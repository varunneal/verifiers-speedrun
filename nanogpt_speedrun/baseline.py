"""
Baseline GPT training script for nanogpt-speedrun.
Muon optimizer + AdamW, SentencePiece tokenizer (vocab_size=4096), FineWeb 10B.
"""

import os
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


# ─── Distributed Setup ─────────────────────────────────────────────────────────

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
world_size = dist.get_world_size()
rank = dist.get_rank()
is_main = rank == 0
# world_size must divide 8: local_batch_size = BATCH_SIZE // world_size must be a whole
# number of MBS-token microbatches per rank (8/world_size microbatches: 8 at ws=1, 1 at ws=8).
# This is a real invariant, not an 8-GPU assumption — it holds and stays meaningful at ws=1.
assert 8 % world_size == 0


# ─── Data Loading ──────────────────────────────────────────────────────────────

VOCAB_SIZE = 4096
SEQ_LEN = 1024
BATCH_SIZE = 8 * 64 * 1024  # tokens per step across all GPUs
MBS = 64  # microbatch size (sequences)
VAL_TOKENS = 20 * 524288

def load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens
    return tokens

def distributed_data_generator(pattern: str, batch_size: int, seq_len: int = SEQ_LEN, loop: bool = False):
    files = sorted(Path("/data/sp4096").glob(pattern))
    if not files:
        files = sorted(Path("/data").glob(pattern))
    assert files, "No files found"
    local_batch_size = batch_size // world_size
    file_iter = iter(files)
    tokens, pos = load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            try:
                tokens, pos = load_data_shard(next(file_iter)), 0
            except StopIteration:
                if not loop:
                    return
                file_iter = iter(files)
                tokens, pos = load_data_shard(next(file_iter)), 0
        buf = tokens[pos + rank * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device=device, dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device=device, dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


# ─── Architecture ─────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = nn.Linear(dim, hdim, bias=True)
        self.k = nn.Linear(dim, hdim, bias=True)
        self.v = nn.Linear(dim, hdim, bias=True)
        self.proj = nn.Linear(hdim, dim, bias=True)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            scale=0.12, is_causal=True
        ).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.proj(y)

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = nn.Linear(dim, hdim, bias=True)
        self.proj = nn.Linear(hdim, dim, bias=True)

    def forward(self, x: Tensor):
        return self.proj(self.fc(x).relu().square())

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.out_norm = RMSNorm(model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=True)
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                m.bfloat16()

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.out_norm(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.out_norm(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


# ─── Muon Optimizer ──────────────────────────────────────────────────────────

@torch.compile
def muon_step_stacked(grads: Tensor, momentums: Tensor, mu: float) -> tuple[Tensor, Tensor]:
    """Batched Muon update: momentum + nesterov + Newton-Schulz orthogonalization.

    grads:     (N, rows, cols) bf16
    momentums: (N, rows, cols) bf16
    Returns:   (updates, new_momentums) both (N, rows, cols)
    """
    momentums.lerp_(grads, 1 - mu)
    updates = grads.lerp_(momentums, mu)

    X = updates.bfloat16()
    tall = updates.size(-2) > updates.size(-1)
    if tall:
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        A = X @ X.mT
        B = -1.5 * A + 0.5 * A @ A
        X = 2.0 * X + B @ X

    if tall:
        X = X.mT

    X *= max(1, updates.size(-2) / updates.size(-1)) ** 0.5
    return X, momentums

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = group["params"]
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["mu"]

            # Determine which params this rank is responsible for
            my_params = []
            for base_i in range(0, len(params), world_size):
                idx = base_i + rank
                if idx < len(params):
                    p = params[idx]
                    if len(self.state[p]) == 0:
                        self.state[p]["momentum"] = torch.zeros_like(p)
                    my_params.append(p)

            # Group by shape, stack, and process each bucket
            shape_buckets: dict[tuple, list] = {}
            for p in my_params:
                shape_buckets.setdefault(p.shape, []).append(p)

            for shape, bucket in shape_buckets.items():
                grads = torch.stack([p.grad for p in bucket])                    # (N, rows, cols)
                moms = torch.stack([self.state[p]["momentum"] for p in bucket])  # (N, rows, cols)

                updates, new_moms = muon_step_stacked(grads, moms, mu)

                for i, p in enumerate(bucket):
                    self.state[p]["momentum"].copy_(new_moms[i])
                    p.mul_(1 - lr * wd)
                    p.add_(updates[i], alpha=-lr)

            # Sync params across ranks
            if world_size > 1:
                params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
                for base_i in range(0, len(params_pad), world_size):
                    dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


# ─── Training ─────────────────────────────────────────────────────────────────

TRAIN_STEPS = int(os.environ.get("TRAIN_STEPS", "10000"))
COOLDOWN_FRAC = 0.7
TIME_LIMIT = 7200  # 2 hours

model = GPT(vocab_size=VOCAB_SIZE, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)

for name, p in model.named_parameters():
    w = p.data
    if name.endswith("weight"):
        if "proj" in name:
            w.zero_()
        elif "embed" in name:
            w.normal_()
        else:
            w.normal_(std=0.33**0.5 / w.size(-1)**0.5)
    elif name.endswith("bias"):
        w.zero_()
    elif name.endswith("gains"):
        w.normal_(mean=1, std=0)

for p in model.parameters():
    dist.broadcast(p.detach(), 0)

optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.7),
                    dict(params=[model.lm_head.weight], lr=0.004),
                    dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.015)],
                   betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
optimizer2 = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                  lr=0.025, weight_decay=0.05)
optimizers = [optimizer1, optimizer2]
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]

train_loader = distributed_data_generator("fineweb_train_*.bin", BATCH_SIZE)
val_inputs, val_targets = next(distributed_data_generator("fineweb_val_*.bin", VAL_TOKENS))

def validate():
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for i in range(len(val_inputs) // MBS):
            val_loss += model(val_inputs[i*MBS:(i+1)*MBS], val_targets[i*MBS:(i+1)*MBS])
    dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
    val_loss = val_loss.item() / VAL_TOKENS
    model.train()
    return val_loss

def lr_schedule(step):
    progress = step / TRAIN_STEPS
    if progress < 1 - COOLDOWN_FRAC:
        return 1.0
    return (1 - progress) / COOLDOWN_FRAC

training_time = 0
dist.barrier()
t0 = time.perf_counter()

for step in range(TRAIN_STEPS + 1):
    # Validation
    val_step_freq = 125 if step / TRAIN_STEPS < 0.9 else 25
    if step % val_step_freq == 0 or step == TRAIN_STEPS:
        dist.barrier()
        training_time += time.perf_counter() - t0
        val_loss = validate()
        if is_main:
            print(f"step:{step}/{TRAIN_STEPS} val_loss:{val_loss:.5f} time:{training_time:.3f}s")
        dist.barrier()
        t0 = time.perf_counter()

    if step == TRAIN_STEPS or training_time >= TIME_LIMIT:
        break

    # Training step
    batch = next(train_loader, None)
    if batch is None:
        break
    inputs, targets = batch
    assert len(inputs) % MBS == 0
    for i in range(len(inputs) // MBS):
        model(inputs[i*MBS:(i+1)*MBS], targets[i*MBS:(i+1)*MBS]).backward()
    for p in model.parameters():
        assert p.grad is not None
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

    eta = lr_schedule(step)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)

if is_main:
    final_loss = validate()
    print(f"FINAL_VAL_LOSS:{final_loss}")
    print(f"WALL_TIME:{training_time:.3f}")

dist.destroy_process_group()
