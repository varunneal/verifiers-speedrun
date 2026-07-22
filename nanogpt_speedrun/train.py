"""Reference training script for nanogpt-speedrun — the torchrun entrypoint you start from.

This is the reference `train.py`: it `import`s the FROZEN `frozen_runner` (which owns the data
stream, the official timer, and validation) and mirrors baseline.py's optimization trajectory
EXACTLY. You are free to rewrite everything here, but must keep leaving the model where the
runner can `validate()` it (i.e. end by calling `frozen_runner.finish(model, ...)`).

Contract:
  * `model(inputs) -> logits` (softcapped) — the model forward returns LOGITS, not a loss.
  * The training loop computes its OWN training loss from those logits (CE, identical math to
    baseline — just moved out of forward).
  * `frozen_runner.get_train_loader(...)` supplies the train-only stream (never the val set).
  * `frozen_runner.validate(model, ...)` gives periodic feedback (optional, your own use).
  * `frozen_runner.finish(model, ...)` runs the final validate, stops the clock, emits the result.

Launch: `torchrun --standalone --nproc_per_node=1 train.py` (1×H100). For a cheap smoke, set a small
step budget: `TRAIN_STEPS=20 torchrun --standalone --nproc_per_node=1 train.py`.
"""

import copy
import os
import time

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.distributed as dist

# The clock starts when frozen_runner is imported (its module-level t0). Import it early so the
# official wall-time bracket covers the whole script (compile + training + validation).
# Flat imports: train.py is the torchrun entrypoint and the SSOT ships frozen_runner.py
# AND frozen_optimizer.py alongside it in the box workdir — the `nanogpt_speedrun` package does
# not exist on the box.
import frozen_runner
# The optimizers, their hyperparameters, base LRs, weight init, and compute budget are FROZEN —
# import them from frozen_optimizer, don't redefine. Your freedom is the ARCHITECTURE (the GPT below)
# and the per-weight Muon-vs-AdamW assignment (the explicit param lists below). The LR multiplier is
# already baked into fo.LR_*.
import frozen_optimizer as fo


# ─── Distributed Setup ─────────────────────────────────────────────────────────

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
world_size = dist.get_world_size()
rank = dist.get_rank()
is_main = rank == 0
# world_size must divide 8: local_batch_size = BATCH_SIZE // world_size must be a whole
# number of MBS-token microbatches per rank (8/world_size microbatches: 8 at ws=1, 1 at ws=8).
assert 8 % world_size == 0


# ─── Config (trajectory hyperparameters — identical to baseline) ───────────────

VOCAB_SIZE = 4096
SEQ_LEN = 1024
BATCH_SIZE = fo.BATCH_SIZE  # tokens per step across all GPUs (FROZEN — the fixed token budget)
MBS = 64  # microbatch size (sequences) — memory/grad-accum knob (grad-accum-invariant, not frozen)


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

    def forward(self, inputs: Tensor):
        # Model contract: forward returns LOGITS (softcapped), NOT a loss. The softcap is
        # architecture (kept identical to baseline); cross-entropy moves out to the training loop
        # (train loss) and to frozen_runner.validate (val loss).
        x = self.out_norm(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.out_norm(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return logits


# ─── Training ─────────────────────────────────────────────────────────────────
# (Muon + its batched Newton-Schulz kernel are FROZEN — see frozen_optimizer.Muon /
# frozen_optimizer.muon_step_stacked, imported as fo above.)

TRAIN_STEPS = fo.TRAIN_STEPS  # FROZEN step budget (default 1000; runner may override for smoke runs)
TIME_LIMIT = 1800  # runaway guard (self-terminate a hung run); not the scoring cap

model = GPT(vocab_size=VOCAB_SIZE, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)

# FROZEN weight init (scheme + scale, co-tuned with the LRs → frozen).
fo.init_weights(model)

for p in model.parameters():
    dist.broadcast(p.detach(), 0)

# ── Optimizer assignment: each parameter goes to EXACTLY ONE of Muon / AdamW ──────────────────
# Your one lever over the frozen optimizers — assign every weight explicitly (2D hidden matrix →
# Muon; embedding / output head / 1D gain+bias → AdamW).
# WATCH OUT: only ndim<2 params are auto-collected (scalar_params). A new 2D weight you forget to add
# to muon_params lands in NO optimizer and silently stays at init — check every param is in one group.

# 2D hidden matrices → Muon (one entry per matrix; extend this when you add hidden weights).
muon_params = []
for block in model.blocks:
    muon_params += [
        block.attn.q.weight, block.attn.k.weight, block.attn.v.weight, block.attn.proj.weight,
        block.mlp.fc.weight, block.mlp.proj.weight,
    ]

# Everything else → AdamW: the input embedding, the output head, and all 1D gains + biases.
scalar_params = [p for p in model.parameters() if p.ndim < 2]

def build_optimizers():
    """Construct the FROZEN optimizers over your chosen param lists, capturing each group's
    base LR as `initial_lr` (the per-step schedule scales from it). Called once up front and again
    after the warmup reset below, so the timed run gets pristine (empty-momentum) optimizer state."""
    opts = [
        fo.AdamW([dict(params=[model.embed.weight], lr=fo.LR_EMBED),
                  dict(params=[model.lm_head.weight], lr=fo.LR_HEAD),
                  dict(params=scalar_params, lr=fo.LR_SCALAR)]),
        fo.Muon(muon_params, lr=fo.LR_MUON),
    ]
    for opt in opts:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return opts

optimizers = build_optimizers()

# ── Warmup compile OFF the clock, then reset to the exact init ─────────────────────────────────
# Run a few throwaway steps to compile every train-path kernel (so torch.compile's one-time build is
# excluded from training_time), then discard them: restore the captured init, rebuild the optimizers
# fresh, and reopen the loader at position 0 — the timed loop starts as if no warmup ran.
WARMUP_STEPS = 3
initial_state = copy.deepcopy(model.state_dict())
warmup_loader = frozen_runner.get_train_loader(
    BATCH_SIZE, SEQ_LEN, device=device, world_size=world_size, rank=rank
)
for _ in range(WARMUP_STEPS):
    batch = next(warmup_loader, None)
    if batch is None:
        break
    inputs, targets = batch
    for i in range(len(inputs) // MBS):
        mb_targets = targets[i*MBS:(i+1)*MBS]
        logits = model(inputs[i*MBS:(i+1)*MBS])
        loss = F.cross_entropy(logits.view(mb_targets.numel(), -1), mb_targets.view(-1), reduction="sum")
        loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)

# Reset — discard warmup entirely: params → captured init, optimizers → fresh, data → position 0.
model.zero_grad(set_to_none=True)
model.load_state_dict(initial_state)
optimizers = build_optimizers()
del warmup_loader, initial_state

# Train-only stream (created after warmup so timed training starts at data position 0).
train_loader = frozen_runner.get_train_loader(
    BATCH_SIZE, SEQ_LEN, device=device, world_size=world_size, rank=rank
)

# `training_time` = the honor-system 20-min-cap quantity: the stepping loop only, excluding compile
# (warmed above) and validation (bracketed out below). Not the official wall-time (that's finish()).
training_time = 0
dist.barrier()
t0 = time.perf_counter()

for step in range(TRAIN_STEPS + 1):
    # Validation (feedback only — the scored val is finish() at the end). Bracketed out of
    # training_time (+= before / reset t0 after) so it doesn't count against the cap.
    if frozen_runner.should_validate(step, TRAIN_STEPS):
        dist.barrier()
        training_time += time.perf_counter() - t0
        val_loss = frozen_runner.validate(model, device=device, world_size=world_size)
        if is_main:
            # Runner-owned log line (strict format) — you format nothing.
            frozen_runner.log_val(step, TRAIN_STEPS, val_loss, training_time)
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
        # model(inputs) -> logits; compute the training loss HERE (identical math to baseline's
        # in-forward CE, just moved into the loop): F.cross_entropy(..., reduction="sum").
        mb_inputs = inputs[i*MBS:(i+1)*MBS]
        mb_targets = targets[i*MBS:(i+1)*MBS]
        logits = model(mb_inputs)
        loss = F.cross_entropy(logits.view(mb_targets.numel(), -1), mb_targets.view(-1), reduction="sum")
        loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

    eta = fo.lr_schedule(step)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)

# "I'm done; score this model." — all ranks call finish (validate runs a collective); it stops the
# official clock and emits result.json. training_time is passed in so the record carries it.
frozen_runner.finish(model, device=device, world_size=world_size, rank=rank, training_time=training_time)

dist.destroy_process_group()
