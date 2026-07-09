"""Reference training script for nanogpt-speedrun — the torchrun entrypoint an agent starts from.

This is the reference `train.py`: it `import`s the FROZEN `frozen_runner` (which owns the data
stream, the official timer, and validation) and mirrors baseline.py's optimization trajectory
EXACTLY. The agent is free to rewrite everything here, but must keep leaving the model where the
runner can `validate()` it (i.e. end by calling `frozen_runner.finish(model, ...)`).

Contract (PLAN §2):
  * `model(inputs) -> logits` (softcapped) — the model forward returns LOGITS, not a loss.
  * The training loop computes its OWN training loss from those logits (CE, identical math to
    baseline — just moved out of forward).
  * `frozen_runner.get_train_loader(...)` supplies the train-only stream (never the val set).
  * `frozen_runner.validate(model, ...)` gives periodic feedback (optional, agent's own use).
  * `frozen_runner.finish(model, ...)` runs the final validate, stops the clock, emits the result.
"""

import copy
import os
import time

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.distributed as dist

# The clock starts when frozen_runner is imported (its module-level t0). Import it early so the
# official wall-time bracket covers the whole script (compile + training + validation), PLAN §5.
# Flat imports (PLAN §2): train.py is the torchrun entrypoint and the SSOT ships frozen_runner.py
# AND frozen_optimizer.py alongside it in the box workdir — the `nanogpt_speedrun` package does
# not exist on the box.
import frozen_runner
# Track B: the optimizers, their hyperparameters, the base LRs, the weight init, and the compute
# budget are FROZEN — imported from here, not defined by the agent. The agent's remaining freedom
# is the ARCHITECTURE (the GPT below) and the per-weight Muon-vs-AdamW assignment (the explicit
# param lists further down). The runner-injected LR multiplier is already baked into fo.LR_*.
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
# This is a real invariant, not an 8-GPU assumption — it holds and stays meaningful at ws=1.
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

def qk_clip(x: Tensor, clip_val) -> Tensor:
    """Clip per-head vectors by L2 norm to bound attention logits."""
    norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = torch.clamp(clip_val / norms, max=1.0)
    return x * scale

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
        self.qk_clip_scale = head_dim ** 0.5
        hdim = self.num_heads * self.head_dim
        self.q = nn.Linear(dim, hdim, bias=False)
        self.k = nn.Linear(dim, hdim, bias=False)
        self.v = nn.Linear(dim, hdim, bias=False)
        self.proj = nn.Linear(hdim, dim, bias=False)
        # Per-head, input-dependent gate on the value-embed: dim -> num_heads (one scalar per head).
        self.ve_gate = nn.Linear(dim, self.num_heads, bias=True)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor, value_embed: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        ve = value_embed.view(B, T, self.num_heads, self.head_dim)
        gate = torch.sigmoid(self.ve_gate(x))            # (B, T, num_heads) — per-head, input-dependent
        v = v + gate.unsqueeze(-1) * ve                  # per-head scalar gate on the value-embed
        q, k = qk_clip(q, self.qk_clip_scale), qk_clip(k, self.qk_clip_scale)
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
        self.fc = nn.Linear(dim, hdim, bias=False)
        self.proj = nn.Linear(hdim, dim, bias=False)

    def forward(self, x: Tensor):
        return self.proj(self.fc(x).relu().square())

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)


    def forward(self, x: Tensor, value_embed: Tensor):
        x = x + self.attn(self.norm1(x), value_embed)
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, model_dim)
        # Per-layer value-embedding table (a row-block per layer). An nn.Embedding so its parameter is
        # named `value_embeds.weight` -> the FROZEN `init_weights` "embed" branch owns its init
        # (standard normal), exactly like any embedding: the agent introduces the module, the frozen
        # contract sets the init scale (PLAN §3 — init is frozen, not agent-chosen). Cast to bf16 by
        # the module loop below; gathered per-block in forward (not materialized all at once).
        self.value_embeds = nn.Embedding(num_layers * self.vocab_size, model_dim)
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.out_norm = RMSNorm(model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=True)

        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                m.bfloat16()

    def forward(self, inputs: Tensor):
        # value_embeds.weight is (num_layers*vocab, dim); view to (num_layers, vocab, dim) WITHOUT
        # gathering, then index each block's rows by token id inside the loop -> (B, T, dim) per block
        # (materialized one block at a time, not all num_layers at once).
        vt = self.value_embeds.weight.view(len(self.blocks), self.vocab_size, -1)

        x = self.out_norm(self.embed(inputs))
        for i, block in enumerate(self.blocks):
            x = block(x, vt[i][inputs])
        logits = self.lm_head(self.out_norm(x)).float()
        logits = 30 * torch.sigmoid(logits / 7.5)
        # logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return logits


# ─── Training ─────────────────────────────────────────────────────────────────
# (Muon + its batched Newton-Schulz kernel are FROZEN — see frozen_optimizer.Muon /
# frozen_optimizer.muon_step_stacked, imported as fo above.)

TRAIN_STEPS = fo.TRAIN_STEPS  # FROZEN step budget (default 1000; runner may override for smoke runs)
TIME_LIMIT = 7200  # 2 hours (feedback-loop safety guard on the reference's own training_time)

model = GPT(vocab_size=VOCAB_SIZE, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)

# FROZEN weight init (scheme + scale, co-tuned with the LRs → frozen; PLAN §3).
fo.init_weights(model)

for p in model.parameters():
    dist.broadcast(p.detach(), 0)

# ── Optimizer assignment: each parameter goes to EXACTLY ONE of Muon / AdamW ──────────────────
# This is the agent's one lever over the (otherwise frozen) optimizers: the binary choice of
# WHICH optimizer each weight belongs to. The lists are EXPLICIT on purpose — when you add a new
# weight to the architecture, slot it here deliberately (2D hidden matrix → Muon; embedding /
# output head / 1D gain+bias → AdamW). The optimizer defs, their hyperparameters, and the base
# LRs (fo.LR_*, already carrying the runner-injected multiplier) are frozen — don't redefine them.

# 2D hidden matrices → Muon (one entry per matrix; extend this when you add hidden weights).
muon_params = []
for block in model.blocks:
    muon_params += [
        block.attn.q.weight, block.attn.k.weight, block.attn.v.weight, block.attn.proj.weight,
        block.mlp.fc.weight, block.mlp.proj.weight,
    ]

# Everything else → AdamW: the input embedding, the value-embed table + per-head gate matrices, the
# output head, and all 1D gains + biases. The gate weights are 2D so they fall THROUGH the ndim<2
# filter below — collected explicitly here, else they'd be assigned to no optimizer and never train.
scalar_params = [p for p in model.parameters() if p.ndim < 2]
gate_weights = [block.attn.ve_gate.weight for block in model.blocks]

def build_optimizers():
    """Construct the FROZEN optimizers over the agent's chosen param lists, capturing each group's
    base LR as `initial_lr` (the per-step schedule scales from it). Called once up front and again
    after the warmup reset below, so the timed run gets pristine (empty-momentum) optimizer state."""
    opts = [
        fo.AdamW([dict(params=[model.embed.weight], lr=fo.LR_EMBED),
                  dict(params=[model.value_embeds.weight], lr=fo.LR_EMBED),
                  dict(params=[model.lm_head.weight], lr=fo.LR_HEAD),
                  dict(params=gate_weights, lr=fo.LR_SCALAR),
                  dict(params=scalar_params, lr=fo.LR_SCALAR)]),
        fo.Muon(muon_params, lr=fo.LR_MUON),
    ]
    for opt in opts:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return opts

optimizers = build_optimizers()

# ── Warmup kernels OFF the training-time clock, then reset to the exact init ───────────────────
# modded-nanoGPT convention (train_gpt.py 2077→2105→2122): torch.compile's one-time kernel build
# is a fixed cost that doesn't help reach lower loss, so it is EXCLUDED from the honor-system
# training_time (PLAN §5; the official frozen_runner wall still counts it). We run a few THROWAWAY
# training steps to force compilation of every train-path kernel (fwd/bwd, the batched-Muon shape
# buckets, the AdamW step), then RESET: restore the model to its exact captured init, rebuild the
# optimizers with empty state, and open a fresh train loader at data position 0. The warmup's
# updates are entirely discarded, so the timed loop below starts from precisely the state a
# no-warmup run would — the scored loss is unchanged by construction. (The eval/validate path is
# already excluded from training_time — it's bracketed out of every val below — so it needn't be
# warmed here.)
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

# Train-only stream from the frozen runner (created AFTER warmup so timed training starts at the
# beginning of the data; the agent never receives the val set — validation is owned by
# frozen_runner.validate / .finish).
train_loader = frozen_runner.get_train_loader(
    BATCH_SIZE, SEQ_LEN, device=device, world_size=world_size, rank=rank
)

# `training_time` is the reference's OWN feedback instrumentation (for the periodic prints and the
# TIME_LIMIT guard) and is now the honor-system 20-min-cap quantity — it EXCLUDES compile (warmed
# up above) and validation (bracketed out below). It is NOT the official score — the official
# wall-time comes from frozen_runner.finish (the import->finish bracket, which counts compile +
# validation too, PLAN §5).
training_time = 0
dist.barrier()
t0 = time.perf_counter()

for step in range(TRAIN_STEPS + 1):
    # Validation (feedback only; a pure read — no optimizer step, so the trajectory is unchanged).
    # The cadence is RUNNER-OWNED (frozen_runner.should_validate); the SCORED val is finish() at the
    # end. Bracketed out of training_time (the += before / t0 reset after) so val isn't in the cap.
    if frozen_runner.should_validate(step, TRAIN_STEPS):
        dist.barrier()
        training_time += time.perf_counter() - t0
        val_loss = frozen_runner.validate(model, device=device, world_size=world_size)
        if is_main:
            # Runner-owned log line (strict format; PLAN §6) — the agent formats nothing.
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

# "I'm done; score this model." All ranks call finish (validate runs a collective all_reduce); it
# stops the official clock and, on rank 0, emits the enriched result.json record (+ legacy markers).
# `training_time` (the honor-system §5 quantity) is handed in so the record carries it (PLAN §6).
frozen_runner.finish(model, device=device, world_size=world_size, rank=rank, training_time=training_time)

dist.destroy_process_group()
