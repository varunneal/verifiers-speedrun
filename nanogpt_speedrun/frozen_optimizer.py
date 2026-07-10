"""Frozen optimizer / init / LR module for Track B (PLAN.md §3, §4).

Track B constrains the agent to *architecture* research: it may NOT touch the optimizer
definitions, their hyperparameters, the base learning rates, the weight-init scheme/scale,
or the compute budget (batch size + # of steps). This module owns all of those. The agent's
`train.py` `import`s it and references its symbols; it must not redefine or shadow them
(honor-system for now — AST checks + runtime attestation come later, PLAN §4).

What the agent DOES still choose freely (its architecture-level degree of freedom): the
*membership* — which parameters go to Muon vs AdamW. That is one binary choice per weight,
expressed as the param lists the agent passes to `Muon(...)` / `AdamW(...)`. The reference
`train.py` writes those lists explicitly, so introducing a new weight is a conscious "→ Muon"
or "→ AdamW" decision, not something silently swept up by a shape filter.

Design invariants (mirrors frozen_runner.py):
  * Importable WITHOUT a GPU or torchrun. No cuda/dist calls at module scope; every collective
    is guarded inside a function. The pure config + init logic is unit-testable on CPU.
  * The LR multiplier is RUNNER-INJECTED: read once from ``$LR_MULT`` at import (the SSOT
    ``run_training_job`` sets it per sweep point). The agent cannot set it — the base-LR
    constants below are already pre-scaled by it, so referencing e.g. ``LR_EMBED`` yields the
    swept value directly. Default 1.0 reproduces the calibrated baseline (val loss 2.759).
"""

from __future__ import annotations

import os

import torch
from torch import Tensor
import torch.distributed as dist


# ─── Runner-injected LR multiplier (Track B LR-sensitivity sweep) ──────────────
# Read ONCE at import from the environment the SSOT (run_training_job) controls. The agent
# never sets this; the base LRs below are pre-scaled by it. 1.0 == the calibrated 1× point.
LR_MULT = float(os.environ.get("LR_MULT", "1.0"))


# ─── Frozen compute budget (fixed tokens; PLAN §3) ─────────────────────────────
# Fixed # steps × fixed tokens/step == a fixed TOKEN budget. Both are frozen so "1000 steps"
# is a coherent fixed-compute budget. TRAIN_STEPS stays env-overridable so the runner can set
# short smoke runs; the frozen Track-B value is 1000 (the ~17-min 1×H100 baseline).
BATCH_SIZE = 8 * 64 * 1024  # tokens per step across all GPUs (frozen)
TRAIN_STEPS = int(os.environ.get("TRAIN_STEPS", "1000"))

# The one LR-schedule knob (steady ×1.0, then linear cooldown to 0 over the final fraction).
# PLAN §3 leaves cooldown-fraction exposure open; DECISION: start FROZEN, revisit in Phase 3.
COOLDOWN_FRAC = 0.7


# ─── Frozen base learning rates (calibrated per-role; pre-scaled by the multiplier) ──
# These are the baseline's per-parameter LRs (PLAN §3 "the base learning rate"). The single
# runner-injected LR_MULT scales ALL of them uniformly — that uniform scaling IS the swept
# quantity whose AUC Track B scores. Referencing these already yields the swept value.
LR_EMBED = 0.7 * LR_MULT
LR_HEAD = 0.004 * LR_MULT
LR_SCALAR = 0.015 * LR_MULT
LR_MUON = 0.025 * LR_MULT


# ─── Frozen AdamW hyperparameters ──────────────────────────────────────────────
ADAMW_BETAS = (0.8, 0.95)
ADAMW_EPS = 1e-10
ADAMW_WEIGHT_DECAY = 0.001

# ─── Frozen Muon hyperparameters ───────────────────────────────────────────────
MUON_WEIGHT_DECAY = 0.05
MUON_MU = 0.95


# ─── Muon Optimizer (frozen definition) ────────────────────────────────────────

@torch.compile
def muon_step_stacked(grads: Tensor, momentums: Tensor, mu: float) -> tuple[Tensor, Tensor]:
    """Batched Muon update: momentum + nesterov + Newton-Schulz orthogonalization.

    grads:     (N, rows, cols) bf16
    momentums: (N, rows, cols) bf16
    Returns:   (updates, new_momentums) both (N, rows, cols)

    Stacks same-shape params into ONE compiled bmm instead of ~72 per-param Newton-Schulz calls
    (the throughput optimization). Trajectory-identical to the per-param update — each param's
    result depends only on its own grad+momentum, so batching order can't change it; verified
    numerically vs the per-param reference to 0 max|diff| on square and both non-square shapes.
    `tall` is captured from the ORIGINAL shape so the transpose-back is symmetric (a naive
    `X.size(-2) > X.size(-1)` after the loop reads the already-transposed X → wrong for rows>cols).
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
    """Frozen batched-Muon optimizer for the 2D hidden matrices the agent routes here.

    Identical update to the calibrated baseline. Unlike the earlier inline copy in train.py,
    this reads ``world_size``/``rank`` from the (already-initialized) process group INSIDE
    ``step`` rather than closing over module globals — so the frozen module has no distributed
    state at import and stays CPU-importable. At world_size==1 (no dist / tests) each rank owns
    every param and the cross-rank all_gather degenerates to a self-copy, so it is skipped.
    """

    def __init__(self, params, lr=LR_MUON, weight_decay=MUON_WEIGHT_DECAY, mu=MUON_MU):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        dist_on = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if dist_on else 1
        rank = dist.get_rank() if dist_on else 0

        for group in self.param_groups:
            params = group["params"]
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["mu"]

            # Determine which params this rank is responsible for (identical rank-sharding to the
            # per-param version: params are pre-sorted by size, strided by world_size).
            my_params = []
            for base_i in range(0, len(params), world_size):
                idx = base_i + rank
                if idx < len(params):
                    p = params[idx]
                    if len(self.state[p]) == 0:
                        self.state[p]["momentum"] = torch.zeros_like(p)
                    my_params.append(p)

            # Group this rank's params by shape, stack each bucket, run one batched Newton-Schulz.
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

            # Sync params across ranks. At world_size==1 each rank already owns and updates every
            # param, so this all_gather degenerates to a self-copy (a provable value no-op) — skip it.
            if world_size > 1:
                params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
                for base_i in range(0, len(params_pad), world_size):
                    dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


# ─── AdamW factory (frozen hyperparameters; agent supplies the param groups) ────

def AdamW(param_groups):
    """Frozen AdamW: fixed betas / eps / weight_decay. The agent passes the param GROUPS —
    ``[dict(params=[...], lr=LR_EMBED), ...]`` — choosing membership and using the frozen LRs
    above. ``fused`` follows CUDA availability (True on the real GPU run == the calibrated
    setup; False on CPU test boxes, which never run the reference trajectory).
    """
    return torch.optim.AdamW(
        param_groups,
        betas=ADAMW_BETAS,
        eps=ADAMW_EPS,
        weight_decay=ADAMW_WEIGHT_DECAY,
        fused=torch.cuda.is_available(),
    )


# ─── Frozen weight init (scheme + scale; PLAN §3 — co-tuned with LR, so frozen) ─

def init_weights(model) -> None:
    """Frozen weight-init scheme + scale, applied in-place over ``model.named_parameters()``.

    Identical to the calibrated baseline's init: ``*proj*`` weights zeroed (residual-branch
    zero-init), ``*embed*`` weights standard-normal, other weights normal with std
    ``sqrt(0.33)/sqrt(fan_in)``, biases zeroed, ``gains`` set to 1. Name-keyed so it applies to
    whatever architecture the agent builds (params whose names don't match keep torch defaults).

    Extending the arch: init keys on the NAME SUFFIX — any ``*.weight`` is initialized for you (a
    ``proj`` in the name → zeroed for a residual branch, ``embed`` → the large N(0,1), else → the
    fan-in normal above); ``*.bias`` → 0; ``*.gains`` → 1. The footguns are the special cases: a
    residual projection you want zeroed must have ``proj`` in its name, a learnable gain must be named
    ``*gains``, and a param ending in none of weight/bias/gains keeps torch's default — set it yourself.
    """
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()
            else:
                w.normal_(std=0.33 ** 0.5 / w.size(-1) ** 0.5)
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)


# ─── Frozen LR schedule (steady, then linear cooldown) ─────────────────────────

def lr_schedule(step: int) -> float:
    """The frozen per-step LR multiplier: steady ×1.0 for the first ``1 - COOLDOWN_FRAC`` of
    training, then linear decay to 0 over the final ``COOLDOWN_FRAC``. Scales the base LRs each
    step (the agent applies it as ``group["lr"] = group["initial_lr"] * lr_schedule(step)``).
    """
    progress = step / TRAIN_STEPS
    if progress < 1 - COOLDOWN_FRAC:
        return 1.0
    return (1 - progress) / COOLDOWN_FRAC


__all__ = [
    "LR_MULT",
    "BATCH_SIZE",
    "TRAIN_STEPS",
    "COOLDOWN_FRAC",
    "LR_EMBED",
    "LR_HEAD",
    "LR_SCALAR",
    "LR_MUON",
    "ADAMW_BETAS",
    "ADAMW_EPS",
    "ADAMW_WEIGHT_DECAY",
    "MUON_WEIGHT_DECAY",
    "MUON_MU",
    "muon_step_stacked",
    "Muon",
    "AdamW",
    "init_weights",
    "lr_schedule",
]
