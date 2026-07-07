"""Frozen runner for the nanogpt-speedrun validation contract (PLAN.md §2, §5).

This module is the FROZEN side of the run. On the official re-run WE control it (`verify`),
so its timer and `validate()` are trustworthy regardless of what the agent's `train.py` does.
The agent's `train.py` `import`s this module and calls into it:

    - ``get_train_loader(...)`` — the train-ONLY data stream (the agent never receives the val set).
    - ``validate(model, ...)``  — loads the held-out val set INTERNALLY, computes the CE itself
                                  from ``model(inputs) -> logits`` (the val targets never enter the
                                  caller's namespace).
    - ``finish(model, ...)``    — the agent's explicit "I'm done; score this model": final
                                  validate, stop the clock, emit the trusted result.

Design invariants:
  * Importable WITHOUT a GPU or torchrun. NO cuda / dist / process-group calls at module scope;
    every collective is guarded inside a function. This keeps the pure helpers (CE math, result
    emission) unit-testable on CPU with no running process group.
  * The official clock starts at IMPORT (module-level ``t0``). ``finish()`` stops it, so the
    measured wall-time is the whole import -> finish bracket, which INCLUDES torch.compile,
    training, and validation (PLAN §5 — "time the script, not the infrastructure").
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.distributed as dist

# ─── Official clock ────────────────────────────────────────────────────────────
# The clock starts the instant this module is imported. Because `train.py` imports
# frozen_runner near the top, this brackets essentially the entire script (compile +
# training + validation), matching PLAN §5. `finish()` reads it to stop the clock.
t0 = time.perf_counter()

# ─── Contract constants (must match the reference trajectory in train.py) ──────
VOCAB_SIZE = 4096
SEQ_LEN = 1024
VAL_TOKENS = 20 * 524288  # held-out validation tokens; the official-loss denominator
# Val batch is chunked over sequences to bound vocab*seq*batch memory. 64 == baseline's MBS,
# so `validate()` sums the CE in the exact same chunk boundaries/order as baseline.validate()
# → numerically identical reduction.
VAL_CHUNK_SEQS = 64

# Data patterns/locations. The train loader ONLY ever globs the train pattern (the agent never
# sees the val set); the val pattern is used solely by the internal val loader.
TRAIN_SHARD_PATTERN = "fineweb_train_*.bin"
VAL_SHARD_PATTERN = "fineweb_val_*.bin"
DATA_DIRS = ("/data/sp4096", "/data")

# The trusted, machine-readable result file. P1.c's SSOT reads THIS (not stdout) to obtain the
# official (loss, time) — it replaces the throwaway stdout parsing scaffold from P0.b.
RESULT_FILENAME = "result.json"

# Cached held-out val batch (loaded once, on first validate; never handed to the caller).
_val_batch_cache: tuple[torch.Tensor, torch.Tensor] | None = None


# ─── Data loading ──────────────────────────────────────────────────────────────

def load_data_shard(file: Path) -> torch.Tensor:
    """Read a tokenized FineWeb shard (uint16 tokens behind a 256×int32 header)."""
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        f.seek(256 * 4)
        # numpy-free read: readinto a bytearray (a writable buffer), NOT tensor.numpy() — the
        # torch-only training image has no numpy, and `tensor.numpy()` requires it. torch.frombuffer
        # then wraps the same bytes (no copy) as a uint16 tensor — identical tokens to the old path.
        buf = bytearray(2 * num_tokens)
        nbytes = f.readinto(buf)
        assert nbytes == 2 * num_tokens
    return torch.frombuffer(buf, dtype=torch.uint16)


def _find_shards(pattern: str, data_dirs=DATA_DIRS) -> list[Path]:
    """Return the sorted shards matching `pattern`, trying each data dir in order.

    Mirrors baseline's "glob /data/sp4096, fall back to /data" behaviour. `data_dirs` is a
    parameter purely so unit tests can point it at a tmp dir of fake .bin files.
    """
    for d in data_dirs:
        files = sorted(Path(d).glob(pattern))
        if files:
            return files
    return []


def _data_generator(pattern: str, batch_size: int, seq_len: int, *,
                    device, world_size: int, rank: int, loop: bool = False):
    """Byte-for-byte port of baseline.distributed_data_generator (sharding math preserved).

    Yields ``(inputs, targets)`` of shape ``(-1, seq_len)`` for the calling rank's shard.
    Kept private so both the (public) train loader and the (internal) val loader share the
    exact same sharding logic.
    """
    files = _find_shards(pattern)
    assert files, f"No files found for pattern {pattern!r}"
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


def get_train_loader(batch_size: int, seq_len: int = SEQ_LEN, *,
                     device, world_size: int, rank: int):
    """The TRAIN-ONLY data stream handed to `train.py`.

    Generator yielding ``(inputs, targets)`` drawn ONLY from ``fineweb_train_*.bin``. The pattern
    is hardcoded to the train shards here, so the agent's script can never obtain the val set via
    this loader — the held-out val data is loaded internally by ``validate()`` only. Sharding math
    is identical to baseline's ``distributed_data_generator`` (same ``local_batch_size`` split).
    """
    return _data_generator(
        TRAIN_SHARD_PATTERN, batch_size, seq_len,
        device=device, world_size=world_size, rank=rank, loop=False,
    )


def _load_val_batch(*, device, world_size: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw the single held-out val batch (VAL_TOKENS) — mirrors baseline's
    ``next(distributed_data_generator("fineweb_val_*.bin", VAL_TOKENS))``."""
    gen = _data_generator(
        VAL_SHARD_PATTERN, VAL_TOKENS, SEQ_LEN,
        device=device, world_size=world_size, rank=rank, loop=False,
    )
    return next(gen)


def _get_val_batch(*, device, world_size: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cached held-out val batch, loading it once on first call."""
    global _val_batch_cache
    if _val_batch_cache is None:
        _val_batch_cache = _load_val_batch(device=device, world_size=world_size, rank=rank)
    return _val_batch_cache


# ─── Cross-entropy (the val loss the frozen runner owns) ───────────────────────

def cross_entropy_sum(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Summed token cross-entropy for one (micro)batch of logits — the loss reduction WE own.

    Identical math to baseline's in-forward CE: ``F.cross_entropy(logits.view(numel, -1),
    targets.view(-1), reduction="sum")``. Pure (no cuda/dist) → unit-testable on CPU.
    """
    return F.cross_entropy(
        logits.reshape(targets.numel(), -1), targets.reshape(-1), reduction="sum"
    )


def chunked_cross_entropy_sum(logits: torch.Tensor, targets: torch.Tensor,
                              chunk_seqs: int = VAL_CHUNK_SEQS) -> torch.Tensor:
    """Summed CE over the leading (batch/sequence) dim, accumulated in `chunk_seqs`-sized chunks.

    Sums the same per-token losses as a single ``cross_entropy_sum`` over the whole batch; the
    chunking only bounds peak memory (vocab*seq*chunk instead of vocab*seq*batch). Equal up to
    float non-associativity. Pure → unit-testable on CPU. (This mirrors, on precomputed logits,
    exactly the accumulation `validate()` does over the model's per-chunk logits.)
    """
    n = logits.size(0)
    total = logits.new_zeros(())
    num_chunks = (n + chunk_seqs - 1) // chunk_seqs
    for i in range(num_chunks):
        lc = logits[i * chunk_seqs:(i + 1) * chunk_seqs]
        tc = targets[i * chunk_seqs:(i + 1) * chunk_seqs]
        total = total + cross_entropy_sum(lc, tc)
    return total


# ─── Validation (frozen; owns the val CE and val targets) ──────────────────────

def should_validate(step: int, total_steps: int) -> bool:
    """Runner-owned periodic-validation cadence for the agent's FEEDBACK (PLAN §5).

    Validate more often near the end, where the LR cooldown makes the loss move fast: every 125
    steps through the first 90% of training, every 25 thereafter, and always on the final step.
    This is only the feedback cadence — the SCORED validation is separate: `finish()` runs it once
    at the very end regardless. Moving this out of `train.py` keeps the cadence (and thus how often
    the loss is read) frozen-side rather than agent-controlled.
    """
    freq = 125 if step / total_steps < 0.9 else 25
    return step % freq == 0 or step == total_steps


def validate(model, *, device, world_size: int) -> float:
    """Compute the official held-out validation loss.

    Loads the held-out val set INTERNALLY (cached after first load; the val targets never enter
    the caller's namespace), runs `model` in eval()/no_grad calling ``model(inputs) -> logits``,
    computes the cross-entropy ITSELF (chunked over the batch), all_reduce-SUMs the loss across
    ranks, and returns ``loss_sum / VAL_TOKENS``. Restores the model's prior train/eval mode.

    Numerically identical to baseline.validate()'s reduction: same VAL_CHUNK_SEQS(=MBS) chunking,
    same ``F.cross_entropy(reduction="sum")`` accumulation order, same ``all_reduce`` SUM, same
    ``/ VAL_TOKENS`` denominator.
    """
    # rank is read from the (already-initialized) process group rather than passed, so the
    # signature stays `(model, *, device, world_size)`. Falls back to 0 with no dist (e.g. tests).
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    inputs, targets = _get_val_batch(device=device, world_size=world_size, rank=rank)

    was_training = model.training
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    with torch.no_grad():
        num_seqs = inputs.size(0)
        for i in range(num_seqs // VAL_CHUNK_SEQS):
            logits = model(inputs[i * VAL_CHUNK_SEQS:(i + 1) * VAL_CHUNK_SEQS])
            tc = targets[i * VAL_CHUNK_SEQS:(i + 1) * VAL_CHUNK_SEQS]
            loss_sum = loss_sum + cross_entropy_sum(logits, tc)
    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    val_loss = loss_sum.item() / VAL_TOKENS
    if was_training:
        model.train()
    return val_loss


# ─── Result emission (the trusted machine-readable score) ──────────────────────

def write_result(final_val_loss: float, wall_time: float,
                 path: str | Path = RESULT_FILENAME) -> dict:
    """Write the trusted ``result.json`` and return the dict written.

    This file — ``{"final_val_loss": <float>, "wall_time": <float>}`` in the CWD — is the trusted
    emission that REPLACES stdout parsing in P1.c's SSOT. Pure I/O (no cuda/dist) → unit-testable.
    """
    result = {"final_val_loss": float(final_val_loss), "wall_time": float(wall_time)}
    Path(path).write_text(json.dumps(result))
    return result


def emit_result(final_val_loss: float, wall_time: float,
                path: str | Path = RESULT_FILENAME) -> dict:
    """Emit the official result: the trusted ``result.json`` PLUS legacy stdout lines.

    ``result.json`` is what the SSOT trusts (P1.c). The ``FINAL_VAL_LOSS:`` / ``WALL_TIME:`` prints
    are belt-and-suspenders for human logs and the legacy stdout scraper — keep the exact marker
    format the reference baseline used.
    """
    result = write_result(final_val_loss, wall_time, path)
    print(f"FINAL_VAL_LOSS:{final_val_loss}")
    print(f"WALL_TIME:{wall_time:.3f}")
    return result


# ─── Finish (stop the clock; score the model) ──────────────────────────────────

def finish(model, *, device, world_size: int, rank: int) -> tuple[float, float]:
    """The agent's explicit "I'm done; score this model" call.

    All ranks must call this (``validate`` runs a collective all_reduce). It barriers, runs a final
    ``validate(model)``, stops the official clock (``wall = perf_counter() - t0`` — the import->finish
    bracket, INCLUDING compile/training/validation per PLAN §5), and — on rank 0 only — EMITs the
    trusted result (``result.json`` + legacy stdout lines). Returns ``(final_val_loss, wall_time)``.
    """
    if world_size > 1:
        dist.barrier()
    final_val_loss = validate(model, device=device, world_size=world_size)
    wall_time = time.perf_counter() - t0
    if rank == 0:
        emit_result(final_val_loss, wall_time)
    return final_val_loss, wall_time
