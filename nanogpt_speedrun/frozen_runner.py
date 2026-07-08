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

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.distributed as dist

# ─── Official clock ────────────────────────────────────────────────────────────
# The clock starts the instant this module is imported. Because `train.py` imports
# frozen_runner near the top, this brackets essentially the entire script (compile +
# training + validation), matching PLAN §5. `finish()` reads it to stop the clock.
t0 = time.perf_counter()
# Wall-clock epoch at import (for the result.json `started_at` timestamp — `t0` is monotonic and
# not convertible to a calendar time). `finished_at` is stamped at `finish()`.
_started_epoch = time.time()
# torchrun sets RANK in the env before `dist.init_process_group`, so this is readable at import —
# used to gate the rank-0-only self-print header below without needing a live process group.
_RANK = int(os.environ.get("RANK", "0"))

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


# ─── Human log line (runner-formatted; PLAN §6) ────────────────────────────────
# The log is the submission substrate: a self-contained, human-readable record whose STRUCTURED
# lines the runner owns (the agent formats nothing). The agent's own free-form prints interleave
# and are harmless — the authoritative numbers live in `result.json`, never in a scrape of the log.


def log_val(step: int, total_steps: int, val_loss: float, training_time: float) -> str:
    """Print ONE runner-formatted validation line (modded-nanoGPT style) and return it.

    Format: ``step:{step}/{total} val_loss:{loss:.4f} train_time:{ms}ms`` — a strict, distinctive
    signature so it stays cleanly separable from the agent's own free-form prints (a future log
    reader can pick these lines out and ignore everything else). `training_time` is in SECONDS (the
    §5 honor-system quantity); logged as integer milliseconds. Feedback only — the scored numbers
    come from `result.json`, never from parsing this line.
    """
    line = (
        f"step:{step}/{total_steps} "
        f"val_loss:{val_loss:.4f} "
        f"train_time:{int(round(training_time * 1000))}ms"
    )
    print(line)
    return line


def emit_source_header(path: str | None = None) -> str:
    """Print the training script's own source as the HEAD of the log (modded-nanoGPT style).

    Makes each log SELF-CONTAINED (PLAN §6: "you submit logs; the logs contain the code"): the exact
    code that produced the run is the first thing in the log, so a future `verify` can re-run exactly
    what the log documents. Reads `path` (default the torchrun entrypoint ``sys.argv[0]``), prints it
    followed by a ``=``-line separator, and returns what it printed. Best-effort — unreadable source
    degrades to a short note rather than raising.
    """
    src_path = path or (sys.argv[0] if sys.argv else "")
    try:
        source = Path(src_path).read_text()
    except Exception:
        source = f"# <source unavailable: {src_path!r}>\n"
    header = f"{source}\n{'=' * 80}\n"
    print(header, end="")
    return header


def _should_emit_source_header() -> bool:
    """Self-print the source only for REAL tool-launched runs — rank 0, `RUN_ID` injected by the
    tool, and the entrypoint actually named `train.py`. The `train.py` name check keeps the header
    from firing (and printing pytest's own source) when this module is merely imported in a test."""
    try:
        return (
            _RANK == 0
            and bool(os.environ.get("RUN_ID"))
            and Path(sys.argv[0]).name == "train.py"
        )
    except Exception:
        return False


# ─── Result emission (the trusted machine-readable record; PLAN §6) ────────────

def _iso(epoch: float) -> str:
    """UTC ISO-8601 timestamp for an epoch seconds value."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _hash_entrypoint() -> str:
    """SHA-256 of the entrypoint source — the fallback `code_sha256` when the tool didn't inject
    one (e.g. a bash-launched run). Tool-injected `CODE_SHA256` is authoritative; this keeps the
    record well-formed regardless. Best-effort → "" if the source can't be read."""
    try:
        return hashlib.sha256(Path(sys.argv[0]).read_bytes()).hexdigest()
    except Exception:
        return ""


def build_result(final_val_loss: float, wall_time: float, *, training_time: float | None = None,
                 run_id: str | None = None, lr_mult: float | None = None,
                 n_steps: int | None = None, code_sha256: str | None = None,
                 started_at: str | None = None, finished_at: str | None = None) -> dict:
    """Assemble the enriched run record (PLAN §6).

    Runner-injected fields default from the env the SSOT set (`RUN_ID`, `LR_MULT`, `TRAIN_STEPS`,
    `CODE_SHA256`) so the agent formats nothing; explicit args override (tests / callers).
    `code_sha256` falls back to hashing the entrypoint when the tool didn't inject it. `final_val_loss`
    and `wall_time` are the runner-MEASURED (trusted) scalars; `training_time` is the agent-reported
    §5 honor-system quantity. Pure (no cuda/dist) → unit-testable.
    """
    if run_id is None:
        run_id = os.environ.get("RUN_ID", "")
    if lr_mult is None:
        lr_mult = float(os.environ.get("LR_MULT", "1.0"))
    if n_steps is None:
        n_steps = int(os.environ.get("TRAIN_STEPS", "1000"))
    if code_sha256 is None:
        code_sha256 = os.environ.get("CODE_SHA256") or _hash_entrypoint()
    return {
        "run_id": run_id,
        "lr_mult": float(lr_mult),
        "n_steps": int(n_steps),
        "final_val_loss": float(final_val_loss),
        "training_time": (None if training_time is None else float(training_time)),
        "wall_time": float(wall_time),
        "code_sha256": code_sha256,
        "started_at": started_at or _iso(_started_epoch),
        "finished_at": finished_at or _iso(time.time()),
    }


def write_result(final_val_loss: float, wall_time: float,
                 path: str | Path = RESULT_FILENAME, **fields) -> dict:
    """Write the trusted, enriched ``result.json`` (PLAN §6) and return the dict written.

    The record is what `submit` parses (`json.load`, never a stdout scrape). `**fields`
    (training_time / run_id / lr_mult / n_steps / code_sha256 / timestamps) pass through to
    `build_result`, which defaults the runner-injected fields from env. Pure I/O → unit-testable.
    """
    result = build_result(final_val_loss, wall_time, **fields)
    Path(path).write_text(json.dumps(result))
    return result


def emit_result(final_val_loss: float, wall_time: float,
                path: str | Path = RESULT_FILENAME, **fields) -> dict:
    """Emit the official record: the trusted ``result.json`` PLUS legacy stdout markers.

    ``result.json`` is what the SSOT trusts. The ``FINAL_VAL_LOSS:`` / ``WALL_TIME:`` prints are
    belt-and-suspenders for human logs and the legacy stdout scraper (keep the exact marker format).
    """
    result = write_result(final_val_loss, wall_time, path, **fields)
    print(f"FINAL_VAL_LOSS:{final_val_loss}")
    print(f"WALL_TIME:{wall_time:.3f}")
    return result


# ─── Finish (stop the clock; score the model) ──────────────────────────────────

def finish(model, *, device, world_size: int, rank: int,
           training_time: float | None = None) -> tuple[float, float]:
    """The agent's explicit "I'm done; score this model" call.

    All ranks must call this (``validate`` runs a collective all_reduce). It barriers, runs a final
    ``validate(model)``, stops the official clock (``wall = perf_counter() - t0`` — the import->finish
    bracket, INCLUDING compile/training/validation per PLAN §5), and — on rank 0 only — EMITs the
    enriched ``result.json`` record (+ legacy stdout markers). Returns ``(final_val_loss, wall_time)``.

    `training_time` is the caller's honor-system §5 training-time (compile/val excluded); passed in
    because the agent measures it (the runner only owns the official `wall_time`). Recorded into
    ``result.json`` for the submission bundle (PLAN §6); ``None`` if the caller didn't track it.
    """
    if world_size > 1:
        dist.barrier()
    final_val_loss = validate(model, device=device, world_size=world_size)
    wall_time = time.perf_counter() - t0
    if rank == 0:
        emit_result(final_val_loss, wall_time, training_time=training_time)
    return final_val_loss, wall_time


# ─── Self-print the source at import (modded-nanoGPT style; PLAN §6) ────────────
# For a real tool-launched run this fires the instant `train.py` does `import frozen_runner`, so the
# script's own source is the FIRST thing in the log — making the log a self-contained submission.
# Gated (rank 0 · tool-injected RUN_ID · entrypoint named train.py) so it never fires under pytest.
if _should_emit_source_header():
    try:
        emit_source_header()
    except Exception:
        pass
