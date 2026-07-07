"""CPU-only unit tests for `nanogpt_speedrun.frozen_runner` (P1.a gate).

No GPU, no torchrun, no process group. These exercise the PURE helpers — the chunked val CE, the
result emission, the train-only glob pattern — and confirm the module imports cleanly with no
CUDA / dist. Run: `.venv/bin/python -m pytest tests/test_frozen_runner.py -x -q`.
"""

import json
import os
import sys

# Ensure THIS worktree's `nanogpt_speedrun` is imported (not an installed copy elsewhere).
_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORKTREE_ROOT not in sys.path:
    sys.path.insert(0, _WORKTREE_ROOT)

import pytest
import torch
import torch.nn.functional as F
import torch.distributed as dist

from nanogpt_speedrun import frozen_runner


# ─── Runner-owned validation cadence (PLAN §5) ─────────────────────────────────

def test_should_validate_cadence():
    total = 1000

    def old_inline(step):  # the exact cadence that used to live in train.py
        freq = 125 if step / total < 0.9 else 25
        return step % freq == 0 or step == total

    # frozen_runner.should_validate reproduces the old inline cadence for every step.
    assert all(frozen_runner.should_validate(s, total) == old_inline(s) for s in range(total + 1))

    hits = [s for s in range(total + 1) if frozen_runner.should_validate(s, total)]
    assert hits[:7] == [0, 125, 250, 375, 500, 625, 750]   # every 125 through 90%
    assert hits[-6:] == [875, 900, 925, 950, 975, 1000]    # every 25 in the last 10%, incl. final
    assert frozen_runner.should_validate(total, total)     # always validates on the final step
    assert not frozen_runner.should_validate(1, total)     # a plain step is not a val step


# ─── Importability (no CUDA / no dist required at import) ───────────────────────

def test_imports_without_cuda_or_dist():
    # The mere fact this module imported (on a CPU-only test host) proves import needs no CUDA.
    assert not dist.is_initialized(), "frozen_runner must not init a process group at import"
    # The official clock is armed at import time as a plain float.
    assert isinstance(frozen_runner.t0, float)


def test_reimport_is_clean():
    # Re-importing must not touch CUDA/dist either (guards against module-scope collectives).
    import importlib
    importlib.reload(frozen_runner)
    assert not dist.is_initialized()


# ─── Cross-entropy correctness: chunked == single F.cross_entropy(reduction="sum") ──

@pytest.mark.parametrize("dtype,rtol,atol", [
    (torch.float64, 1e-10, 1e-10),  # proves the algorithm (float64 removes rounding noise)
    (torch.float32, 1e-4, 1e-2),    # proves it in the production dtype (logits are .float())
])
@pytest.mark.parametrize("chunk_seqs", [1, 3, 7, 64, 200, 512])
def test_chunked_ce_equals_single(dtype, rtol, atol, chunk_seqs):
    torch.manual_seed(0)
    n_seqs, vocab = 200, 37  # n_seqs deliberately NOT a multiple of most chunk sizes
    logits = torch.randn(n_seqs, vocab, dtype=dtype)
    targets = torch.randint(0, vocab, (n_seqs,))

    single = frozen_runner.cross_entropy_sum(logits, targets)
    chunked = frozen_runner.chunked_cross_entropy_sum(logits, targets, chunk_seqs=chunk_seqs)

    # Chunking covers every token regardless of divisibility → same sum up to float associativity.
    assert torch.allclose(single, chunked, rtol=rtol, atol=atol), (single.item(), chunked.item())


def test_cross_entropy_sum_matches_torch_reference():
    # cross_entropy_sum is exactly F.cross_entropy(..., reduction="sum") — the reduction WE own.
    torch.manual_seed(1)
    mbs, seq, vocab = 4, 16, 29  # 3D logits (batch, seq, vocab) as the model emits
    logits = torch.randn(mbs, seq, vocab, dtype=torch.float64)
    targets = torch.randint(0, vocab, (mbs, seq))
    ours = frozen_runner.cross_entropy_sum(logits, targets)
    ref = F.cross_entropy(logits.reshape(mbs * seq, vocab), targets.reshape(-1), reduction="sum")
    assert torch.allclose(ours, ref, rtol=1e-12, atol=1e-12)


# ─── Train-loader pattern: only ever globs the train shards (never val) ────────

def test_train_shard_pattern_is_train_only():
    assert frozen_runner.TRAIN_SHARD_PATTERN == "fineweb_train_*.bin"
    assert "val" not in frozen_runner.TRAIN_SHARD_PATTERN
    assert "val" not in frozen_runner.VAL_SHARD_PATTERN or frozen_runner.VAL_SHARD_PATTERN != frozen_runner.TRAIN_SHARD_PATTERN


def test_find_shards_globs_only_matching_pattern(tmp_path):
    # A dir holding BOTH train and val shards — the train pattern must never pick up the val file.
    for name in ("fineweb_train_000000.bin", "fineweb_train_000001.bin", "fineweb_val_000000.bin"):
        (tmp_path / name).write_bytes(b"")
    found = frozen_runner._find_shards(frozen_runner.TRAIN_SHARD_PATTERN, [str(tmp_path)])
    names = sorted(p.name for p in found)
    assert names == ["fineweb_train_000000.bin", "fineweb_train_000001.bin"]
    assert all("val" not in n for n in names)


def test_get_train_loader_uses_train_pattern(monkeypatch):
    # Confirm get_train_loader's data glob is the TRAIN pattern (and only that) by capturing the
    # pattern _find_shards is called with, then aborting before any (fake) shard is read.
    captured = {}

    def fake_find(pattern, data_dirs=frozen_runner.DATA_DIRS):
        captured["pattern"] = pattern
        raise RuntimeError("stop-before-load")

    monkeypatch.setattr(frozen_runner, "_find_shards", fake_find)
    gen = frozen_runner.get_train_loader(1024, device="cpu", world_size=1, rank=0)
    with pytest.raises(RuntimeError, match="stop-before-load"):
        next(gen)
    assert captured["pattern"] == "fineweb_train_*.bin"
    assert "val" not in captured["pattern"]


# ─── Result emission: result.json is valid JSON with two float keys ────────────

def test_write_result_produces_valid_json(tmp_path):
    path = tmp_path / "result.json"
    result = frozen_runner.write_result(3.2812, 123.456, path)

    # Returned dict.
    assert result == {"final_val_loss": 3.2812, "wall_time": 123.456}

    # On-disk file parses and has exactly the two float keys.
    loaded = json.loads(path.read_text())
    assert set(loaded.keys()) == {"final_val_loss", "wall_time"}
    assert isinstance(loaded["final_val_loss"], float)
    assert isinstance(loaded["wall_time"], float)
    assert loaded["final_val_loss"] == pytest.approx(3.2812)
    assert loaded["wall_time"] == pytest.approx(123.456)


def test_write_result_coerces_to_float(tmp_path):
    # Ints (e.g. a wall_time of exactly 100) must be written as JSON floats.
    path = tmp_path / "result.json"
    result = frozen_runner.write_result(3, 100, path)
    assert isinstance(result["final_val_loss"], float)
    assert isinstance(result["wall_time"], float)
    loaded = json.loads(path.read_text())
    assert isinstance(loaded["final_val_loss"], float)
    assert isinstance(loaded["wall_time"], float)


def test_emit_result_writes_file_and_prints(tmp_path, capsys):
    # emit_result = write_result + legacy stdout markers (belt-and-suspenders / human logs).
    path = tmp_path / "result.json"
    frozen_runner.emit_result(3.2812, 123.456, path)
    out = capsys.readouterr().out
    assert "FINAL_VAL_LOSS:3.2812" in out
    assert "WALL_TIME:123.456" in out
    loaded = json.loads(path.read_text())
    assert loaded == {"final_val_loss": 3.2812, "wall_time": 123.456}
