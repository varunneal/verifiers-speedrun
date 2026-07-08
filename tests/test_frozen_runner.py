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


# ─── Result emission: the enriched run record (PLAN §6) ────────────────────────

# The exact §6 schema `result.json` must carry (the ONLY thing `submit` parses).
_RECORD_KEYS = {
    "run_id", "lr_mult", "n_steps", "final_val_loss", "training_time",
    "wall_time", "code_sha256", "started_at", "finished_at",
}


def test_write_result_produces_enriched_record(tmp_path):
    path = tmp_path / "result.json"
    result = frozen_runner.write_result(
        3.2812, 123.456, path,
        training_time=100.0, run_id="abc123", lr_mult=2.0, n_steps=1000,
        code_sha256="deadbeef",
        started_at="2026-01-01T00:00:00+00:00", finished_at="2026-01-01T00:20:00+00:00",
    )
    # Trusted scalars + honor-system training_time + provenance all present in the returned dict.
    assert result["final_val_loss"] == 3.2812
    assert result["wall_time"] == 123.456
    assert result["training_time"] == 100.0
    assert result["run_id"] == "abc123"
    assert result["lr_mult"] == 2.0
    assert result["n_steps"] == 1000
    assert result["code_sha256"] == "deadbeef"

    # On-disk file parses (json.load, not a scrape) and carries exactly the §6 schema.
    loaded = json.loads(path.read_text())
    assert set(loaded.keys()) == _RECORD_KEYS
    assert isinstance(loaded["final_val_loss"], float)
    assert isinstance(loaded["wall_time"], float)
    assert loaded["final_val_loss"] == pytest.approx(3.2812)


def test_write_result_coerces_to_float(tmp_path):
    # Ints (e.g. a wall_time of exactly 100) must be written as JSON floats.
    path = tmp_path / "result.json"
    result = frozen_runner.write_result(3, 100, path)
    assert isinstance(result["final_val_loss"], float)
    assert isinstance(result["wall_time"], float)
    loaded = json.loads(path.read_text())
    assert isinstance(loaded["final_val_loss"], float)
    assert isinstance(loaded["wall_time"], float)


def test_build_result_defaults_from_injected_env(monkeypatch):
    # The runner-injected fields (which the tool sets, not the agent) default from the env.
    monkeypatch.setenv("RUN_ID", "r-42")
    monkeypatch.setenv("LR_MULT", "5.0")
    monkeypatch.setenv("TRAIN_STEPS", "200")
    monkeypatch.setenv("CODE_SHA256", "cafe")
    r = frozen_runner.build_result(2.5, 300.0, training_time=250.0)
    assert (r["run_id"], r["lr_mult"], r["n_steps"], r["code_sha256"]) == ("r-42", 5.0, 200, "cafe")
    assert (r["final_val_loss"], r["wall_time"], r["training_time"]) == (2.5, 300.0, 250.0)
    assert r["started_at"] and r["finished_at"]  # ISO timestamps present


def test_build_result_falls_back_without_env(monkeypatch):
    for k in ("RUN_ID", "LR_MULT", "TRAIN_STEPS", "CODE_SHA256"):
        monkeypatch.delenv(k, raising=False)
    r = frozen_runner.build_result(1.0, 2.0)
    assert r["run_id"] == ""            # no RUN_ID injected → empty
    assert r["lr_mult"] == 1.0          # LR_MULT default = the 1× point
    assert r["n_steps"] == 1000         # TRAIN_STEPS default
    assert r["training_time"] is None   # not passed → null
    assert isinstance(r["code_sha256"], str)  # falls back to hashing the entrypoint (best-effort)


def test_emit_result_writes_record_and_prints(tmp_path, capsys):
    # emit_result = write_result (enriched record) + legacy stdout markers (belt-and-suspenders).
    path = tmp_path / "result.json"
    frozen_runner.emit_result(3.2812, 123.456, path, training_time=100.0,
                              run_id="x", lr_mult=1.0, n_steps=1000, code_sha256="h")
    out = capsys.readouterr().out
    assert "FINAL_VAL_LOSS:3.2812" in out
    assert "WALL_TIME:123.456" in out
    loaded = json.loads(path.read_text())
    assert set(loaded.keys()) == _RECORD_KEYS
    assert loaded["final_val_loss"] == 3.2812 and loaded["wall_time"] == 123.456
    assert loaded["training_time"] == 100.0 and loaded["run_id"] == "x"


# ─── Human log lines: runner format + robust curve parse (PLAN §6) ─────────────

def test_log_val_strict_format(capsys):
    # training_time is SECONDS → logged as integer milliseconds; val_loss to 4 dp.
    line = frozen_runner.log_val(125, 1000, 3.49409, 12.0)
    assert line == "step:125/1000 val_loss:3.4941 train_time:12000ms"
    assert frozen_runner.log_val(1000, 1000, 2.7606, 865.0) == \
        "step:1000/1000 val_loss:2.7606 train_time:865000ms"
    assert "step:125/1000 val_loss:3.4941 train_time:12000ms" in capsys.readouterr().out


def test_log_val_line_is_distinct_from_agent_noise():
    # The strict format keeps runner lines separable from the agent's free-form prints (PLAN §6):
    # a future reader picks val lines out by this shape and ignores everything else. We assert the
    # shape here rather than ship a parser the env doesn't yet consume.
    line = frozen_runner.log_val(500, 1000, 2.9410, 400.0)
    assert line.startswith("step:500/1000 val_loss:") and line.endswith("ms")
    for noise in ("train_loss: 3.51", "[dbg] grad_norm=1.23", "UserWarning: torchy", "FINAL_VAL_LOSS:2.76"):
        assert not noise.startswith("step:")  # agent/footer lines don't collide with the val shape


# ─── Self-print header: self-contained log, gated OFF in tests ─────────────────

def test_emit_source_header_is_self_contained(tmp_path, capsys):
    script = tmp_path / "train.py"
    script.write_text("print('hello from the script')\n# the whole source\n")
    header = frozen_runner.emit_source_header(str(script))
    assert "print('hello from the script')" in header
    assert "=" * 80 in header  # source / body separator
    assert "print('hello from the script')" in capsys.readouterr().out


def test_emit_source_header_missing_file_degrades(capsys):
    header = frozen_runner.emit_source_header("/nonexistent/train.py")
    assert "source unavailable" in header  # best-effort — never raises


def test_source_header_gated_off_under_pytest():
    # Under pytest (entrypoint isn't train.py, no RUN_ID injected), the import-time self-print is OFF
    # — so importing frozen_runner in a test never dumps a script's source into the test output.
    assert frozen_runner._should_emit_source_header() is False
