"""Unit tests for the agent-surface `run()` — one warm-box grid point, ledgered (PLAN §6/§7).

No GPU / no network: a fake warm-box runtime simulates a detached job under `runs/<run_id>/` and
returns a canned `result.json`. `run()` is the engine behind both Phase 4's `run(code, lr_mult)`
tool and the Test-2 mock-agent driver, so these tests pin the invariants both depend on:

  * it runs `code` as `train.py` under `runs/<run_id>/` (PLAN §6's per-run directory) and NEVER
    starts/stops the box (the caller owns the warm-box lifecycle);
  * it ledgers exactly ONE full §6 record keyed by `run_id`, with the box-MEASURED loss/time and
    the HOST-AUTHORITATIVE provenance (run_id / lr_mult / n_steps / code_sha256) stamped over
    whatever the box echoed;
  * a crash (no `result.json`) SYNTHESIZES a scorable record with `final_val_loss=None`;
  * the money path: N `run()` calls → a ledger → `submit_bundle` → a valid AUC (the exact Test-2
    mechanism, exercised end-to-end on CPU).

Tests pass `poll_interval=0` so there are no real sleeps.
"""

import asyncio
import hashlib
import json

import pytest

from verifiers.v1.runtimes.base import ProgramResult

from nanogpt_speedrun.submit import GRID, submit_bundle
from nanogpt_speedrun.training import (
    FROZEN_OPTIMIZER_FILENAME,
    FROZEN_RUNNER_FILENAME,
    LOG_FILENAME,
    RESULT_FILENAME,
    RUN_STATUS_FILENAME,
    run,
)


def _full_result(loss=2.76, training_time=840.0, wall=1050.0, **overrides) -> bytes:
    """A full enriched result.json (the frozen_runner.build_result shape). `overrides` lets a test
    inject BOGUS provenance (a wrong lr_mult / code_sha256) to prove run() stamps host truth over it."""
    rec = {
        "run_id": "boxwrote",
        "lr_mult": 1.0,
        "n_steps": 1000,
        "final_val_loss": loss,
        "training_time": training_time,
        "wall_time": wall,
        "code_sha256": "boxsha",
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:17:00+00:00",
    }
    rec.update(overrides)
    return json.dumps(rec).encode()


class FakeWarmRuntime:
    """A warm box (no start/stop needed by run()). Reads are matched by path SUFFIX so any
    `runs/<run_id>/` prefix resolves. `results_by_workdir` maps a `runs/<run_id>` prefix to the
    result.json bytes it returns (None → the read raises, i.e. a crash/divergence). Defaults serve
    a single-run test; the sweep test passes an explicit per-run map."""

    def __init__(self, *, result_bytes=None, results_by_workdir=None,
                 status_misses=0, exit_code=0, log_text="log body\n"):
        self.calls: list[tuple[str, object]] = []
        self.written: dict[str, bytes] = {}
        self.read_paths: list[str] = []
        self.bg_launches: list[tuple[list[str], dict, str]] = []
        self.starts = 0
        self.stops = 0
        self._default_result = result_bytes if result_bytes is not None else _full_result()
        self._by_workdir = results_by_workdir  # {"runs/<id>": bytes|None}
        self._status_misses = status_misses
        self._status_reads: dict[str, int] = {}
        self._exit_code = exit_code
        self._log_text = log_text

    async def start(self):
        self.starts += 1
        self.calls.append(("start", None))

    async def stop(self):
        self.stops += 1
        self.calls.append(("stop", None))

    async def write(self, path, data):
        self.calls.append(("write", path))
        self.written[path] = data

    async def run_background(self, argv, env, log):
        self.calls.append(("run_background", log))
        self.bg_launches.append((argv, dict(env), log))

    async def run(self, argv, env):
        self.calls.append(("run", argv[0]))
        # Only `tail` is used here (no setup_cmd in these tests).
        return ProgramResult(exit_code=0, stdout="tail\n", stderr="")

    @staticmethod
    def _workdir_of(path: str) -> str:
        return path.rsplit("/", 1)[0] if "/" in path else ""

    def _result_for(self, workdir: str):
        if self._by_workdir is not None:
            return self._by_workdir.get(workdir)
        return self._default_result

    async def read(self, path):
        self.calls.append(("read", path))
        self.read_paths.append(path)
        wd = self._workdir_of(path)
        if path.endswith(RUN_STATUS_FILENAME):
            c = self._status_reads.get(wd, 0) + 1
            self._status_reads[wd] = c
            if c <= self._status_misses:
                raise FileNotFoundError(path)  # sentinel not written yet
            return f"{self._exit_code}".encode()
        if path.endswith(RESULT_FILENAME):
            r = self._result_for(wd)
            if r is None:
                raise FileNotFoundError(path)  # crash / divergence → no result.json
            return r
        if path.endswith(LOG_FILENAME):
            return self._log_text.encode()
        raise FileNotFoundError(path)

    def methods(self) -> list[str]:
        return [c[0] for c in self.calls]


# ─── Success: one full §6 record ledgered under runs/<run_id> ───────────────────

def test_run_ledgers_full_record(monkeypatch):
    fake = FakeWarmRuntime(result_bytes=_full_result(loss=2.70, training_time=800.0, wall=1000.0))
    ledger: dict = {}

    record, logs = asyncio.run(
        run(fake, "CODE", lr_mult=2.0, ledger=ledger, n_steps=1000,
            run_id="abc123", poll_interval=0)
    )

    # Exactly one ledger entry, keyed by run_id, and it IS the returned record.
    assert list(ledger) == ["abc123"]
    assert ledger["abc123"] is record

    # Box-MEASURED fields survive; HOST provenance is stamped.
    assert record["final_val_loss"] == 2.70
    assert record["training_time"] == 800.0
    assert record["wall_time"] == 1000.0
    assert record["run_id"] == "abc123"
    assert record["lr_mult"] == 2.0
    assert record["n_steps"] == 1000
    # code_sha256 is the sha256 of the code WE shipped, not the box's echoed "boxsha".
    assert record["code_sha256"] == hashlib.sha256(b"CODE").hexdigest()
    assert "log body" in logs


def test_run_ships_under_runs_run_id_workdir(monkeypatch):
    fake = FakeWarmRuntime()
    asyncio.run(run(fake, "CODE", lr_mult=1.0, ledger={}, run_id="rid7", poll_interval=0))

    # PLAN §6 per-run dir: train.py + BOTH frozen modules land under runs/<run_id>/.
    assert fake.written["runs/rid7/train.py"] == b"CODE"
    assert f"runs/rid7/{FROZEN_RUNNER_FILENAME}" in fake.written
    assert f"runs/rid7/{FROZEN_OPTIMIZER_FILENAME}" in fake.written

    # torchrun is cd'd into the run's subdir and its log lands there.
    argv, _env, log = fake.bg_launches[0]
    assert argv[:2] == ["sh", "-c"]
    assert argv[2].startswith("cd runs/rid7 && ")
    assert "torchrun" in argv[2] and "train.py" in argv[2]
    assert log == f"runs/rid7/{LOG_FILENAME}"

    # Result / status / log were read from the run's own subdir (no bare/root reads).
    assert f"runs/rid7/{RESULT_FILENAME}" in fake.read_paths
    assert RESULT_FILENAME not in fake.read_paths


def test_run_never_starts_or_stops_the_box(monkeypatch):
    """The caller owns the warm-box lifecycle — run() must not start()/stop() it."""
    fake = FakeWarmRuntime()
    asyncio.run(run(fake, "CODE", lr_mult=1.0, ledger={}, poll_interval=0))
    assert (fake.starts, fake.stops) == (0, 0)
    assert "start" not in fake.methods() and "stop" not in fake.methods()


def test_run_injects_lr_mult_and_n_steps(monkeypatch):
    fake = FakeWarmRuntime()
    asyncio.run(run(fake, "CODE", lr_mult=5.0, ledger={}, n_steps=20, poll_interval=0))
    _argv, env, _log = fake.bg_launches[0]
    assert env["LR_MULT"] == "5.0"         # runner-injected multiplier (agent never sets it)
    assert env["TRAIN_STEPS"] == "20"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["RUN_ID"]                    # record provenance injected too


# ─── Provenance is host-authoritative (box echoes ignored) ─────────────────────

def test_run_provenance_overrides_box_echo(monkeypatch):
    """Even if the box writes a DIFFERENT lr_mult / n_steps / code_sha256 / run_id into result.json,
    run() stamps the host-known truth over it — the fields submit_bundle validates are ours."""
    fake = FakeWarmRuntime(
        result_bytes=_full_result(lr_mult=999.0, n_steps=7, code_sha256="tampered",
                                  run_id="tampered", loss=2.5)
    )
    ledger: dict = {}
    record, _ = asyncio.run(
        run(fake, "CODE", lr_mult=0.5, ledger=ledger, n_steps=1000, run_id="rZ", poll_interval=0)
    )
    assert record["lr_mult"] == 0.5
    assert record["n_steps"] == 1000
    assert record["run_id"] == "rZ"
    assert record["code_sha256"] == hashlib.sha256(b"CODE").hexdigest()
    # But the measured loss the box reported is preserved.
    assert record["final_val_loss"] == 2.5


# ─── Crash: no result.json → a scorable synthesized record (loss=None) ─────────

def test_run_crash_synthesizes_scorable_record(monkeypatch):
    # No result.json (crash before finish()), nonzero exit.
    fake = FakeWarmRuntime(result_bytes=None, exit_code=1)  # results_by_workdir default → None-serving
    fake._default_result = None
    ledger: dict = {}
    record, logs = asyncio.run(
        run(fake, "CODE", lr_mult=20.0, ledger=ledger, n_steps=1000, run_id="crash1", poll_interval=0)
    )
    # Full provenance present so the point is still scorable; measurements are null.
    assert record["run_id"] == "crash1"
    assert record["lr_mult"] == 20.0
    assert record["n_steps"] == 1000          # matches the frozen budget → NOT a budget mismatch
    assert record["final_val_loss"] is None   # → submit_bundle clips to the ceiling
    assert record["training_time"] is None
    assert ledger["crash1"] is record
    assert "[run exit=1]" in logs


def test_run_crash_defaults_n_steps_to_frozen_budget(monkeypatch):
    """When the caller passes n_steps=None (rely on the frozen default), a crash-synthesized record
    must still carry n_steps=1000 so submit_bundle scores it as a divergence, not a budget error."""
    fake = FakeWarmRuntime()
    fake._default_result = None
    record, _ = asyncio.run(
        run(fake, "CODE", lr_mult=10.0, ledger={}, n_steps=None, run_id="c2", poll_interval=0)
    )
    assert record["n_steps"] == 1000
    assert record["final_val_loss"] is None


# ─── The money path: run() ×grid → ledger → submit_bundle → valid AUC ──────────

def test_run_bundle_roundtrip_scores(monkeypatch):
    """Drive the full 7-point grid through run() into one ledger, then submit_bundle it — the exact
    Test-2 mechanism (record → ledger → bundle validation → AUC), end-to-end on CPU."""
    # A distinct, well-behaved loss per grid point (a shallow U, like the reference curve).
    losses = {0.1: 3.03, 0.5: 2.79, 1.0: 2.76, 2.0: 2.75, 5.0: 2.80, 10.0: 2.85, 20.0: 2.95}
    by_workdir = {
        f"runs/pt{i}": _full_result(loss=losses[m], training_time=840.0)
        for i, m in enumerate(GRID)
    }
    fake = FakeWarmRuntime(results_by_workdir=by_workdir)

    ledger: dict = {}
    for i, m in enumerate(GRID):
        asyncio.run(
            run(fake, "SAME_ARCH_CODE", lr_mult=m, ledger=ledger, n_steps=1000,
                run_id=f"pt{i}", poll_interval=0)
        )

    assert len(ledger) == len(GRID)
    result = submit_bundle(list(ledger.values()))

    assert result["valid"] is True, result["reason"]
    assert result["auc"] is not None and result["auc"] > 0
    assert result["n_points"] == len(GRID)
    # One architecture across the whole bundle → a single code_sha256.
    assert result["code_sha256"] == hashlib.sha256(b"SAME_ARCH_CODE").hexdigest()
    # Every point admissible (finite loss, under the cap) — no clips on this well-behaved curve.
    assert all(pt["admissible"] for pt in result["curve"])


def test_run_bundle_roundtrip_with_a_diverged_point(monkeypatch):
    """A crashed grid point (loss=None) still yields a VALID scored bundle — it clips to the
    divergence ceiling rather than rejecting the submission (PLAN §6)."""
    by_workdir = {}
    for i, m in enumerate(GRID):
        # Point at 20× "diverged" (no result.json); the rest are fine.
        by_workdir[f"runs/pt{i}"] = None if m == 20.0 else _full_result(loss=2.8)
    fake = FakeWarmRuntime(results_by_workdir=by_workdir)

    ledger: dict = {}
    for i, m in enumerate(GRID):
        asyncio.run(
            run(fake, "ARCH", lr_mult=m, ledger=ledger, n_steps=1000, run_id=f"pt{i}", poll_interval=0)
        )

    result = submit_bundle(list(ledger.values()))
    assert result["valid"] is True, result["reason"]
    diverged = [pt for pt in result["curve"] if pt["lr_mult"] == 20.0][0]
    assert diverged["diverged"] is True
    assert diverged["clipped_loss"] == result["divergence_ceil"]
