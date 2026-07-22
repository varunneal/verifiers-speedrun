"""Unit tests for the Track-B rollout wiring (ROADMAP Phase 4) — the toolset + taskset around the
already-validated `training.run` / `submit_bundle` surface. No GPU / no MCP server:

  * the `SpeedrunToolset` tools are driven directly — `self.state` falls back to the server's
    `_inert_state` (a fresh `SpeedrunState`) outside a real MCP call, which is exactly the manual-run
    hook — with a `FakeWarmRuntime` (reused from test_run) pre-injected as the on-box runtime;
  * the taskset's `@reward` / `@stop` / `@metric` / `@group_reward` / `finalize` are called directly
    (the vf decorators just tag the method, leaving it a normal async bound method).

These pin the wiring that Test 2 exercised on GPU via a hand-written mock driver: run → ledger →
submit_bundle → AUC, plus the reward/stop/finalize a real rollout adds around it.
"""

import asyncio

import pytest

from test_run import FakeWarmRuntime, _full_result  # sibling test module (pytest prepend import)

from nanogpt_speedrun.servers.speedrun import SpeedrunToolset, SpeedrunToolsetConfig
from nanogpt_speedrun.state import SpeedrunState
from nanogpt_speedrun.submit import GRID
from nanogpt_speedrun.taskset import NanoGPTSpeedrunConfig, NanoGPTSpeedrunTaskset


def _toolset(fake, **cfg) -> SpeedrunToolset:
    """A toolset with the on-box runtime pre-injected (so `_ensure_runtime` returns the fake) and a
    fresh inert `SpeedrunState` as `self.state` (the no-channel manual-run path). poll_interval=0 →
    no real sleeps."""
    ts = SpeedrunToolset(SpeedrunToolsetConfig(poll_interval=0.0, run_timeout=1.0, **cfg))
    ts._runtime = fake
    return ts


class _FakeTrace:
    """Minimal Trace stand-in for scoring/stop/finalize: a `state` + a writable `info` dict."""

    def __init__(self, state: SpeedrunState):
        self.state = state
        self.info: dict = {}


# ── Toolset construction resolves the typed state ────────────────────────────────

def test_toolset_resolves_speedrun_state():
    ts = SpeedrunToolset(SpeedrunToolsetConfig())
    assert isinstance(ts._inert_state, SpeedrunState)
    assert ts.config.colocated is True  # colocation is the Track-B default (PLAN §7)


# ── run: ledgers a full record, reads train.py fresh ────────────────────────────

def test_run_tool_ledgers_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH_V1")
    ts = _toolset(FakeWarmRuntime(result_bytes=_full_result(loss=2.70, training_time=800.0)))

    summary = asyncio.run(ts.run_point(lr_mult=2.0, run_id="r1"))

    assert "r1" in ts._inert_state.runs
    rec = ts._inert_state.runs["r1"]
    assert rec["lr_mult"] == 2.0 and rec["final_val_loss"] == 2.70
    assert "run_id=r1" in summary and "2.70" in summary


def test_run_tool_mirrors_live_log_when_configured(tmp_path, monkeypatch):
    """Tap (a): with `live_log_path` set, `run` mirrors the box-side training-log tail to that path
    each poll (so an operator can tail it in flight). status_misses=1 forces one poll iteration."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH_V1")
    live = tmp_path / "live.log"
    fake = FakeWarmRuntime(result_bytes=_full_result(loss=2.70, training_time=800.0),
                           status_misses=1)
    ts = _toolset(fake, live_log_path=str(live))

    asyncio.run(ts.run_point(lr_mult=1.0, run_id="r1"))

    assert live.exists() and live.read_text()  # the live tail was mirrored during the poll loop


def test_run_tool_no_live_log_by_default(tmp_path, monkeypatch):
    """Default (`live_log_path=""`) writes nothing to the fs — unit/manual runs stay side-effect-free."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH_V1")
    fake = FakeWarmRuntime(result_bytes=_full_result(loss=2.70, training_time=800.0),
                           status_misses=1)
    ts = _toolset(fake)  # no live_log_path → tap disabled

    asyncio.run(ts.run_point(lr_mult=1.0, run_id="r1"))

    assert not any(p.name == "current.log" for p in tmp_path.rglob("*"))


def test_run_tool_missing_entrypoint_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no train.py written
    ts = _toolset(FakeWarmRuntime())
    summary = asyncio.run(ts.run_point(lr_mult=1.0))
    assert summary.startswith("ERROR")
    assert ts._inert_state.runs == {}


def test_run_tool_empty_entrypoint_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("   \n")
    ts = _toolset(FakeWarmRuntime())
    summary = asyncio.run(ts.run_point(lr_mult=1.0))
    assert "empty" in summary and ts._inert_state.runs == {}


def test_run_tool_summary_reports_missing_grid_points(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    ts = _toolset(FakeWarmRuntime())
    summary = asyncio.run(ts.run_point(lr_mult=1.0, run_id="only"))
    # One point in → the other six grid multipliers are still needed for a bundle.
    assert "still needed" in summary
    assert "20" in summary  # a not-yet-covered multiplier is listed


# ── the money path: 7 run() calls → submit → valid AUC, terminal ────────────────

def test_full_grid_run_then_submit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ONE_ARCH")  # never edited → code-consistent bundle
    losses = {0.1: 3.03, 0.5: 2.79, 1.0: 2.76, 2.0: 2.75, 5.0: 2.80, 10.0: 2.85, 20.0: 2.95}
    by_workdir = {f"runs/pt{i}": _full_result(loss=losses[m], training_time=840.0)
                  for i, m in enumerate(GRID)}
    ts = _toolset(FakeWarmRuntime(results_by_workdir=by_workdir))

    ids = []
    for i, m in enumerate(GRID):
        asyncio.run(ts.run_point(lr_mult=m, run_id=f"pt{i}"))
        ids.append(f"pt{i}")

    assert len(ts._inert_state.runs) == len(GRID)
    summary = asyncio.run(ts.submit(run_ids=ids))

    st = ts._inert_state
    assert st.submitted is True
    assert st.n_submits == 1
    assert st.best_auc > 0
    assert st.best_result["valid"] is True
    assert st.best_result["n_points"] == len(GRID)
    assert "SUBMITTED" in summary and "AUC" in summary


def test_submit_partial_grid_is_malformed_and_resubmittable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    ts = _toolset(FakeWarmRuntime())
    # Only two of seven grid points.
    ids = []
    for i, m in enumerate([0.5, 2.0]):
        asyncio.run(ts.run_point(lr_mult=m, run_id=f"p{i}"))
        ids.append(f"p{i}")

    summary = asyncio.run(ts.submit(run_ids=ids))
    assert "MALFORMED" in summary
    assert ts._inert_state.submitted is False  # malformed does NOT end the session
    assert ts._inert_state.n_submits == 1


def test_submit_unknown_run_id_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    ts = _toolset(FakeWarmRuntime())
    asyncio.run(ts.run_point(lr_mult=1.0, run_id="real"))
    summary = asyncio.run(ts.submit(run_ids=["real", "ghost"]))
    assert "unknown run_id" in summary and "ghost" in summary
    assert ts._inert_state.submitted is False


def test_submit_diverged_point_still_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    by_workdir = {f"runs/pt{i}": (None if m == 20.0 else _full_result(loss=2.8))
                  for i, m in enumerate(GRID)}
    ts = _toolset(FakeWarmRuntime(results_by_workdir=by_workdir))
    ids = []
    for i, m in enumerate(GRID):
        asyncio.run(ts.run_point(lr_mult=m, run_id=f"pt{i}"))
        ids.append(f"pt{i}")
    asyncio.run(ts.submit(run_ids=ids))
    st = ts._inert_state
    assert st.submitted is True
    diverged = [pt for pt in st.best_result["curve"] if pt["lr_mult"] == 20.0][0]
    assert diverged["diverged"] is True


# ── taskset scoring / stop / finalize ───────────────────────────────────────────

def _taskset(**cfg) -> NanoGPTSpeedrunTaskset:
    return NanoGPTSpeedrunTaskset(NanoGPTSpeedrunConfig(**cfg))


def test_reward_is_negative_auc():
    ts = _taskset()
    trace = _FakeTrace(SpeedrunState(best_auc=14.87))
    assert asyncio.run(ts.neg_auc(trace)) == pytest.approx(-14.87)


def test_reward_floor_when_no_submission():
    ts = _taskset(no_submission_penalty=44.0)
    trace = _FakeTrace(SpeedrunState())  # best_auc = -1 (unset)
    assert asyncio.run(ts.neg_auc(trace)) == -44.0


def test_stop_fires_on_submitted():
    ts = _taskset()
    trace = _FakeTrace(SpeedrunState(submitted=True))
    assert asyncio.run(ts.budget_or_submitted(trace)) is True


def test_stop_stamps_clock_on_first_check_then_runs():
    ts = _taskset(budget_seconds=10_000.0)
    trace = _FakeTrace(SpeedrunState())
    assert trace.state.started_at == 0.0
    first = asyncio.run(ts.budget_or_submitted(trace))
    assert first is False and trace.state.started_at > 0.0  # clock started, budget not spent


def test_stop_fires_when_budget_exhausted():
    import time

    ts = _taskset(budget_seconds=10.0)
    # started_at is epoch wall-clock (state.py) so the box-side tools can read it — 1000s ago exhausts.
    trace = _FakeTrace(SpeedrunState(started_at=time.time() - 1000.0))
    assert asyncio.run(ts.budget_or_submitted(trace)) is True


def test_finalize_mirrors_state_into_info():
    ts = _taskset()
    st = SpeedrunState(
        runs={"a": {"run_id": "a", "final_val_loss": 2.8}},
        submitted=True, best_auc=14.9, best_result={"valid": True, "auc": 14.9},
    )
    trace = _FakeTrace(st)
    task = ts.load_tasks()[0]
    asyncio.run(ts.finalize(task, trace, runtime=None))
    assert trace.info["num_runs"] == 1
    assert trace.info["submitted"] is True
    assert trace.info["best_auc"] == 14.9
    assert trace.info["best_result"]["auc"] == 14.9
    assert trace.info["runs"] == [{"run_id": "a", "final_val_loss": 2.8}]
    assert list(trace.info["grid"]) == list(GRID)
    assert trace.info["n_steps"] == 1000


def test_finalize_none_when_unsubmitted():
    ts = _taskset()
    trace = _FakeTrace(SpeedrunState())
    asyncio.run(ts.finalize(ts.load_tasks()[0], trace, runtime=None))
    assert trace.info["best_auc"] is None
    assert trace.info["best_result"] is None
    assert trace.info["submitted"] is False


def test_metric_reports_session_counts():
    ts = _taskset()
    st = SpeedrunState(runs={"a": {}, "b": {}}, n_submits=1, submitted=True, best_auc=15.0)
    m = asyncio.run(ts.run_metrics(_FakeTrace(st)))
    assert m == {"num_runs": 2.0, "num_submits": 1.0, "submitted": 1.0, "best_auc": 15.0}


def test_group_reward_lowest_auc_wins():
    ts = _taskset()
    traces = [_FakeTrace(SpeedrunState(best_auc=15.0)),
              _FakeTrace(SpeedrunState(best_auc=14.5)),
              _FakeTrace(SpeedrunState())]  # no submission
    assert asyncio.run(ts.best_in_group(traces)) == [0.0, 1.0, 0.0]


def test_group_reward_all_unsubmitted_is_zero():
    ts = _taskset()
    traces = [_FakeTrace(SpeedrunState()), _FakeTrace(SpeedrunState())]
    assert asyncio.run(ts.best_in_group(traces)) == [0.0, 0.0]


# ── status tool + budget surfacing ──────────────────────────────────────────────

def test_status_reports_budget_and_coverage(tmp_path, monkeypatch):
    import time

    monkeypatch.chdir(tmp_path)
    ts = _toolset(FakeWarmRuntime(), budget_seconds=12600.0)
    ts._inert_state.started_at = time.time() - 600.0  # 10 min into a 210-min budget
    ts._inert_state.runs = {"a": {"lr_mult": 1.0}}  # one grid point covered
    out = asyncio.run(ts.status())
    assert "research budget" in out and "min left" in out
    assert "still needed" in out and "20" in out  # 20x not covered yet
    assert "none yet" in out  # no valid submission


def test_status_without_budget_says_clock_not_started():
    ts = _toolset(FakeWarmRuntime())  # budget_seconds defaults to 0, started_at 0
    out = asyncio.run(ts.status())
    assert "starts on your first" in out


def test_run_summary_includes_budget_line_when_injected(tmp_path, monkeypatch):
    import time

    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    ts = _toolset(FakeWarmRuntime(), budget_seconds=12600.0)
    ts._inert_state.started_at = time.time() - 300.0
    summary = asyncio.run(ts.run_point(lr_mult=1.0, run_id="r1"))
    assert "research budget" in summary and "min left" in summary


def test_run_summary_omits_budget_line_when_unset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("ARCH")
    ts = _toolset(FakeWarmRuntime())  # no budget injected (test/manual path)
    summary = asyncio.run(ts.run_point(lr_mult=1.0, run_id="r1"))
    assert "research budget" not in summary


def test_taskset_tools_propagates_budget_into_toolset():
    ts = NanoGPTSpeedrunTaskset(NanoGPTSpeedrunConfig(budget_seconds=999.0))
    task = ts.load_tasks()[0]
    toolset = ts.tools(task)[0]
    assert toolset.config.budget_seconds == 999.0
    assert toolset.config.grid == GRID  # the rest of the toolset config is preserved


# ── state strictness (the broken dict-access SpeedrunState is gone) ──────────────

def test_state_forbids_extra_fields():
    with pytest.raises(Exception):
        SpeedrunState(bogus_field=1)
