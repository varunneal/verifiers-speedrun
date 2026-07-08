"""Unit tests for the Track B sweep driver `run_sweep` (warm-box, N sequential LR points).

No GPU / no network: `make_runtime` is patched to a fake that simulates N detached jobs on ONE
box, each in its own `point_<i>/` subdir. The invariants we pin (ROADMAP Phase 3, PLAN §3):

  * ONE warm box for the whole sweep — a single `start` / `stop`, not one per point (this is what
    lets torch's inductor cache amortize compile across points).
  * Per-point isolation — each point's `train.py` / frozen modules / `result.json` / `run_status` /
    `train.log` live under `point_<i>/`, so a point never reads a prior point's stale result.
  * The runner injects each point's `LR_MULT` (the agent never sets it).
  * Results returned in input order; a diverged/crashed point records `(mult, None, None, ...)` and
    the sweep continues; `setup_cmd` runs ONCE before the loop; `on_point` fires per point.
"""

import asyncio
from importlib import resources
from types import SimpleNamespace

import pytest

from verifiers.v1.runtimes.base import ProgramResult

from nanogpt_speedrun.training import (
    FROZEN_OPTIMIZER_FILENAME,
    FROZEN_RUNNER_FILENAME,
    LOG_FILENAME,
    RESULT_FILENAME,
    RUN_STATUS_FILENAME,
    run_sweep,
)


def _result_bytes(loss: float, wall: float) -> bytes:
    return f'{{"final_val_loss": {loss}, "wall_time": {wall}}}'.encode()


def _real_source(name: str) -> bytes:
    return resources.files("nanogpt_speedrun").joinpath(name).read_text(encoding="utf-8").encode()


class FakeSweepRuntime:
    """Simulates N detached jobs on one warm box, keyed by the `point_<i>/` path prefix.

    `results_by_index[i]` is the bytes `read(point_i/result.json)` returns; a value of `None` means
    "no result.json" (crash/divergence) → the read raises. `exit_by_index` / `log_by_index` default
    to 0 / "". `status_misses` is how many times `read(point_i/run_status)` misses before the exit
    code appears (per point), so `status_misses>=1` exercises one live-tail iteration per point.
    """

    def __init__(
        self,
        *,
        results_by_index: dict[int, bytes | None],
        exit_by_index: dict[int, int] | None = None,
        log_by_index: dict[int, str] | None = None,
        status_misses: int = 0,
        tail_text: str = "tail\n",
        setup_exit: int = 0,
        setup_stdout: str = "",
        setup_stderr: str = "",
    ):
        self.calls: list[tuple[str, object]] = []
        self.written: dict[str, bytes] = {}
        self.write_order: list[str] = []
        self.read_paths: list[str] = []
        self.bg_launches: list[tuple[list[str], dict[str, str], str]] = []
        self.setup_runs: list[list[str]] = []
        self.tail_calls: list[list[str]] = []
        self.starts = 0
        self.stops = 0

        self._results = results_by_index
        self._exit = exit_by_index or {}
        self._logs = log_by_index or {}
        self._status_misses = status_misses
        self._status_reads: dict[int | None, int] = {}
        self._tail_text = tail_text
        self._setup_exit = setup_exit
        self._setup_stdout = setup_stdout
        self._setup_stderr = setup_stderr

    async def start(self):
        self.starts += 1
        self.calls.append(("start", None))

    async def stop(self):
        self.stops += 1
        self.calls.append(("stop", None))

    async def write(self, path, data):
        self.calls.append(("write", path))
        self.written[path] = data
        self.write_order.append(path)

    async def run_background(self, argv, env, log):
        self.calls.append(("run_background", log))
        self.bg_launches.append((argv, dict(env), log))

    async def run(self, argv, env):
        self.calls.append(("run", argv[0]))
        if argv[0] == "tail":
            self.tail_calls.append(argv)
            return ProgramResult(exit_code=0, stdout=self._tail_text, stderr="")
        # Otherwise it's the one-time setup_cmd (`sh -c ...`).
        self.setup_runs.append(argv)
        return ProgramResult(
            exit_code=self._setup_exit, stdout=self._setup_stdout, stderr=self._setup_stderr
        )

    @staticmethod
    def _index_of(path: str) -> int | None:
        if path.startswith("point_"):
            return int(path.split("/", 1)[0][len("point_"):])
        return None

    async def read(self, path):
        self.calls.append(("read", path))
        self.read_paths.append(path)
        i = self._index_of(path)
        if path.endswith(RUN_STATUS_FILENAME):
            c = self._status_reads.get(i, 0) + 1
            self._status_reads[i] = c
            if c <= self._status_misses:
                raise FileNotFoundError(path)  # sentinel not written yet
            return f"{self._exit.get(i, 0)}".encode()
        if path.endswith(RESULT_FILENAME):
            r = self._results.get(i)
            if r is None:
                raise FileNotFoundError(path)  # no result → crash/divergence
            return r
        if path.endswith(LOG_FILENAME):
            return self._logs.get(i, "").encode()
        raise FileNotFoundError(path)

    def methods(self) -> list[str]:
        return [c[0] for c in self.calls]


def _patch(monkeypatch, fake):
    monkeypatch.setattr("nanogpt_speedrun.training.make_runtime", lambda config, name=None: fake)


# ─── One warm box, N points, in input order ────────────────────────────────────

def test_sweep_one_warm_box_results_in_order(monkeypatch):
    fake = FakeSweepRuntime(
        results_by_index={
            0: _result_bytes(3.0, 100.0),
            1: _result_bytes(2.7, 110.0),
            2: _result_bytes(3.2, 120.0),
        }
    )
    _patch(monkeypatch, fake)

    mults = [0.5, 1.0, 2.0]
    results = asyncio.run(
        run_sweep("print('hi')", SimpleNamespace(gpu="H100"), mults, poll_interval=0)
    )

    # ONE warm box for the whole sweep — not one per point.
    assert (fake.starts, fake.stops) == (1, 1)

    # (mult, loss, wall) in input order.
    assert [(m, l, w) for (m, l, w, _logs) in results] == [
        (0.5, 3.0, 100.0),
        (1.0, 2.7, 110.0),
        (2.0, 3.2, 120.0),
    ]


# ─── Per-point subdir isolation (no stale reads across points) ─────────────────

def test_sweep_per_point_subdir_isolation(monkeypatch):
    fake = FakeSweepRuntime(
        results_by_index={i: _result_bytes(3.0 - i * 0.1, 100.0 + i) for i in range(3)}
    )
    _patch(monkeypatch, fake)

    asyncio.run(
        run_sweep("CODE", SimpleNamespace(gpu="H100"), [0.5, 1.0, 2.0], poll_interval=0)
    )

    # Every point ships train.py + BOTH frozen modules under its OWN subdir.
    for i in range(3):
        assert fake.written[f"point_{i}/train.py"] == b"CODE"
        assert fake.written[f"point_{i}/{FROZEN_RUNNER_FILENAME}"] == _real_source(FROZEN_RUNNER_FILENAME)
        assert fake.written[f"point_{i}/{FROZEN_OPTIMIZER_FILENAME}"] == _real_source(FROZEN_OPTIMIZER_FILENAME)

    # Each point's result / status / log are read from its OWN subdir — a point never reads another's.
    for i in range(3):
        assert f"point_{i}/{RESULT_FILENAME}" in fake.read_paths
        assert f"point_{i}/{RUN_STATUS_FILENAME}" in fake.read_paths
    # No bare (root-level) result.json / run_status was ever read (that would be a cross-point leak).
    assert RESULT_FILENAME not in fake.read_paths
    assert RUN_STATUS_FILENAME not in fake.read_paths


def test_sweep_launch_cds_into_point_subdir(monkeypatch):
    fake = FakeSweepRuntime(results_by_index={0: _result_bytes(3.0, 100.0), 1: _result_bytes(2.7, 110.0)})
    _patch(monkeypatch, fake)

    asyncio.run(run_sweep("x", SimpleNamespace(gpu="H100"), [1.0, 2.0], poll_interval=0))

    for i, (argv, _env, log) in enumerate(fake.bg_launches):
        assert argv[:2] == ["sh", "-c"]
        inner = argv[2]
        assert inner.startswith(f"cd point_{i} && ")  # runs in the point's subdir
        assert "torchrun" in inner and "--standalone" in inner and "train.py" in inner
        assert f"echo $? > {RUN_STATUS_FILENAME}" in inner
        assert log == f"point_{i}/{LOG_FILENAME}"  # log lands in the subdir too


# ─── LR_MULT is injected per point (the agent never sets it) ────────────────────

def test_sweep_injects_lr_mult_per_point(monkeypatch):
    fake = FakeSweepRuntime(results_by_index={i: _result_bytes(3.0, 100.0) for i in range(4)})
    _patch(monkeypatch, fake)

    mults = [0.1, 1.0, 2.5, 10.0]
    asyncio.run(run_sweep("x", SimpleNamespace(gpu="H100"), mults, poll_interval=0))

    assert [env["LR_MULT"] for (_argv, env, _log) in fake.bg_launches] == ["0.1", "1.0", "2.5", "10.0"]
    # And PYTHONUNBUFFERED is set on every launch.
    assert all(env["PYTHONUNBUFFERED"] == "1" for (_a, env, _l) in fake.bg_launches)


def test_sweep_passes_n_steps_to_every_point(monkeypatch):
    fake = FakeSweepRuntime(results_by_index={0: _result_bytes(3.0, 100.0), 1: _result_bytes(2.7, 110.0)})
    _patch(monkeypatch, fake)

    asyncio.run(run_sweep("x", SimpleNamespace(gpu="H100"), [1.0, 2.0], n_steps=20, poll_interval=0))

    assert all(env["TRAIN_STEPS"] == "20" for (_a, env, _l) in fake.bg_launches)


# ─── setup_cmd runs ONCE, before the loop ──────────────────────────────────────

def test_sweep_setup_cmd_runs_once_before_loop(monkeypatch):
    fake = FakeSweepRuntime(
        results_by_index={0: _result_bytes(3.0, 100.0), 1: _result_bytes(2.7, 110.0)},
        setup_stdout="installed",
    )
    _patch(monkeypatch, fake)

    results = asyncio.run(
        run_sweep(
            "x", SimpleNamespace(gpu="H100"), [1.0, 2.0],
            setup_cmd="apt-get install -y build-essential", poll_interval=0,
        )
    )

    # Exactly one setup run (not one per point), and it happened before the first launch.
    assert fake.setup_runs == [["sh", "-c", "apt-get install -y build-essential"]]
    methods = fake.methods()
    assert methods.index("run") < methods.index("run_background")
    # Its output is folded into the FIRST point's logs (and not the others).
    assert "[setup_cmd exit=0]" in results[0][3] and "installed" in results[0][3]
    assert "[setup_cmd exit=0]" not in results[1][3]


# ─── A diverged / crashed point records None and the sweep continues ───────────

def test_sweep_diverged_point_records_none_and_continues(monkeypatch):
    # Point 1 produced no result.json (crash / divergence) and exited nonzero; 0 and 2 are fine.
    fake = FakeSweepRuntime(
        results_by_index={0: _result_bytes(3.0, 100.0), 1: None, 2: _result_bytes(3.2, 120.0)},
        exit_by_index={1: 1},
    )
    _patch(monkeypatch, fake)

    results = asyncio.run(
        run_sweep("x", SimpleNamespace(gpu="H100"), [0.5, 1.0, 2.0], poll_interval=0)
    )

    assert (results[0][0], results[0][1]) == (0.5, 3.0)
    assert (results[1][0], results[1][1], results[1][2]) == (1.0, None, None)  # diverged
    assert "[run exit=1]" in results[1][3]
    assert (results[2][0], results[2][1]) == (2.0, 3.2)
    # The one warm box was still torn down once at the end.
    assert (fake.starts, fake.stops) == (1, 1)


# ─── on_point callback fires per point, in order ───────────────────────────────

def test_sweep_on_point_callback(monkeypatch):
    fake = FakeSweepRuntime(
        results_by_index={0: _result_bytes(3.0, 100.0), 1: _result_bytes(2.7, 110.0)}
    )
    _patch(monkeypatch, fake)

    seen = []
    asyncio.run(
        run_sweep(
            "x", SimpleNamespace(gpu="H100"), [0.5, 1.0], poll_interval=0,
            on_point=lambda i, m, loss, wall: seen.append((i, m, loss, wall)),
        )
    )

    assert seen == [(0, 0.5, 3.0, 100.0), (1, 1.0, 2.7, 110.0)]


# ─── log_dir live-tail writes a per-point local file ───────────────────────────

def test_sweep_log_dir_live_tail(monkeypatch, tmp_path):
    # One sentinel miss per point forces exactly one live-tail iteration per point.
    fake = FakeSweepRuntime(
        results_by_index={0: _result_bytes(3.0, 100.0), 1: _result_bytes(2.7, 110.0)},
        status_misses=1,
        tail_text="live chunk\n",
    )
    _patch(monkeypatch, fake)

    asyncio.run(
        run_sweep(
            "x", SimpleNamespace(gpu="H100"), [1.0, 2.0],
            log_dir=str(tmp_path), poll_interval=0,
        )
    )

    # Each point live-tailed from its own subdir log and mirrored to <log_dir>/point_<i>.log.
    assert (tmp_path / "point_0.log").read_text() == "live chunk\n"
    assert (tmp_path / "point_1.log").read_text() == "live chunk\n"
    for argv in fake.tail_calls:
        assert argv[0] == "tail"
    tailed = {argv[-1] for argv in fake.tail_calls}
    assert tailed == {f"point_0/{LOG_FILENAME}", f"point_1/{LOG_FILENAME}"}
