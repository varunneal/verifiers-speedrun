"""Unit tests for the SSOT GPU training path `run_training_job` (P0.b + P1.c + the streaming fix).

No GPU and no network: `make_runtime` is monkeypatched to a fake Runtime that records its
lifecycle calls and simulates a DETACHED training job. `run_training_job` now:

  * launches training via `run_background(["sh","-c", "...torchrun...; echo $? > run_status"], env,
    LOG_FILENAME)` (detached, combined output to a box-side log) rather than a blocking `run`;
  * polls a completion sentinel (`run_status`) + live-tails the log from the host;
  * on completion OR internal timeout, recovers the FULL log and the trusted `result.json` BEFORE
    tearing the box down — the partial log must survive a timeout/crash.

We assert that the agent's `code` is shipped as `train.py` beside OUR trusted `frozen_runner.py`
(the trust anchor, §2); that the trusted `(loss, time)` come from `result.json`; that a missing /
malformed / partial `result.json` degrades to `(None, None)` without raising; that the box is torn
down on every path; and that `nproc_per_node` / `TRAIN_STEPS` / `PYTHONUNBUFFERED` are wired right.
Tests pass `poll_interval=0` so there are no real sleeps.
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
    _parse_result_json,
    run_training_job,
)

# A well-formed trusted result.json payload (the frozen runner's emission).
GOOD_RESULT = b'{"final_val_loss": 3.21, "wall_time": 842.5}'

# A recovered training log with the legacy stdout markers (used for the stdout-fallback path).
CANNED_LOG_WITH_MARKERS = (
    "step:10/10 val_loss:3.20100 time:840.000s\n"
    "FINAL_VAL_LOSS:3.21\n"
    "WALL_TIME:842.5\n"
)

# A recovered training log WITHOUT any parseable markers (partial / crashed run).
CANNED_PARTIAL_LOG = "step:3/10 loss:6.1\nstep:4/10 loss:5.9\n<killed>\n"


def _real_frozen_runner_source() -> bytes:
    """The exact bytes of our installed `frozen_runner.py` — what the SSOT must ship."""
    return (
        resources.files("nanogpt_speedrun")
        .joinpath("frozen_runner.py")
        .read_text(encoding="utf-8")
        .encode()
    )


def _real_frozen_optimizer_source() -> bytes:
    """The exact bytes of our installed `frozen_optimizer.py` — the SSOT ships it too (Track B)."""
    return (
        resources.files("nanogpt_speedrun")
        .joinpath("frozen_optimizer.py")
        .read_text(encoding="utf-8")
        .encode()
    )


class FakeRuntime:
    """A no-op Runtime stand-in that records lifecycle calls and simulates the detached job.

    The detached training process is simulated purely through `read`:
      * `read(RUN_STATUS_FILENAME)` (the completion sentinel) MISSES `status_after_polls` times
        (raising FileNotFoundError, i.e. "not written yet"), then returns `exit_code`. Set
        `status_after_polls=None` to never complete → the host `timeout` must fire.
      * `read(RESULT_FILENAME)` returns `result_bytes` (or raises if `result_raises`).
      * `read(LOG_FILENAME)` returns `log_bytes` (or raises if `log_raises`).
    `run(["tail", ...])` returns the canned `tail_text`; `run(["sh","-c", setup])` returns the setup
    result. `run_background` records what training was launched with (and can raise if configured).
    """

    def __init__(
        self,
        *,
        status_after_polls: int | None = 0,
        exit_code: int = 0,
        result_bytes: bytes = GOOD_RESULT,
        result_raises: bool = False,
        log_bytes: bytes = CANNED_PARTIAL_LOG.encode(),
        log_raises: bool = False,
        tail_text: str = "",
        setup_stdout: str = "",
        setup_stderr: str = "",
        setup_exit: int = 0,
        run_background_raises: bool = False,
    ):
        # Each entry is (method, detail) — detail is the path for read, argv[0] for run, argv for
        # run_background, None for start/stop/write-lifecycle bookkeeping.
        self.calls: list[tuple[str, object]] = []
        self.written: dict[str, bytes] = {}
        self.read_paths: list[str] = []
        # What training was launched with (captured from run_background).
        self.bg_argv: list[str] | None = None
        self.bg_env: dict[str, str] | None = None
        self.bg_log: str | None = None
        # Setup + tail bookkeeping.
        self.setup_argv: list[str] | None = None
        self.setup_env: dict[str, str] | None = None
        self.tail_argv: list[str] | None = None

        self._status_after_polls = status_after_polls
        self._status_reads = 0
        self._exit_code = exit_code
        self._result_bytes = result_bytes
        self._result_raises = result_raises
        self._log_bytes = log_bytes
        self._log_raises = log_raises
        self._tail_text = tail_text
        self._setup_stdout = setup_stdout
        self._setup_stderr = setup_stderr
        self._setup_exit = setup_exit
        self._run_background_raises = run_background_raises

    async def start(self):
        self.calls.append(("start", None))

    async def write(self, path, data):
        self.calls.append(("write", path))
        self.written[path] = data

    async def run_background(self, argv, env, log):
        self.calls.append(("run_background", argv))
        self.bg_argv = argv
        self.bg_env = env
        self.bg_log = log
        if self._run_background_raises:
            raise RuntimeError("boom")

    async def run(self, argv, env):
        self.calls.append(("run", argv[0]))
        if argv[0] == "tail":
            self.tail_argv = argv
            return ProgramResult(exit_code=0, stdout=self._tail_text, stderr="")
        # Anything else is the pre-run setup_cmd (`sh -c ...`).
        self.setup_argv = argv
        self.setup_env = env
        return ProgramResult(
            exit_code=self._setup_exit,
            stdout=self._setup_stdout,
            stderr=self._setup_stderr,
        )

    async def read(self, path):
        self.calls.append(("read", path))
        self.read_paths.append(path)
        if path == RUN_STATUS_FILENAME:
            self._status_reads += 1
            if (
                self._status_after_polls is None
                or self._status_reads <= self._status_after_polls
            ):
                raise FileNotFoundError(path)  # sentinel not written yet
            return f"{self._exit_code}".encode()
        if path == RESULT_FILENAME:
            if self._result_raises:
                raise FileNotFoundError(path)
            return self._result_bytes
        if path == LOG_FILENAME:
            if self._log_raises:
                raise FileNotFoundError(path)
            return self._log_bytes
        raise FileNotFoundError(path)

    async def stop(self):
        self.calls.append(("stop", None))

    # --- helpers for assertions ---

    def methods(self) -> list[str]:
        return [c[0] for c in self.calls]


def _patch_make_runtime(monkeypatch, fake):
    """Patch `make_runtime` where training.py looks it up so the fake is returned."""

    def _fake_make_runtime(config, name=None):
        return fake

    monkeypatch.setattr("nanogpt_speedrun.training.make_runtime", _fake_make_runtime)


# ─── Happy path: sentinel completes, trusted result.json is the score ──────────

def test_happy_path_reads_trusted_result_json(monkeypatch):
    # One sentinel miss, then a clean exit; the full recovered log carries the markers too.
    fake = FakeRuntime(
        status_after_polls=1,
        exit_code=0,
        result_bytes=GOOD_RESULT,
        log_bytes=CANNED_LOG_WITH_MARKERS.encode(),
    )
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
    )

    # Score comes from result.json (read from the workdir), not the stdout scrape.
    assert (loss, wall_time) == (3.21, 842.5)
    assert RESULT_FILENAME in fake.read_paths

    # Training was launched DETACHED via run_background with the sentinel wrapper + LOG_FILENAME.
    assert fake.bg_argv is not None
    assert fake.bg_argv[:2] == ["sh", "-c"]
    inner = fake.bg_argv[2]
    assert "torchrun" in inner
    assert "train.py" in inner
    assert f"echo $? > {RUN_STATUS_FILENAME}" in inner
    assert fake.bg_log == LOG_FILENAME

    # The recovered log + the completion status marker are surfaced in `logs`.
    assert "[run exit=0]" in logs
    assert "FINAL_VAL_LOSS:3.21" in logs


# ─── We ship the agent's train.py AND our trusted frozen_runner.py ─────────────

def test_ships_train_py_and_our_frozen_runner(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    code = "print('train me')"
    asyncio.run(run_training_job(code, SimpleNamespace(gpu="H100"), poll_interval=0))

    # The agent's code was written as train.py.
    assert fake.written["train.py"] == code.encode()

    # OUR trusted frozen_runner.py was shipped beside it (the trust anchor) and matches the
    # installed package source verbatim.
    shipped = fake.written[FROZEN_RUNNER_FILENAME]
    assert FROZEN_RUNNER_FILENAME == "frozen_runner.py"
    assert shipped == _real_frozen_runner_source()
    assert shipped  # non-empty
    assert b"def finish(" in shipped
    assert b"RESULT_FILENAME" in shipped

    # OUR frozen_optimizer.py (Track B) was shipped too — the reference train.py imports it and it
    # reads the runner-injected $LR_MULT.
    shipped_opt = fake.written[FROZEN_OPTIMIZER_FILENAME]
    assert FROZEN_OPTIMIZER_FILENAME == "frozen_optimizer.py"
    assert shipped_opt == _real_frozen_optimizer_source()
    assert b"LR_MULT" in shipped_opt
    assert b"class Muon(" in shipped_opt
    assert b"def init_weights(" in shipped_opt


def test_ships_our_frozen_runner_regardless_of_agent_code(monkeypatch):
    """The frozen runner is OURS no matter what the agent puts in `code` (§2 trust anchor)."""
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    # Agent code that names frozen_runner is irrelevant — we still ship our real source.
    asyncio.run(
        run_training_job(
            "frozen_runner = 'pwned'", SimpleNamespace(gpu="H100"), poll_interval=0
        )
    )

    assert fake.written[FROZEN_RUNNER_FILENAME] == _real_frozen_runner_source()


# ─── Lifecycle order: start -> writes -> run_background -> poll -> recover -> stop ─

def test_lifecycle_order(monkeypatch):
    # One sentinel miss (→ one live tail) then a hit, so we exercise the full poll+recover order.
    fake = FakeRuntime(status_after_polls=1)
    _patch_make_runtime(monkeypatch, fake)

    asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0))

    assert fake.methods() == [
        "start",
        "write",  # train.py
        "write",  # frozen_runner.py
        "write",  # frozen_optimizer.py
        "run_background",  # detached launch
        "read",  # sentinel MISS
        "run",  # live tail
        "read",  # sentinel HIT
        "read",  # recover full log
        "read",  # recover result.json
        "stop",
    ]
    # train.py is written before the frozen modules (insertion order preserved).
    assert list(fake.written) == ["train.py", FROZEN_RUNNER_FILENAME, FROZEN_OPTIMIZER_FILENAME]
    # Recovery reads the log BEFORE result.json, both before stop.
    assert fake.read_paths[-2:] == [LOG_FILENAME, RESULT_FILENAME]


def test_stop_called_when_launch_raises(monkeypatch):
    fake = FakeRuntime(run_background_raises=True)
    _patch_make_runtime(monkeypatch, fake)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
        )

    # The detached launch blew up before we could poll, but the `finally` still tears down.
    assert fake.methods() == ["start", "write", "write", "write", "run_background", "stop"]


# ─── PYTHONUNBUFFERED + TRAIN_STEPS + extra env are wired into the launch env ──

def test_launch_env_has_unbuffered_and_train_steps(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    asyncio.run(
        run_training_job(
            "print('hi')",
            SimpleNamespace(gpu="H100"),
            n_steps=5,
            lr_mult=2.5,
            env={"FOO": "bar"},
            poll_interval=0,
        )
    )

    assert fake.bg_env is not None
    assert fake.bg_env["PYTHONUNBUFFERED"] == "1"
    assert fake.bg_env["TRAIN_STEPS"] == "5"
    assert fake.bg_env["LR_MULT"] == "2.5"  # Track B runner-injected multiplier
    assert fake.bg_env["FOO"] == "bar"


def test_lr_mult_absent_when_not_passed(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)
    asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0))
    # No lr_mult ⇒ no LR_MULT env ⇒ frozen_optimizer falls back to its default 1.0 (the 1× point).
    assert fake.bg_env is not None and "LR_MULT" not in fake.bg_env


# ─── TIMEOUT RECOVERY: the regression test for the whole streaming fix ─────────

def test_timeout_recovers_partial_log_before_stop(monkeypatch):
    """Sentinel never appears → the internal `timeout` fires. The partial log MUST be recovered
    (read LOG_FILENAME) BEFORE the box is torn down, and the TIMEOUT marker surfaces in logs."""
    fake = FakeRuntime(
        status_after_polls=None,  # never completes
        result_raises=True,  # result.json absent (run didn't finish)
        log_bytes=CANNED_PARTIAL_LOG.encode(),
    )
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job(
            "print('hi')", SimpleNamespace(gpu="H100"), timeout=0, poll_interval=0
        )
    )

    # No trusted result and no salvageable markers in the partial log → (None, None).
    assert (loss, wall_time) == (None, None)
    # The partial log was recovered and surfaced, with the TIMEOUT marker.
    assert "[run TIMEOUT after 0s]" in logs
    assert "<killed>" in logs  # a line from the partial log
    # The full log was read (recovery) and the box was STILL torn down, last.
    assert LOG_FILENAME in fake.read_paths
    assert fake.methods()[-1] == "stop"


# ─── Crash: nonzero sentinel, no result.json → (None, None), box torn down ─────

def test_crash_nonzero_exit_no_result(monkeypatch):
    fake = FakeRuntime(exit_code=1, result_raises=True, log_bytes=CANNED_PARTIAL_LOG.encode())
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
    )

    assert (loss, wall_time) == (None, None)
    assert "[run exit=1]" in logs
    assert fake.methods()[-1] == "stop"


# ─── Missing / malformed result.json degrades to (None, None), still tears down ─

def test_missing_result_json_returns_none(monkeypatch):
    fake = FakeRuntime(result_raises=True, log_bytes=CANNED_PARTIAL_LOG.encode())
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, _ = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
    )

    assert (loss, wall_time) == (None, None)
    assert RESULT_FILENAME in fake.read_paths  # the read was attempted
    assert fake.methods()[-1] == "stop"  # box still torn down


def test_malformed_result_json_returns_none(monkeypatch):
    fake = FakeRuntime(result_bytes=b"not json at all", log_bytes=CANNED_PARTIAL_LOG.encode())
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, _ = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
    )

    assert (loss, wall_time) == (None, None)
    assert fake.methods()[-1] == "stop"


def test_stdout_fallback_when_result_missing(monkeypatch):
    """result.json absent but the RECOVERED LOG has the legacy markers → salvage them
    (best-effort secondary fallback — not the trusted path)."""
    fake = FakeRuntime(result_raises=True, log_bytes=CANNED_LOG_WITH_MARKERS.encode())
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, _ = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"), poll_interval=0)
    )

    assert (loss, wall_time) == (3.21, 842.5)


# ─── setup_cmd runs (blocking) BEFORE the detached launch, output in logs ──────

def test_setup_cmd_runs_before_launch(monkeypatch):
    fake = FakeRuntime(setup_stdout="installed build-essential", setup_exit=0)
    _patch_make_runtime(monkeypatch, fake)

    _, _, logs = asyncio.run(
        run_training_job(
            "print('hi')",
            SimpleNamespace(gpu="H100"),
            setup_cmd="apt-get install -y build-essential",
            poll_interval=0,
        )
    )

    # The setup `run` happened, before the detached `run_background`.
    methods = fake.methods()
    assert "run" in methods and "run_background" in methods
    assert methods.index("run") < methods.index("run_background")
    assert fake.setup_argv == ["sh", "-c", "apt-get install -y build-essential"]
    # Its output is folded into the returned logs.
    assert "installed build-essential" in logs
    assert "[setup_cmd exit=0]" in logs


# ─── nproc_per_node from gpu, embedded in the sh -c inner string ───────────────

@pytest.mark.parametrize(
    "gpu,expected_nproc",
    [
        ("H100:8", 8),
        ("H100", 1),
        (None, 1),
    ],
)
def test_nproc_per_node_from_gpu(monkeypatch, gpu, expected_nproc):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu=gpu), poll_interval=0))

    assert fake.bg_argv is not None
    assert fake.bg_argv[:2] == ["sh", "-c"]
    inner = fake.bg_argv[2]
    assert "torchrun" in inner
    assert "--standalone" in inner
    assert f"--nproc_per_node={expected_nproc}" in inner
    assert "train.py" in inner
    assert f"echo $? > {RUN_STATUS_FILENAME}" in inner


# ─── log_path live tailing: the local file is overwritten with the tail each poll ─

def test_log_path_live_tail_written(monkeypatch, tmp_path):
    # One sentinel miss forces exactly one live-tail iteration.
    fake = FakeRuntime(status_after_polls=1, tail_text="live tail chunk\n")
    _patch_make_runtime(monkeypatch, fake)

    local_log = tmp_path / "live.log"
    asyncio.run(
        run_training_job(
            "print('hi')",
            SimpleNamespace(gpu="H100"),
            log_path=local_log,
            poll_interval=0,
        )
    )

    # The tail was fetched in place and mirrored to the local host file.
    assert fake.tail_argv is not None
    assert fake.tail_argv[0] == "tail"
    assert local_log.read_text() == "live tail chunk\n"


# ─── Pure result.json parser ───────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw,expected",
    [
        (b'{"final_val_loss": 3.21, "wall_time": 842.5}', (3.21, 842.5)),
        ('{"final_val_loss": 1.0, "wall_time": 2.0}', (1.0, 2.0)),  # str also accepted
        (b"not json", (None, None)),
        (b'{"final_val_loss": 3.2}', (None, None)),  # missing wall_time
        (b'{"final_val_loss": "oops", "wall_time": 1.0}', (None, None)),  # non-numeric
        (b"[]", (None, None)),  # wrong shape
    ],
)
def test_parse_result_json(raw, expected):
    assert _parse_result_json(raw) == expected
