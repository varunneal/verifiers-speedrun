"""Unit tests for the SSOT GPU training path `run_training_job` (P0.b + P1.c).

No GPU and no network: `make_runtime` is monkeypatched to a fake Runtime that records its
lifecycle calls (`start`/`write`/`run`/`read`/`stop`) and returns canned data. We assert that:

  * the agent's `code` is shipped as `train.py`, and OUR trusted `frozen_runner.py` is shipped
    beside it (the trust anchor, §2) with its real package source;
  * the trusted `(loss, time)` come from reading `result.json` (not the stdout scrape);
  * a missing / malformed `result.json` degrades to `(None, None)` without raising, and the box
    is still torn down;
  * the lifecycle order (`start -> writes -> run -> read -> stop`) holds, with teardown on error;
  * `nproc_per_node` and the `TRAIN_STEPS` env are derived correctly.
"""

import asyncio
from importlib import resources
from types import SimpleNamespace

import pytest

from verifiers.v1.runtimes.base import ProgramResult

from nanogpt_speedrun.training import (
    FROZEN_RUNNER_FILENAME,
    RESULT_FILENAME,
    _parse_result_json,
    run_training_job,
)

# A well-formed trusted result.json payload (the frozen runner's emission).
GOOD_RESULT = b'{"final_val_loss": 3.21, "wall_time": 842.5}'

CANNED_STDOUT = (
    "step:10/10 val_loss:3.20100 time:840.000s\n"
    "FINAL_VAL_LOSS:3.21\n"
    "WALL_TIME:842.5\n"
)


def _real_frozen_runner_source() -> bytes:
    """The exact bytes of our installed `frozen_runner.py` — what the SSOT must ship."""
    return (
        resources.files("nanogpt_speedrun")
        .joinpath("frozen_runner.py")
        .read_text(encoding="utf-8")
        .encode()
    )


class FakeRuntime:
    """A no-op Runtime stand-in that records the order of lifecycle calls."""

    def __init__(
        self,
        *,
        stdout="",
        stderr="",
        run_raises=False,
        result_bytes=GOOD_RESULT,
        read_raises=False,
    ):
        self.calls: list[str] = []
        self.written: dict[str, bytes] = {}
        self.run_argv: list[str] | None = None
        self.run_env: dict[str, str] | None = None
        self.read_path: str | None = None
        self._stdout = stdout
        self._stderr = stderr
        self._run_raises = run_raises
        self._result_bytes = result_bytes
        self._read_raises = read_raises

    async def start(self):
        self.calls.append("start")

    async def write(self, path, data):
        self.calls.append("write")
        self.written[path] = data

    async def run(self, argv, env):
        self.calls.append("run")
        self.run_argv = argv
        self.run_env = env
        if self._run_raises:
            raise RuntimeError("boom")
        return ProgramResult(exit_code=0, stdout=self._stdout, stderr=self._stderr)

    async def read(self, path):
        self.calls.append("read")
        self.read_path = path
        if self._read_raises:
            raise FileNotFoundError(path)
        return self._result_bytes

    async def stop(self):
        self.calls.append("stop")


def _patch_make_runtime(monkeypatch, fake):
    """Patch `make_runtime` where training.py looks it up so the fake is returned."""

    def _fake_make_runtime(config, name=None):
        return fake

    monkeypatch.setattr("nanogpt_speedrun.training.make_runtime", _fake_make_runtime)


# ─── Trusted result.json is the source of the score ────────────────────────────

def test_reads_trusted_result_json(monkeypatch):
    fake = FakeRuntime(stdout=CANNED_STDOUT, result_bytes=GOOD_RESULT)
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"))
    )

    # Score comes from result.json, read from the workdir at the expected path.
    assert (loss, wall_time) == (3.21, 842.5)
    assert fake.read_path == RESULT_FILENAME == "result.json"
    # Combined logs are still returned for inspection.
    assert "FINAL_VAL_LOSS:3.21" in logs
    assert "WALL_TIME:842.5" in logs


# ─── We ship the agent's train.py AND our trusted frozen_runner.py ─────────────

def test_ships_train_py_and_our_frozen_runner(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    code = "print('train me')"
    asyncio.run(run_training_job(code, SimpleNamespace(gpu="H100")))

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


def test_ships_our_frozen_runner_regardless_of_agent_code(monkeypatch):
    """The frozen runner is OURS no matter what the agent puts in `code` (§2 trust anchor)."""
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    # Agent code that names frozen_runner is irrelevant — we still ship our real source.
    asyncio.run(
        run_training_job("frozen_runner = 'pwned'", SimpleNamespace(gpu="H100"))
    )

    assert fake.written[FROZEN_RUNNER_FILENAME] == _real_frozen_runner_source()


# ─── Lifecycle order: start -> writes -> run -> read -> stop ────────────────────

def test_lifecycle_order(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu="H100")))

    # start -> write(train.py) -> write(frozen_runner.py) -> run -> read -> stop.
    assert fake.calls == ["start", "write", "write", "run", "read", "stop"]
    # train.py is written before frozen_runner.py (insertion order preserved).
    assert list(fake.written) == ["train.py", FROZEN_RUNNER_FILENAME]


def test_stop_called_when_run_raises(monkeypatch):
    fake = FakeRuntime(run_raises=True)
    _patch_make_runtime(monkeypatch, fake)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu="H100")))

    # `run` blew up before we could read result.json, but the `finally` still tears down. No
    # `read` happens on this path.
    assert fake.calls == ["start", "write", "write", "run", "stop"]


# ─── Missing / malformed result.json degrades to (None, None), still tears down ─

def test_missing_result_json_returns_none(monkeypatch):
    # read() raises (file absent, e.g. the run crashed before finish()). Empty stdout so the
    # secondary fallback also yields nothing.
    fake = FakeRuntime(stdout="", read_raises=True)
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"))
    )

    assert (loss, wall_time) == (None, None)
    assert "read" in fake.calls  # the read was attempted
    assert fake.calls[-1] == "stop"  # box still torn down


def test_malformed_result_json_returns_none(monkeypatch):
    fake = FakeRuntime(stdout="", result_bytes=b"not json at all")
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, logs = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"))
    )

    assert (loss, wall_time) == (None, None)
    assert fake.calls[-1] == "stop"


def test_stdout_fallback_when_result_missing(monkeypatch):
    """If result.json is missing but the legacy stdout markers are present, salvage them
    (best-effort secondary fallback — not the trusted path)."""
    fake = FakeRuntime(stdout=CANNED_STDOUT, read_raises=True)
    _patch_make_runtime(monkeypatch, fake)

    loss, wall_time, _ = asyncio.run(
        run_training_job("print('hi')", SimpleNamespace(gpu="H100"))
    )

    assert (loss, wall_time) == (3.21, 842.5)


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


# ─── nproc_per_node + TRAIN_STEPS plumbing (unchanged from P0.b) ────────────────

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

    asyncio.run(run_training_job("print('hi')", SimpleNamespace(gpu=gpu)))

    assert fake.run_argv is not None
    assert fake.run_argv[0] == "torchrun"
    assert "--standalone" in fake.run_argv
    assert f"--nproc_per_node={expected_nproc}" in fake.run_argv
    assert fake.run_argv[-1] == "train.py"


def test_n_steps_passed_as_train_steps_env(monkeypatch):
    fake = FakeRuntime()
    _patch_make_runtime(monkeypatch, fake)

    asyncio.run(
        run_training_job(
            "print('hi')",
            SimpleNamespace(gpu="H100"),
            n_steps=5,
            env={"FOO": "bar"},
        )
    )

    assert fake.run_env is not None
    assert fake.run_env["TRAIN_STEPS"] == "5"
    assert fake.run_env["FOO"] == "bar"
