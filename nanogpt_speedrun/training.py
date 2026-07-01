"""Single source of truth (SSOT) for running a GPT training job on GPU hardware.

`run_training_job` is the one host-side path that provisions a fresh GPU box via the
verifiers v1 `Runtime` abstraction, ships the agent's `train.py` PLUS our trusted
`frozen_runner.py`, launches it under `torchrun`, reads back the trusted `(loss, time)`,
and tears the box down. It is backend-agnostic: it works with any `RuntimeConfig`
(modal / prime / docker / subprocess), so there are no Modal-specific imports at module
scope (§7 of PLAN.md).

This is the path used by the baseline e2e gate, by the agent's `run` tool, and by the
authoritative `verify` re-run — get it right once.

Trust model (PLAN §2, §7): the agent's `code` is only ever written as `train.py`. We ALWAYS
ship OUR `frozen_runner.py` alongside it — that is the trust anchor. `train.py` imports
`frozen_runner`, which owns the timer + `validate()` and, on `finish()`, writes the trusted
``result.json = {"final_val_loss": <float>, "wall_time": <float>}`` in the run's CWD. After the
run we read THAT file (not agent-printed stdout) to obtain the official score.
"""

from __future__ import annotations

import json
from importlib import resources

from verifiers.v1.runtimes import RuntimeConfig, make_runtime
from verifiers.v1.runtimes.base import parse_gpu

# The trusted, machine-readable result file the frozen runner emits in the run's CWD. This
# MIRRORS ``frozen_runner.RESULT_FILENAME`` (kept as a literal here rather than imported so this
# module stays importable host-side without pulling in torch). Reading THIS is the primary,
# trusted way we obtain the official (loss, time) — it replaces the P0.b stdout scrape.
RESULT_FILENAME = "result.json"

# The frozen-runner module file we ship alongside the agent's train.py in the box workdir. The
# `nanogpt_speedrun` package does NOT exist on the box, so `train.py` does a flat
# `import frozen_runner`; this is the file that import resolves to.
FROZEN_RUNNER_FILENAME = "frozen_runner.py"


def _frozen_runner_source() -> bytes:
    """Read OUR trusted `frozen_runner.py` source to ship it into the run's workdir.

    This is the TRUST ANCHOR (§2): we always ship our own frozen runner, regardless of the
    agent's `code`. Read via `importlib.resources` from the installed `nanogpt_speedrun` package
    so it works from any cwd and does NOT import the module body (i.e. no torch import here).
    """
    src = resources.files(__package__).joinpath(FROZEN_RUNNER_FILENAME).read_text(
        encoding="utf-8"
    )
    return src.encode()


def _parse_result_json(raw: bytes | str) -> tuple[float | None, float | None]:
    """Parse the trusted `result.json` bytes into `(final_val_loss, wall_time)`.

    Returns `(None, None)` for any malformed / partial payload (not JSON, wrong shape, missing
    keys, non-numeric values) — the caller treats that identically to a missing file. `json.loads`
    accepts bytes directly.
    """
    try:
        data = json.loads(raw)
        loss = data["final_val_loss"]
        wall = data["wall_time"]
        return float(loss), float(wall)
    except (ValueError, TypeError, KeyError):
        return None, None


def _parse_metrics(stdout: str) -> tuple[float | None, float | None]:
    """SECONDARY FALLBACK ONLY. Parse `(loss, time)` out of the script's stdout markers.

    The trusted source is `result.json` (see `_parse_result_json`); this legacy stdout scrape is
    kept only as a best-effort fallback for human logs when `result.json` is absent, and its
    numbers are NOT trusted for scoring. The reference baseline / `frozen_runner.emit_result`
    print `FINAL_VAL_LOSS:<float>` and `WALL_TIME:<float>` lines belt-and-suspenders.

    Takes the LAST occurrence of each marker (torchrun runs N ranks; the final printed value is
    the one we want). Returns `None` for a metric that never appears / fails to parse.
    """
    loss: float | None = None
    wall: float | None = None
    for line in stdout.splitlines():
        if "FINAL_VAL_LOSS:" in line:
            try:
                loss = float(line.split("FINAL_VAL_LOSS:", 1)[1].strip())
            except (ValueError, IndexError):
                pass
        elif "WALL_TIME:" in line:
            try:
                wall = float(line.split("WALL_TIME:", 1)[1].strip())
            except (ValueError, IndexError):
                pass
    return loss, wall


async def run_training_job(
    code: str,
    runtime_cfg: RuntimeConfig,
    *,
    n_steps: int | None = None,
    env: dict | None = None,
    setup_cmd: str | None = None,
) -> tuple[float | None, float | None, str]:
    """Provision a fresh GPU box, run `code` as `train.py` under torchrun, return its result.

    Ships OUR `frozen_runner.py` next to the agent's `train.py` (the trust anchor, §2), runs
    torchrun, then reads the trusted `result.json` the frozen runner emits to obtain the score.

    Args:
        code: The full text of `train.py` to execute (the agent's script, or the baseline).
        runtime_cfg: Any v1 `RuntimeConfig` (modal / prime / ...). The GPU count is read off
            its `gpu` field to size `torchrun --nproc_per_node`.
        n_steps: If given, passed to the script as the `TRAIN_STEPS` env var (the baseline
            reads `os.environ.get("TRAIN_STEPS", ...)`) — short runs make smoke tests cheap.
        env: Extra environment variables for the training process (merged; `TRAIN_STEPS`
            from `n_steps` takes precedence).
        setup_cmd: Optional shell command run in the box BEFORE torchrun (outside train.py's
            timer, so it doesn't affect the measured wall-time). Used to install extra system
            deps the image lacks (e.g. a C compiler for torch.compile). Temporary escape hatch —
            the durable fix is baking such deps into the image.

    Returns:
        `(final_val_loss, wall_time, logs)` — the trusted metrics from `result.json` (both are
        `None` if the run crashed before `finish()` emitted it) and the combined stdout+stderr
        for inspection. Never raises on a missing/malformed result: it still returns the logs.
    """
    # GPU count -> torchrun --nproc_per_node. parse_gpu("H100:8") -> ("H100", 8);
    # "H100" -> ("H100", 1); None/"" -> (None, 0). A count of 0/None means a non-GPU
    # config (e.g. subprocess) — fall back to a single process.
    _, gpu_count = parse_gpu(getattr(runtime_cfg, "gpu", None))
    nproc_per_node = gpu_count if gpu_count and gpu_count > 0 else 1

    run_env: dict[str, str] = dict(env or {})
    if n_steps is not None:
        run_env["TRAIN_STEPS"] = str(n_steps)

    argv = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        "train.py",
    ]

    runtime = make_runtime(runtime_cfg)
    try:
        await runtime.start()
        # Ship the agent's code as train.py AND our trusted frozen_runner.py beside it. The
        # agent's `code` is ONLY ever train.py; frozen_runner is always OURS (the trust anchor).
        await runtime.write("train.py", code.encode())
        await runtime.write(FROZEN_RUNNER_FILENAME, _frozen_runner_source())

        # Optional pre-run setup (e.g. install a C compiler for torch.compile). Runs BEFORE
        # torchrun, so it's outside train.py's timer and doesn't pollute the measured wall-time.
        setup_logs = ""
        if setup_cmd:
            setup_res = await runtime.run(["sh", "-c", setup_cmd], run_env)
            setup_logs = (
                f"[setup_cmd exit={setup_res.exit_code}]\n{setup_res.stdout}\n{setup_res.stderr}\n"
            )

        result = await runtime.run(argv, run_env)
        logs = setup_logs + "\n".join(p for p in (result.stdout, result.stderr) if p)

        # PRIMARY / TRUSTED: read the frozen runner's result.json from the workdir. If the run
        # crashed before finish() (file missing/unreadable) or wrote a malformed payload, fall
        # back to (None, None) — never raise; we still return the full logs for inspection.
        loss: float | None = None
        wall_time: float | None = None
        try:
            raw = await runtime.read(RESULT_FILENAME)
            loss, wall_time = _parse_result_json(raw)
        except Exception:
            # result.json absent/unreadable (e.g. run crashed before finish()).
            loss, wall_time = None, None

        # Best-effort secondary fallback: if the trusted file yielded nothing, salvage the
        # legacy stdout markers for human-facing logs (NOT trusted for scoring, see above).
        if loss is None and wall_time is None:
            loss, wall_time = _parse_metrics(result.stdout)

        return loss, wall_time, logs
    finally:
        # Tear down on every path — success, error, and cancellation. The GPU box is the
        # costly resource; never leak it (mirrors the rollout's `finally`-driven teardown).
        await runtime.stop()
