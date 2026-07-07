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

import asyncio
import json
import shlex
import time
from importlib import resources
from pathlib import Path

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

# The frozen-optimizer module (Track B): frozen optimizer/init/base-LR/budget the agent imports as
# `import frozen_optimizer`. Shipped ALWAYS (like frozen_runner) — the reference train.py imports
# it, and it is the module that reads the runner-injected `$LR_MULT`. Unused by Track A scripts
# that don't import it; harmless to ship regardless.
FROZEN_OPTIMIZER_FILENAME = "frozen_optimizer.py"

# The combined stdout+stderr log the DETACHED training process streams to, in the box workspace.
# We launch training via ``run_background(..., LOG_FILENAME)`` and poll THIS file from the host so
# that partial output survives a timeout/crash — ``runtime.run()`` would instead buffer everything
# in the box and hand back nothing on a non-clean exit (the bug this fix closes).
LOG_FILENAME = "train.log"

# Completion sentinel: the launch wrapper writes torchrun's exit code here AFTER it exits. Because
# the API gives no exit code / liveness for a detached job, the appearance of this file is how the
# host poll learns the run finished. It is written strictly AFTER torchrun exits, i.e. AFTER
# ``frozen_runner.finish()`` has already emitted ``result.json`` — so there is no read race.
RUN_STATUS_FILENAME = "run_status"

# Per-call timeout for each host->box poll op (read sentinel / tail). A single flaky or hung remote
# call must not wedge the poll loop past its deadline, so every poll-time call is bounded by this.
_POLL_CALL_TIMEOUT = 60.0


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


def _frozen_optimizer_source() -> bytes:
    """Read OUR trusted `frozen_optimizer.py` source to ship it into the run's workdir.

    Like `_frozen_runner_source`, this is a trusted module WE always ship (Track B's frozen
    optimizer/init/base-LR/budget). Read via `importlib.resources` so it works from any cwd and
    without importing the module body (no torch import here).
    """
    src = resources.files(__package__).joinpath(FROZEN_OPTIMIZER_FILENAME).read_text(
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
    lr_mult: float | None = None,
    env: dict | None = None,
    setup_cmd: str | None = None,
    timeout: float | None = None,
    poll_interval: float = 15.0,
    log_path: str | Path | None = None,
    log_tail_bytes: int = 65536,
) -> tuple[float | None, float | None, str]:
    """Provision a fresh GPU box, run `code` as `train.py` under torchrun, return its result.

    Ships OUR `frozen_runner.py` next to the agent's `train.py` (the trust anchor, §2), launches
    torchrun **detached** to a log file, and polls that log + a completion sentinel from the host.
    On completion OR the internal `timeout`, it recovers the FULL log and the trusted `result.json`
    BEFORE tearing the box down — so a run that overruns or crashes still yields its partial logs
    (and any partial data), which the old buffer-and-return-on-clean-exit path silently dropped.

    Args:
        code: The full text of `train.py` to execute (the agent's script, or the baseline).
        runtime_cfg: Any v1 `RuntimeConfig` (modal / prime / ...). The GPU count is read off
            its `gpu` field to size `torchrun --nproc_per_node`.
        n_steps: If given, passed to the script as the `TRAIN_STEPS` env var (the baseline
            reads `os.environ.get("TRAIN_STEPS", ...)`) — short runs make smoke tests cheap.
        lr_mult: Track B's runner-injected LR multiplier. If given, passed as the `LR_MULT` env
            var that `frozen_optimizer` reads at import to scale all base LRs uniformly — this is
            the swept quantity (the agent never sets it). `None` ⇒ unset ⇒ the frozen module's
            default 1.0 (the calibrated 1× point).
        env: Extra environment variables for the training process (merged; `TRAIN_STEPS`
            from `n_steps` and `LR_MULT` from `lr_mult` take precedence).
        setup_cmd: Optional shell command run in the box BEFORE torchrun (outside train.py's
            timer, so it doesn't affect the measured wall-time). Used to install extra system
            deps the image lacks (e.g. a C compiler for torch.compile). Temporary escape hatch —
            the durable fix is baking such deps into the image.
        timeout: Internal wall bound (seconds) for the training phase — the host poll loop's
            deadline. When it elapses, the loop stops, recovers the partial log, and returns
            `(None, None, <logs incl. TIMEOUT marker>)`. `None` ⇒ unbounded (poll until the
            sentinel appears). This is the PRIMARY bound; the caller's outer `wait_for` is a backstop.
        poll_interval: Seconds slept between polls (tests pass `0` for no real sleep).
        log_path: If set, the LOCAL host file overwritten with the log tail each poll — live
            tailing for the calibration script. `None` for the agent `run` / `verify` paths.
        log_tail_bytes: Bytes of the box-side log tail fetched per poll.

    Returns:
        `(final_val_loss, wall_time, logs)` — the trusted metrics from `result.json` (both are
        `None` if the run crashed / timed out before `finish()` emitted it) and the recovered
        combined stdout+stderr for inspection. Never raises on a missing/malformed/partial result:
        it always returns the logs, and always tears the box down.
    """
    # GPU count -> torchrun --nproc_per_node. parse_gpu("H100:8") -> ("H100", 8);
    # "H100" -> ("H100", 1); None/"" -> (None, 0). A count of 0/None means a non-GPU
    # config (e.g. subprocess) — fall back to a single process.
    _, gpu_count = parse_gpu(getattr(runtime_cfg, "gpu", None))
    nproc_per_node = gpu_count if gpu_count and gpu_count > 0 else 1

    run_env: dict[str, str] = dict(env or {})
    # PYTHONUNBUFFERED so the child's `print()` isn't block-buffered — otherwise the live tail /
    # recovered log would lag far behind the run (defeating the whole streaming fix).
    run_env["PYTHONUNBUFFERED"] = "1"
    if n_steps is not None:
        run_env["TRAIN_STEPS"] = str(n_steps)
    if lr_mult is not None:
        run_env["LR_MULT"] = str(lr_mult)

    argv = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        "train.py",
    ]
    # Wrap the entrypoint so the shell records torchrun's exit code to the sentinel AFTER it exits
    # (the API gives no exit code for a detached job). `$?` is torchrun's status; because the sentinel
    # appears only post-exit, `result.json` (on success) is already complete when the poll sees it.
    inner = f"{shlex.join(argv)}; echo $? > {shlex.quote(RUN_STATUS_FILENAME)}"

    runtime = make_runtime(runtime_cfg)
    try:
        await runtime.start()
        # Ship the agent's code as train.py AND our trusted frozen_runner.py beside it. The
        # agent's `code` is ONLY ever train.py; frozen_runner is always OURS (the trust anchor).
        await runtime.write("train.py", code.encode())
        await runtime.write(FROZEN_RUNNER_FILENAME, _frozen_runner_source())
        # Track B's frozen optimizer/init/base-LR/budget — the reference train.py imports it, and
        # it reads the `$LR_MULT` we inject above. Shipped ALWAYS (trusted, like frozen_runner).
        await runtime.write(FROZEN_OPTIMIZER_FILENAME, _frozen_optimizer_source())

        # Optional pre-run setup (e.g. install a C compiler for torch.compile). Runs BEFORE
        # torchrun as a blocking `run` — it's short, outside train.py's timer, and buffering its
        # output in the box is fine (it isn't the long phase we need streaming for).
        setup_logs = ""
        if setup_cmd:
            setup_res = await runtime.run(["sh", "-c", setup_cmd], run_env)
            setup_logs = (
                f"[setup_cmd exit={setup_res.exit_code}]\n{setup_res.stdout}\n{setup_res.stderr}\n"
            )

        # Launch DETACHED: combined stdout+stderr stream to LOG_FILENAME in the box workspace and
        # `run_background` returns immediately (no exit code, no liveness). We poll from the host.
        await runtime.run_background(["sh", "-c", inner], run_env, LOG_FILENAME)

        # Poll loop: watch for the sentinel, live-tail the growing log. Every remote call is bounded
        # by `_POLL_CALL_TIMEOUT` so one hung call can't push the loop past its deadline.
        deadline = time.perf_counter() + timeout if timeout is not None else None
        exit_code: int | None = None
        timed_out = False
        while True:
            try:
                raw = await asyncio.wait_for(
                    runtime.read(RUN_STATUS_FILENAME), _POLL_CALL_TIMEOUT
                )
                exit_code = int(raw.decode().strip())
            except Exception:
                # Sentinel absent / empty / half-written, or a flaky read → treat as "not done".
                pass
            else:
                break  # torchrun exited; result.json (if the run succeeded) is already complete.
            if deadline is not None and time.perf_counter() > deadline:
                timed_out = True
                break
            # Live tail (best-effort): mirror the box-side log tail to a local file for the
            # calibration script. Never let a tail failure wedge the loop.
            try:
                tail = await asyncio.wait_for(
                    runtime.run(
                        ["tail", "-c", str(log_tail_bytes), LOG_FILENAME], run_env
                    ),
                    _POLL_CALL_TIMEOUT,
                )
                if log_path is not None:
                    Path(log_path).write_text(tail.stdout)
            except Exception:
                pass
            await asyncio.sleep(poll_interval)

        # RECOVERY — do this BEFORE stop(): once the box is torn down its log is gone (modal /
        # prime / docker). Pull the full log first, then the trusted result.json.
        try:
            final_log = (await runtime.read(LOG_FILENAME)).decode(errors="replace")
        except Exception:
            final_log = ""

        # PRIMARY / TRUSTED: the frozen runner's result.json. Missing/unreadable (crash or timeout
        # before finish()) or malformed → (None, None); never raise.
        loss: float | None = None
        wall_time: float | None = None
        try:
            raw_result = await runtime.read(RESULT_FILENAME)
            loss, wall_time = _parse_result_json(raw_result)
        except Exception:
            loss, wall_time = None, None

        # Best-effort secondary fallback: salvage the legacy stdout markers from the recovered log
        # (NOT trusted for scoring — see `_parse_metrics`).
        if loss is None and wall_time is None:
            loss, wall_time = _parse_metrics(final_log)

        status = (
            f"[run TIMEOUT after {timeout}s]" if timed_out else f"[run exit={exit_code}]"
        )
        logs = f"{setup_logs}{status}\n{final_log}"
        return loss, wall_time, logs
    finally:
        # Tear down on every path — success, crash, timeout, and error. The GPU box is the
        # costly resource; never leak it (mirrors the rollout's `finally`-driven teardown).
        await runtime.stop()
