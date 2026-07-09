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
import hashlib
import json
import shlex
import time
import uuid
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
# This IS the run's `log.txt` (PLAN §6): the self-printed source header, the runner's strict step
# lines, and any agent free-form prints, in one self-contained human record. We launch training via
# ``run_background(..., LOG_FILENAME)`` and poll THIS file from the host so that partial output
# survives a timeout/crash — ``runtime.run()`` would instead buffer everything in the box and hand
# back nothing on a non-clean exit (the bug this fix closes).
LOG_FILENAME = "log.txt"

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


def _job_env(*, n_steps: int | None, lr_mult: float | None, env: dict | None,
             code_sha256: str | None = None, run_id: str | None = None) -> dict[str, str]:
    """Build the training process env: PYTHONUNBUFFERED + optional TRAIN_STEPS / LR_MULT / record ids.

    PYTHONUNBUFFERED so the child's `print()` isn't block-buffered (otherwise the live tail /
    recovered log lags far behind the run). TRAIN_STEPS (from `n_steps`) and LR_MULT (from
    `lr_mult`) take precedence over `env` — they are the RUNNER-controlled knobs (short smoke runs;
    the Track B sweep multiplier the agent can't set). CODE_SHA256 / RUN_ID are the record-provenance
    the frozen runner bakes into ``result.json`` (PLAN §6) — computed by the tool, not the agent, so
    the run record's code identity comes from what WE shipped (like LR_MULT, the agent can't set it).
    """
    run_env: dict[str, str] = dict(env or {})
    run_env["PYTHONUNBUFFERED"] = "1"
    if n_steps is not None:
        run_env["TRAIN_STEPS"] = str(n_steps)
    if lr_mult is not None:
        run_env["LR_MULT"] = str(lr_mult)
    if code_sha256 is not None:
        run_env["CODE_SHA256"] = code_sha256
    if run_id is not None:
        run_env["RUN_ID"] = run_id
    return run_env


async def _run_job_on_box(
    runtime,
    code: str,
    *,
    nproc_per_node: int,
    n_steps: int | None = None,
    lr_mult: float | None = None,
    env: dict | None = None,
    setup_cmd: str | None = None,
    timeout: float | None = None,
    poll_interval: float = 15.0,
    log_path: str | Path | None = None,
    log_tail_bytes: int = 65536,
    run_id: str | None = None,
    workdir: str = "",
) -> tuple[float | None, float | None, str]:
    """Run ONE training job on an ALREADY-STARTED runtime; do NOT start/stop it.

    This is the inner half of the SSOT: the CALLER owns the box lifecycle. `run_training_job` wraps
    it on a FRESH box (``workdir=""``); `run_sweep` calls it N times on ONE WARM box, each point in
    its own ``workdir`` subdir. All of a job's files — the agent's `train.py`, OUR trusted
    `frozen_runner.py` / `frozen_optimizer.py`, and the emitted `train.log` / `result.json` /
    `run_status` — live under ``workdir`` so sequential jobs on a warm box never read each other's
    stale outputs. (The `/tmp` inductor cache is cwd-independent, so per-job subdirs still SHARE
    compiled kernels — only the first sweep point pays torch.compile.)

    Ships the frozen modules, launches torchrun DETACHED into the job's log, polls the sentinel +
    live-tails, and on completion OR `timeout` recovers the full log and the trusted `result.json`
    BEFORE returning. Never raises on a missing/malformed result — returns `(None, None, logs)`. See
    `run_training_job` for the arg semantics (this shares them, plus `nproc_per_node`/`workdir`).
    """
    def _p(name: str) -> str:
        """Path of `name` inside this job's workdir (the bare name at the box root when workdir='')."""
        return f"{workdir}/{name}" if workdir else name

    # Record provenance (PLAN §6): the run record's code identity is the sha256 of the code WE
    # shipped (re-derived host-side, not trusted off the box), plus a unique run id (the ledger key).
    # Both are injected into the env the frozen runner reads at `finish()` — the agent never sets them.
    code_sha256 = hashlib.sha256(code.encode()).hexdigest()
    run_id = run_id or uuid.uuid4().hex[:12]
    run_env = _job_env(n_steps=n_steps, lr_mult=lr_mult, env=env,
                       code_sha256=code_sha256, run_id=run_id)

    # Ship the agent's code as train.py AND our trusted frozen modules beside it, all under the
    # job's workdir. The agent's `code` is ONLY ever train.py; the frozen modules are always OURS
    # (the trust anchor, §2). `runtime.write` creates the parent dir (both modal + subprocess).
    await runtime.write(_p("train.py"), code.encode())
    await runtime.write(_p(FROZEN_RUNNER_FILENAME), _frozen_runner_source())
    await runtime.write(_p(FROZEN_OPTIMIZER_FILENAME), _frozen_optimizer_source())

    # Optional pre-run setup (e.g. install a C compiler for torch.compile). Runs BEFORE torchrun as
    # a blocking `run` — short, outside train.py's timer, and buffering its output in the box is fine.
    setup_logs = ""
    if setup_cmd:
        setup_res = await runtime.run(["sh", "-c", setup_cmd], run_env)
        setup_logs = (
            f"[setup_cmd exit={setup_res.exit_code}]\n{setup_res.stdout}\n{setup_res.stderr}\n"
        )

    argv = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        "train.py",
    ]
    # `cd` into the job's workdir (when set) so torchrun's flat imports (frozen_runner /
    # frozen_optimizer) resolve and its `result.json` / `run_status` land there. The trailing
    # `echo $? > run_status` records torchrun's exit code AFTER it exits (the API gives no exit code
    # for a detached job); because the sentinel appears only post-exit, `result.json` (on success)
    # is already complete when the poll sees it. `&&` binds tighter than `;`, so `$?` is torchrun's.
    cd = f"cd {shlex.quote(workdir)} && " if workdir else ""
    inner = f"{cd}{shlex.join(argv)}; echo $? > {shlex.quote(RUN_STATUS_FILENAME)}"

    # Launch DETACHED: combined stdout+stderr stream to the job's LOG_FILENAME and `run_background`
    # returns immediately (no exit code, no liveness). We poll from the host.
    await runtime.run_background(["sh", "-c", inner], run_env, _p(LOG_FILENAME))

    # Poll loop: watch for the sentinel, live-tail the growing log. Every remote call is bounded by
    # `_POLL_CALL_TIMEOUT` so one hung call can't push the loop past its deadline.
    deadline = time.perf_counter() + timeout if timeout is not None else None
    exit_code: int | None = None
    timed_out = False
    while True:
        try:
            raw = await asyncio.wait_for(
                runtime.read(_p(RUN_STATUS_FILENAME)), _POLL_CALL_TIMEOUT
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
        # calibration / sweep script. Never let a tail failure wedge the loop.
        try:
            tail = await asyncio.wait_for(
                runtime.run(
                    ["tail", "-c", str(log_tail_bytes), _p(LOG_FILENAME)], run_env
                ),
                _POLL_CALL_TIMEOUT,
            )
            if log_path is not None:
                Path(log_path).write_text(tail.stdout)
        except Exception:
            pass
        await asyncio.sleep(poll_interval)

    # RECOVERY — do this BEFORE the caller may stop() the box: once it is torn down its log is gone
    # (modal / prime / docker). Pull the full log first, then the trusted result.json.
    try:
        final_log = (await runtime.read(_p(LOG_FILENAME))).decode(errors="replace")
    except Exception:
        final_log = ""

    # PRIMARY / TRUSTED: the frozen runner's result.json. Missing/unreadable (crash or timeout
    # before finish()) or malformed → (None, None); never raise.
    loss: float | None = None
    wall_time: float | None = None
    try:
        raw_result = await runtime.read(_p(RESULT_FILENAME))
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
    """Provision a FRESH GPU box, run `code` as `train.py` under torchrun, return its result.

    The fresh-box SSOT path — used by the baseline e2e gate, the agent's `run` tool, and the
    authoritative `verify` re-run. It provisions a clean box, delegates the whole write→launch→
    poll→recover cycle to `_run_job_on_box` (at the box root, ``workdir=""``), and tears the box
    down on every path. `run_sweep` is the sibling that keeps ONE box warm across N LR points.

    Ships OUR `frozen_runner.py` (+ `frozen_optimizer.py`) next to the agent's `train.py` (the trust
    anchor, §2), launches torchrun **detached**, and polls that log + a completion sentinel from the
    host. On completion OR the internal `timeout`, it recovers the FULL log and the trusted
    `result.json` BEFORE tearing the box down — so a run that overruns or crashes still yields its
    partial logs (which the old buffer-and-return-on-clean-exit path silently dropped).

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

    runtime = make_runtime(runtime_cfg)
    try:
        await runtime.start()
        return await _run_job_on_box(
            runtime,
            code,
            nproc_per_node=nproc_per_node,
            n_steps=n_steps,
            lr_mult=lr_mult,
            env=env,
            setup_cmd=setup_cmd,
            timeout=timeout,
            poll_interval=poll_interval,
            log_path=log_path,
            log_tail_bytes=log_tail_bytes,
            workdir="",
        )
    finally:
        # Tear down on every path — success, crash, timeout, and error. The GPU box is the
        # costly resource; never leak it (mirrors the rollout's `finally`-driven teardown).
        await runtime.stop()


async def run_sweep(
    code: str,
    runtime_cfg: RuntimeConfig,
    lr_mults: list[float],
    *,
    n_steps: int | None = None,
    env: dict | None = None,
    setup_cmd: str | None = None,
    timeout: float | None = None,
    poll_interval: float = 15.0,
    log_dir: str | Path | None = None,
    log_tail_bytes: int = 65536,
    on_point=None,
) -> list[tuple[float, float | None, float | None, str]]:
    """Run `code` at each LR multiplier on ONE WARM box — the Track B sweep driver (PLAN §3, ROADMAP P3).

    Provisions a SINGLE box and runs the agent's architecture once per LR multiplier, each point in
    its own subdir. torch's on-disk inductor cache (`/tmp/torchinductor_*`, shared across processes
    on the box and cwd-independent) amortizes torch.compile to ~ONCE per sweep — only the first
    point compiles; the rest hit the cache. This is why we do NOT provision a fresh box per point
    (that would pay N× provisioning + N× compile). The runner injects each point's `LR_MULT` (the
    agent never sets it); `frozen_optimizer` reads it at import and bakes it into the base LRs.

    Args:
        lr_mults: the held-out LR-multiplier grid to sweep (e.g. [0.02, 0.05, 0.1, 0.5, 1, 2, 5, 10]).
        n_steps / env / timeout / poll_interval / log_tail_bytes: as `run_training_job`, applied to
            EVERY point (same fixed step budget across the sweep).
        setup_cmd: optional one-time box setup (e.g. compiler install), run ONCE before the loop —
            NOT per point.
        log_dir: if set, point i live-tails to `<log_dir>/point_<i>.log` on the host.
        on_point: optional callback `(i, lr_mult, loss, wall_time)` invoked after each point
            completes — use it to persist results incrementally so a mid-sweep box failure doesn't
            lose the points already run.

    Returns:
        A list of `(lr_mult, final_val_loss, wall_time, logs)` in the input order of `lr_mults`. A
        point that diverged / crashed / timed out has `loss=None` (or NaN) — feed the `(mult, loss)`
        pairs to `auc.auc_over_log_multiplier`, which clips such points to the divergence ceiling.
    """
    _, gpu_count = parse_gpu(getattr(runtime_cfg, "gpu", None))
    nproc_per_node = gpu_count if gpu_count and gpu_count > 0 else 1

    runtime = make_runtime(runtime_cfg)
    results: list[tuple[float, float | None, float | None, str]] = []
    try:
        await runtime.start()

        # One-time box setup (e.g. compiler install) BEFORE the loop — shared by every point (it is
        # not part of any point's timer). Its output is folded into the first point's logs below.
        setup_prefix = ""
        if setup_cmd:
            res = await runtime.run(
                ["sh", "-c", setup_cmd], _job_env(n_steps=None, lr_mult=None, env=env)
            )
            setup_prefix = f"[setup_cmd exit={res.exit_code}]\n{res.stdout}\n{res.stderr}\n"

        for i, mult in enumerate(lr_mults):
            lp = f"{log_dir}/point_{i}.log" if log_dir is not None else None
            loss, wall_time, logs = await _run_job_on_box(
                runtime,
                code,
                nproc_per_node=nproc_per_node,
                n_steps=n_steps,
                lr_mult=mult,
                env=env,
                setup_cmd=None,  # setup ran once above, not per point
                timeout=timeout,
                poll_interval=poll_interval,
                log_path=lp,
                log_tail_bytes=log_tail_bytes,
                workdir=f"point_{i}",
            )
            results.append((mult, loss, wall_time, (setup_prefix + logs) if i == 0 else logs))
            if on_point is not None:
                on_point(i, mult, loss, wall_time)
        return results
    finally:
        # Always tear down the one warm box — success or mid-sweep failure. Points already run are
        # in `results` (and were surfaced via `on_point`); nothing provisioned is leaked.
        await runtime.stop()


# ─── The agent surface: run() — one grid point on a WARM box, ledgered (PLAN §6/§7) ───────────────

# Mirror of ``frozen_optimizer.TRAIN_STEPS`` / ``submit.N_STEPS_EXPECTED`` (=1000): the frozen step
# budget a successful record carries when the caller didn't override ``n_steps`` (``frozen_runner``
# defaults ``TRAIN_STEPS`` to "1000"). A crash-SYNTHESIZED record must match it, or ``submit_bundle``
# would flag a budget mismatch (malformed) instead of scoring the crashed point as a divergence.
# Kept a literal so this module stays torch-free (importing frozen_optimizer would pull in torch).
DEFAULT_TRAIN_STEPS = 1000


def _authoritative_provenance(run_id: str, lr_mult: float, n_steps: int,
                              code_sha256: str) -> dict:
    """The record fields the TOOL controls — never trusted off the box (PLAN §6).

    The ledger key (``run_id``), the runner-injected multiplier (``lr_mult``), the frozen step
    budget (``n_steps``), and the code identity (``code_sha256``) are all known host-side, so
    ``run()`` STAMPS these over whatever the box wrote. That makes the ledgered record
    host-authoritative for exactly the fields ``submit_bundle`` validates (grid coverage /
    code-consistency / budget) and unifies the success and crash paths (the crash record is just
    these + null measurements). In honor-system v1 the frozen runner already injects the same values
    from the env we set, so this is belt-and-suspenders + deterministic, not a behaviour change.
    """
    return {
        "run_id": run_id,
        "lr_mult": float(lr_mult),
        "n_steps": int(n_steps),
        "code_sha256": code_sha256,
    }


async def _read_full_result(runtime, workdir: str) -> dict | None:
    """Read the FULL ``result.json`` dict from the job's workdir (the enriched §6 record).

    Unlike ``_parse_result_json`` (which collapses to ``(loss, wall)`` for the fresh-box SSOT),
    this returns EVERY field ``submit_bundle`` needs (``final_val_loss`` / ``training_time`` /
    timestamps + the runner-echoed provenance). Returns ``None`` for a missing / unparseable /
    non-dict payload (a crash before ``finish()``); never raises.
    """
    try:
        raw = await runtime.read(f"{workdir}/{RESULT_FILENAME}")
        data = json.loads(raw)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


async def run(
    runtime,
    code: str,
    *,
    lr_mult: float,
    ledger: dict,
    n_steps: int | None = None,
    nproc_per_node: int = 1,
    run_id: str | None = None,
    env: dict | None = None,
    setup_cmd: str | None = None,
    timeout: float | None = None,
    poll_interval: float = 15.0,
    log_path: str | Path | None = None,
    log_tail_bytes: int = 65536,
) -> tuple[dict, str]:
    """Run ONE grid point on an already-started (WARM) runtime and ledger its full §6 run record.

    This is the agent-surface iteration primitive (PLAN §6/§7, ROADMAP Phase 4): the engine behind
    the eventual ``run(code, lr_mult)`` tool AND the Test-2 mock-agent driver — built as a plain
    function so BOTH drive the IDENTICAL path in the IDENTICAL placement (no ops-path drift). It runs
    ``code`` as ``train.py`` once, via the inner SSOT ``_run_job_on_box``, under ``runs/<run_id>/`` —
    which IS PLAN §6's per-run directory, so the run's ``train.py`` / frozen modules / ``log.txt`` /
    ``result.json`` all land there and sequential runs on the warm box never read each other's stale
    outputs. It then reads back the FULL enriched ``result.json`` (not the ``(loss, wall)`` collapse),
    stamps the host-authoritative provenance over it (``_authoritative_provenance``), writes the
    record into ``ledger[run_id]``, and returns ``(record, logs)``.

    The CALLER owns the box lifecycle (this never ``start()``s / ``stop()``s — like ``_run_job_on_box``,
    the warm box is provisioned once and reused across the sweep) and owns the ``ledger`` mapping
    (env-side ``SpeedrunState`` for the tool; a plain dict for the mock driver). ``run()`` writes
    exactly ONE entry into it — this is what makes every tool-launched run submittable and
    bash-launched runs not (PLAN §6: ``$LR_MULT`` / ``$RUN_ID`` stay runner-injected).

    A crash / timeout before ``finish()`` (no ``result.json``) yields a SYNTHESIZED record with
    ``final_val_loss=None`` so the point stays SCORABLE — ``submit_bundle`` clips it to the divergence
    ceiling rather than rejecting the whole bundle as malformed.

    Args:
        runtime: an ALREADY-STARTED v1 runtime (the warm box) — subprocess on-box for Test-2 /
            Phase-4, or any runtime for tests. ``run()`` does not manage its lifecycle.
        code: the full ``train.py`` text for this point (one architecture across the whole sweep).
        lr_mult: the runner-injected LR multiplier for this grid point (the agent never sets it).
        ledger: a mutable mapping ``run_id -> record`` that ``run()`` writes this run's record into.
        n_steps: the frozen step budget (``TRAIN_STEPS`` env). ``None`` ⇒ the frozen default (1000);
            the synthesized record on a crash uses the same effective value so the budget check passes.
        nproc_per_node: ``torchrun --nproc_per_node`` (1 on a 1×H100 warm box). The warm subprocess
            runtime has no ``gpu`` field to derive it from, so the caller passes it explicitly.
        run_id: the ledger key + per-run subdir name. Defaults to a fresh 12-hex id.
        env / setup_cmd / timeout / poll_interval / log_path / log_tail_bytes: as ``_run_job_on_box``.

    Returns:
        ``(record, logs)`` — the ledgered §6 record dict (host-authoritative provenance + the
        box-measured ``final_val_loss`` / ``training_time`` / ``wall_time`` / timestamps, or nulls
        on a crash) and the recovered combined log (untrusted agent feedback).
    """
    run_id = run_id or uuid.uuid4().hex[:12]
    code_sha256 = hashlib.sha256(code.encode()).hexdigest()
    effective_steps = n_steps if n_steps is not None else DEFAULT_TRAIN_STEPS
    workdir = f"runs/{run_id}"

    # Launch + poll + recover on the warm box (the inner SSOT). We keep only the recovered logs —
    # the trusted numbers come from the FULL result.json re-read below, not this collapsed return.
    _loss, _wall, logs = await _run_job_on_box(
        runtime,
        code,
        nproc_per_node=nproc_per_node,
        n_steps=n_steps,
        lr_mult=lr_mult,
        env=env,
        setup_cmd=setup_cmd,
        timeout=timeout,
        poll_interval=poll_interval,
        log_path=log_path,
        log_tail_bytes=log_tail_bytes,
        run_id=run_id,
        workdir=workdir,
    )

    provenance = _authoritative_provenance(run_id, lr_mult, effective_steps, code_sha256)
    box_record = await _read_full_result(runtime, workdir)
    if box_record is None:
        # Crash / timeout before finish(): no result.json. Synthesize a SCORABLE diverged record —
        # host-authoritative provenance + null measurements → submit_bundle clips it to the ceiling.
        record = {
            **provenance,
            "final_val_loss": None,
            "training_time": None,
            "wall_time": None,
            "started_at": None,
            "finished_at": None,
        }
    else:
        # Success: keep the box-MEASURED fields (loss / training_time / wall / timestamps) but stamp
        # the provenance WE control over whatever the box echoed — deterministic + tamper-legible.
        record = {**box_record, **provenance}

    ledger[run_id] = record
    return record, logs
