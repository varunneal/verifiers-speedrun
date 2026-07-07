"""Run the reference baseline (train.py via frozen_runner) on a Modal GPU — the P1.e/P0.e run.

Ships `nanogpt_speedrun/train.py` (+ the frozen runner) through the SSOT `run_training_job`
onto a fresh GPU box, runs it under torchrun, and reads back the trusted `(loss, time)` from
`frozen_runner`'s `result.json`. This is:
  - P1.e: proves the refactored baseline runs end-to-end on GPU via frozen_runner.
  - P0.e: a full-length run calibrates the reference `target_loss` / `baseline_time`.

Env knobs:
  GPU             GPU spec (default "H100" → torchrun --nproc_per_node=1)
  TRAIN_STEPS     step count (20 = quick smoke; 10000 = full ~1h baseline on 1xH100)
  RUN_TIMEOUT     overall wall bound in seconds (smoke ~1200; full ~9000)
  TAG             output filename tag (e.g. "smoke" / "full")
  IMAGE           registry image (default: the digest-pinned SSOT in nanogpt_speedrun/image.py)

Writes runs/<TAG>_<GPU>_result.json and runs/<TAG>_<GPU>.log (live-tailed during the run, then
overwritten with the full recovered log). Exit codes: 0 = real (loss,time); 1 = run produced no
result (crash OR internal RUN_TIMEOUT overrun — the partial log is still written); 2 = outer
backstop fired (a wedged teardown); 3 = infra/provisioning failure before training (no partial
log to recover; run_training_job has already torn down any box it provisioned).

Run (overnight, sleep-proof):
  caffeinate -i .venv/bin/python -u scripts/run_baseline_h100.py    # TAG/TRAIN_STEPS via env
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

from nanogpt_speedrun.image import TRAINING_IMAGE
from nanogpt_speedrun.training import run_training_job
from verifiers.v1.runtimes.modal import ModalConfig

# Digest-pinned SSOT (nanogpt_speedrun/image.py) — never a mutable tag (stale-materialization bug).
# The env override stays for probing alternate images during development.
IMAGE = os.environ.get("IMAGE", TRAINING_IMAGE)
# Which script to ship as the torchrun entrypoint. Default is the frozen-runner reference
# (train.py). Point at baseline.py to probe the standalone reference directly (it self-times and
# prints FINAL_VAL_LOSS/WALL_TIME, which run_training_job picks up via its stdout fallback).
SCRIPT = os.environ.get("SCRIPT", "nanogpt_speedrun/train.py")
GPU = os.environ.get("GPU", "H100")
STEPS = int(os.environ.get("TRAIN_STEPS", "10000"))
RUN_TIMEOUT = float(os.environ.get("RUN_TIMEOUT", "9000"))  # 2.5h default (full run)
TAG = os.environ.get("TAG", "baseline")
# Optional pre-run box setup (outside the timer). Empty by default: image v1b bakes
# build-essential+numpy, so the old apt default is no longer needed — and it also apt-installed
# python3-dev, which the ROADMAP records as SIGSEGVing (removed footgun). Set SETUP_CMD to re-enable.
SETUP_CMD = os.environ.get("SETUP_CMD", "")
# Outer backstop only: run_training_job enforces RUN_TIMEOUT internally (its poll loop) and returns
# partial logs on overrun. This guards a hung teardown (`stop()`), not the training phase, so give it
# generous slack over the internal bound.
BACKSTOP_TIMEOUT = RUN_TIMEOUT + 600


async def main() -> int:
    code = Path(SCRIPT).read_text()
    # Generous CPU/RAM for data loading (200MB shards, pinned) + torch on the GPU box.
    cfg = ModalConfig(image=IMAGE, gpu=GPU, cpu=8.0, memory=32.0)
    print(f"[baseline] script={SCRIPT} GPU={GPU} steps={STEPS} run_timeout={RUN_TIMEOUT}s image={IMAGE}", flush=True)
    # Create runs/ up front so run_training_job's live tailing (log_path) can write during the run.
    Path("runs").mkdir(exist_ok=True)
    live_log = f"runs/{TAG}_{GPU}.log"
    t0 = time.perf_counter()
    try:
        # RUN_TIMEOUT is enforced INSIDE run_training_job (in-band recovery of the partial log);
        # the outer wait_for is only a backstop against a wedged teardown.
        loss, wall, logs = await asyncio.wait_for(
            run_training_job(
                code,
                cfg,
                n_steps=STEPS,
                setup_cmd=SETUP_CMD or None,
                timeout=RUN_TIMEOUT,
                log_path=live_log,
            ),
            timeout=BACKSTOP_TIMEOUT,
        )
    except asyncio.TimeoutError:
        elapsed = time.perf_counter() - t0
        print(f"[baseline] BACKSTOP TIMEOUT after {elapsed:.0f}s (backstop {BACKSTOP_TIMEOUT}s) — "
              "run_training_job's own timeout/teardown did not return in time (likely a hung stop()).",
              flush=True)
        return 2
    except Exception as e:
        # Infra/provisioning failure raised BEFORE the training phase (e.g. Modal sandbox never came
        # up, auth/image-pull/network error). There's no partial log to recover, and run_training_job's
        # own `finally: stop()` has already torn down any box it provisioned — so this is not a cost
        # leak. We just want a clean, labelled exit + a DISTINCT code (3, vs 1 = "trained but no
        # result") instead of a bare traceback in an unattended overnight log. Print the traceback too
        # so an infra failure is still diagnosable. (CancelledError is BaseException, not Exception,
        # so Ctrl-C / task cancellation still propagates rather than being swallowed here.)
        elapsed = time.perf_counter() - t0
        print(f"[baseline] INFRA FAILURE after {elapsed:.0f}s — {type(e).__name__}: {e} "
              "(no GPU result; box already torn down by run_training_job).", flush=True)
        traceback.print_exc()
        Path("runs").mkdir(exist_ok=True)
        Path(f"runs/{TAG}_{GPU}_result.json").write_text(json.dumps(
            {"gpu": GPU, "steps": STEPS, "final_val_loss": None, "wall_time": None,
             "error": f"{type(e).__name__}: {e}"}, indent=2
        ))
        return 3

    result_path = Path(f"runs/{TAG}_{GPU}_result.json")
    log_path = Path(live_log)
    result_path.write_text(json.dumps(
        {"gpu": GPU, "steps": STEPS, "final_val_loss": loss, "wall_time": wall}, indent=2
    ))
    # Overwrite the live-tailed file with the FULL recovered log (setup + status marker + log).
    log_path.write_text(logs)
    elapsed = time.perf_counter() - t0
    ok = loss is not None and wall is not None
    status = "DONE" if ok else "NO RESULT (crash/timeout — partial log written)"
    print(f"[baseline] {status} in {elapsed:.0f}s (driver wall) — "
          f"official final_val_loss={loss} wall_time={wall}s", flush=True)
    print(f"[baseline] result -> {result_path}   full log -> {log_path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
