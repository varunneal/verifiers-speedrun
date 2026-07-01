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
  IMAGE           registry image (default the normalized sp4096-v1a)

Writes runs/<TAG>_<GPU>_result.json and runs/<TAG>_<GPU>.log. Exit 0 on a real (loss,time),
1 if the run produced no result, 2 on overall timeout.

Run (overnight, sleep-proof):
  caffeinate -i .venv/bin/python -u scripts/run_baseline_h100.py    # TAG/TRAIN_STEPS via env
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

from nanogpt_speedrun.training import run_training_job
from verifiers.v1.runtimes.modal import ModalConfig

IMAGE = os.environ.get("IMAGE", "ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1a")
GPU = os.environ.get("GPU", "H100")
STEPS = int(os.environ.get("TRAIN_STEPS", "10000"))
RUN_TIMEOUT = float(os.environ.get("RUN_TIMEOUT", "9000"))  # 2.5h default (full run)
TAG = os.environ.get("TAG", "baseline")
# Optional pre-run box setup (outside the timer). Default installs the C toolchain torch.compile
# needs, which the torch-only slim image lacks. Set SETUP_CMD="" to disable (once baked in image).
SETUP_CMD = os.environ.get(
    "SETUP_CMD", "apt-get update -qq && apt-get install -y -qq build-essential python3-dev"
)


async def main() -> int:
    code = Path("nanogpt_speedrun/train.py").read_text()
    # Generous CPU/RAM for data loading (200MB shards, pinned) + torch on the GPU box.
    cfg = ModalConfig(image=IMAGE, gpu=GPU, cpu=8.0, memory=32.0)
    print(f"[baseline] GPU={GPU} steps={STEPS} run_timeout={RUN_TIMEOUT}s image={IMAGE}", flush=True)
    t0 = time.perf_counter()
    try:
        loss, wall, logs = await asyncio.wait_for(
            run_training_job(code, cfg, n_steps=STEPS, setup_cmd=SETUP_CMD or None),
            timeout=RUN_TIMEOUT,
        )
    except asyncio.TimeoutError:
        elapsed = time.perf_counter() - t0
        print(f"[baseline] TIMEOUT after {elapsed:.0f}s (limit {RUN_TIMEOUT}s) — "
              "GPU never scheduled or the run overran. Sandbox torn down by run_training_job.",
              flush=True)
        return 2

    Path("runs").mkdir(exist_ok=True)
    result_path = Path(f"runs/{TAG}_{GPU}_result.json")
    log_path = Path(f"runs/{TAG}_{GPU}.log")
    result_path.write_text(json.dumps(
        {"gpu": GPU, "steps": STEPS, "final_val_loss": loss, "wall_time": wall}, indent=2
    ))
    log_path.write_text(logs)
    elapsed = time.perf_counter() - t0
    print(f"[baseline] DONE in {elapsed:.0f}s (driver wall) — "
          f"official final_val_loss={loss} wall_time={wall}s", flush=True)
    print(f"[baseline] result -> {result_path}   full log -> {log_path}", flush=True)
    return 0 if (loss is not None and wall is not None) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
