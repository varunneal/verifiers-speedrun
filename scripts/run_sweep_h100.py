"""Run a Track B LR-multiplier sweep on ONE warm Modal H100 (Phase 3 Test 1).

Ships the reference `train.py` through the SSOT `run_sweep` onto a SINGLE warm GPU box and runs it
once per LR multiplier (each with its own runner-injected `$LR_MULT`), reading back the trusted
`(loss, wall)` per point from `frozen_runner`'s `result.json`. This validates the warm-box sweep
driver end-to-end on real GPU — one provisioning, N sequential `torchrun` jobs, the on-disk inductor
cache shared so only the FIRST point pays torch.compile — and produces curve points for the
LR-sensitivity AUC (PLAN §3, ROADMAP Phase 3 "Test 1").

Env knobs:
  LR_MULTS      comma-separated multipliers to sweep (default "0.5,2.0" — bracket the known 1×)
  TRAIN_STEPS   steps per point (20 = cheap smoke; 1000 = the full Track B budget)
  GPU           GPU spec (default "H100" → torchrun --nproc_per_node=1)
  RUN_TIMEOUT   per-point training wall bound, seconds (default 2400 = 40 min; baseline ~18 min)
  OUTER_TIMEOUT overall backstop INCLUDING the provisioning/queue wait (default 10800 = 3h)
  TAG           output filename tag (default "sweep")
  IMAGE         registry image (default: the digest-pinned SSOT in nanogpt_speedrun/image.py)
  ANCHOR_1X     known reference 1× loss to fold into the sanity AUC (default "2.7606"; "" to skip)

Writes runs/<TAG>_results.json (rewritten incrementally as each point completes, via on_point) and
runs/<TAG>/point_<i>.log (live-tailed during each point). Exit codes:
  0 = every point produced a trusted (loss, wall)
  1 = >=1 point missing a result (crash/timeout/divergence) but >=1 point succeeded — partial curve
  2 = outer backstop fired (a wedged provision/teardown) — run_sweep didn't return in time
  3 = infra/provisioning failure before ANY point trained (box never came up); box already torn down

Run (overnight, sleep-proof):
  caffeinate -i .venv/bin/python -u scripts/run_sweep_h100.py            # smoke: LR_MULTS/TRAIN_STEPS via env
  TRAIN_STEPS=1000 caffeinate -i .venv/bin/python -u scripts/run_sweep_h100.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

from nanogpt_speedrun.auc import DIVERGENCE_CEIL, auc_over_log_multiplier
from nanogpt_speedrun.image import TRAINING_IMAGE
from nanogpt_speedrun.training import run_sweep
from verifiers.v1.runtimes.modal import ModalConfig

IMAGE = os.environ.get("IMAGE", TRAINING_IMAGE)
SCRIPT = os.environ.get("SCRIPT", "nanogpt_speedrun/train.py")
GPU = os.environ.get("GPU", "H100")
STEPS = int(os.environ.get("TRAIN_STEPS", "20"))  # default = cheap smoke; set 1000 for the full run
LR_MULTS = [float(x) for x in os.environ.get("LR_MULTS", "0.5,2.0").split(",") if x.strip()]
RUN_TIMEOUT = float(os.environ.get("RUN_TIMEOUT", "2400"))   # per-point training bound
OUTER_TIMEOUT = float(os.environ.get("OUTER_TIMEOUT", "10800"))  # backstop incl. provisioning wait
TAG = os.environ.get("TAG", "sweep")
_anchor = os.environ.get("ANCHOR_1X", "2.7606").strip()
ANCHOR_1X = float(_anchor) if _anchor else None


def _write_results(path: Path, points: list[dict], meta: dict) -> None:
    path.write_text(json.dumps({**meta, "points": points}, indent=2))


async def main() -> int:
    code = Path(SCRIPT).read_text()
    cfg = ModalConfig(image=IMAGE, gpu=GPU, cpu=8.0, memory=32.0)
    print(f"[sweep] script={SCRIPT} GPU={GPU} steps={STEPS} lr_mults={LR_MULTS} "
          f"run_timeout={RUN_TIMEOUT}s image={IMAGE}", flush=True)

    Path("runs").mkdir(exist_ok=True)
    log_dir = Path("runs") / TAG
    log_dir.mkdir(parents=True, exist_ok=True)  # run_sweep's live tail writes point_<i>.log here
    result_path = Path("runs") / f"{TAG}_results.json"
    meta = {"gpu": GPU, "steps": STEPS, "lr_mults": LR_MULTS, "image": IMAGE}

    # Incremental persistence: each completed point is written immediately, so a mid-sweep box
    # failure still leaves the earlier points on disk.
    points: list[dict] = []

    def on_point(i: int, mult: float, loss: float | None, wall: float | None) -> None:
        ok = loss is not None and wall is not None
        points.append({"lr_mult": mult, "final_val_loss": loss, "wall_time": wall})
        _write_results(result_path, points, meta)
        marker = "ok" if ok else "NO RESULT (crash/timeout/divergence)"
        print(f"[sweep] point {i} lr_mult={mult}: loss={loss} wall={wall}s [{marker}] "
              f"-> {result_path}", flush=True)

    t0 = time.perf_counter()
    try:
        results = await asyncio.wait_for(
            run_sweep(
                code, cfg, LR_MULTS,
                n_steps=STEPS,
                timeout=RUN_TIMEOUT,
                log_dir=str(log_dir),
                on_point=on_point,
            ),
            timeout=OUTER_TIMEOUT,
        )
    except asyncio.TimeoutError:
        elapsed = time.perf_counter() - t0
        print(f"[sweep] BACKSTOP TIMEOUT after {elapsed:.0f}s (backstop {OUTER_TIMEOUT}s) — "
              "run_sweep did not return (wedged provisioning or teardown). Partial points (if any) "
              f"are in {result_path}.", flush=True)
        return 2
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"[sweep] INFRA FAILURE after {elapsed:.0f}s — {type(e).__name__}: {e} "
              "(box never trained a point; already torn down by run_sweep).", flush=True)
        traceback.print_exc()
        _write_results(result_path, points, {**meta, "error": f"{type(e).__name__}: {e}"})
        return 3

    # ── Report the curve + a sanity AUC ────────────────────────────────────────
    # Full recovered logs live per-point in runs/<TAG>/point_<i>.log; keep result JSON lean.
    curve = [(m, loss, wall) for (m, loss, wall, _logs) in results]
    print("\n[sweep] curve (lr_mult -> final_val_loss @ wall):", flush=True)
    for m, loss, wall in curve:
        print(f"    {m:>7}x  loss={loss}  wall={wall}s", flush=True)

    # Fold in the known 1× anchor (from the Phase-2 reconfirm) for a sanity AUC if 1× wasn't swept.
    auc_pts = [(m, loss) for (m, loss, _w) in curve]
    if ANCHOR_1X is not None and not any(m == 1.0 for (m, _l) in auc_pts):
        auc_pts.append((1.0, ANCHOR_1X))
        print(f"[sweep] (folded reference 1× anchor loss={ANCHOR_1X} into the sanity AUC)", flush=True)

    auc = None
    try:
        auc = auc_over_log_multiplier(auc_pts, ceil=DIVERGENCE_CEIL)
        print(f"[sweep] sanity AUC over {len(auc_pts)} points "
              f"(clip ceil={DIVERGENCE_CEIL:.4f}): {auc:.4f}", flush=True)
    except ValueError as e:
        print(f"[sweep] AUC not computed ({e}) — need >=2 valid points.", flush=True)

    # Persist the final summary (points + curve + auc) alongside the incremental file.
    _write_results(
        result_path,
        [{"lr_mult": m, "final_val_loss": loss, "wall_time": wall} for (m, loss, wall) in curve],
        {**meta, "anchor_1x": ANCHOR_1X, "sanity_auc": auc, "divergence_ceil": DIVERGENCE_CEIL},
    )

    n_ok = sum(1 for (_m, loss, wall) in curve if loss is not None and wall is not None)
    elapsed = time.perf_counter() - t0
    print(f"\n[sweep] DONE in {elapsed:.0f}s (driver wall) — {n_ok}/{len(curve)} points ok. "
          f"results -> {result_path}   logs -> {log_dir}/point_*.log", flush=True)
    return 0 if n_ok == len(curve) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
