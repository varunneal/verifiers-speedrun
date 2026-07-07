"""Preflight the training image on Modal — the per-digest trust gate (PLAN §11).

Provisions a Modal box FROM THE DIGEST-PINNED SSOT image (`nanogpt_speedrun.image.TRAINING_IMAGE`),
ships `scripts/preflight_check.py` into it, runs it, and asserts every check passes. Run this ONCE
per digest before any long GPU run trusts the image — it is the standing answer to "does this exact
materialized image actually have a working baked C toolchain + numpy + data?", the thing that was
never verified for sp4096-v1b (every prior v1b GPU attempt died at H100 scheduling, not at a check).

**Runs on a CPU box by default** (`GPU` unset): the load-bearing check — torch.compile building a
C++ kernel — exercises the baked compiler on CPU, so the preflight needs no scarce H100 and
schedules instantly. Set `GPU=H100` to additionally materialize on GPU hardware (e.g. to confirm
the digest ref resolves on a GPU sandbox too), at the cost of the capacity queue.

Env knobs:
  IMAGE   registry image (default: the digest-pinned SSOT; override to preflight a candidate)
  GPU     GPU spec, e.g. "H100" (default: unset → CPU box)
  PROVISION_TIMEOUT   seconds to bound runtime.start() (default 300)

Run:
    .venv/bin/python scripts/preflight.py

Exit codes: 0 = PASS (image trustworthy for this digest); 1 = a check FAILED (do NOT trust the
image); 2 = provisioning timed out (infra, not the image); 3 = infra/SDK error before the check ran.
"""

from __future__ import annotations

import asyncio
import os
import sys
import traceback
from pathlib import Path

from nanogpt_speedrun.image import DIGEST, TRAINING_IMAGE
from verifiers.v1.runtimes import make_runtime
from verifiers.v1.runtimes.modal import ModalConfig

IMAGE = os.environ.get("IMAGE", TRAINING_IMAGE)
GPU = os.environ.get("GPU") or None  # unset → CPU box (default); "H100" to also test GPU materialization
PROVISION_TIMEOUT = float(os.environ.get("PROVISION_TIMEOUT", "300"))

CHECK_SRC = Path(__file__).with_name("preflight_check.py").read_text()


async def main() -> int:
    cfg = ModalConfig(image=IMAGE, gpu=GPU, cpu=2.0, memory=8.0)
    where = f"GPU={GPU!r}" if GPU else "CPU box"
    print(f"[preflight] image digest {DIGEST}", flush=True)
    print(f"[preflight] provisioning Modal ({where}) from {IMAGE} ...", flush=True)
    runtime = make_runtime(cfg)
    try:
        try:
            await asyncio.wait_for(runtime.start(), timeout=PROVISION_TIMEOUT)
        except asyncio.TimeoutError:
            print(f"[preflight] TIMEOUT: runtime.start() did not return within {PROVISION_TIMEOUT}s "
                  "— provisioning is the blocker (capacity / SDK hang), not the image.", flush=True)
            return 2
        print(f"[preflight] sandbox up ({runtime.descriptor}); running preflight_check.py ...", flush=True)
        await runtime.write("preflight_check.py", CHECK_SRC.encode())
        result = await runtime.run(["python", "preflight_check.py"], {"PYTHONUNBUFFERED": "1"})
        print("----- preflight_check.py stdout -----")
        print(result.stdout)
        if result.stderr.strip():
            print("----- stderr -----")
            print(result.stderr)
        ok = result.exit_code == 0 and "=== preflight PASS ===" in result.stdout
        print(f"[preflight] exit_code={result.exit_code}  -> {'PASS' if ok else 'FAIL'}")
        if ok:
            print(f"[preflight] digest {DIGEST} is trustworthy for training runs.")
        return 0 if ok else 1
    except Exception as e:
        print(f"[preflight] INFRA FAILURE — {type(e).__name__}: {e} (no check result).", flush=True)
        traceback.print_exc()
        return 3
    finally:
        await runtime.stop()
        print("[preflight] sandbox torn down.")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
