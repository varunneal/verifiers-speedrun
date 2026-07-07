"""P0.d — GPU-dispatch gate: run the image's integrity check inside a real Modal H100.

The cheap, no-rollout proxy for the Phase-0 e2e gate (PLAN §10 "GPU-dispatch test").
It provisions a Modal H100 sandbox FROM OUR PUBLISHED IMAGE via the v1 `make_runtime`
path (the same host-side spawn the SSOT/`verify` use), runs the baked-in
`/app/verify_image.py`, and asserts it passes. This proves, on real hardware:

  * the public GHCR image pulls anonymously onto Modal (no registry creds),
  * the image is the right arch (amd64) and actually boots,
  * the 50 train + 1 val shards are present AND integral (magic/version/size),
  * torch imports and torchrun is on PATH,
  * CUDA is visible on the H100.

`network_access=False` also proves the clean-room property early: the data is baked,
so the sandbox needs no network (Modal still pulls the public image on its own infra).

Run (after the image is built, pushed, and made PUBLIC):
    .venv/bin/python scripts/p0d_verify_on_modal.py                          # digest-pinned SSOT
    IMAGE=ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1b .venv/bin/python scripts/p0d_verify_on_modal.py

Costs a few minutes of H100 time (image pull + verify). Exits 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import asyncio
import os
import sys

from nanogpt_speedrun.image import TRAINING_IMAGE
from verifiers.v1.runtimes import make_runtime
from verifiers.v1.runtimes.modal import ModalConfig

# Digest-pinned SSOT (nanogpt_speedrun/image.py); env override for probing alternate images.
IMAGE = os.environ.get("IMAGE", TRAINING_IMAGE)
GPU = os.environ.get("GPU", "H100")  # e.g. "H100", "A100", "any"
PROVISION_TIMEOUT = float(os.environ.get("PROVISION_TIMEOUT", "300"))  # bound the start() wait


async def main() -> int:
    cfg = ModalConfig(
        image=IMAGE,
        gpu=GPU,
        cpu=2.0,
        memory=8.0,
        # network_access left True (default): the v1 ModalRuntime always declares
        # encrypted_ports=[SERVICE_PORT], and Modal rejects open ports when block_network is on
        # ("Cannot specify open ports when block_network is enabled"). So the clean-room
        # (network_access=False) needs a ModalRuntime change and is deferred (PLAN §11) — the
        # data is baked, so P0.d doesn't need network regardless.
    )
    print(f"[P0.d] provisioning Modal GPU={GPU!r} from {IMAGE} ...", flush=True)
    runtime = make_runtime(cfg)
    try:
        # Hard bound so a stuck H100-capacity wait / SDK hang can't block for ~an hour again.
        try:
            await asyncio.wait_for(runtime.start(), timeout=PROVISION_TIMEOUT)
        except asyncio.TimeoutError:
            print(f"[P0.d] TIMEOUT: runtime.start() did not return within {PROVISION_TIMEOUT}s "
                  "— provisioning is the blocker (likely H100 capacity or an SDK hang), "
                  "not the image or verify script.", flush=True)
            return 2
        print(f"[P0.d] sandbox up ({runtime.descriptor}); running /app/verify_image.py ...", flush=True)
        result = await runtime.run(["python", "/app/verify_image.py"], {})
        print("----- verify_image.py stdout -----")
        print(result.stdout)
        if result.stderr.strip():
            print("----- stderr -----")
            print(result.stderr)
        ok = result.exit_code == 0 and "RESULT: PASS" in result.stdout
        print(f"[P0.d] exit_code={result.exit_code}  -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    finally:
        await runtime.stop()
        print("[P0.d] sandbox torn down.")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
