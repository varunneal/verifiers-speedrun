"""In-image preflight checks — run INSIDE the training image to prove it is trustworthy.

This is the per-digest preflight body (PLAN §11 "Image reference & preflight"): it verifies the
materialized image has everything a real training run needs, BEFORE a long GPU run trusts it. It is
shipped into the box and run by `scripts/preflight.py` (host driver), so it must be self-contained —
stdlib + torch + numpy ONLY (all baked; no `nanogpt_speedrun` package on the box).

Checks (exit 0 iff all pass, else 1):
  1. torch imports (+ its compiled-in CUDA version).
  2. numpy imports — the dep whose absence silently degraded the stale sp4096-v1a.
  3. **torch.compile builds a CPU kernel end-to-end** — the load-bearing check. Inductor's CPU
     backend codegens C++ and invokes the system compiler (build-essential's g++); a missing
     toolchain raises `InductorError: Failed to find C compiler` — the exact crash that killed
     probe200 (2026-07-01). Runs on CPU on purpose, so the preflight needs NO scarce H100.
  4. Data shards present + integral at /data/sp4096 — 50 train + 1 val, header magic/version.

Standalone use (inside any candidate image):  python preflight_check.py
"""

from __future__ import annotations

import glob
import struct
import sys
from pathlib import Path

DATA_DIR = "/data/sp4096"
MAGIC = 20240520
VERSION = 1
N_TRAIN_EXPECTED = 50
N_VAL_EXPECTED = 1


def check_torch() -> tuple[bool, str]:
    try:
        import torch
    except Exception as e:  # pragma: no cover - environment probe
        return False, f"import torch failed: {type(e).__name__}: {e}"
    return True, f"torch {torch.__version__} (built for CUDA {torch.version.cuda})"


def check_numpy() -> tuple[bool, str]:
    try:
        import numpy as np
    except Exception as e:  # pragma: no cover - environment probe
        return False, f"import numpy failed: {type(e).__name__}: {e}"
    return True, f"numpy {np.__version__}"


def check_torch_compile() -> tuple[bool, str]:
    """Compile + run a CPU kernel — exercises the baked C toolchain (the compiler bug's home)."""
    try:
        import torch

        @torch.compile
        def fused(x):
            # A pointwise+reduction fusion forces inductor to codegen and compile a C++ kernel
            # (rather than short-circuit to eager), so a missing compiler surfaces here.
            return (x * 2.0 + 1.0).relu().square().sum()

        x = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
        got = fused(x).item()
        want = ((x * 2.0 + 1.0).relu().square().sum()).item()
        if abs(got - want) > 1e-3 * max(1.0, abs(want)):
            return False, f"compiled kernel wrong: got {got} want {want}"
    except Exception as e:  # the "Failed to find C compiler" path lands here
        return False, f"torch.compile failed: {type(e).__name__}: {str(e)[:300]}"
    return True, "torch.compile built + ran a CPU kernel (C toolchain OK)"


def _shard_header_ok(path: Path) -> tuple[bool, str]:
    try:
        with path.open("rb") as f:
            head = f.read(256 * 4)
        if len(head) < 12:
            return False, f"{path.name}: header too short"
        magic, version, ntok = struct.unpack("<iii", head[:12])
        if magic != MAGIC:
            return False, f"{path.name}: magic {magic} != {MAGIC}"
        if version != VERSION:
            return False, f"{path.name}: version {version} != {VERSION}"
        expected = 256 * 4 + 2 * ntok
        actual = path.stat().st_size
        if actual != expected:
            return False, f"{path.name}: size {actual} != {expected} (truncated?)"
    except Exception as e:  # pragma: no cover - environment probe
        return False, f"{path.name}: {type(e).__name__}: {e}"
    return True, f"{path.name}: ok ({ntok} tokens)"


def check_data() -> tuple[bool, str]:
    train = sorted(glob.glob(f"{DATA_DIR}/fineweb_train_*.bin"))
    val = sorted(glob.glob(f"{DATA_DIR}/fineweb_val_*.bin"))
    if len(train) != N_TRAIN_EXPECTED or len(val) != N_VAL_EXPECTED:
        return False, f"found {len(train)} train + {len(val)} val (want {N_TRAIN_EXPECTED}+{N_VAL_EXPECTED}) in {DATA_DIR}"
    # Header-check the first train shard and the val shard (full per-shard scan lives in verify_image.py).
    for p in (Path(train[0]), Path(val[0])):
        ok, detail = _shard_header_ok(p)
        if not ok:
            return False, detail
    return True, f"{len(train)} train + {len(val)} val shards present + headers valid"


CHECKS = [
    ("torch import", check_torch),
    ("numpy import", check_numpy),
    ("torch.compile (C toolchain)", check_torch_compile),
    ("data shards", check_data),
]


def main() -> int:
    print("=== preflight_check ===", flush=True)
    all_ok = True
    for name, fn in CHECKS:
        ok, detail = fn()
        all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    print(f"=== preflight {'PASS' if all_ok else 'FAIL'} ===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
