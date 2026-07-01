#!/usr/bin/env python3
"""Integrity gate for the nanogpt-speedrun training image.

Runs INSIDE the image (stdlib + torch only). It is the P0.a gate: a truncated /
partial bake passes a naive `ls` but fails the per-shard size check here.

Checks:
  1. Exactly 50 train shards + 1 val shard at /data/sp4096/.
  2. For EVERY shard: the 256xint32 header magic (20240520) + version (1), and that the
     on-disk file size == 256*4 + 2*num_tokens (uint16 tokens) — the truncation check.
     This replicates baseline.load_data_shard's integrity read.
  3. `import torch` works and reports a version.
  4. torchrun is available (on PATH via shutil.which + importable torch.distributed.run).

Exit code: 0 if everything passes, 1 on any failure.

Run:  python /app/verify_image.py
"""

import glob
import os
import shutil
import struct
import sys

DATA_DIR = "/data/sp4096"
MAGIC = 20240520        # header[0] — magic number (baseline.load_data_shard)
VERSION = 1             # header[1] — format version
HEADER_INTS = 256       # header is 256 x int32
HEADER_BYTES = HEADER_INTS * 4  # = 1024 bytes
BYTES_PER_TOKEN = 2     # tokens are uint16
EXPECT_TRAIN = 50
EXPECT_VAL = 1

failures: list[str] = []


def _fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL  {msg}")


def _pass(msg: str) -> None:
    print(f"  PASS  {msg}")


def read_header(path: str):
    """Read the 256xint32 header, matching baseline.load_data_shard.

    Returns (magic, version, num_tokens) or None if the file is smaller than the header
    (i.e. truncated below 1024 bytes).
    """
    with open(path, "rb") as f:
        raw = f.read(HEADER_BYTES)
    if len(raw) < HEADER_BYTES:
        return None
    # 256 little-endian int32s. baseline uses torch.from_file(..., dtype=int32) which reads
    # native endianness; the shards are produced on x86 (little-endian), so '<' matches.
    header = struct.unpack("<256i", raw)
    return header[0], header[1], header[2]


def check_shard(path: str) -> bool:
    """Full integrity check of a single shard. Returns True iff it passes."""
    name = os.path.basename(path)
    hdr = read_header(path)
    if hdr is None:
        _fail(f"{name}: file smaller than the 1024-byte header (truncated bake)")
        return False

    magic, version, num_tokens = hdr
    ok = True
    if magic != MAGIC:
        _fail(f"{name}: magic {magic} != {MAGIC}")
        ok = False
    if version != VERSION:
        _fail(f"{name}: version {version} != {VERSION}")
        ok = False

    expected_size = HEADER_BYTES + BYTES_PER_TOKEN * num_tokens
    actual_size = os.path.getsize(path)
    if actual_size != expected_size:
        _fail(
            f"{name}: on-disk size {actual_size} != expected {expected_size} "
            f"(1024 + 2*{num_tokens}) — truncated / partial bake"
        )
        ok = False

    if ok:
        _pass(f"{name}: tokens={num_tokens} size={actual_size}")
    return ok


def check_shards() -> None:
    print(f"[1] Shard inventory + integrity  ({DATA_DIR})")
    if not os.path.isdir(DATA_DIR):
        _fail(f"{DATA_DIR} does not exist — data not baked into the image")
        return

    train = sorted(glob.glob(os.path.join(DATA_DIR, "fineweb_train_*.bin")))
    val = sorted(glob.glob(os.path.join(DATA_DIR, "fineweb_val_*.bin")))

    if len(train) == EXPECT_TRAIN:
        _pass(f"found {len(train)} train shards (expected {EXPECT_TRAIN})")
    else:
        _fail(f"found {len(train)} train shards, expected {EXPECT_TRAIN}")
    if len(val) == EXPECT_VAL:
        _pass(f"found {len(val)} val shard (expected {EXPECT_VAL})")
    else:
        _fail(f"found {len(val)} val shards, expected {EXPECT_VAL}")

    for path in train + val:
        check_shard(path)


def check_torch() -> None:
    print("[2] torch")
    try:
        import torch  # noqa: PLC0415
        print(f"  torch.__version__ = {torch.__version__}")
        # Informational only: local `docker run` has no GPU; the definitive CUDA check is
        # running this script inside a Modal/Prime H100 sandbox (P0.d).
        print(f"  torch.cuda.is_available() = {torch.cuda.is_available()} (info only)")
        _pass("import torch")
    except Exception as e:  # noqa: BLE001
        _fail(f"import torch raised: {e!r}")


def check_torchrun() -> None:
    print("[3] torchrun")
    path = shutil.which("torchrun")
    if path:
        _pass(f"torchrun on PATH at {path}")
    else:
        _fail("torchrun not found on PATH (shutil.which)")
    try:
        import torch.distributed.run  # noqa: F401,PLC0415
        _pass("import torch.distributed.run")
    except Exception as e:  # noqa: BLE001
        _fail(f"import torch.distributed.run raised: {e!r}")


def main() -> int:
    print("=== nanogpt-speedrun image integrity gate ===")
    check_shards()
    check_torch()
    check_torchrun()

    print("=============================================")
    if failures:
        print(f"RESULT: FAIL ({len(failures)} problem(s))")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: PASS (all checks green)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
