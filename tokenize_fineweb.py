"""Tokenize FineWeb into binary shards for the nanogpt-speedrun benchmark.

Downloads the SentencePiece tokenizer from HF, streams FineWeb text, and writes
shards in the same binary format the training script expects:
  - 256 × int32 header (magic=20240520, version=1, num_tokens, rest=0)
  - num_tokens × uint16 token ids

Usage:
    # Tokenize 5B tokens (50 train shards × 100M tokens + 1 val shard)
    uv run python tokenize_fineweb.py --output-dir ./data/sp4096 --vocab-size 4096

    # Verify existing shards match (re-tokenize first shard and compare)
    uv run python tokenize_fineweb.py --output-dir ./data/sp4096 --vocab-size 4096 --verify-only

    # Smaller test run
    uv run python tokenize_fineweb.py --output-dir ./data/sp4096 --vocab-size 4096 --num-train-shards 2
"""

import argparse
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = 20240520
VERSION = 1
HEADER_INTS = 256
TOKENS_PER_SHARD = 100_000_000  # 100M tokens per shard
VAL_TOKENS = 50_000_000  # 50M tokens for validation


def write_shard(path: Path, tokens: np.ndarray):
    """Write a binary shard: 256×int32 header + uint16 token data."""
    num_tokens = len(tokens)
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0] = MAGIC
    header[1] = VERSION
    header[2] = num_tokens
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    return num_tokens


def read_shard(path: Path) -> np.ndarray:
    """Read a binary shard, return token array."""
    with open(path, "rb") as f:
        header_bytes = f.read(HEADER_INTS * 4)
        header = np.frombuffer(header_bytes, dtype=np.int32)
        assert header[0] == MAGIC, f"Bad magic: {header[0]}"
        assert header[1] == VERSION, f"Bad version: {header[1]}"
        num_tokens = int(header[2])
        token_bytes = f.read(num_tokens * 2)
        tokens = np.frombuffer(token_bytes, dtype=np.uint16)
    return tokens


def load_tokenizer(vocab_size: int, cache_dir: Path):
    """Download and load the SentencePiece tokenizer from HF."""
    import sentencepiece as spm
    from huggingface_hub import hf_hub_download

    model_file = f"fineweb_{vocab_size}_bpe.model"
    local_path = hf_hub_download(
        repo_id="varunneal/fineweb-tokenized",
        repo_type="dataset",
        filename=f"tokenizers/{model_file}",
        local_dir=cache_dir,
    )
    sp = spm.SentencePieceProcessor()
    sp.Load(str(local_path))
    assert sp.GetPieceSize() == vocab_size, (
        f"Tokenizer vocab size mismatch: expected {vocab_size}, got {sp.GetPieceSize()}"
    )
    return sp


def stream_fineweb_texts(split: str = "train", skip: int = 0):
    """Stream text documents from FineWeb."""
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb",
        name="sample-10BT",
        split=split,
        streaming=True,
    )
    for i, row in enumerate(ds):
        if i < skip:
            continue
        yield row["text"]


def tokenize_to_shards(
    sp,
    output_dir: Path,
    prefix: str,
    num_shards: int,
    tokens_per_shard: int,
    text_iter,
):
    """Tokenize streaming text into fixed-size binary shards."""
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_idx = 0
    token_buf = []
    buf_len = 0
    total_tokens = 0
    total_docs = 0
    t0 = time.time()

    for text in text_iter:
        ids = sp.Encode(text)
        token_buf.extend(ids)
        buf_len += len(ids)
        total_docs += 1

        while buf_len >= tokens_per_shard and shard_idx < num_shards:
            shard_tokens = np.array(token_buf[:tokens_per_shard], dtype=np.uint16)
            token_buf = token_buf[tokens_per_shard:]
            buf_len = len(token_buf)

            shard_name = f"{prefix}_{shard_idx:06d}.bin"
            shard_path = output_dir / shard_name
            write_shard(shard_path, shard_tokens)
            total_tokens += tokens_per_shard
            shard_idx += 1

            elapsed = time.time() - t0
            rate = total_tokens / elapsed / 1e6
            print(
                f"  Wrote {shard_name} | "
                f"{shard_idx}/{num_shards} shards | "
                f"{total_tokens/1e9:.2f}B tokens | "
                f"{rate:.1f}M tok/s | "
                f"{total_docs:,} docs"
            )

        if shard_idx >= num_shards:
            break

    # Handle last partial shard if we ran out of text
    if shard_idx < num_shards and buf_len > 0:
        shard_tokens = np.array(token_buf[:tokens_per_shard], dtype=np.uint16)
        shard_name = f"{prefix}_{shard_idx:06d}.bin"
        shard_path = output_dir / shard_name
        n = write_shard(shard_path, shard_tokens)
        total_tokens += n
        shard_idx += 1
        print(
            f"  Wrote {shard_name} (partial: {n:,} tokens) | "
            f"{shard_idx}/{num_shards} shards"
        )

    elapsed = time.time() - t0
    print(
        f"\nDone: {shard_idx} shards, {total_tokens/1e9:.2f}B tokens, "
        f"{total_docs:,} docs, {elapsed:.0f}s"
    )
    return shard_idx, total_tokens


def verify_shard(sp, shard_path: Path, text_iter, tokens_to_check: int = 10_000):
    """Re-tokenize the first N tokens worth of text and compare to an existing shard."""
    existing = read_shard(shard_path)
    print(f"Verifying {shard_path.name}: {len(existing):,} tokens in shard")

    # Tokenize fresh
    fresh_tokens = []
    for text in text_iter:
        ids = sp.Encode(text)
        fresh_tokens.extend(ids)
        if len(fresh_tokens) >= tokens_to_check:
            break

    fresh = np.array(fresh_tokens[:tokens_to_check], dtype=np.uint16)
    existing_prefix = existing[:tokens_to_check]

    if np.array_equal(fresh, existing_prefix):
        print(f"  MATCH: first {tokens_to_check:,} tokens are identical")
        return True
    else:
        mismatches = np.where(fresh != existing_prefix)[0]
        first_mismatch = mismatches[0]
        print(
            f"  MISMATCH at token {first_mismatch}: "
            f"fresh={fresh[first_mismatch]}, existing={existing_prefix[first_mismatch]}"
        )
        print(f"  Total mismatches in first {tokens_to_check:,}: {len(mismatches)}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Tokenize FineWeb into binary shards")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096, choices=[4096, 8192])
    parser.add_argument("--num-train-shards", type=int, default=50)
    parser.add_argument("--tokens-per-shard", type=int, default=TOKENS_PER_SHARD)
    parser.add_argument("--val-tokens", type=int, default=VAL_TOKENS)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify existing shards match fresh tokenization")
    parser.add_argument("--skip-val", action="store_true")
    args = parser.parse_args()

    print(f"Loading tokenizer (vocab_size={args.vocab_size})...")
    sp = load_tokenizer(args.vocab_size, args.cache_dir)
    print(f"  Loaded: {sp.GetPieceSize()} pieces")

    if args.verify_only:
        shard_path = args.output_dir / "fineweb_train_000000.bin"
        if not shard_path.exists():
            print(f"ERROR: {shard_path} not found")
            return
        text_iter = stream_fineweb_texts("train", skip=0)
        verify_shard(sp, shard_path, text_iter)
        return

    total_train_tokens = args.num_train_shards * args.tokens_per_shard
    print(
        f"\nTokenizing FineWeb → {args.output_dir}")
    print(
        f"  Train: {args.num_train_shards} shards × {args.tokens_per_shard/1e6:.0f}M = "
        f"{total_train_tokens/1e9:.1f}B tokens"
    )
    if not args.skip_val:
        print(f"  Val: 1 shard × {args.val_tokens/1e6:.0f}M tokens")

    # Tokenize training data
    print("\n--- Training shards ---")
    text_iter = stream_fineweb_texts("train")
    train_shards, train_tokens = tokenize_to_shards(
        sp, args.output_dir, "fineweb_train", args.num_train_shards,
        args.tokens_per_shard, text_iter,
    )

    # Tokenize validation data (use a different slice — skip past training docs)
    if not args.skip_val:
        print("\n--- Validation shard ---")
        # Use the end of the stream for validation to avoid overlap
        val_text_iter = stream_fineweb_texts("train", skip=5_000_000)
        val_shards, val_tokens = tokenize_to_shards(
            sp, args.output_dir, "fineweb_val", 1,
            args.val_tokens, val_text_iter,
        )

    print(f"\n{'='*60}")
    print(f"Total: {train_tokens/1e9:.2f}B train + ", end="")
    if not args.skip_val:
        print(f"{val_tokens/1e6:.0f}M val")
    else:
        print("(val skipped)")


if __name__ == "__main__":
    main()
