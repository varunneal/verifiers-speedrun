# nanogpt-speedrun training image (P0.a)

Builds and publishes the **training image** the v1 Modal/Prime runtimes pull by name.
The v1 runtimes take only an image **name** (`ModalConfig.image` →
`modal.Image.from_registry(...)`) — there is **no Modal Volume** and **no programmatic
`.run_commands()` build** — so the tokenized data and every training dependency must be
**baked into a published registry image**.

- **Image:** `ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1`
- **Registry:** GHCR, **public** (free storage/bandwidth, no anonymous pull rate limits).
- **Contents:** `torch==2.12.1` (runtime dep — torch only, on purpose) + all **50 train
  shards + 1 val shard** of tokenized FineWeb (sp4096) baked at `/data/sp4096/`.
- **Why torch-only:** `baseline.py`'s only third-party import is `torch`; Phase-1's
  `frozen_runner` is stdlib + torch too. Keeping the image torch-only means code/prompt
  changes never force a rebuild — you rebuild **only when the data changes** (sp4096 ↔
  sp8192, shard count, val set).

## Files

| File | Role |
| --- | --- |
| `Dockerfile` | Multi-stage: stage 1 downloads shards via `huggingface_hub`; stage 2 = `python:3.12-slim` + `torch` + the baked `/data`. huggingface_hub stays out of the final image. |
| `verify_image.py` | Integrity gate (stdlib + torch only). Runs **inside** the image. |
| `build_and_push.sh` | Builds with `TORCH_VERSION` build-arg and pushes to `IMAGE`. |
| `.dockerignore` | Keeps the build context small (staged at the repo root by the script). |

## Prerequisites

- Docker daemon running (BuildKit; the default in modern Docker).
- `gh` authenticated with **`write:packages`** scope.
- Network on the build machine (stage 1 downloads ~10GB from HuggingFace at build time).

## End-to-end flow

All commands run from the **repo root** (`build_and_push.sh` `cd`s there itself).

### 1. Auth (once)

```bash
gh auth refresh -s write:packages
gh auth token | docker login ghcr.io -u varunneal --password-stdin
```

There is no `gh` image-push command: `gh` provides the token, `docker` does the push.

### 2. Build + push

```bash
./docker/build_and_push.sh
# or override:
IMAGE=ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1 TORCH_VERSION=2.12.1 ./docker/build_and_push.sh
```

Under the hood:

```bash
docker build --build-arg TORCH_VERSION=2.12.1 \
  -t ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1 -f docker/Dockerfile .
docker push ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1
```

> The script temporarily stages `docker/.dockerignore` at the repo root for the build,
> because `docker build -f docker/Dockerfile .` reads the ignore file from the **context
> root** (repo root), not from `docker/`. Without it the daemon would tar ~19GB of
> `.cache`/`.venv`/`.git` into the context. It is removed again on exit.

### 3. Make the package public (once, after the first push)

GitHub → your profile → **Packages** → `nanogpt-speedrun` → **Package settings** →
**Danger Zone** → **Change visibility** → **Public**.

Public = Modal/Prime pull anonymously (no registry creds in the runtime) with no rate limits.

### 4. Verify

**Local (no GPU)** — inventory + shard integrity + torch + torchrun:

```bash
docker run --rm ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1 python /app/verify_image.py
```

Expect `RESULT: PASS`. Local runs report `torch.cuda.is_available() = False` (no GPU on
the laptop) — that line is informational only.

**Definitive check (P0.d):** run `verify_image.py` **inside a Modal H100 sandbox** via the
SSOT `run_training_job` — that confirms the image also pulls anonymously and that torch sees
CUDA on real hardware. The local `docker run` only proves data + torch + torchrun are baked
in correctly.

## What `verify_image.py` checks (the gate)

1. **Inventory:** exactly **50** `fineweb_train_*.bin` + **1** `fineweb_val_*.bin` under
   `/data/sp4096/`.
2. **Per-shard integrity (every shard):** reads the 256×int32 header and asserts
   `header[0] == 20240520` (magic) and `header[1] == 1` (version), then asserts the on-disk
   file size equals `256*4 + 2*num_tokens` bytes (`num_tokens = header[2]`, tokens are
   uint16). This replicates `baseline.load_data_shard` and **catches a truncated / partial
   bake that would pass a naive `ls`.**
3. **torch:** `import torch` succeeds and prints its version.
4. **torchrun:** present on `PATH` (`shutil.which`) **and** `import torch.distributed.run`
   succeeds.

Prints a per-check PASS/FAIL log and a final `RESULT: PASS|FAIL`; exits non-zero on any
failure.

## Rebuild policy

Rebuild + repush **only when the data changes** (tokenizer variant, shard count, val set).
On rebuild, re-pin torch to the latest stable (`2.12.1` today) per the roadmap policy.

## Alternative data path (no build-time network)

The Dockerfile documents a `COPY`-from-local alternative using the already-downloaded shards
at `.cache/download_shards/datasets/datasets/fineweb10B_sp4096/*.bin`. It sends ~10GB of
build context to the daemon (vs ~none for `snapshot_download`) and requires un-excluding
`.cache` in `.dockerignore`. Prefer `snapshot_download`.
