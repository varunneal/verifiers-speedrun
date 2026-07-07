# syntax=docker/dockerfile:1
#
# nanogpt-speedrun training image  (P0.a)
# =======================================
# Bakes the tokenized FineWeb (sp4096: 50 train shards + 1 val shard) AND torch into a
# published OCI image. The v1 Modal/Prime runtimes pull an image BY NAME
# (ModalConfig.image -> modal.Image.from_registry("ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1")):
# there is no Modal Volume and no programmatic .run_commands() build, so both the data and
# every training dependency must live inside the image.
#
# SINGLE-STAGE (deliberate): an earlier multi-stage build (download in a `data` stage, then
# `COPY --from=data /data /data`) overflowed the local builder's disk — the COPY duplicates the
# ~10GB data layer (source layer + the compressed diff written to the content store), needing
# ~40GB+ transient. Downloading straight into the final image removes that duplication (~33GB
# peak). Cost: `huggingface_hub` remains in the image (~100MB) — harmless.
#
# BAKED DEPS (P1.e decision): torch + numpy + a C compiler (build-essential).
# torch.compile/Triton need a C compiler the slim base lacks (previously bridged per-run via
# `run_training_job(setup_cmd=...)` apt-get, outside the timer), and agents commonly reach for
# numpy in their scripts. Baking these removes the per-run apt latency and stops numpy-using
# scripts from crashing. NOTE: we do NOT apt-install python3-dev — the interpreter here is the
# from-source /usr/local/bin/python3.12 whose headers (/usr/local/include/python3.12/Python.h)
# already ship in the base image; distro python3-dev would pull a *different* python3.13 whose
# postinst SIGSEGVs under QEMU amd64-on-arm64 cross-build anyway. build-essential's gcc + those
# headers are what inductor uses. Rebuild when the DATA changes (sp4096↔sp8192, shard count,
# val set) OR when these baked DEPS change.
#
# Result: data at /data/sp4096/fineweb_train_*.bin (50) + /data/sp4096/fineweb_val_*.bin (1),
# exactly where baseline.py / frozen_runner.py glob.

FROM python:3.12-slim

ARG TORCH_VERSION=2.12.1
# The default PyPI torch wheel bundles the CUDA userspace libs, so this slim base runs on an
# H100 Modal/Prime sandbox (the sandbox provides the NVIDIA driver) with no extra system libs.
# torch first (own layer) so it stays cached when only the data below changes.
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}"

WORKDIR /app

# Download all 50 train shards + 1 val shard from the public HF dataset directly into this image.
# Same snapshot_download the (soon-to-be-deleted) modal_app.py used — lands files at /data/sp4096/*.bin.
# Build machine needs network; dataset is public so no HF auth required. This ~10GB layer is the
# big one and comes last-but-one so editing verify_image.py below doesn't rebuild it.
RUN pip install --no-cache-dir "huggingface_hub" && \
    python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='varunneal/fineweb-tokenized', repo_type='dataset', \
allow_patterns='sp4096/*', local_dir='/data')"

# Baked C compiler + numpy (see BAKED DEPS note in the header). Placed AFTER the ~10GB data layer
# so editing/adding these never invalidates that expensive layer's cache. build-essential gives
# torch.compile/Triton a C compiler (base image already ships the python3.12 headers); numpy is a
# common agent-script dependency. We deliberately do NOT install python3-dev (see header note).
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy

# Integrity gate (tiny final layer). Run inside the image with:  python /app/verify_image.py
COPY docker/verify_image.py /app/verify_image.py

# No ENTRYPOINT / CMD — the Modal/Prime runtime clears them and drives torchrun itself.
#
# ALTERNATIVE (no build-time network): COPY the already-local shards instead of downloading.
# The tokenized shards live locally at (relative to the repo root = build context):
#     .cache/download_shards/datasets/datasets/fineweb10B_sp4096/*.bin   (50 train + 1 val)
# Then edit docker/.dockerignore to NOT exclude .cache, and replace the snapshot_download RUN with:
#     RUN mkdir -p /data/sp4096
#     COPY .cache/download_shards/datasets/datasets/fineweb10B_sp4096/*.bin /data/sp4096/
# Trade-off: tars ~10GB of shards into the build context. Prefer snapshot_download.
