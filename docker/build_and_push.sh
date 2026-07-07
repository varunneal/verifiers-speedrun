#!/usr/bin/env bash
#
# Build + push the nanogpt-speedrun training image to GHCR (P0.a).
#
# Usage:
#   ./docker/build_and_push.sh
#   IMAGE=ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1 TORCH_VERSION=2.12.1 ./docker/build_and_push.sh
#
# WHY THE NORMALIZE STEP (after push):
#   On an Apple-Silicon host whose Docker (colima) uses the *containerd image store*,
#   `docker push` emits a MIXED media-type manifest — an OCI manifest whose layers are
#   OCI-typed EXCEPT the tiny final `COPY` layer, which stays Docker-typed
#   (application/vnd.docker.image.rootfs.diff.tar.gzip). Modal provisions from_registry
#   images via skopeo -> umoci, and umoci REJECTS a Docker-typed layer inside an OCI
#   manifest ("layer data is an unsupported mediatype"), so the pushed image is unusable
#   on Modal as-is. normalize_manifest.py relabels the offending layer(s) to the OCI type
#   and re-PUTs the manifest in place — a ~1s, metadata-only, zero-blob-transfer fix that
#   makes the image uniform-OCI (umoci/Modal-safe). It is idempotent and self-verifying.
#
set -euo pipefail

# --- config (override via env) ---
# Canonical tag is sp4096-v1b (the normalized, Modal-safe manifest; see normalize_manifest.py).
# BUMP THE TAG ON EVERY REBUILD (v1b -> v1c -> ...). Do NOT overwrite an existing tag: Modal
# caches its materialized `from_registry` image by the tag STRING, so re-pushing new content to
# the same tag leaves Modal serving the STALE old image (observed 2026-07-01: an overwritten
# sp4096-v1a still ran without the freshly-baked numpy/gcc). A new tag string forces a fresh pull.
IMAGE="${IMAGE:-ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1b}"
TORCH_VERSION="${TORCH_VERSION:-2.12.1}"
# Modal/Prime H100 sandboxes are x86_64, so the image MUST be linux/amd64. On Apple Silicon
# (colima) docker builds arm64 by default, which would fail to run on Modal — force amd64.
# The build cross-compiles under QEMU emulation (pip installs prebuilt amd64 wheels; no native
# compilation), so it works on an arm64 host, just slower.
PLATFORM="${PLATFORM:-linux/amd64}"

# Always build from the repo root (context = repo root), no matter where this is invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ---------------------------------------------------------------------------
# AUTH PRELUDE — run once before the first push (uncomment / run manually):
#
#   # grant the local gh token package-write scope:
#   gh auth refresh -s write:packages
#
#   # log docker into GHCR using the gh token:
#   gh auth token | docker login ghcr.io -u varunneal --password-stdin
#
# There is NO `gh` image-push command: `gh` does the auth, `docker` does the push.
#
# AFTER THE FIRST PUSH, make the package PUBLIC so Modal/Prime pull anonymously (no creds,
# no rate limits):
#   GitHub -> profile -> Packages -> nanogpt-speedrun -> Package settings
#     -> Danger Zone -> Change visibility -> Public
# ---------------------------------------------------------------------------

# Stage docker/.dockerignore at the context root so it is actually honored by the build.
# (`docker build -f docker/Dockerfile .` reads the ignore file from the context root, i.e.
# repo root, NOT from docker/.) Without this the daemon would tar ~19GB of .cache/.venv/.git.
# Only stage it if there is no existing root .dockerignore; restore on exit either way.
STAGED_DOCKERIGNORE=""
if [[ ! -e "${REPO_ROOT}/.dockerignore" ]]; then
  cp "${SCRIPT_DIR}/.dockerignore" "${REPO_ROOT}/.dockerignore"
  STAGED_DOCKERIGNORE="${REPO_ROOT}/.dockerignore"
fi
cleanup() {
  [[ -n "${STAGED_DOCKERIGNORE}" ]] && rm -f "${STAGED_DOCKERIGNORE}"
}
trap cleanup EXIT

echo ">>> Building ${IMAGE}  (torch==${TORCH_VERSION}, platform=${PLATFORM})"
docker build --platform "${PLATFORM}" --build-arg TORCH_VERSION="${TORCH_VERSION}" -t "${IMAGE}" -f docker/Dockerfile .

echo ">>> Pushing ${IMAGE}"
docker push "${IMAGE}"

# Normalize the just-pushed manifest to uniform-OCI in place (see header comment for WHY).
# Metadata-only relabel of any Docker-typed layer -> OCI, so umoci/Modal can unpack it.
# Idempotent + self-verifying; exits non-zero if a Docker-typed layer remains.
echo ">>> Normalizing ${IMAGE} to uniform-OCI (umoci/Modal-safe)"
python3 "${SCRIPT_DIR}/normalize_manifest.py" "${IMAGE}"

echo ">>> Done. ${IMAGE} pushed and normalized to uniform-OCI for Modal."
echo ">>> If this was the first push, make the GHCR package PUBLIC (see AUTH PRELUDE above)."
echo ">>> Verify locally:  docker run --rm ${IMAGE} python /app/verify_image.py"
