"""Single source of truth for the training container image (PLAN §11 "Image reference & preflight").

Every consumer — the baseline run, the sweep, `verify`, the taskset — imports the image reference
FROM HERE, pinned by immutable content **digest** rather than a mutable tag. Modal caches
`from_registry` by the reference string, so a *reused tag* can serve a stale materialization — this
is exactly what burned us on `sp4096-v1a` (2026-07-01: an overwritten tag still ran without the
freshly-baked numpy/gcc). A digest is content-addressed, so staleness is impossible by construction.
The human tag is retained only as a label mapping the digest back to a build.

Updating the image (rare — only when the DATA or baked DEPS change):
  1. Edit `docker/Dockerfile`, bump the tag in `docker/build_and_push.sh` (v1b → v1c → …), build+push.
  2. `docker/normalize_manifest.py` re-PUTs the manifest by tag for Modal's skopeo/umoci path — this
     CHANGES the digest, so the value to pin is the **post-normalize** digest.
  3. Resolve it (no auth needed for a public repo):
         TOKEN=$(curl -s "https://ghcr.io/token?scope=repository:varunneal/nanogpt-speedrun:pull" \
                 | sed -n 's/.*"token":"\\([^"]*\\)".*/\\1/p')
         curl -sI -H "Authorization: Bearer $TOKEN" \
              -H "Accept: application/vnd.oci.image.manifest.v1+json" \
              https://ghcr.io/v2/varunneal/nanogpt-speedrun/manifests/<tag> \
              | grep -i docker-content-digest
  4. Update `TAG` + `DIGEST` below, then re-run `scripts/preflight.py` ONCE for the new digest before
     any long GPU run trusts it. Nothing else in the codebase changes.
"""

from __future__ import annotations

REGISTRY = "ghcr.io"
REPOSITORY = "varunneal/nanogpt-speedrun"

# Human-readable label for the pinned content. NOT used to reference the image (see DIGEST) — it
# exists only so a person can map the digest back to a build. Bump on every rebuild.
TAG = "sp4096-v1b"

# Immutable content digest of the training image — the POST-normalize manifest (normalize_manifest.py
# re-PUTs by tag and changes the digest, so this MUST be the normalized one). Resolved from GHCR
# (see the module docstring). This digest bakes: torch 2.12.1, all 50 train + 1 val FineWeb sp4096
# shards at /data/sp4096, build-essential (C toolchain for torch.compile/Triton), and numpy.
DIGEST = "sha256:851220ff9e7a229c00a0f8713a27009516078fd32bafdf61b66599a685cdbfd1"

# The canonical, digest-pinned reference every consumer passes to `ModalConfig(image=...)`.
TRAINING_IMAGE = f"{REGISTRY}/{REPOSITORY}@{DIGEST}"

# The mutable-tag reference — for humans / build tooling ONLY. Do NOT pass this to a runtime; it is
# subject to the stale-materialization bug the digest pin exists to prevent.
TRAINING_IMAGE_TAG = f"{REGISTRY}/{REPOSITORY}:{TAG}"

__all__ = ["REGISTRY", "REPOSITORY", "TAG", "DIGEST", "TRAINING_IMAGE", "TRAINING_IMAGE_TAG"]
