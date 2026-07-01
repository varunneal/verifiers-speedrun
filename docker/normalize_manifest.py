#!/usr/bin/env python3
"""Normalize a pushed GHCR image manifest to be uniform-OCI (umoci/Modal-safe).

WHY THIS EXISTS
---------------
Building on an Apple-Silicon host whose Docker (colima) uses the *containerd image
store* and pushing with `docker push` emits a MIXED media-type manifest: an OCI
manifest (application/vnd.oci.image.manifest.v1+json) whose layers are OCI-typed
EXCEPT the small final `COPY` layer, which stays Docker-typed
(application/vnd.docker.image.rootfs.diff.tar.gzip). Modal provisions
`from_registry` images via `skopeo copy` -> `umoci raw unpack`, and umoci REJECTS a
Docker-typed layer inside an OCI manifest ("layer data is an unsupported
mediatype"). The pushed image is therefore unusable on Modal as-is.

THE FIX (metadata-only, no rebuild, ~1s, zero blob transfer)
------------------------------------------------------------
A layer's media-type is manifest *metadata* — it is NOT part of the blob digest.
So relabeling the offending layer(s) to the OCI type and re-PUTting the manifest to
the SAME tag makes the manifest uniform-OCI (umoci-safe) without moving a single
blob. This module fetches the manifest, relabels every Docker-typed layer (and the
config / manifest mediaType if needed) to its OCI equivalent, PUTs it back in place,
then re-fetches and verifies the result is fully OCI.

Properties:
  * idempotent  — already-uniform manifests are a harmless no-op (PUT skipped).
  * verifying   — after the PUT it re-fetches and asserts manifest+config+every
                  layer mediaType is OCI; exits non-zero with a clear error if any
                  Docker-typed layer remains.
  * auth-reusing — pulls the ghcr.io Basic auth from ~/.docker/config.json and
                  exchanges it for a pull,push bearer token; falls back to
                  `gh auth token` if the docker credential is missing.

Only ghcr.io is supported today; other hosts error clearly.

Usage:
    python3 docker/normalize_manifest.py ghcr.io/<repo>:<tag>
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile

# --- media types -----------------------------------------------------------
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
OCI_LAYER_GZIP = "application/vnd.oci.image.layer.v1.tar+gzip"
OCI_LAYER_PREFIX = "application/vnd.oci.image.layer."

DOCKER_MANIFEST_V2 = "application/vnd.docker.distribution.manifest.v2+json"
DOCKER_CONFIG = "application/vnd.docker.container.image.v1+json"
DOCKER_LAYER_GZIP = "application/vnd.docker.image.rootfs.diff.tar.gzip"

# Docker-typed layer -> OCI-typed layer. Kept as a table so foreign/zstd variants
# are easy to add later; today only the standard gzipped rootfs diff is produced.
DOCKER_TO_OCI_LAYER = {
    DOCKER_LAYER_GZIP: OCI_LAYER_GZIP,
    "application/vnd.docker.image.rootfs.diff.tar": "application/vnd.oci.image.layer.v1.tar",
}

# Index / manifest-list types we explicitly refuse (single-platform build expected).
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}

# Broad Accept so we can *detect* whatever the registry actually stored.
ACCEPT_MANIFEST = ",".join(
    [OCI_MANIFEST, DOCKER_MANIFEST_V2, *INDEX_TYPES]
)

HOST = "ghcr.io"


class NormalizeError(RuntimeError):
    """Fatal, user-facing error (printed without a traceback)."""


# --- ref parsing -----------------------------------------------------------
def parse_ref(ref: str) -> tuple[str, str]:
    """Parse 'ghcr.io/<repo>:<tag>' -> (repo, tag). ghcr.io only; tag required."""
    r = ref.strip()
    if "://" in r:
        r = r.split("://", 1)[1]
    host = r.split("/", 1)[0]
    if host != HOST:
        raise NormalizeError(
            f"only {HOST} is supported, got host '{host}' (ref: {ref!r})"
        )
    rest = r[len(HOST) + 1 :]
    if not rest or "/" not in rest:
        raise NormalizeError(f"malformed ref {ref!r}: expected {HOST}/<repo>:<tag>")
    if "@" in rest:
        raise NormalizeError(
            f"digest refs are not supported (need a tag to PUT in place): {ref!r}"
        )
    last = rest.rsplit("/", 1)[-1]
    if ":" not in last:
        raise NormalizeError(f"ref {ref!r} must include a ':<tag>'")
    repo, tag = rest.rsplit(":", 1)
    if not repo or not tag:
        raise NormalizeError(f"malformed ref {ref!r}: empty repo or tag")
    return repo, tag


# --- auth ------------------------------------------------------------------
def _docker_config_basic() -> str | None:
    """Return the base64 'user:token' Basic credential for ghcr.io, or None."""
    path = os.path.expanduser("~/.docker/config.json")
    try:
        with open(path) as f:
            cfg = json.load(f)
    except (FileNotFoundError, ValueError):
        return None
    auth = cfg.get("auths", {}).get(HOST, {}).get("auth")
    return auth or None


def _gh_basic() -> str | None:
    """Build a base64 'user:token' Basic credential from `gh auth token`, or None."""
    try:
        token = subprocess.run(
            ["gh", "auth", "token"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if not token:
        return None
    # Username is used only for the Basic scheme; GHCR validates the token itself.
    user = "x-access-token"
    try:
        login = subprocess.run(
            ["gh", "api", "user", "--jq", ".login"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if login:
            user = login
    except (OSError, subprocess.CalledProcessError):
        pass
    return base64.b64encode(f"{user}:{token}".encode()).decode()


def get_basic_credential() -> tuple[str, str]:
    """Return (basic_b64, source). Prefers docker config, falls back to gh."""
    basic = _docker_config_basic()
    if basic:
        return basic, "~/.docker/config.json"
    basic = _gh_basic()
    if basic:
        return basic, "gh auth token"
    raise NormalizeError(
        "no ghcr.io credential found: neither ~/.docker/config.json "
        '(auths."ghcr.io".auth) nor `gh auth token` is available. '
        "Run: gh auth token | docker login ghcr.io -u <user> --password-stdin"
    )


def _curl(
    method: str,
    url: str,
    headers: dict[str, str],
    data: bytes | None = None,
    follow: bool = False,
) -> tuple[int, bytes, dict[str, str]]:
    """Run curl and return (http_status, body_bytes, response_headers).

    We shell out to the system curl (not urllib) because the macOS framework
    Python ships without a usable CA bundle, so urllib's TLS verify fails; the
    system curl uses the OS trust store and just works. curl is also what the
    proven manual fix used.
    """
    body_fd, body_path = tempfile.mkstemp(prefix="nm_body_")
    os.close(body_fd)
    hdr_fd, hdr_path = tempfile.mkstemp(prefix="nm_hdr_")
    os.close(hdr_fd)
    cmd = ["curl", "-sS", "-X", method, "-o", body_path, "-D", hdr_path, "-w", "%{http_code}"]
    if follow:
        cmd.append("-L")
    for k, v in headers.items():
        cmd += ["-H", f"{k}: {v}"]
    if data is not None:
        cmd += ["--data-binary", "@-"]
    cmd.append(url)
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True)
        code_str = proc.stdout.decode().strip() or "000"
        if not code_str.isdigit() or proc.returncode != 0 and code_str == "000":
            raise NormalizeError(
                f"curl {method} {url} failed (rc={proc.returncode}): "
                f"{proc.stderr.decode('utf-8', 'replace').strip()}"
            )
        with open(body_path, "rb") as f:
            body = f.read()
        resp_headers: dict[str, str] = {}
        with open(hdr_path, "r", errors="replace") as f:
            for line in f:
                if ":" in line and not line.startswith("HTTP/"):
                    k, _, v = line.partition(":")
                    resp_headers[k.strip().lower()] = v.strip()
        return int(code_str), body, resp_headers
    finally:
        for p in (body_path, hdr_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def get_bearer_token(repo: str, basic: str) -> str:
    """Exchange a Basic credential for a pull,push bearer token."""
    url = (
        f"https://{HOST}/token?service={HOST}"
        f"&scope=repository:{repo}:pull,push"
    )
    status, body, _ = _curl("GET", url, {"Authorization": f"Basic {basic}"}, follow=True)
    if status != 200:
        raise NormalizeError(
            f"token exchange failed ({status}) for repo {repo}: "
            f"{body.decode('utf-8', 'replace')}"
        )
    data = json.loads(body)
    token = data.get("token") or data.get("access_token")
    if not token:
        raise NormalizeError(f"token endpoint returned no token: {data}")
    return token


# --- registry I/O ----------------------------------------------------------
def fetch_manifest(repo: str, ref: str, token: str) -> tuple[dict, str]:
    """GET a manifest by tag or digest. Returns (parsed_json, content_type)."""
    url = f"https://{HOST}/v2/{repo}/manifests/{ref}"
    status, body, headers = _curl(
        "GET",
        url,
        {"Authorization": f"Bearer {token}", "Accept": ACCEPT_MANIFEST},
        follow=True,
    )
    if status != 200:
        raise NormalizeError(
            f"fetch manifest failed ({status}) {url}: {body.decode('utf-8', 'replace')}"
        )
    return json.loads(body), headers.get("content-type", "")


def put_manifest(repo: str, tag: str, token: str, manifest: dict) -> str:
    """PUT a manifest to a tag. Returns the registry Docker-Content-Digest."""
    url = f"https://{HOST}/v2/{repo}/manifests/{tag}"
    body = json.dumps(manifest, separators=(",", ":")).encode()
    status, resp_body, headers = _curl(
        "PUT",
        url,
        {"Authorization": f"Bearer {token}", "Content-Type": OCI_MANIFEST},
        data=body,
    )
    if status not in (200, 201):
        raise NormalizeError(
            f"PUT manifest failed ({status}) {url}: {resp_body.decode('utf-8', 'replace')}"
        )
    return headers.get("docker-content-digest", "<none>")


# --- relabel + verify ------------------------------------------------------
def describe(manifest: dict) -> str:
    """One-line-per-entry summary of manifest/config/layer mediaTypes."""
    lines = [f"  manifest.mediaType = {manifest.get('mediaType')}"]
    lines.append(f"  config.mediaType   = {manifest.get('config', {}).get('mediaType')}")
    for i, layer in enumerate(manifest.get("layers", [])):
        lines.append(
            f"  layer[{i}].mediaType = {layer.get('mediaType')} "
            f"(size {layer.get('size')})"
        )
    return "\n".join(lines)


def relabel(manifest: dict) -> tuple[dict, bool]:
    """Return (new_manifest, changed) with all Docker types mapped to OCI.

    Digest-safe: only mediaType metadata fields are touched, never digests/sizes,
    so no blobs need to move.
    """
    m = json.loads(json.dumps(manifest))  # deep copy
    changed = False

    if m.get("mediaType") != OCI_MANIFEST:
        m["mediaType"] = OCI_MANIFEST
        changed = True

    cfg = m.get("config")
    if isinstance(cfg, dict) and cfg.get("mediaType") == DOCKER_CONFIG:
        cfg["mediaType"] = OCI_CONFIG
        changed = True

    for layer in m.get("layers", []):
        mt = layer.get("mediaType")
        if mt in DOCKER_TO_OCI_LAYER:
            layer["mediaType"] = DOCKER_TO_OCI_LAYER[mt]
            changed = True

    return m, changed


def verify_oci(manifest: dict) -> None:
    """Raise NormalizeError if manifest/config/any layer is not OCI-typed."""
    problems: list[str] = []
    if manifest.get("mediaType") != OCI_MANIFEST:
        problems.append(f"manifest.mediaType = {manifest.get('mediaType')!r}")
    cfg_mt = manifest.get("config", {}).get("mediaType")
    if cfg_mt != OCI_CONFIG:
        problems.append(f"config.mediaType = {cfg_mt!r}")
    for i, layer in enumerate(manifest.get("layers", [])):
        mt = layer.get("mediaType", "")
        if not mt.startswith(OCI_LAYER_PREFIX):
            problems.append(f"layer[{i}].mediaType = {mt!r}")
    if problems:
        raise NormalizeError(
            "verification FAILED — non-OCI mediaType(s) remain:\n    "
            + "\n    ".join(problems)
        )


# --- driver ----------------------------------------------------------------
def normalize(ref: str) -> int:
    repo, tag = parse_ref(ref)
    print(f">>> normalize_manifest: {HOST}/{repo}:{tag}")

    basic, source = get_basic_credential()
    print(f"    auth: {source}")
    token = get_bearer_token(repo, basic)

    manifest, content_type = fetch_manifest(repo, tag, token)
    if manifest.get("mediaType") in INDEX_TYPES or "manifests" in manifest:
        raise NormalizeError(
            f"ref points to a multi-arch index ({manifest.get('mediaType') or content_type}); "
            "this normalizer expects a single-platform manifest (the amd64 build). "
            "Handle the index separately."
        )

    print("    BEFORE:")
    print(describe(manifest))

    fixed, changed = relabel(manifest)
    if changed:
        digest = put_manifest(repo, tag, token, fixed)
        print(f"    relabeled Docker->OCI, PUT to :{tag} -> {digest}")
    else:
        print("    already uniform-OCI — no changes needed (no-op)")

    # Always re-fetch from the registry and verify what is actually stored.
    verify_manifest, _ = fetch_manifest(repo, tag, token)
    print("    AFTER:")
    print(describe(verify_manifest))
    verify_oci(verify_manifest)
    print(f">>> OK: {HOST}/{repo}:{tag} is uniform-OCI (umoci/Modal-safe)")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(f"usage: {os.path.basename(sys.argv[0])} ghcr.io/<repo>:<tag>", file=sys.stderr)
        return 2
    try:
        return normalize(argv[0])
    except NormalizeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
