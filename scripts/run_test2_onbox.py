"""Test 2 — mock-agent LR sweep driven THROUGH THE AGENT SURFACE, on one warm H100 (ROADMAP Phase 3).

This is the Phase-3 "Test 2" GPU dress-rehearsal AND the first live use of the Phase-4 agent
surface. Unlike `run_sweep_h100.py` (a HOST-orchestrated sweep the agent never uses — superseded,
deleted in Phase 5), this drives the sweep the way the real agent will: a mock-agent loop that runs
**ON the held H100** and calls the exact Phase-4 primitive `training.run(...)` once per LR multiplier,
then scores the ledgered bundle with `submit.submit_bundle(...)`. So one GPU spend validates two
things at once (PLAN §6/§7, ROADMAP Phase 3 "Test 2"):

  1. **The metric is discriminative** — the Test-2 architecture variant's 7-point AUC vs the baseline
     reference **15.02** (`runs/sweep_combined.json`). Any difference beyond σ (≈0.001–0.002) is the
     pass; the variant need not WIN (be lower) — the point is the metric tells architectures apart.
  2. **The whole agent-surface mechanism works on real hardware** — §6 run records → env-side ledger
     → bundle validation → AUC-on-submit, in the agent's PLACEMENT (an on-box `SubprocessRuntime`
     launching torchrun locally, NOT a host→box spawn). The 7 sequential `run()`s share the box's
     on-disk inductor cache, so only point #1 pays torch.compile (validated in Test 1).

Placement (PLAN §7): the driver is a Modal `@app.function` pinned to the H100; the image layers the
LOCAL verifiers clone + the `nanogpt_speedrun` package onto the digest-pinned training image. INSIDE
the box it makes a `SubprocessRuntime` (verifiers' local runtime — `is_local`, `run_background`) and
plays agent. The scored summary is returned to the HOST (Modal serializes it); the host writes
`experiments/test2/{result.json, NOTES.md}` — never on the ephemeral box.

Env knobs:
  LR_MULTS       comma-separated grid (default = the full Test-1 grid "0.1,0.5,1,2,5,10,20")
  TRAIN_STEPS    steps per point (default 1000 = the Track B budget; 20 = a cheap on-box smoke)
  GPU            GPU spec (default "H100" → torchrun --nproc_per_node=1)
  RUN_TIMEOUT    per-point training-poll deadline, seconds (default 2400 = 40 min; baseline ~18 min)
  FN_TIMEOUT     Modal function wall bound INCLUDING the whole sweep (default 14400 = 4h)
  POLL_INTERVAL  seconds between on-box completion polls (default 15)
  EXPERIMENT     the variant train.py to sweep (default experiments/test2/train.py)
  OUT_DIR        where the HOST writes result.json + NOTES.md (default experiments/test2)
  REFERENCE_AUC  the baseline AUC to compare against (default "15.02"; "" to skip the comparison)

The sweep runs DETACHED (`--detach`) and stashes its summary in a Modal Dict; `main` spawns it and
returns at once, then `::fetch` retrieves the result. This is deliberate: a ~2h attached `modal run`
is fragile — a killed client orphans and LEAKS the H100 (seen: an orphaned box ran ~14 min before we
caught it). Detached, the app self-terminates on completion / FN_TIMEOUT and the result survives a
dropped client. Always `modal container list` after, and `modal app stop <id>` to kill early.

Run (gate the spend — cheap import-check FIRST, then the full sweep):
  # $0 CPU de-risk: build+cache the image, validate the import chain on the box
  .venv/bin/modal run scripts/run_test2_onbox.py::check
  # on-box smoke (2 pts × 20 steps), detached; fetch when it finishes
  LR_MULTS=0.5,2.0 TRAIN_STEPS=20 RESULT_KEY=smoke .venv/bin/modal run --detach scripts/run_test2_onbox.py::main
  RESULT_KEY=smoke .venv/bin/modal run scripts/run_test2_onbox.py::fetch
  # full Test 2 (7×1000) → AUC vs 15.02, detached; fetch when it finishes (~2h)
  .venv/bin/modal run --detach scripts/run_test2_onbox.py::main
  .venv/bin/modal run scripts/run_test2_onbox.py::fetch
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from nanogpt_speedrun.image import TRAINING_IMAGE
from nanogpt_speedrun.submit import GRID

# ── Host-read config (evaluated when `modal run` imports this module on the host) ──────────────────
REPO = Path(__file__).resolve().parents[1]
# The local verifiers fork (package `verifiers.v1`). CLAUDE.md pins it at /Users/varun/Projects/verifiers.
VERIFIERS_DIR = os.environ.get("VERIFIERS_DIR", "/Users/varun/Projects/verifiers")

GPU = os.environ.get("GPU", "H100")
STEPS = int(os.environ.get("TRAIN_STEPS", "1000"))
_lr = os.environ.get("LR_MULTS", "").strip()
LR_MULTS = [float(x) for x in _lr.split(",") if x.strip()] if _lr else list(GRID)
RUN_TIMEOUT = float(os.environ.get("RUN_TIMEOUT", "2400"))
# The box's hard wall bound — also the leak backstop for a detached run (§ below). 3h covers the
# ~2h 7×1000 sweep with headroom; a hung point is separately bounded by RUN_TIMEOUT (40 min).
FN_TIMEOUT = int(os.environ.get("FN_TIMEOUT", "10800"))
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "15"))
EXPERIMENT = os.environ.get("EXPERIMENT", "experiments/test2/train.py")
OUT_DIR = os.environ.get("OUT_DIR", "experiments/test2")
_ref = os.environ.get("REFERENCE_AUC", "15.02").strip()
REFERENCE_AUC = float(_ref) if _ref else None
# The server-side result key — main (spawn) and fetch must agree, so both derive it from the same
# env. Keyed per-config so a smoke (n20_g2) and the full run (n1000_g7) never collide in the Dict.
RESULT_KEY = os.environ.get("RESULT_KEY", f"n{STEPS}_g{len(LR_MULTS)}")

app = modal.App("nanogpt-test2-onbox")

# Server-side result store. A ~2h `modal run` cannot reliably stay attached — if the local client is
# killed, a plain ephemeral run also LEAKS the box (an orphaned container ran ~14 min before we caught
# it). So the sweep runs DETACHED (survives a dropped client, self-terminates on completion / FN_TIMEOUT)
# and stashes its summary HERE before returning; `main` spawns it and exits immediately, and `fetch`
# reads the summary back to write the host artifacts whenever the run finishes.
results_dict = modal.Dict.from_name("nanogpt-test2-results", create_if_missing=True)

# The image: the digest-pinned training image (torch + data + toolchain) + the LOCAL verifiers fork
# (editable, so the on-box `SubprocessRuntime` + `run()`/`submit_bundle` are the SAME code as the host)
# + the `nanogpt_speedrun` package as local source. `modal` is pip-installed because
# `import nanogpt_speedrun` runs __init__ → taskset.py, which does a top-level `import modal` (a
# legacy dead-path import, deleted in Phase 5); we work around it HERE in the script rather than bend
# the SSOT for a test. `add_local_python_source` must come LAST (a runtime mount — no build step may
# follow it); `add_local_dir(copy=True)` puts the clone in the image so `run_commands` can install it.
image = (
    modal.Image.from_registry(TRAINING_IMAGE, add_python=None)
    .add_local_dir(
        VERIFIERS_DIR,
        "/pkgs/verifiers",
        copy=True,
        ignore=[".git", ".venv", "**/__pycache__", "**/*.pyc", "**/*.egg-info",
                ".pytest_cache", "build", "dist", "outputs", "wandb"],
    )
    .run_commands("pip install --no-cache-dir -e /pkgs/verifiers")
    .pip_install("modal")  # see note above: import nanogpt_speedrun → taskset.py → `import modal`
    .add_local_python_source("nanogpt_speedrun")
)


@app.function(image=image, cpu=2.0, timeout=600)
def import_check() -> dict:
    """Cheap CPU-container de-risk of the IMAGE BUILD + IMPORT CHAIN — no GPU, no H100 queue.

    Runs on a CPU container from the EXACT sweep image, so it builds+caches that image and proves,
    for pennies, everything the GPU run needs BEFORE waiting in the H100 queue: the layered image
    boots; the local verifiers fork imports; `import nanogpt_speedrun` works (it runs __init__ →
    taskset → `import modal`, the reason `modal` is pip-installed); `run` / `submit_bundle` import;
    a real `SubprocessRuntime` starts, round-trips a write/read, and stops; and `torchrun` (the real
    launcher) is on PATH. If this passes, only the actual training is left for the GPU smoke.
    """
    import asyncio
    import platform
    import shutil

    info: dict = {"platform": platform.platform(), "torchrun_on_path": bool(shutil.which("torchrun"))}

    async def _chk() -> bool:
        from verifiers.v1.runtimes import make_runtime
        from verifiers.v1.runtimes.subprocess import SubprocessConfig

        import nanogpt_speedrun  # noqa: F401 — triggers __init__ → taskset → `import modal`
        from nanogpt_speedrun.submit import submit_bundle  # noqa: F401
        from nanogpt_speedrun.training import run  # noqa: F401

        rt = make_runtime(SubprocessConfig(), name="import-check")
        await rt.start()
        try:
            await rt.write("probe.txt", b"ok")
            got = await rt.read("probe.txt")
        finally:
            await rt.stop()
        return got == b"ok"

    info["subprocess_roundtrip"] = asyncio.run(_chk())
    info["ok"] = info["subprocess_roundtrip"] and info["torchrun_on_path"]
    return info


@app.function(image=image, gpu=GPU, timeout=FN_TIMEOUT, cpu=8.0, memory=32.0)
def sweep_on_box(code: str, grid: list[float], n_steps: int,
                 run_timeout: float, poll_interval: float, result_key: str) -> dict:
    """Run the mock-agent sweep ON the held H100, stash the summary server-side, and return it.

    Makes a local `SubprocessRuntime` on this box, then for each grid multiplier calls the EXACT
    Phase-4 primitive `training.run(...)` — which ships the variant as train.py + OUR frozen modules
    under `runs/<run_id>/`, launches torchrun locally, and ledgers the §6 record. The 7 runs share the
    box's `/tmp` inductor cache (only #1 compiles). Finally `submit_bundle` validates + scores the
    ledger, and the summary is written to `results_dict[result_key]` BEFORE returning — so a detached
    run whose local client dropped is still retrievable via `fetch`. The durable host artifacts
    (result.json / NOTES.md) are written host-side, never on this ephemeral box.
    """
    import asyncio

    async def _driver() -> dict:
        from verifiers.v1.runtimes import make_runtime
        from verifiers.v1.runtimes.subprocess import SubprocessConfig

        from nanogpt_speedrun.submit import submit_bundle
        from nanogpt_speedrun.training import run

        rt = make_runtime(SubprocessConfig(), name="test2-onbox")
        await rt.start()
        ledger: dict = {}
        points: list[dict] = []
        try:
            for i, mult in enumerate(grid):
                print(f"[onbox] point {i}/{len(grid)-1} lr_mult={mult} "
                      f"n_steps={n_steps} — launching torchrun ...", flush=True)
                try:
                    record, logs = await run(
                        rt, code,
                        lr_mult=mult, ledger=ledger, n_steps=n_steps,
                        run_id=f"pt{i}", nproc_per_node=1,
                        timeout=run_timeout, poll_interval=poll_interval,
                    )
                    loss = record.get("final_val_loss")
                    points.append({
                        "lr_mult": mult,
                        "final_val_loss": loss,
                        "training_time": record.get("training_time"),
                        "wall_time": record.get("wall_time"),
                        "log_tail": logs[-3000:],
                    })
                    marker = "ok" if loss is not None else "NO RESULT (crash/timeout/divergence)"
                    print(f"[onbox] point {i} lr_mult={mult}: loss={loss} "
                          f"train_time={record.get('training_time')}s [{marker}]", flush=True)
                except Exception as e:  # noqa: BLE001 — one point's infra failure must not lose the rest
                    import traceback
                    points.append({"lr_mult": mult, "final_val_loss": None,
                                   "error": f"{type(e).__name__}: {e}"})
                    print(f"[onbox] point {i} lr_mult={mult}: DRIVER ERROR {type(e).__name__}: {e}",
                          flush=True)
                    traceback.print_exc()
        finally:
            await rt.stop()  # reap the (already-exited) torchrun procs + rmtree the workspace

        # Score whatever landed in the ledger. `grid`/`n_steps` are passed so a partial/smoke run is
        # judged against the SAME grid it swept (a 2-point smoke is a valid 2-point bundle).
        scored = submit_bundle(list(ledger.values()), grid=tuple(grid), n_steps=n_steps)
        return {"scored": scored, "records": list(ledger.values()), "points": points}

    summary = asyncio.run(_driver())
    # Persist server-side BEFORE returning so a dropped local client can still fetch the result.
    results_dict[result_key] = summary
    print(f"[onbox] stored summary under results_dict[{result_key!r}]", flush=True)
    return summary


def _format_notes(summary: dict, meta: dict) -> str:
    """A human NOTES.md: the swept curve, the AUC, and the comparison to the reference baseline."""
    scored = summary["scored"]
    lines = [
        "# Test 2 — mock-agent LR sweep (on-box, through the agent surface)",
        "",
        f"- experiment: `{meta['experiment']}`",
        f"- grid: {meta['grid']}",
        f"- n_steps: {meta['n_steps']}   GPU: {meta['gpu']}",
        f"- code_sha256: `{scored.get('code_sha256')}`",
        "",
    ]
    if not scored["valid"]:
        lines += [f"**MALFORMED bundle** — {scored['reason']}", ""]
    else:
        lines += [
            f"**AUC over log(mult) = {scored['auc']:.4f}**  (mean loss {scored['mean_loss']:.4f}, "
            f"{scored['n_points']} points, divergence ceil {scored['divergence_ceil']:.4f})",
            "",
        ]
        ref = meta.get("reference_auc")
        if ref is not None:
            delta = scored["auc"] - ref
            verdict = "LOWER (more LR-robust)" if delta < 0 else "HIGHER (less LR-robust)"
            lines += [
                f"Baseline reference AUC = {ref} → Δ = {delta:+.4f} ({verdict} than baseline). "
                "Any Δ beyond σ≈0.001–0.002 confirms the metric discriminates architectures.",
                "",
            ]
        lines += ["| lr_mult | final_val_loss | clipped | training_time (s) | flags |",
                  "| --- | --- | --- | --- | --- |"]
        for pt in scored["curve"]:
            flags = []
            if pt["diverged"]:
                flags.append("diverged")
            if pt["over_cap"]:
                flags.append("over-cap")
            lines.append(
                f"| {pt['lr_mult']} | {pt['final_val_loss']} | {pt['clipped_loss']:.4f} | "
                f"{pt['training_time']} | {','.join(flags) or 'ok'} |"
            )
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def check() -> None:
    """`modal run scripts/run_test2_onbox.py::check` — the cheap CPU de-risk (build + import chain)."""
    info = import_check.remote()
    print(f"[import-check] {info}", flush=True)
    print("[import-check] " + ("PASS ✓" if info.get("ok") else "FAIL ✗ — do NOT spend GPU yet"),
          flush=True)


def _persist_and_report(summary: dict) -> None:
    """Host-side: print the curve + AUC vs reference and write result.json / NOTES.md under OUT_DIR."""
    scored = summary["scored"]
    meta = {
        "experiment": EXPERIMENT, "grid": LR_MULTS, "n_steps": STEPS, "gpu": GPU,
        "reference_auc": REFERENCE_AUC, "image": TRAINING_IMAGE,
    }
    print("\n[test2] ── result ──────────────────────────────────────────────", flush=True)
    if not scored["valid"]:
        print(f"[test2] MALFORMED bundle: {scored['reason']}", flush=True)
    else:
        print(f"[test2] AUC = {scored['auc']:.4f}  (mean loss {scored['mean_loss']:.4f}, "
              f"{scored['n_points']} points)", flush=True)
        for pt in scored["curve"]:
            print(f"    {pt['lr_mult']:>6}x  loss={pt['final_val_loss']}  "
                  f"clipped={pt['clipped_loss']:.4f}  train_time={pt['training_time']}s", flush=True)
        if REFERENCE_AUC is not None:
            delta = scored["auc"] - REFERENCE_AUC
            print(f"[test2] vs baseline {REFERENCE_AUC}: Δ = {delta:+.4f} "
                  f"({'lower/more-robust' if delta < 0 else 'higher/less-robust'})", flush=True)

    out = REPO / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"meta": meta, **summary}, indent=2))
    (out / "NOTES.md").write_text(_format_notes(summary, meta))
    print(f"[test2] wrote {out/'result.json'} and {out/'NOTES.md'}", flush=True)


@app.local_entrypoint()
def main() -> None:
    """Spawn the on-box sweep DETACHED and exit — run with `modal run --detach ... ::main`.

    We do NOT block on the ~2h sweep: a long-attached client is fragile (a killed client orphans /
    LEAKS the box). Instead spawn the function (it stashes its result in `results_dict[RESULT_KEY]`)
    and return immediately; retrieve the result later with `::fetch`. Requires `--detach` so the app
    outlives this entrypoint.
    """
    code = (REPO / EXPERIMENT).read_text()
    print(f"[test2] EXPERIMENT={EXPERIMENT} GPU={GPU} n_steps={STEPS} grid={LR_MULTS}\n"
          f"[test2] run_timeout={RUN_TIMEOUT}s fn_timeout={FN_TIMEOUT}s result_key={RESULT_KEY!r}\n"
          f"[test2] image={TRAINING_IMAGE}", flush=True)

    call = sweep_on_box.spawn(code, LR_MULTS, STEPS, RUN_TIMEOUT, POLL_INTERVAL, RESULT_KEY)
    print(f"[test2] spawned sweep (call {call.object_id}) — runs DETACHED on Modal (~2h for 7×1000).\n"
          f"[test2] fetch the result when it finishes with:\n"
          f"        RESULT_KEY={RESULT_KEY} modal run scripts/run_test2_onbox.py::fetch", flush=True)


@app.local_entrypoint()
def fetch() -> None:
    """Read the detached sweep's summary from the Dict and write the host artifacts (idempotent).

    `RESULT_KEY=... modal run scripts/run_test2_onbox.py::fetch` — reports "not ready" until the
    detached sweep has stored its result, then persists result.json / NOTES.md under OUT_DIR.
    """
    try:
        summary = results_dict[RESULT_KEY]
    except KeyError:
        print(f"[fetch] result_key={RESULT_KEY!r} not ready yet — the sweep is still running "
              "(or never ran). Try again later.", flush=True)
        return
    _persist_and_report(summary)
