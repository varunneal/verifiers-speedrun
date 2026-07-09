"""Track B submission scoring: validate a run-record bundle and score it as an AUC (PLAN §6).

`submit_bundle` is the scoring SSOT for a Track B submission. A submission is a BUNDLE of run
records — one per LR-multiplier grid point, all from the SAME architecture — and the score is the
area under the LR-sensitivity curve (``auc.auc_over_log_multiplier``). Both agent-facing entry
points funnel through here: Phase 4's ``submit(run_ids)`` passes the records it pulls from the
env-side ledger, and the Test-2 mock-agent driver passes records it loads from disk. Same scoring,
different record source — so this function is **pure**: it takes a list of record dicts (the
``result.json`` shape ``frozen_runner.build_result`` emits) and returns a scored result, with NO
GPU / disk / ledger access.

Two outcomes, kept distinct (PLAN §6):

  * **Malformed** (``valid=False``, no score) — a structural / integrity failure the agent fixes and
    RESUBMITS, NOT a bad score:
      (a) **grid coverage** — the records' multipliers must be EXACTLY the grid, one record per point;
      (b) **code-consistency** — every record carries the same ``code_sha256`` (a curve stitched from
          different architectures is not a valid single-architecture sweep — the biggest unintentional
          cheat; the code is intrinsic to the bundle since each log self-prints its own source);
      (c) **budget integrity** — every record ran the frozen ``n_steps`` (a different budget is not
          comparable — a short run's higher loss is legitimate, not a divergence).
  * **Scored** (``valid=True``) — the per-point final val loss integrated over ``log(multiplier)``. A
    point clips to the divergence ceiling ``ln(vocab)`` when it is missing / non-finite (diverged) OR
    its honor-system ``training_time`` exceeds the 20-min cap (inadmissible → forfeits its loss, §5).

The malformed checks are **legibility, not anti-cheat** (honor system — PLAN §6): they catch the
*unintentional* cheats (a duplicated point, a mixed-architecture curve, a wrong-budget run), and the
boundary is legible. A determined adversary that forges records on the warm box is the expected,
harden-later failure mode (the spot-check re-run — Phase 5). This module is pure math (imports only
``auc``) so every branch is trivially unit-testable on CPU.
"""

from __future__ import annotations

import math

from .auc import DIVERGENCE_CEIL, auc_over_log_multiplier, clip_loss

# Frozen Track-B LR-multiplier grid (PLAN §3; Test-1-finalized). A valid bundle covers EXACTLY this,
# one record per point. Config-injected in Phase 4 (the taskset owns it); a literal here for now.
GRID = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)

# Frozen compute budget (PLAN §3 — ``frozen_optimizer.TRAIN_STEPS``). Every scored record must have
# run exactly this many steps; a different budget is not comparable. Mirrored as a literal to keep
# this module torch-free (importing frozen_optimizer would pull in torch).
N_STEPS_EXPECTED = 1000

# The per-run training-time admissibility cap: 1000 steps in ≤ 20 min of honor-system training time
# on the reference 1×H100 (PLAN §5). A point whose ``training_time`` exceeds this is inadmissible →
# it forfeits its loss and clips to the ceiling (same mechanism as a divergence).
TRAINING_TIME_CAP_S = 20 * 60

# Keys every record must carry (all runner-injected / known host-side, so present even for a crashed
# point). ``final_val_loss`` / ``training_time`` are read too but MAY be None (a diverged point).
_REQUIRED_KEYS = ("lr_mult", "n_steps", "code_sha256")


def _as_float_or_none(x) -> float | None:
    """Coerce a record value to float, or None if it is None / unparseable.

    Lenient parsing (PLAN §6(d) "a missing/NaN/diverged point scores at the clip"): an unparseable
    ``final_val_loss`` is treated as a diverged point (→ None → clips to the ceiling), never as a
    malformed bundle. Applied to ``training_time`` too (unparseable → cap simply unenforced).
    """
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _match_grid_point(lr_mult, grid, *, rel_tol: float = 1e-9):
    """Return the grid multiplier that ``lr_mult`` equals (within float tolerance), or None if off-grid.

    The runner-injected ``lr_mult`` round-trips a grid literal through ``str()`` → env → ``float()``,
    so it is bit-identical to the grid value in practice; ``math.isclose`` only guards against any
    float drift and can never match a genuinely different multiplier (grid points are ≥5× apart).
    """
    if lr_mult is None:
        return None
    for g in grid:
        if math.isclose(lr_mult, g, rel_tol=rel_tol, abs_tol=1e-12):
            return g
    return None


def _check_malformed(records, grid, n_steps) -> str | None:
    """Return a legible reason string if the bundle is MALFORMED, else None (PLAN §6 a/b/c).

    Aggregates ALL structural problems into one message (so a bundle that is both mixed-code AND
    missing a point reports both). Shape/required-key checks run first — the code / budget / grid
    checks assume well-shaped records, so a shape failure short-circuits before them.
    """
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        return "empty bundle: expected one record per grid multiplier"

    shape_problems: list[str] = []
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            shape_problems.append(f"record {i} is not a dict")
            continue
        missing = [k for k in _REQUIRED_KEYS if k not in r]
        if missing:
            shape_problems.append(f"record {i} missing key(s) {missing}")
    if shape_problems:
        return "; ".join(shape_problems)

    problems: list[str] = []

    # (b) code-consistency — one architecture across the whole bundle.
    shas = {r["code_sha256"] for r in records}
    if len(shas) > 1:
        problems.append(
            f"code-inconsistent: {len(shas)} distinct code_sha256 across the bundle "
            "(a curve stitched from different architectures)"
        )

    # (c) budget integrity — every point ran the frozen step budget.
    bad_steps = sorted({r["n_steps"] for r in records if r["n_steps"] != n_steps})
    if bad_steps:
        problems.append(
            f"budget mismatch: record(s) ran n_steps {bad_steps}, expected {n_steps}"
        )

    # (a) grid coverage — exactly one record per grid multiplier.
    matched = [_match_grid_point(r["lr_mult"], grid) for r in records]
    offgrid = sorted(r["lr_mult"] for r, g in zip(records, matched) if g is None)
    present = [g for g in matched if g is not None]
    missing_pts = sorted(set(grid) - set(present))
    dup_pts = sorted({g for g in present if present.count(g) > 1})
    if offgrid:
        problems.append(f"off-grid multiplier(s) {offgrid} not in the grid {list(grid)}")
    if missing_pts:
        problems.append(f"missing grid multiplier(s) {missing_pts}")
    if dup_pts:
        problems.append(f"duplicate record(s) for multiplier(s) {dup_pts} (one record per point)")

    return "; ".join(problems) if problems else None


def _malformed_result(reason: str, ceil: float, grid) -> dict:
    """The stable result shape for a malformed (unscored) bundle."""
    return {
        "valid": False,
        "reason": reason,
        "auc": None,
        "curve": None,
        "code_sha256": None,
        "mean_loss": None,
        "divergence_ceil": ceil,
        "n_points": None,
        "grid": list(grid),
    }


def submit_bundle(
    records,
    *,
    grid=GRID,
    n_steps: int = N_STEPS_EXPECTED,
    cap_seconds: float = TRAINING_TIME_CAP_S,
    ceil: float = DIVERGENCE_CEIL,
) -> dict:
    """Validate a run-record bundle and score it as a Track B AUC (PLAN §6). Pure — no GPU/disk.

    Args:
        records: one ``result.json``-shaped dict per grid multiplier, all from one architecture
            (``frozen_runner.build_result`` fields). ``final_val_loss`` / ``training_time`` may be
            None for a diverged/crashed point (it clips to the ceiling); the other required keys
            (``lr_mult`` / ``n_steps`` / ``code_sha256``) are runner-injected and always present.
        grid: the expected LR-multiplier grid the bundle must cover exactly (default ``GRID``).
        n_steps: the frozen step budget every record must have run (default 1000).
        cap_seconds: the per-run training-time admissibility cap (default 1200 s = 20 min); a point
            over it forfeits its loss → clips to ``ceil``.
        ceil: the divergence ceiling losses clip to (default ``ln(vocab) ≈ 8.32``).

    Returns:
        A result dict. **Malformed** → ``{valid: False, reason: <why>, auc: None, curve: None, ...}``
        (resubmittable). **Scored** → ``{valid: True, reason: None, auc: <float>, curve: [per-point
        dicts ordered by ascending multiplier], code_sha256, mean_loss, divergence_ceil, n_points}``.
        Each curve point carries ``final_val_loss`` (raw), ``clipped_loss`` (the y-value integrated),
        ``over_cap`` / ``diverged`` / ``admissible`` flags, and ``run_id`` for traceability.
    """
    grid = tuple(grid)

    reason = _check_malformed(records, grid, n_steps)
    if reason is not None:
        return _malformed_result(reason, ceil, grid)

    # Well-formed: exactly one record per grid point (coverage + de-dup already guaranteed above).
    by_point = {_match_grid_point(r["lr_mult"], grid): r for r in records}

    curve: list[dict] = []
    auc_points: list[tuple[float, float]] = []
    for g in sorted(grid):
        r = by_point[g]
        raw = _as_float_or_none(r.get("final_val_loss"))
        tt = _as_float_or_none(r.get("training_time"))
        over_cap = tt is not None and tt > cap_seconds
        diverged = raw is None or not math.isfinite(raw)
        # Inadmissible (over cap) forfeits the loss entirely → ceiling; otherwise the usual
        # divergence clip (None / non-finite / above-ceiling → ceiling, else pass through).
        clipped = ceil if over_cap else clip_loss(raw, ceil)
        curve.append({
            "lr_mult": g,
            "run_id": r.get("run_id"),
            "final_val_loss": raw,
            "training_time": tt,
            "clipped_loss": clipped,
            "over_cap": over_cap,
            "diverged": diverged,
            "admissible": not (over_cap or diverged),
        })
        auc_points.append((g, clipped))

    auc = auc_over_log_multiplier(auc_points, ceil=ceil)
    mean_loss = sum(c["clipped_loss"] for c in curve) / len(curve)

    return {
        "valid": True,
        "reason": None,
        "auc": auc,
        "curve": curve,
        "code_sha256": records[0]["code_sha256"],
        "mean_loss": mean_loss,
        "divergence_ceil": ceil,
        "n_points": len(grid),
        "grid": list(grid),
    }


__all__ = [
    "GRID",
    "N_STEPS_EXPECTED",
    "TRAINING_TIME_CAP_S",
    "submit_bundle",
]
