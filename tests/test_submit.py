"""Unit tests for `submit_bundle` — the Track B bundle validation + AUC scoring SSOT (PLAN §6).

Covers the two outcomes and every branch: malformed (grid coverage, code-consistency, budget
integrity, shape) vs scored (per-point clip on divergence + over-cap), plus AUC parity with the
`auc` module and the reference-curve numbers (AUC 15.02).
"""

from __future__ import annotations

import math

import pytest

from nanogpt_speedrun.auc import DIVERGENCE_CEIL, auc_over_log_multiplier, clip_loss
from nanogpt_speedrun.submit import GRID, TRAINING_TIME_CAP_S, submit_bundle

# The Test-1 reference curve (runs/sweep_combined.json): baseline arch swept over the grid. AUC over
# log(mult) = 15.0229, mean loss 2.8354 — the number Test 2 must beat.
REFERENCE_CURVE = {
    0.1: 3.0262676239013673,
    0.5: 2.786347198486328,
    1.0: 2.7606,
    2.0: 2.7522041320800783,
    5.0: 2.7986515045166014,
    10.0: 2.852008247375488,
    20.0: 2.9502195358276366,
}
REFERENCE_AUC = 15.022906198004854


def rec(lr_mult, loss, *, n_steps=1000, tt=800.0, sha="arch-abc", run_id=None):
    """Build one well-formed run record (the `frozen_runner.build_result` shape)."""
    return {
        "run_id": run_id or f"run-{lr_mult}",
        "lr_mult": lr_mult,
        "n_steps": n_steps,
        "final_val_loss": loss,
        "training_time": tt,
        "wall_time": 1000.0,
        "code_sha256": sha,
        "started_at": "2026-07-09T00:00:00+00:00",
        "finished_at": "2026-07-09T00:15:00+00:00",
    }


def reference_records():
    return [rec(m, loss) for m, loss in REFERENCE_CURVE.items()]


# ─── Scored (valid) path ────────────────────────────────────────────────────────

def test_happy_path_scores_reference_auc():
    res = submit_bundle(reference_records())
    assert res["valid"] is True
    assert res["reason"] is None
    assert res["auc"] == pytest.approx(REFERENCE_AUC)
    assert res["mean_loss"] == pytest.approx(sum(REFERENCE_CURVE.values()) / 7)
    assert res["code_sha256"] == "arch-abc"
    assert res["n_points"] == 7
    assert len(res["curve"]) == 7
    # Curve is ordered by ascending multiplier and every point is admissible (no clip).
    assert [c["lr_mult"] for c in res["curve"]] == sorted(GRID)
    assert all(c["admissible"] and not c["over_cap"] and not c["diverged"] for c in res["curve"])
    assert all(c["clipped_loss"] == c["final_val_loss"] for c in res["curve"])


def test_auc_matches_auc_module_parity():
    """The returned AUC is exactly `auc_over_log_multiplier` over the clipped points (SSOT parity)."""
    records = reference_records()
    res = submit_bundle(records)
    expected = auc_over_log_multiplier(
        [(m, clip_loss(l)) for m, l in REFERENCE_CURVE.items()], ceil=DIVERGENCE_CEIL
    )
    assert res["auc"] == pytest.approx(expected)


def test_record_order_does_not_change_result():
    forward = submit_bundle(reference_records())
    shuffled = submit_bundle(list(reversed(reference_records())))
    assert shuffled["valid"] is True
    assert shuffled["auc"] == pytest.approx(forward["auc"])
    assert [c["lr_mult"] for c in shuffled["curve"]] == sorted(GRID)


# ─── Per-point clipping: divergence + over-cap ──────────────────────────────────

@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), float("-inf")])
def test_diverged_point_clips_to_ceiling(bad):
    records = [rec(m, (bad if m == 20.0 else loss)) for m, loss in REFERENCE_CURVE.items()]
    res = submit_bundle(records)
    assert res["valid"] is True
    tail = next(c for c in res["curve"] if c["lr_mult"] == 20.0)
    assert tail["diverged"] is True
    assert tail["admissible"] is False
    assert tail["clipped_loss"] == DIVERGENCE_CEIL
    # The clipped ceiling drives the AUC vs a curve where 20× kept its real 2.95 loss.
    assert res["auc"] > submit_bundle(reference_records())["auc"]


def test_finite_loss_above_ceiling_clips():
    records = [rec(m, (99.0 if m == 20.0 else loss)) for m, loss in REFERENCE_CURVE.items()]
    tail = next(c for c in submit_bundle(records)["curve"] if c["lr_mult"] == 20.0)
    assert tail["clipped_loss"] == DIVERGENCE_CEIL
    assert tail["diverged"] is False  # a finite (if huge) loss is not "diverged", just clamped


def test_over_cap_point_clips_to_ceiling_despite_good_loss():
    # 20× reaches a fine 2.95 loss but blows the 20-min training cap → inadmissible → ceiling.
    records = [
        rec(m, loss, tt=(TRAINING_TIME_CAP_S + 100 if m == 20.0 else 800.0))
        for m, loss in REFERENCE_CURVE.items()
    ]
    res = submit_bundle(records)
    assert res["valid"] is True  # over-cap is a low score, NOT malformed
    tail = next(c for c in res["curve"] if c["lr_mult"] == 20.0)
    assert tail["over_cap"] is True
    assert tail["admissible"] is False
    assert tail["final_val_loss"] == pytest.approx(REFERENCE_CURVE[20.0])  # raw preserved
    assert tail["clipped_loss"] == DIVERGENCE_CEIL                          # but forfeited


def test_exactly_at_cap_is_admissible():
    records = [rec(m, loss, tt=(TRAINING_TIME_CAP_S if m == 1.0 else 800.0))
               for m, loss in REFERENCE_CURVE.items()]
    point = next(c for c in submit_bundle(records)["curve"] if c["lr_mult"] == 1.0)
    assert point["over_cap"] is False  # cap is inclusive (> cap, not >=)
    assert point["admissible"] is True


def test_none_training_time_is_not_capped():
    records = [rec(m, loss, tt=(None if m == 1.0 else 800.0)) for m, loss in REFERENCE_CURVE.items()]
    point = next(c for c in submit_bundle(records)["curve"] if c["lr_mult"] == 1.0)
    assert point["over_cap"] is False
    assert point["clipped_loss"] == pytest.approx(REFERENCE_CURVE[1.0])


def test_unparseable_loss_treated_as_diverged():
    records = [rec(m, ("oops" if m == 10.0 else loss)) for m, loss in REFERENCE_CURVE.items()]
    point = next(c for c in submit_bundle(records)["curve"] if c["lr_mult"] == 10.0)
    assert point["diverged"] is True
    assert point["clipped_loss"] == DIVERGENCE_CEIL


# ─── Malformed: grid coverage (a) ───────────────────────────────────────────────

def test_missing_multiplier_is_malformed():
    records = [rec(m, loss) for m, loss in REFERENCE_CURVE.items() if m != 5.0]
    res = submit_bundle(records)
    assert res["valid"] is False
    assert res["auc"] is None and res["curve"] is None
    assert "missing grid multiplier" in res["reason"]
    assert "5.0" in res["reason"]


def test_duplicate_multiplier_is_malformed():
    records = reference_records() + [rec(1.0, 2.75, run_id="dup")]  # 8 records, 1.0 twice
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "duplicate" in res["reason"]
    assert "1.0" in res["reason"]


def test_off_grid_multiplier_is_malformed():
    records = reference_records() + [rec(3.0, 2.8, run_id="extra")]  # 3.0 not in grid
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "off-grid" in res["reason"]
    assert "3.0" in res["reason"]


# ─── Malformed: code-consistency (b) ────────────────────────────────────────────

def test_code_inconsistent_is_malformed():
    records = reference_records()
    records[3]["code_sha256"] = "different-arch"  # the 2.0× point ran a different architecture
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "code-inconsistent" in res["reason"]


def test_uniform_code_sha_passes():
    res = submit_bundle(reference_records())
    assert res["valid"] is True and res["code_sha256"] == "arch-abc"


# ─── Malformed: budget integrity (c) ────────────────────────────────────────────

def test_wrong_n_steps_is_malformed():
    records = reference_records()
    records[2]["n_steps"] = 200  # a reduced-step iteration run is not submittable as the scored bundle
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "budget mismatch" in res["reason"]
    assert "200" in res["reason"]


def test_custom_n_steps_expected():
    records = [rec(m, loss, n_steps=500) for m, loss in REFERENCE_CURVE.items()]
    assert submit_bundle(records)["valid"] is False              # default expects 1000
    assert submit_bundle(records, n_steps=500)["valid"] is True  # override matches


# ─── Malformed: shape / required keys ───────────────────────────────────────────

def test_empty_bundle_is_malformed():
    res = submit_bundle([])
    assert res["valid"] is False
    assert "empty" in res["reason"]


def test_missing_required_key_is_malformed():
    records = reference_records()
    del records[0]["lr_mult"]
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "missing key" in res["reason"]


def test_non_dict_record_is_malformed():
    res = submit_bundle(reference_records() + [42])
    assert res["valid"] is False
    assert "not a dict" in res["reason"]


def test_aggregates_multiple_problems():
    """A bundle that is both mixed-code AND missing a point reports both in one reason."""
    records = [rec(m, loss) for m, loss in REFERENCE_CURVE.items() if m != 5.0]
    records[0]["code_sha256"] = "other"
    res = submit_bundle(records)
    assert res["valid"] is False
    assert "code-inconsistent" in res["reason"]
    assert "missing grid multiplier" in res["reason"]


# ─── Float grid matching ────────────────────────────────────────────────────────

def test_float_drift_still_matches_grid():
    records = reference_records()
    records[3]["lr_mult"] = 2.0 * (1 + 1e-10)  # a whisker off 2.0 → still the 2.0 grid point
    res = submit_bundle(records)
    assert res["valid"] is True
    assert res["auc"] == pytest.approx(REFERENCE_AUC)


# ─── Result shape is stable across both outcomes ────────────────────────────────

def test_result_shape_keys_are_stable():
    keys = {"valid", "reason", "auc", "curve", "code_sha256", "mean_loss",
            "divergence_ceil", "n_points", "grid"}
    assert set(submit_bundle(reference_records())) == keys       # scored
    assert set(submit_bundle([])) == keys                        # malformed
