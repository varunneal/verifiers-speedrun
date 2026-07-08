"""Unit tests for the Track B AUC scorer (nanogpt_speedrun/auc.py).

Pure math, no GPU: the trapezoid integral over log(LR multiplier), the divergence clip
(None / NaN / inf / above-ceiling → the uniform-model ceiling ln(vocab)), order-insensitivity,
and the <2-point guard. These pin the scoring so a sweep of `(lr_mult, loss)` points maps to a
well-defined, lower-is-better score (PLAN §3).
"""

import math

import pytest

from nanogpt_speedrun.auc import (
    DIVERGENCE_CEIL,
    VOCAB_SIZE,
    auc_over_log_multiplier,
    clip_loss,
)

CEIL = DIVERGENCE_CEIL


# ─── The ceiling is ln(vocab) ──────────────────────────────────────────────────

def test_divergence_ceil_is_ln_vocab():
    assert VOCAB_SIZE == 4096
    assert DIVERGENCE_CEIL == pytest.approx(math.log(4096))
    assert DIVERGENCE_CEIL == pytest.approx(8.3178, abs=1e-3)


# ─── clip_loss: the divergence policy ──────────────────────────────────────────

@pytest.mark.parametrize(
    "loss,expected",
    [
        (2.7, 2.7),            # normal trained loss passes through untouched
        (0.0, 0.0),            # a (hypothetical) zero loss is finite and below ceil
        (CEIL, CEIL),          # exactly at the ceiling
        (CEIL + 1.0, CEIL),    # finite but above ceiling → clamped
        (20.0, CEIL),          # badly-but-finitely diverged → clamped
        (None, CEIL),          # crash/timeout: no result → treated as divergence
        (float("nan"), CEIL),  # blown-up loss → divergence
        (float("inf"), CEIL),  # +inf → divergence
        (float("-inf"), CEIL), # -inf is non-finite → divergence (clamped, not passed through)
    ],
)
def test_clip_loss(loss, expected):
    assert clip_loss(loss) == pytest.approx(expected)


def test_clip_loss_custom_ceiling():
    assert clip_loss(None, ceil=5.0) == 5.0
    assert clip_loss(9.9, ceil=5.0) == 5.0
    assert clip_loss(4.2, ceil=5.0) == 4.2


# ─── auc_over_log_multiplier: the trapezoid integral ───────────────────────────

def test_flat_curve_equals_loss_times_log_range():
    # Constant loss c over [m0, m1] ⇒ area = c * (ln m1 - ln m0).
    pts = [(1.0, 3.0), (10.0, 3.0)]
    assert auc_over_log_multiplier(pts) == pytest.approx(3.0 * (math.log(10) - math.log(1)))


def test_two_point_trapezoid():
    # area = 0.5*(y0+y1)*(x1-x0) with x = ln(m).
    pts = [(1.0, 2.0), (2.0, 4.0)]
    expected = 0.5 * (2.0 + 4.0) * (math.log(2.0) - math.log(1.0))
    assert auc_over_log_multiplier(pts) == pytest.approx(expected)


def test_geometric_grid_multi_segment():
    # A geometric grid is EQUALLY spaced in log-x, so each segment has width ln(step). Verify the
    # sum against an explicit trapezoid computation.
    pts = [(0.5, 3.0), (1.0, 2.5), (2.0, 2.7), (4.0, 3.5)]
    xs = [math.log(m) for m, _ in pts]
    ys = [l for _, l in pts]
    expected = sum(0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(pts) - 1))
    assert auc_over_log_multiplier(pts) == pytest.approx(expected)


def test_order_insensitive():
    ordered = [(0.1, 3.2), (1.0, 2.7), (10.0, 4.0)]
    shuffled = [(10.0, 4.0), (0.1, 3.2), (1.0, 2.7)]
    assert auc_over_log_multiplier(shuffled) == pytest.approx(auc_over_log_multiplier(ordered))


def test_diverged_tail_uses_ceiling():
    # A NaN/None tail point contributes as if its loss were the ceiling.
    finite = [(1.0, 2.7), (10.0, CEIL)]
    with_nan = [(1.0, 2.7), (10.0, float("nan"))]
    with_none = [(1.0, 2.7), (10.0, None)]
    ref = auc_over_log_multiplier(finite)
    assert auc_over_log_multiplier(with_nan) == pytest.approx(ref)
    assert auc_over_log_multiplier(with_none) == pytest.approx(ref)


def test_lower_auc_is_better_and_flatter():
    # A flat, low architecture should score below a spiky one on the same grid — the whole point of
    # the metric (low loss AND LR-robust).
    grid = [0.1, 0.5, 1.0, 2.0, 10.0]
    robust = auc_over_log_multiplier([(m, 2.7) for m in grid])
    # Same best-case loss at 1×, but diverges at the tails.
    fragile = auc_over_log_multiplier(
        [(0.1, 5.0), (0.5, 3.2), (1.0, 2.7), (2.0, 3.4), (10.0, CEIL)]
    )
    assert robust < fragile


def test_duplicate_multiplier_zero_width_segment():
    # A repeated multiplier is a zero-width segment (0 area); it must not raise or corrupt the total.
    pts = [(1.0, 2.0), (1.0, 9.0), (2.0, 4.0)]
    # Only the (1.0->2.0) segment has width; the two x=ln(1)=0 points add a zero-width segment.
    assert auc_over_log_multiplier(pts) == pytest.approx(auc_over_log_multiplier([(1.0, 2.0), (1.0, 9.0), (2.0, 4.0)]))
    assert math.isfinite(auc_over_log_multiplier(pts))


# ─── Guards ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pts", [[], [(1.0, 2.7)]])
def test_fewer_than_two_points_raises(pts):
    with pytest.raises(ValueError, match=">=2 points"):
        auc_over_log_multiplier(pts)


def test_nonpositive_and_none_multipliers_dropped():
    # Multipliers <=0 / None are invalid (we integrate over log(m)); they're dropped, and if too few
    # valid points remain it raises.
    with pytest.raises(ValueError, match=">=2 points"):
        auc_over_log_multiplier([(0.0, 2.7), (-1.0, 2.7), (None, 2.7), (1.0, 2.7)])
    # With two valid points it computes over just those.
    pts = [(0.0, 9.9), (1.0, 2.0), (2.0, 4.0)]
    assert auc_over_log_multiplier(pts) == pytest.approx(auc_over_log_multiplier([(1.0, 2.0), (2.0, 4.0)]))
