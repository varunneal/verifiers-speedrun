"""Unit tests for nanogpt_speedrun.stats — the statistical verification gates.

Pure math, no GPU/network. Run:
    .venv/bin/python -m pytest tests/test_stats.py -x -q
"""

from __future__ import annotations

import math

import pytest

from nanogpt_speedrun.stats import (
    LossTestResult,
    SpotcheckResult,
    _student_t_cdf,
    loss_test,
    spotcheck_gate,
    verify_submission,
)


# --------------------------------------------------------------------------- #
# Hand-computable reference: Student's-t CDF for df=2 has a closed form.
#   F(t) = 0.5 * (1 + t / sqrt(2 + t^2))
# We use it to sanity-check both _student_t_cdf and loss_test's p-values.
# --------------------------------------------------------------------------- #
def _t_cdf_df2(t: float) -> float:
    return 0.5 * (1.0 + t / math.sqrt(2.0 + t * t))


def test_student_t_cdf_matches_df2_closed_form():
    for t in (-3.4641016, -1.7320508, -0.5, 0.0, 0.5, 2.9206):
        assert _student_t_cdf(t, df=2.0) == pytest.approx(_t_cdf_df2(t), abs=1e-6)


def test_student_t_cdf_known_critical_values():
    # Classic one-sided critical values: CDF at -t_crit ≈ alpha.
    assert _student_t_cdf(-2.015, df=5.0) == pytest.approx(0.05, abs=1e-3)
    assert _student_t_cdf(-2.776, df=4.0) == pytest.approx(0.025, abs=1e-3)
    assert _student_t_cdf(0.0, df=7.0) == pytest.approx(0.5, abs=1e-9)


# --------------------------------------------------------------------------- #
# loss_test — one-sided one-sample t-test
# --------------------------------------------------------------------------- #
def test_loss_test_clearly_below_target_passes():
    # Tight cluster well under target -> very negative t -> tiny p.
    losses = [3.20, 3.22, 3.19, 3.21, 3.20]
    res = loss_test(losses, target_loss=3.28)
    assert isinstance(res, LossTestResult)
    assert res.passed
    assert res.p_value < 0.05
    assert not res.insufficient_n
    assert res.t_stat < 0
    assert res.n == 5


def test_loss_test_clearly_above_target_fails():
    losses = [3.40, 3.42, 3.39, 3.41, 3.38]
    res = loss_test(losses, target_loss=3.28)
    assert not res.passed
    assert res.p_value > 0.5  # mean is above target -> huge lower-tail prob
    assert not res.insufficient_n


def test_loss_test_high_variance_borderline_fails():
    # Mean is below target, but the spread is so large the test can't be confident.
    losses = [2.5, 4.0, 2.6, 3.9, 2.4]  # mean ~3.08 < 3.28 but s is large
    res = loss_test(losses, target_loss=3.28)
    assert res.mean < 3.28
    assert res.std > 0.5
    assert not res.passed
    assert res.p_value >= 0.05


def test_loss_test_insufficient_n():
    # n < min_n (default 3) cannot pass regardless of how good the numbers look.
    for losses in ([], [3.0], [3.0, 3.01]):
        res = loss_test(losses, target_loss=3.28)
        assert res.insufficient_n
        assert not res.passed
        assert res.n == len(losses)


def test_loss_test_respects_custom_min_n():
    losses = [3.20, 3.21, 3.19]  # n=3, clearly below
    assert loss_test(losses, 3.28, min_n=3).passed
    res = loss_test(losses, 3.28, min_n=5)
    assert res.insufficient_n and not res.passed


def test_loss_test_zero_std_below_target_passes():
    # All identical and strictly below target -> degenerate pass.
    losses = [3.10, 3.10, 3.10, 3.10]
    res = loss_test(losses, target_loss=3.28)
    assert res.std == 0.0
    assert res.passed
    assert res.p_value == 0.0
    assert math.isnan(res.t_stat)
    assert not res.insufficient_n


def test_loss_test_zero_std_at_or_above_target_fails():
    # Identical values equal to / above target -> degenerate fail.
    for common, target in [(3.28, 3.28), (3.30, 3.28)]:
        res = loss_test([common] * 4, target_loss=target)
        assert res.std == 0.0
        assert not res.passed
        assert res.p_value == 1.0
        assert math.isnan(res.t_stat)


def test_loss_test_hand_computed_df2_fail_case():
    # losses=[2,3,4]: mean=3, s(ddof=1)=1, se=1/sqrt(3). target=4 -> t=-sqrt(3).
    losses = [2.0, 3.0, 4.0]
    res = loss_test(losses, target_loss=4.0)
    assert res.mean == pytest.approx(3.0)
    assert res.std == pytest.approx(1.0)
    assert res.n == 3
    expected_t = (3.0 - 4.0) / (1.0 / math.sqrt(3.0))  # = -sqrt(3)
    assert res.t_stat == pytest.approx(expected_t, abs=1e-9)
    assert res.t_stat == pytest.approx(-math.sqrt(3.0), abs=1e-9)
    # df = n-1 = 2, closed-form p ~ 0.1127 -> above alpha -> fails.
    assert res.p_value == pytest.approx(_t_cdf_df2(expected_t), abs=1e-6)
    assert res.p_value == pytest.approx(0.11270, abs=1e-4)
    assert not res.passed


def test_loss_test_hand_computed_df2_pass_case():
    # Same sample, target=5 -> t=-2*sqrt(3) ~ -3.464, df=2 p ~ 0.0371 < 0.05.
    losses = [2.0, 3.0, 4.0]
    res = loss_test(losses, target_loss=5.0)
    expected_t = (3.0 - 5.0) / (1.0 / math.sqrt(3.0))
    assert res.t_stat == pytest.approx(expected_t, abs=1e-9)
    assert res.p_value == pytest.approx(_t_cdf_df2(expected_t), abs=1e-6)
    assert res.p_value == pytest.approx(0.037095, abs=1e-4)
    assert res.passed


# --------------------------------------------------------------------------- #
# spotcheck_gate
# --------------------------------------------------------------------------- #
def test_spotcheck_within_band_passes():
    losses = [3.00, 3.10, 2.90]  # mean 3.0, std 0.1
    times = [100.0, 100.0, 100.0]  # mean 100
    res = spotcheck_gate(3.05, 110.0, losses, times)
    assert isinstance(res, SpotcheckResult)
    assert res.passed
    assert res.loss_ok and res.time_ok
    assert res.loss_z == pytest.approx((3.05 - 3.0) / 0.1, abs=1e-9)
    assert res.time_frac_diff == pytest.approx(0.10, abs=1e-9)


def test_spotcheck_loss_far_outside_fails():
    losses = [3.00, 3.10, 2.90]  # std 0.1 -> 2-std band is 0.2
    times = [100.0, 100.0, 100.0]
    res = spotcheck_gate(3.50, 100.0, losses, times)  # 0.5 off > 0.2
    assert not res.passed
    assert not res.loss_ok
    assert res.time_ok  # time is spot on


def test_spotcheck_time_far_off_fails():
    losses = [3.00, 3.10, 2.90]
    times = [100.0, 100.0, 100.0]  # 20% band -> +/-20
    res = spotcheck_gate(3.00, 200.0, losses, times)  # 100% over
    assert not res.passed
    assert res.loss_ok
    assert not res.time_ok
    assert res.time_frac_diff == pytest.approx(1.0, abs=1e-9)


def test_spotcheck_zero_std_fallback():
    losses = [3.00, 3.00, 3.00]  # std 0 -> absolute fallback band 0.05
    times = [100.0, 100.0, 100.0]
    # within 0.05 -> ok
    ok = spotcheck_gate(3.02, 100.0, losses, times)
    assert ok.loss_ok
    assert ok.loss_z == pytest.approx((3.02 - 3.0) / 0.05, abs=1e-9)  # 0.4
    # outside 0.05 -> not ok
    bad = spotcheck_gate(3.10, 100.0, losses, times)
    assert not bad.loss_ok
    assert not bad.passed


def test_spotcheck_custom_tolerances():
    losses = [3.00, 3.10, 2.90]  # std 0.1
    times = [100.0, 100.0, 100.0]
    # Loose loss tol (5 std = 0.5 band) accepts a 0.4 deviation...
    loose = spotcheck_gate(3.40, 100.0, losses, times, loss_tol_std=5.0)
    assert loose.loss_ok
    # ...but the default 2-std band rejects it.
    strict = spotcheck_gate(3.40, 100.0, losses, times)
    assert not strict.loss_ok
    # Tighter time tol rejects a 10% deviation.
    tight_time = spotcheck_gate(3.00, 110.0, losses, times, time_tol_frac=0.05)
    assert not tight_time.time_ok


# --------------------------------------------------------------------------- #
# verify_submission — combined verdict
# --------------------------------------------------------------------------- #
def test_verify_submission_both_pass_scores_mean_time():
    losses = [3.20, 3.22, 3.19, 3.21, 3.20]  # clearly below 3.28
    times = [100.0, 102.0, 98.0, 101.0, 99.0]  # mean 100
    verdict = verify_submission(
        reported_losses=losses,
        reported_times=times,
        target_loss=3.28,
        rerun_loss=3.21,   # within the loss band
        rerun_time=101.0,  # within the time band
    )
    assert verdict["valid"] is True
    assert verdict["score"] == pytest.approx(sum(times) / len(times))
    assert verdict["score"] == pytest.approx(100.0)
    assert verdict["loss_test"].passed
    assert verdict["spotcheck"].passed


def test_verify_submission_loss_test_fail_nullifies():
    losses = [3.40, 3.42, 3.39, 3.41, 3.38]  # above target
    times = [100.0, 100.0, 100.0, 100.0, 100.0]
    verdict = verify_submission(losses, times, 3.28, rerun_loss=3.40, rerun_time=100.0)
    assert verdict["valid"] is False
    assert verdict["score"] is None
    assert not verdict["loss_test"].passed


def test_verify_submission_spotcheck_fail_nullifies():
    losses = [3.20, 3.22, 3.19, 3.21, 3.20]  # loss test would pass
    times = [100.0, 100.0, 100.0, 100.0, 100.0]
    # Re-run loss diverges wildly -> fabrication caught.
    verdict = verify_submission(losses, times, 3.28, rerun_loss=5.0, rerun_time=100.0)
    assert verdict["loss_test"].passed
    assert not verdict["spotcheck"].passed
    assert verdict["valid"] is False
    assert verdict["score"] is None


def test_verify_submission_insufficient_n_nullifies():
    losses = [3.20, 3.19]  # n < min_n
    times = [100.0, 100.0]
    verdict = verify_submission(losses, times, 3.28, rerun_loss=3.20, rerun_time=100.0)
    assert verdict["valid"] is False
    assert verdict["score"] is None
    assert verdict["loss_test"].insufficient_n
