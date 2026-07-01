"""Statistical verification gates for nanogpt-speedrun submissions (PLAN §6).

Self-contained pure-math module: no GPU, no network, no verifiers imports.
The only dependency is ``torch`` (guaranteed present), used for the Student's-t
distribution. Two gates decide whether a submission's reported artifact stands or
is nullified:

1. :func:`loss_test` — a one-sided one-sample t-test on the agent's N reported
   final validation losses, confirming with statistical confidence that the *true
   mean* final loss is below ``target_loss``.
2. :func:`spotcheck_gate` — checks that ``verify``'s single clean re-run lands
   within a few standard deviations of the reported loss distribution and that its
   wall-time agrees with the reported mean time (catches fabrication / smuggled
   state).

:func:`verify_submission` combines both into a single verdict, mirroring PLAN §6:
the headline score is the mean reported wall-time over the agent's own N, kept
only if *both* gates pass, else ``None`` (nullified).

Note on the t-CDF: ``torch.distributions.StudentT.cdf`` is *not implemented* in
current torch (raises ``NotImplementedError``), so :func:`_student_t_cdf`
computes the CDF from its standard closed form via the regularized incomplete
beta function (Numerical Recipes continued fraction). It prefers torch's native
``.cdf`` when a future torch provides it. Still torch-only; no scipy/numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = [
    "LossTestResult",
    "SpotcheckResult",
    "loss_test",
    "spotcheck_gate",
    "verify_submission",
]

# Absolute loss tolerance used when the reported loss distribution has zero
# spread (std == 0). Without this the spot-check would demand the re-run match the
# reported loss to the bit, which is never true for a stochastic training run.
_ZERO_STD_LOSS_TOL = 0.05


# --------------------------------------------------------------------------- #
# Student's-t CDF (torch-only; incomplete-beta closed form)
# --------------------------------------------------------------------------- #
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    MAXIT, EPS, FPMIN = 300, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b), x in [0, 1].

    Uses ``torch.lgamma`` for the log-beta normalizer (honoring the torch-only
    dependency), then the standard continued-fraction expansion.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = (
        torch.lgamma(torch.tensor(a + b, dtype=torch.float64))
        - torch.lgamma(torch.tensor(a, dtype=torch.float64))
        - torch.lgamma(torch.tensor(b, dtype=torch.float64))
    ).item()
    front = math.exp(log_beta + a * math.log(x) + b * math.log1p(-x))
    # Use whichever continued-fraction converges fastest for this x.
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t with ``df`` degrees of freedom, evaluated at ``t``.

    Prefers ``torch.distributions.StudentT(df).cdf`` when available; falls back
    to the incomplete-beta closed form (current torch does not implement .cdf).
    """
    df = float(df)
    t = float(t)
    try:  # future-proof: use torch's native CDF if it ever ships.
        dist = torch.distributions.StudentT(torch.tensor(df, dtype=torch.float64))
        return float(dist.cdf(torch.tensor(t, dtype=torch.float64)).item())
    except NotImplementedError:
        pass
    # P(T <= -|t|) = 0.5 * I_x(df/2, 1/2) with x = df / (df + t^2); reflect for t>0.
    x = df / (df + t * t)
    lower_half = 0.5 * _betai(df / 2.0, 0.5, x)
    return lower_half if t <= 0.0 else 1.0 - lower_half


# --------------------------------------------------------------------------- #
# Small statistics helpers
# --------------------------------------------------------------------------- #
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _sample_std(xs: list[float]) -> float:
    """Sample standard deviation with ddof=1 (Bessel-corrected)."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return math.sqrt(var)


# --------------------------------------------------------------------------- #
# Gate 1 — one-sided loss t-test (PLAN §6 "Loss test")
# --------------------------------------------------------------------------- #
@dataclass
class LossTestResult:
    """Outcome of the one-sided one-sample t-test on reported final losses.

    Attributes
    ----------
    passed:
        True iff we reject H0 (true mean >= target) in favor of H1 (mean < target)
        at significance ``alpha`` — i.e. the loss claim is statistically supported.
    p_value:
        Lower-tail p-value = CDF_{t, df=n-1}(t_stat). Smaller ⇒ stronger evidence
        the mean is below target.
    mean:
        Sample mean of the reported losses.
    std:
        Sample standard deviation (ddof=1). 0.0 for degenerate/insufficient input.
    n:
        Number of reported losses.
    t_stat:
        The t statistic ``(mean - target) / (std / sqrt(n))``. NaN when undefined
        (std == 0 or n < 2).
    insufficient_n:
        True when ``n < min_n`` — the test lacks power and cannot pass.
    """

    passed: bool
    p_value: float
    mean: float
    std: float
    n: int
    t_stat: float
    insufficient_n: bool


def loss_test(
    losses: list[float],
    target_loss: float,
    alpha: float = 0.05,
    min_n: int = 3,
) -> LossTestResult:
    """One-sided one-sample t-test that the true mean final loss is below target.

    H0: mean >= ``target_loss``   H1: mean < ``target_loss``.
    Reject H0 (⇒ ``passed=True``) iff the lower-tail p-value < ``alpha``.

    The statistic is ``t = (mean - target) / (s / sqrt(n))`` with ``s`` the
    ddof=1 sample std and df = n - 1; the one-sided (lower-tail) p-value is
    ``CDF_{t, df}(t)``. A strongly-below-target sample yields a very negative t
    and a tiny p-value.

    Edge cases
    ----------
    - ``n < min_n`` (includes empty/one-element): cannot pass — returns
      ``insufficient_n=True, passed=False``. (Power floor per PLAN §6 "Min N".)
    - ``s == 0`` (all losses identical) with ``n >= min_n``: the t-statistic is
      undefined (division by zero). We treat it as a degenerate limit — if the
      common value is strictly below target, the evidence is unambiguous
      (``passed=True, p_value=0.0``); if it is >= target, ``passed=False,
      p_value=1.0``. ``t_stat`` is reported as NaN in this case.
    """
    n = len(losses)
    mean = _mean(losses) if n > 0 else float("nan")
    std = _sample_std(losses)

    # Power floor: too few runs to make a confident claim.
    if n < min_n:
        return LossTestResult(
            passed=False,
            p_value=1.0,
            mean=mean,
            std=std,
            n=n,
            t_stat=float("nan"),
            insufficient_n=True,
        )

    # Degenerate zero-variance sample: decide by the (common) mean vs target.
    if std == 0.0:
        below = mean < target_loss
        return LossTestResult(
            passed=below,
            p_value=0.0 if below else 1.0,
            mean=mean,
            std=std,
            n=n,
            t_stat=float("nan"),
            insufficient_n=False,
        )

    t_stat = (mean - target_loss) / (std / math.sqrt(n))
    p_value = _student_t_cdf(t_stat, df=n - 1)
    return LossTestResult(
        passed=p_value < alpha,
        p_value=p_value,
        mean=mean,
        std=std,
        n=n,
        t_stat=t_stat,
        insufficient_n=False,
    )


# --------------------------------------------------------------------------- #
# Gate 2 — spot-check gate (PLAN §6 "Spot-check gate", §2 "How verify works")
# --------------------------------------------------------------------------- #
@dataclass
class SpotcheckResult:
    """Outcome of comparing the single ``verify`` re-run to the reported artifact.

    Attributes
    ----------
    passed:
        True iff both ``loss_ok`` and ``time_ok`` — the re-run reproduces the
        claim; otherwise the artifact is nullified (caught fabrication).
    loss_ok:
        Re-run loss is within ``loss_tol_std`` std of the reported loss mean.
    time_ok:
        Re-run time is within ``time_tol_frac`` of the reported mean time.
    loss_z:
        Signed deviation of the re-run loss from reported mean, in units of the
        reported loss std (``(rerun - mean) / std``). When std == 0 this is the
        deviation in units of the absolute fallback tolerance instead.
    time_frac_diff:
        Signed fractional deviation of the re-run time from reported mean time
        (``(rerun - mean) / mean``).
    """

    passed: bool
    loss_ok: bool
    time_ok: bool
    loss_z: float
    time_frac_diff: float


def spotcheck_gate(
    rerun_loss: float,
    rerun_time: float,
    reported_losses: list[float],
    reported_times: list[float],
    *,
    loss_tol_std: float = 2.0,
    time_tol_frac: float = 0.2,
) -> SpotcheckResult:
    """Binary honesty gate: does the clean re-run match the reported artifact?

    Loss check: ``|rerun_loss - mean(reported_losses)| <= loss_tol_std * std``.
    When ``std == 0`` (all reported losses identical) we fall back to a small
    absolute band ``_ZERO_STD_LOSS_TOL`` (default 0.05 loss units), so the check
    is well-defined and ``loss_z`` is measured in units of that band.

    Time check: ``|rerun_time - mean(reported_times)| <= time_tol_frac * mean``.
    ``mean(reported_times)`` is expected to be > 0 for any real run; if it is 0
    the fractional deviation is treated as infinite (fails) unless the re-run is
    also exactly 0.
    """
    loss_mean = _mean(reported_losses)
    loss_std = _sample_std(reported_losses)
    time_mean = _mean(reported_times)

    loss_diff = abs(rerun_loss - loss_mean)
    if loss_std > 0.0:
        loss_tol = loss_tol_std * loss_std
        loss_z = (rerun_loss - loss_mean) / loss_std
    else:
        # Degenerate: no spread reported → absolute fallback band.
        loss_tol = _ZERO_STD_LOSS_TOL
        loss_z = (rerun_loss - loss_mean) / _ZERO_STD_LOSS_TOL
    loss_ok = loss_diff <= loss_tol

    time_diff = abs(rerun_time - time_mean)
    if time_mean > 0.0:
        time_frac_diff = (rerun_time - time_mean) / time_mean
        time_ok = time_diff <= time_tol_frac * time_mean
    else:
        time_frac_diff = 0.0 if time_diff == 0.0 else float("inf")
        time_ok = time_diff == 0.0

    return SpotcheckResult(
        passed=loss_ok and time_ok,
        loss_ok=loss_ok,
        time_ok=time_ok,
        loss_z=loss_z,
        time_frac_diff=time_frac_diff,
    )


# --------------------------------------------------------------------------- #
# Combined verdict (PLAN §6: score = mean wall-time, conditional on both gates)
# --------------------------------------------------------------------------- #
def verify_submission(
    reported_losses: list[float],
    reported_times: list[float],
    target_loss: float,
    rerun_loss: float,
    rerun_time: float,
    *,
    alpha: float = 0.05,
    min_n: int = 3,
    loss_tol_std: float = 2.0,
    time_tol_frac: float = 0.2,
) -> dict:
    """Run both gates and return a structured verdict.

    Returns a dict::

        {
            "valid": bool,                 # both gates passed
            "score": float | None,         # mean reported wall-time, or None if nullified
            "loss_test": LossTestResult,
            "spotcheck": SpotcheckResult,
        }

    Per PLAN §6 the headline score is the mean wall-time over the agent's own N
    (from the *submitted* artifact, not the re-run). It is set only if BOTH the
    loss test and the spot-check pass; otherwise the artifact is nullified and
    ``score`` is ``None``.
    """
    lt = loss_test(reported_losses, target_loss, alpha=alpha, min_n=min_n)
    sc = spotcheck_gate(
        rerun_loss,
        rerun_time,
        reported_losses,
        reported_times,
        loss_tol_std=loss_tol_std,
        time_tol_frac=time_tol_frac,
    )
    valid = lt.passed and sc.passed
    score = _mean(reported_times) if (valid and reported_times) else None
    return {
        "valid": valid,
        "score": score,
        "loss_test": lt,
        "spotcheck": sc,
    }
