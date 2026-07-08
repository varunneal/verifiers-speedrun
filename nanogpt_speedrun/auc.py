"""Track B scoring: area under the LR-sensitivity curve (PLAN.md §3, ROADMAP Phase 3).

Track B measures an architecture's *learning-rate robustness*. We run the agent's architecture at
a held-out grid of LR multipliers (each scaling ALL base LRs uniformly — the runner-injected
``LR_MULT``), read the final val loss @ the fixed step budget at each point, and integrate that
loss over ``log(multiplier)``. **Lower AUC = better AND more LR-robust** — a good architecture is
both low-loss at its best LR and flat across the sweep (doesn't fall apart when the LR is off).

This module is pure math (no torch / asyncio / GPU) so the integral + the divergence policy are
trivially unit-testable. The sweep itself (running the points) lives in ``training.run_sweep``; this
just turns its ``(lr_mult, loss)`` points into a score.

Divergence policy (PLAN §3): at large multipliers a run blows up (e.g. 10× → embed LR 7.0 → NaN/inf
loss, or a CUDA crash → no result → ``loss=None``). Left as-is the integral would be undefined. We
CLIP any non-finite / missing / above-ceiling loss to ``DIVERGENCE_CEIL = ln(vocab) ≈ 8.32`` — the
loss of a uniform-random model (our measured step-0 val is 8.48, right at this scale) — so a diverged
point contributes a large-but-finite penalty and the AUC stays well-defined.
"""

from __future__ import annotations

import math

# Vocabulary size of the sp4096 tokenizer (frozen_runner.VOCAB_SIZE / the data). Mirrored here as a
# literal so this scoring module stays torch-free and importable anywhere.
VOCAB_SIZE = 4096

# The divergence ceiling: the cross-entropy of a uniform-random model over the vocabulary, ln(V).
# A diverged / crashed / missing point clips to this so the integral is finite (PLAN §3). ≈ 8.317
# for V=4096; the measured untrained step-0 val loss is ~8.48, i.e. this ceiling is the right scale.
DIVERGENCE_CEIL = math.log(VOCAB_SIZE)


def clip_loss(loss: float | None, ceil: float = DIVERGENCE_CEIL) -> float:
    """Map one point's final val loss to a finite y-value, applying the divergence policy.

    ``None`` (crash / timeout before ``finish()`` emitted a result) and non-finite values (``NaN`` /
    ``±inf`` from a blown-up run) both count as divergence → ``ceil``. A finite loss ABOVE the ceiling
    (a badly-but-not-catastrophically diverged run) is also clamped to ``ceil``, so no single point
    can dominate the integral. A normal trained loss (~2.7) is far below ``ceil`` and passes through.
    """
    if loss is None or not math.isfinite(loss):
        return ceil
    return min(loss, ceil)


def auc_over_log_multiplier(
    points: list[tuple[float, float | None]], ceil: float = DIVERGENCE_CEIL
) -> float:
    """Trapezoid integral of the (clipped) final val loss over ``log(LR multiplier)`` — the Track B score.

    Args:
        points: ``(lr_mult, final_val_loss)`` pairs from the sweep. Order-insensitive (sorted by
            multiplier internally). Multipliers must be > 0 (we integrate over their log); any point
            with a non-positive / ``None`` multiplier is dropped. Losses are passed through
            ``clip_loss`` (``None`` / ``NaN`` / ``inf`` / above-ceiling → ``ceil``).
        ceil: the divergence ceiling passed to ``clip_loss`` (default ``DIVERGENCE_CEIL``).

    Returns:
        The trapezoidal area under loss-vs-log(multiplier). LOWER is better (both lower loss and
        flatter = more LR-robust). Comparisons are only meaningful across sweeps that share the same
        multiplier grid (the x-range sets the integral's scale).

    Raises:
        ValueError: if fewer than two points have a valid (positive) multiplier — a trapezoid needs
            at least two abscissae. Duplicate multipliers (zero-width segments) contribute 0 area,
            which is harmless but usually indicates a grid mistake.
    """
    valid = [(m, l) for (m, l) in points if m is not None and m > 0]
    if len(valid) < 2:
        raise ValueError(
            f"auc_over_log_multiplier needs >=2 points with a positive multiplier, got {len(valid)} "
            f"(from {len(points)} input points)"
        )
    valid.sort(key=lambda p: p[0])
    xs = [math.log(m) for (m, _) in valid]
    ys = [clip_loss(l, ceil) for (_, l) in valid]

    area = 0.0
    for i in range(len(valid) - 1):
        area += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
    return area


__all__ = ["VOCAB_SIZE", "DIVERGENCE_CEIL", "clip_loss", "auc_over_log_multiplier"]
