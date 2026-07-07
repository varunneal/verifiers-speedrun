"""Regression guard for the batched-Muon bit-exactness invariant (frozen_optimizer.py / baseline.py).

`muon_step_stacked` stacks same-shape params into ONE compiled bmm instead of ~72 per-param
Newton-Schulz calls (the throughput optimization). Its correctness rests on a claim that the
batched update is *identical* to the per-param update — each param depends only on its own
grad+momentum, so batching order can't change it. That claim was previously verified only ad-hoc;
this test captures it in the suite so a regression (e.g. the transpose-back bug the docstring warns
about) is caught on CPU, cheaply, before any GPU run leans on it.

The Track B frozen definition now lives in `frozen_optimizer.py` (the reference `train.py` imports
it); `baseline.py` keeps its own inline copy, so comparing the two also guards against drift.
`frozen_optimizer.py` is CPU-importable, but `baseline.py` runs CUDA at import — so we uniformly
extract the actual `muon_step_stacked` source via AST (dropping @torch.compile for eager CPU
execution) and compare each to an INDEPENDENT per-param reference implemented here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

_PKG = Path(__file__).resolve().parent.parent / "nanogpt_speedrun"
_SOURCES = {"frozen_optimizer.py": _PKG / "frozen_optimizer.py", "baseline.py": _PKG / "baseline.py"}


def _load_function(path: Path, name: str):
    """Extract a top-level function from a source file and exec it eagerly (no decorators).

    Drops the decorator list so `@torch.compile` doesn't run — we want the eager numerics, which
    the compiled version must match. Provides `torch` / `Tensor` for the evaluated annotations.
    """
    src = path.read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.decorator_list = []
            module = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(module)
            ns: dict = {"torch": torch, "Tensor": torch.Tensor}
            exec(compile(module, str(path), "exec"), ns)  # noqa: S102 - trusted first-party source
            return ns[name]
    raise AssertionError(f"function {name!r} not found at top level of {path}")


def _muon_update_reference(grad: torch.Tensor, momentum: torch.Tensor, mu: float):
    """Independent PER-PARAM Muon update (canonical modded-nanoGPT Newton-Schulz).

    Momentum + nesterov + 12 Newton-Schulz iterations (coeffs 2, -1.5, 0.5) + shape rescale. `tall`
    is read from the ORIGINAL shape and the transpose is undone symmetrically — the correct handling
    the batched version must reproduce for rows>cols. Non-mutating (clones inputs).
    """
    grad = grad.clone()
    momentum = momentum.lerp(grad, 1 - mu)          # momentum ← mu·momentum + (1-mu)·grad
    update = grad.lerp(momentum, mu)                # nesterov: (1-mu)·grad + mu·momentum
    r, c = update.size(-2), update.size(-1)
    X = update.bfloat16()
    tall = r > c
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        A = X @ X.mT
        B = -1.5 * A + 0.5 * A @ A
        X = 2.0 * X + B @ X
    if tall:
        X = X.mT
    X = X * (max(1, r / c) ** 0.5)
    return X, momentum


# (rows, cols): square, tall (rows>cols, exercises the transpose-back), wide (rows<cols).
_SHAPES = [(64, 64), (96, 64), (64, 96)]


def _make_batch(n: int, r: int, c: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    grads = torch.randn(n, r, c, generator=g, dtype=torch.float32).bfloat16()
    moms = torch.randn(n, r, c, generator=g, dtype=torch.float32).bfloat16()
    return grads, moms


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


@pytest.mark.parametrize("fname", list(_SOURCES))
@pytest.mark.parametrize("r,c", _SHAPES)
def test_batched_matches_per_param_reference(fname, r, c):
    """Each slice of the batched update equals the independent per-param reference (bit-exact)."""
    muon_step_stacked = _load_function(_SOURCES[fname], "muon_step_stacked")
    mu = 0.95
    n = 3
    grads, moms = _make_batch(n, r, c, seed=1234 + r * 100 + c)

    # The batched impl mutates its inputs in place → clone before calling.
    upd_batched, moms_batched = muon_step_stacked(grads.clone(), moms.clone(), mu)

    for i in range(n):
        upd_ref, mom_ref = _muon_update_reference(grads[i], moms[i], mu)
        assert _max_abs_diff(upd_batched[i], upd_ref) == 0.0, (
            f"{fname} shape=({r},{c}) slice {i}: update differs from per-param reference"
        )
        assert _max_abs_diff(moms_batched[i], mom_ref) == 0.0, (
            f"{fname} shape=({r},{c}) slice {i}: momentum differs from per-param reference"
        )


@pytest.mark.parametrize("fname", list(_SOURCES))
@pytest.mark.parametrize("r,c", _SHAPES)
def test_batching_is_order_independent(fname, r, c):
    """A param's result is identical whether stacked with others or run alone (no cross-contamination)."""
    muon_step_stacked = _load_function(_SOURCES[fname], "muon_step_stacked")
    mu = 0.95
    n = 4
    grads, moms = _make_batch(n, r, c, seed=99 + r + c)

    upd_all, moms_all = muon_step_stacked(grads.clone(), moms.clone(), mu)
    for i in range(n):
        upd_i, moms_i = muon_step_stacked(grads[i : i + 1].clone(), moms[i : i + 1].clone(), mu)
        assert _max_abs_diff(upd_all[i], upd_i[0]) == 0.0, f"{fname} ({r},{c}) slice {i}: update batch-dependent"
        assert _max_abs_diff(moms_all[i], moms_i[0]) == 0.0, f"{fname} ({r},{c}) slice {i}: momentum batch-dependent"


def test_frozen_optimizer_and_baseline_muon_agree():
    """The frozen muon_step_stacked (frozen_optimizer.py, used by the reference train.py) and
    baseline.py's inline copy produce identical results — guards the two copies against drift."""
    f_frozen = _load_function(_SOURCES["frozen_optimizer.py"], "muon_step_stacked")
    f_base = _load_function(_SOURCES["baseline.py"], "muon_step_stacked")
    mu = 0.95
    for r, c in _SHAPES:
        grads, moms = _make_batch(3, r, c, seed=7 + r + c)
        u1, m1 = f_frozen(grads.clone(), moms.clone(), mu)
        u2, m2 = f_base(grads.clone(), moms.clone(), mu)
        assert _max_abs_diff(u1, u2) == 0.0, f"frozen vs baseline update differ at ({r},{c})"
        assert _max_abs_diff(m1, m2) == 0.0, f"frozen vs baseline momentum differ at ({r},{c})"
