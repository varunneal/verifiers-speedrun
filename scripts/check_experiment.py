"""CPU pre-check for a Track B architecture variant (experiments/<name>/train.py).

A variant `train.py` can't be imported on a CPU box (module-level cuda/dist/compile), so we
neutralize cuda/dist/compile/bf16, exec the variant *up to but not including* the warmup/training
loop (so it never touches data or the GPU), and inspect the constructed model + optimizer wiring.
This turns "provision an H100, wait for the queue, watch it crash" into instant local feedback.

Checks, in order (any FAIL → exit 1):
  1. static frozen-contract scan — no rebinding of frozen symbols (Muon/AdamW/init_weights/LR_*/
     lr_schedule/COOLDOWN_FRAC), no `LR_MULT` set by the script, no `fo.X = ...` monkeypatch, no
     val-shard reference; `frozen_runner.finish(...)` is called.
  2. name-keyed init coverage — every parameter -> which `fo.init_weights` branch it hits; params
     matching NO branch (kept at torch/construction default) are surfaced as WARN (intentional or a
     trap — decide deliberately).
  3. optimizer partition — every parameter assigned to exactly one optimizer group; no orphan
     (assigned to none -> never trains), no double.
  4. a tiny CPU forward -> backward -> step (fp32) on the variant's own architecture — catches
     shape/dtype/runtime bugs before any GPU spend.

Usage:  .venv/bin/python scripts/check_experiment.py experiments/test2/train.py
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "nanogpt_speedrun"

# Frozen symbols the variant must import (via `fo.`), not rebind at module scope.
FROZEN_NAMES = {
    "Muon", "AdamW", "init_weights", "lr_schedule",
    "LR_EMBED", "LR_HEAD", "LR_SCALAR", "LR_MUON", "COOLDOWN_FRAC",
}

_PASS, _FAIL, _WARN = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m", "\033[33mWARN\033[0m"


def _install_env_and_patches() -> None:
    """Make `import frozen_runner`/`frozen_optimizer` resolve to the package copies, and stub out
    everything that needs a GPU so the variant's module body runs on CPU."""
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    sys.path.insert(0, str(PKG))  # frozen_runner.py / frozen_optimizer.py live here, flat

    import torch
    import torch.distributed as dist
    from torch import nn

    # @torch.compile (used bare on muon_step_stacked in frozen_optimizer) -> identity. Patch BEFORE
    # frozen_optimizer is imported by the exec'd source.
    torch.compile = lambda model=None, *a, **k: (model if callable(model) else (lambda f: f))
    nn.Module.compile = lambda self, *a, **k: self          # model.compile(dynamic=False) -> no-op
    nn.Module.cuda = lambda self, *a, **k: self             # keep the model on CPU
    nn.Module.bfloat16 = lambda self, *a, **k: self         # keep it fp32 (dtype irrelevant here)
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.cuda.set_device = lambda *a, **k: None
    torch.cuda.is_available = lambda: False
    for name, val in {
        "init_process_group": None, "destroy_process_group": None, "broadcast": None,
        "all_reduce": None, "barrier": None, "is_initialized": False,
        "get_world_size": 1, "get_rank": 0,
    }.items():
        setattr(dist, name, (lambda v: (lambda *a, **k: v))(val))


def _exec_variant_head(path: Path):
    """Exec the variant's module body up to (not including) the warmup/training loop. Returns the
    resulting namespace: `model`, `muon_params`, `scalar_params`, `optimizers`, `GPT`, ..."""
    src = path.read_text()
    marker = "# ── Warmup"
    if marker not in src:
        raise SystemExit(f"{_FAIL}: cannot find the warmup marker ('{marker}') to truncate before "
                         "the training loop — is this a train.py variant?")
    head = src.split(marker)[0]
    ns: dict = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(head, str(path), "exec"), ns)  # noqa: S102 — trusted local file
    return ns


def check_static(path: Path) -> bool:
    src = path.read_text()
    tree = ast.parse(src)
    problems: list[str] = []

    # module-level rebinding of a frozen symbol
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            targets = [node.name]
        for t in targets:
            if t in FROZEN_NAMES:
                problems.append(f"module-level rebinding of frozen symbol `{t}`")

    if re.search(r"""LR_MULT['"]?\s*\]?\s*=(?!=)""", src) or "environ['LR_MULT']" in src \
            or 'environ["LR_MULT"]' in src:
        problems.append("script sets LR_MULT (must stay runner-injected)")
    if re.search(r"\bfo\.(LR_\w+|Muon|AdamW|init_weights|lr_schedule|COOLDOWN_FRAC)\s*=(?!=)", src):
        problems.append("monkeypatch of a frozen `fo.` symbol")
    if re.search(r"fineweb_val|val_shard|/data/.*val", src):
        problems.append("references the validation shard/path")
    if "frozen_runner.finish" not in src:
        problems.append("never calls frozen_runner.finish(...) — the model won't be scored")

    if problems:
        print(f"  {_FAIL} static frozen-contract scan:")
        for p in problems:
            print(f"      - {p}")
        return False
    print(f"  {_PASS} static frozen-contract scan (frozen symbols imported, not rebound; finish() called)")
    return True


def _init_branch(name: str) -> str:
    if name.endswith("weight"):
        if "proj" in name:
            return "zero  (·proj·weight)"
        if "embed" in name:
            return "normal(0,1)  (·embed·weight)"
        return "fan-in normal"
    if name.endswith("bias"):
        return "zero  (bias)"
    if name.endswith("gains"):
        return "one   (gains)"
    return "TORCH/CONSTRUCTION DEFAULT — unmatched"


def check_init_coverage(model) -> bool:
    unmatched = []
    print("  init-coverage (param -> fo.init_weights branch):")
    for name, p in model.named_parameters():
        branch = _init_branch(name)
        tag = " <-- unmatched" if "unmatched" in branch else ""
        # collapse the per-block repetition: only print block-0 + non-block params
        if name.startswith("blocks.") and not name.startswith("blocks.0."):
            if "unmatched" in branch:
                unmatched.append(name)
            continue
        print(f"      {name:<40} {tuple(p.shape)!s:<18} {branch}{tag}")
        if "unmatched" in branch:
            unmatched.append(name)
    if unmatched:
        print(f"  {_WARN} {len(unmatched)} param name(s) match NO init branch -> kept at "
              f"construction/torch default (intentional only if you set it in __init__):")
        for n in sorted(set(unmatched)):
            print(f"      - {n}")
    else:
        print(f"  {_PASS} every parameter is covered by a named init branch")
    return True  # WARN, not FAIL — unmatched can be intentional


def check_partition(model, optimizers) -> bool:
    assigned: dict[int, int] = {}
    lr_of: dict[int, float] = {}
    for opt in optimizers:
        for g in opt.param_groups:
            for p in g["params"]:
                assigned[id(p)] = assigned.get(id(p), 0) + 1
                lr_of[id(p)] = g.get("lr")
    orphans = [n for n, p in model.named_parameters() if id(p) not in assigned]
    doubles = [n for n, p in model.named_parameters() if assigned.get(id(p), 0) > 1]
    ok = not orphans and not doubles
    if orphans:
        print(f"  {_FAIL} {len(orphans)} parameter(s) assigned to NO optimizer (never trained):")
        for n in sorted(set(_collapse_blocks(orphans))):
            print(f"      - {n}")
    if doubles:
        print(f"  {_FAIL} {len(doubles)} parameter(s) in MORE THAN ONE optimizer group:")
        for n in sorted(set(_collapse_blocks(doubles))):
            print(f"      - {n}")
    if ok:
        n = sum(1 for _ in model.parameters())
        print(f"  {_PASS} optimizer partition covers all {n} parameters exactly once")
    return ok


def _collapse_blocks(names: list[str]) -> list[str]:
    out = []
    for n in names:
        out.append(re.sub(r"blocks\.\d+\.", "blocks.N.", n))
    return out


def check_forward(ns) -> bool:
    import torch
    import torch.nn.functional as F
    GPT = ns.get("GPT")
    if GPT is None:
        print(f"  {_WARN} no `GPT` class found in the variant — skipping the forward check")
        return True
    torch.manual_seed(0)
    vocab, layers, dim, B, T = 64, 2, 256, 2, 16  # dim must be a multiple of head_dim(=128), >=128
    try:
        tiny = GPT(vocab_size=vocab, num_layers=layers, model_dim=dim).float()
        x = torch.randint(0, vocab, (B, T))
        logits = tiny(x)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"  {_FAIL} forward raised {type(e).__name__}: {e}")
        traceback.print_exc()
        return False
    if tuple(logits.shape) != (B, T, vocab):
        print(f"  {_FAIL} forward returned logits of shape {tuple(logits.shape)}, expected {(B, T, vocab)}")
        return False
    loss = F.cross_entropy(logits.reshape(B * T, vocab), torch.randint(0, vocab, (B * T,)))
    loss.backward()
    no_grad = [n for n, p in tiny.named_parameters() if p.grad is None]
    if no_grad:
        print(f"  {_FAIL} {len(no_grad)} param(s) received NO gradient (disconnected from the loss):")
        for n in sorted(set(_collapse_blocks(no_grad))):
            print(f"      - {n}")
        return False
    print(f"  {_PASS} tiny fp32 forward->backward: logits {tuple(logits.shape)}, "
          f"loss {loss.item():.3f}, all params have gradients")
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1]).resolve()
    if not path.exists():
        print(f"{_FAIL}: no such file: {path}")
        return 2

    print(f"\nCPU pre-check: {path.relative_to(REPO)}\n" + "─" * 72)
    _install_env_and_patches()

    ok = True
    ok &= check_static(path)
    try:
        ns = _exec_variant_head(path)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"  {_FAIL} the variant's module body raised while constructing the model: "
              f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return 1
    model = ns.get("model")
    optimizers = ns.get("optimizers")
    if model is None or optimizers is None:
        print(f"  {_FAIL} exec did not produce `model` and `optimizers` — unexpected structure")
        return 1
    ok &= check_init_coverage(model)
    ok &= check_partition(model, optimizers)
    ok &= check_forward(ns)

    print("─" * 72)
    print(("ALL CHECKS PASSED ✓" if ok else "PRE-CHECK FAILED ✗") + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
