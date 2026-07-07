"""CPU parity tests for the Track B frozen optimizer/init/LR module (frozen_optimizer.py).

train.py can't be imported on a CPU box (module-level cuda/dist), so we validate the pieces it
now imports from frozen_optimizer against a faithful mini-replica of the GPT param NAMING. The
load-bearing property: at LR_MULT=1.0 the frozen module reproduces the calibrated baseline's
optimizer construction + weight init EXACTLY, so the 2.759 reference is preserved by construction.
"""

import copy
import importlib

import torch
from torch import nn

from nanogpt_speedrun import frozen_optimizer as fo


# ─── A mini model that mirrors train.py GPT's parameter NAMES (not its sizes) ───

class _RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(d))


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=True)
        self.k = nn.Linear(d, d, bias=True)
        self.v = nn.Linear(d, d, bias=True)
        self.proj = nn.Linear(d, d, bias=True)


class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d, bias=True)
        self.proj = nn.Linear(4 * d, d, bias=True)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = _Attn(d)   # registration order mirrors train.py Block: attn, mlp, norm1, norm2
        self.mlp = _MLP(d)
        self.norm1 = _RMSNorm(d)
        self.norm2 = _RMSNorm(d)


class _MiniGPT(nn.Module):
    def __init__(self, dim=16, n_layers=2, vocab=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(n_layers)])
        self.out_norm = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=True)


def _old_inline_init(model):
    """The exact init logic that used to live inline in train.py — the reference to port-check."""
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()
            else:
                w.normal_(std=0.33 ** 0.5 / w.size(-1) ** 0.5)
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)


def _explicit_muon_params(model):
    """The explicit Muon assignment train.py now uses (mirrors that source exactly)."""
    muon = []
    for block in model.blocks:
        muon += [
            block.attn.q.weight, block.attn.k.weight, block.attn.v.weight, block.attn.proj.weight,
            block.mlp.fc.weight, block.mlp.proj.weight,
        ]
    return muon


# ─── Frozen constants / LR multiplier ──────────────────────────────────────────

def test_base_lrs_and_config_frozen():
    assert (fo.LR_EMBED, fo.LR_HEAD, fo.LR_SCALAR, fo.LR_MUON) == (0.7, 0.004, 0.015, 0.025)
    assert fo.BATCH_SIZE == 8 * 64 * 1024
    assert fo.COOLDOWN_FRAC == 0.7
    assert fo.ADAMW_BETAS == (0.8, 0.95) and fo.ADAMW_EPS == 1e-10 and fo.ADAMW_WEIGHT_DECAY == 0.001
    assert fo.MUON_WEIGHT_DECAY == 0.05 and fo.MUON_MU == 0.95


def test_lr_multiplier_scales_all_base_lrs(monkeypatch):
    monkeypatch.setenv("LR_MULT", "5.0")
    mod = importlib.reload(fo)
    try:
        assert mod.LR_MULT == 5.0
        assert mod.LR_EMBED == 0.7 * 5.0
        assert mod.LR_HEAD == 0.004 * 5.0
        assert mod.LR_SCALAR == 0.015 * 5.0
        assert mod.LR_MUON == 0.025 * 5.0
    finally:
        monkeypatch.delenv("LR_MULT", raising=False)
        importlib.reload(fo)  # restore the 1× module for other tests


def test_train_steps_default_is_1000(monkeypatch):
    monkeypatch.delenv("TRAIN_STEPS", raising=False)
    mod = importlib.reload(fo)
    assert mod.TRAIN_STEPS == 1000
    importlib.reload(fo)


def test_lr_schedule_steady_then_linear_cooldown():
    # steady ×1 for the first (1 - 0.7) = 30%, then linear to 0 at the final step.
    assert fo.lr_schedule(0) == 1.0
    assert fo.lr_schedule(int(0.29 * fo.TRAIN_STEPS)) == 1.0
    assert fo.lr_schedule(fo.TRAIN_STEPS) == 0.0
    mid = fo.lr_schedule(int(0.85 * fo.TRAIN_STEPS))
    assert 0.0 < mid < 1.0


# ─── init parity ───────────────────────────────────────────────────────────────

def test_init_weights_matches_old_inline_bitexact():
    torch.manual_seed(1234)
    m_old = _MiniGPT()
    _old_inline_init(m_old)

    torch.manual_seed(1234)
    m_new = _MiniGPT()
    fo.init_weights(m_new)

    old = dict(m_old.named_parameters())
    new = dict(m_new.named_parameters())
    assert old.keys() == new.keys()
    for name in old:
        assert torch.equal(old[name], new[name]), f"init diverged for {name}"


def test_init_weights_applies_expected_scheme():
    torch.manual_seed(0)
    m = _MiniGPT()
    fo.init_weights(m)
    # proj weights zero-inited (residual branch)
    assert torch.count_nonzero(m.blocks[0].attn.proj.weight) == 0
    assert torch.count_nonzero(m.blocks[0].mlp.proj.weight) == 0
    # biases zeroed; gains set to 1
    assert torch.count_nonzero(m.blocks[0].attn.q.bias) == 0
    assert torch.equal(m.blocks[0].norm1.gains, torch.ones_like(m.blocks[0].norm1.gains))
    # non-proj/non-embed weight is non-trivially initialized
    assert torch.count_nonzero(m.blocks[0].attn.q.weight) > 0


# ─── param → optimizer assignment parity ───────────────────────────────────────

def test_explicit_muon_list_matches_old_ndim_filter():
    m = _MiniGPT()
    old = [p for p in m.blocks.parameters() if p.ndim >= 2]
    new = _explicit_muon_params(m)
    # same set AND same order (both walk blocks in order; within a block the ndim>=2 filter yields
    # q,k,v,attn.proj,mlp.fc,mlp.proj — exactly the explicit ordering).
    assert [id(p) for p in old] == [id(p) for p in new]


def test_assignment_is_a_partition_of_all_params():
    m = _MiniGPT()
    muon = _explicit_muon_params(m)
    scalar = [p for p in m.parameters() if p.ndim < 2]
    named = [m.embed.weight, m.lm_head.weight]

    all_ids = {id(p) for p in m.parameters()}
    muon_ids, scalar_ids, named_ids = ({id(p) for p in g} for g in (muon, scalar, named))
    # disjoint
    assert muon_ids.isdisjoint(scalar_ids)
    assert muon_ids.isdisjoint(named_ids)
    assert scalar_ids.isdisjoint(named_ids)
    # complete
    assert muon_ids | scalar_ids | named_ids == all_ids


# ─── frozen optimizer construction ─────────────────────────────────────────────

def test_adamw_factory_freezes_hyperparams_and_uses_supplied_lrs():
    m = _MiniGPT()
    scalar = [p for p in m.parameters() if p.ndim < 2]
    opt = fo.AdamW([dict(params=[m.embed.weight], lr=fo.LR_EMBED),
                    dict(params=[m.lm_head.weight], lr=fo.LR_HEAD),
                    dict(params=scalar, lr=fo.LR_SCALAR)])
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs == [fo.LR_EMBED, fo.LR_HEAD, fo.LR_SCALAR]
    for g in opt.param_groups:
        assert g["betas"] == fo.ADAMW_BETAS
        assert g["eps"] == fo.ADAMW_EPS
        assert g["weight_decay"] == fo.ADAMW_WEIGHT_DECAY


def test_muon_construction_sorts_and_freezes_hyperparams():
    m = _MiniGPT()
    muon = _explicit_muon_params(m)
    opt = fo.Muon(muon, lr=fo.LR_MUON)
    (g,) = opt.param_groups
    assert g["lr"] == fo.LR_MUON
    assert g["weight_decay"] == fo.MUON_WEIGHT_DECAY
    assert g["mu"] == fo.MUON_MU
    # params sorted by size descending (largest matrices first — the rank-sharding contract).
    sizes = [p.numel() for p in g["params"]]
    assert sizes == sorted(sizes, reverse=True)


def test_muon_step_worldsize1_no_dist(monkeypatch):
    """The new dist-free path: with no process group, Muon.step treats world_size=1/rank=0 and
    skips the cross-rank all_gather. Stub the (compiled) kernel so the test stays fast + eager."""
    assert not (torch.distributed.is_available() and torch.distributed.is_initialized())

    def _fake_kernel(grads, momentums, mu):
        momentums.lerp_(grads, 1 - mu)
        updates = grads.lerp_(momentums, mu)
        return updates, momentums

    monkeypatch.setattr(fo, "muon_step_stacked", _fake_kernel)

    p = nn.Parameter(torch.randn(4, 4))
    q = nn.Parameter(torch.randn(4, 4))
    for w in (p, q):
        w.grad = torch.randn_like(w)
    before = p.detach().clone()
    opt = fo.Muon([p, q], lr=fo.LR_MUON)
    opt.step()  # must not raise (no dist) and must update params + create momentum state
    assert "momentum" in opt.state[p]
    assert not torch.equal(p.detach(), before)


# ─── warmup + reset pattern (the trajectory-safety guarantee) ──────────────────

def test_warmup_reset_restores_init_and_clears_optimizer_state(monkeypatch):
    """train.py excludes torch.compile from training_time by running THROWAWAY warmup steps, then
    resetting: snapshot state_dict → warmup (params move, optimizer state fills) → load_state_dict
    + rebuild optimizers. That reset MUST restore the exact init and yield empty optimizer state,
    so the timed run is trajectory-identical to a no-warmup run (the 2.759 reference is preserved).
    train.py can't be imported on a CPU box, so we exercise the identical pattern here.
    """
    # eager Muon kernel so a warmup step doesn't trigger a slow CPU compile
    def _fake_kernel(grads, momentums, mu):
        momentums.lerp_(grads, 1 - mu)
        return grads.lerp_(momentums, mu), momentums
    monkeypatch.setattr(fo, "muon_step_stacked", _fake_kernel)

    torch.manual_seed(7)
    model = _MiniGPT()
    fo.init_weights(model)

    muon = _explicit_muon_params(model)
    scalar = [p for p in model.parameters() if p.ndim < 2]

    def build_optimizers():
        return [fo.AdamW([dict(params=[model.embed.weight], lr=fo.LR_EMBED),
                          dict(params=[model.lm_head.weight], lr=fo.LR_HEAD),
                          dict(params=scalar, lr=fo.LR_SCALAR)]),
                fo.Muon(muon, lr=fo.LR_MUON)]

    # snapshot the exact init (what train.py captures before warmup)
    initial_state = copy.deepcopy(model.state_dict())

    # ── warmup: fake grads + a couple of steps → params move, optimizer state populates ──
    opts = build_optimizers()
    for _ in range(2):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        for opt in opts:
            opt.step()
        for p in model.parameters():
            p.grad = None
    # warmup really perturbed things (else the test proves nothing)
    now = model.state_dict()
    assert any(not torch.equal(now[k], initial_state[k]) for k in initial_state)
    assert len(opts[0].state) > 0 and len(opts[1].state) > 0

    # ── reset (exactly what train.py does) ──
    model.load_state_dict(initial_state)
    opts = build_optimizers()

    # every param + buffer restored BIT-EXACTLY
    restored = model.state_dict()
    assert restored.keys() == initial_state.keys()
    for k in initial_state:
        assert torch.equal(restored[k], initial_state[k]), f"{k} not restored to init"
    # fresh optimizers carry NO leaked momentum/step state
    assert len(opts[0].state) == 0 and len(opts[1].state) == 0
