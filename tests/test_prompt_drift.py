"""Prompt drift test (PLAN §9 principle 1): every concrete env-fact number in the RENDERED prompt must
trace to a config field / module constant, never a prose literal — a prompt that lies about the env is
worse than none. We render, assert each injected value is present, AND prove the numbers are genuinely
config-driven by changing the config and checking the prompt changes with it (no stale literals).
"""

from nanogpt_speedrun.auc import DIVERGENCE_CEIL, VOCAB_SIZE
from nanogpt_speedrun.servers.speedrun import SpeedrunToolset, SpeedrunToolsetConfig
from nanogpt_speedrun.taskset import (
    NanoGPTSpeedrunConfig,
    NanoGPTSpeedrunTaskset,
    _fmt_mult,
)


def _render(**cfg):
    """The (system, task) prompts as a real rollout would render them for the given config."""
    task = NanoGPTSpeedrunTaskset(NanoGPTSpeedrunConfig(**cfg)).load_tasks()[0]
    return task.system_prompt, task.prompt


def test_no_unrendered_placeholders():
    # A leftover `{name}` (typo / missing inject) or an escaped `{{` would show up as a brace — the
    # prose itself uses none, so any brace in the output is a bug.
    sysp, usrp = _render()
    for text in (sysp, usrp):
        assert "{" not in text and "}" not in text


def test_tool_names_trace_to_the_toolset_prefix():
    sysp, _ = _render()
    for tool in ("run", "status", "submit"):
        assert f"{SpeedrunToolset.TOOL_PREFIX}_{tool}" in sysp


def test_constants_trace_to_their_source():
    sysp, _ = _render()
    assert f"vocab {VOCAB_SIZE}" in sysp
    assert f"{DIVERGENCE_CEIL:.2f}" in sysp  # the divergence ceiling, not a stale "8.32"


def test_grid_and_point_count_trace_to_config():
    tc = NanoGPTSpeedrunConfig().tools
    sysp, usrp = _render()
    for m in tc.grid:
        assert _fmt_mult(m) in sysp
    assert f"{len(tc.grid)}-point grid" in sysp  # the count is len(grid), not a hardcoded "seven"


def test_budget_math_is_derived_from_inputs():
    # Recompute the budget narrative the SAME way load_tasks does, then assert the prompt renders it —
    # this is the "do the math in code, not in prose" guarantee.
    budget_s, per_step = 12600.0, 1.0
    cfg = NanoGPTSpeedrunConfig(budget_seconds=budget_s, ref_seconds_per_step=per_step)
    n_steps, n_pts = cfg.tools.n_steps, len(cfg.tools.grid)
    run_m = n_steps * per_step / 60.0
    grid_m = n_pts * run_m
    grids = budget_s / (n_pts * n_steps * per_step)
    sysp, _ = _render(budget_seconds=budget_s, ref_seconds_per_step=per_step)
    assert f"~{budget_s / 60:.0f} minutes" in sysp
    assert f"~{run_m:.0f} min" in sysp
    assert f"~{grid_m:.0f} min" in sysp
    assert f"{grids:.1f} grids" in sysp


def test_changing_config_changes_the_prompt_no_stale_literals():
    default, _ = _render()  # budget 210 min, 1000 steps, run ~17 min
    changed, _ = _render(
        budget_seconds=6000.0,
        ref_seconds_per_step=1.0,
        tools=SpeedrunToolsetConfig(n_steps=200),
    )
    # the default-derived values must be GONE (proving they came from config, not literals)
    for stale in ("~210 minutes", "at 1000 steps", "~17 min"):
        assert stale in default and stale not in changed
    # and the recomputed values present
    for fresh in ("~100 minutes", "at 200 steps", "~3 min"):  # 200*1/60 = 3.3 -> 3
        assert fresh in changed


def test_smaller_grid_updates_count_and_multipliers():
    sysp, _ = _render(tools=SpeedrunToolsetConfig(grid=(0.5, 1.0, 2.0)))
    assert "3-point grid" in sysp and "7-point grid" not in sysp
    assert "0.5, 1, 2×" in sysp  # only the configured multipliers, formatted from the grid


def test_cap_and_steps_trace_to_config():
    tc = NanoGPTSpeedrunConfig().tools
    sysp, usrp = _render()
    assert f"{tc.cap_seconds / 60:.0f}-minute per-run training-time cap" in sysp
    assert str(tc.n_steps) in sysp and str(tc.n_steps) in usrp


def test_benchmark_descriptors_trace_to_config():
    # hardware / sequence length / model size are config fields, not prose literals — swapping the
    # config swaps the prompt (and the defaults don't linger).
    default, _ = _render()
    assert "1×H100" in default and "sequence length 1024" in default and "~90M" in default
    changed, _ = _render(hardware="8×H100", seq_len=2048, model_params="~1.3B")
    assert "8×H100" in changed and "sequence length 2048" in changed and "~1.3B" in changed
    for stale in ("1×H100", "sequence length 1024", "~90M"):
        assert stale not in changed
