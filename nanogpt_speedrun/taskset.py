"""nanogpt-speedrun (Track B) — an LLM speedruns an architecture's learning-rate robustness.

The agent iterates on a GPT architecture (optimizer / init / LR / budget frozen — PLAN §3), runs it
across a fixed LR-multiplier grid, and submits the bundle; the env scores the **AUC** of the
LR-sensitivity curve (lower = better + more LR-robust). This wires the already-GPU-validated surface
(`training.run` + `submit.submit_bundle`, Test 2) into a verifiers v1 rollout: a colocated
`SpeedrunToolset` gives the agent `run`/`submit`, and the taskset owns the reward (−AUC), the stop
(budget exhausted OR submitted), and `finalize` (mirror the AUC/curve/ledger into `trace.info`).

Run under the bash_edit harness on a GPU box (PLAN §7):
    uv run eval nanogpt-speedrun -n 1 --harness.id bash_edit \\
        --harness.runtime.type modal --harness.runtime.gpu H100
"""

import time
from pathlib import Path

import verifiers.v1 as vf

from .auc import DIVERGENCE_CEIL, VOCAB_SIZE
from .prompts import SYSTEM_PROMPT, TASK_PROMPT
from .servers.speedrun import SpeedrunToolset, SpeedrunToolsetConfig
from .state import SpeedrunState

_PKG = Path(__file__).parent
# Staged into the agent's workspace by setup() so it starts from a working reference and can `import
# frozen_optimizer`. `run` re-ships the frozen modules into each run's subdir itself, so these are the
# agent's editing/inspection copies, not what actually executes.
_STAGED_FILES = ("train.py", "frozen_optimizer.py", "frozen_runner.py")


def _fmt_mult(m: float) -> str:
    """Render a grid multiplier for the prompt: 1.0 -> "1", 0.1 -> "0.1", 20.0 -> "20"."""
    return str(int(m)) if float(m).is_integer() else str(m)


class NanoGPTSpeedrunTask(vf.Task):
    """One Track-B task. All concrete values are baked into the prompt at load time, so the task
    carries no extra fields (a single frozen benchmark; `num_tasks` just replicates it for RL)."""


class NanoGPTSpeedrunConfig(vf.TasksetConfig):
    num_tasks: int = 1
    """How many (identical) task instances to emit — replicas for RL group rewards; 1 for a POC eval."""

    budget_seconds: float = 12600.0
    """The wall-clock research budget `T` (PLAN §11) — the `@stop` backstop. Default ~3.5h comfortably
    fits one full 1000-step grid (~2h) plus exploration; the NORMAL terminator is stop-on-submit. At a
    reduced `n_steps` (POC-cost lever) set this smaller. (This is the belt in the belt-and-suspenders
    stop; a submission ends the session first.)"""

    no_submission_penalty: float = 44.0
    """Reward floor when the rollout ends with no VALID submission: reward = −this. ≈ the all-diverged
    AUC (ceil ln(4096) × log-range of the default grid ≈ 8.32 × 5.3 ≈ 44) — i.e. "didn't submit" scores
    like "submitted a fully-diverged architecture", strictly worse than any real curve."""

    ref_seconds_per_step: float = 1.0
    """Measured 1×H100 wall-seconds per training step (~1000 s for 1000 steps). The prompt derives its
    budget math (per-run / per-grid minutes) from this — per-step so it recomputes when n_steps or the
    grid changes, instead of hardcoding derived minutes that drift."""

    tools: SpeedrunToolsetConfig = SpeedrunToolsetConfig(colocated=True)
    """The Track-B toolset config — also the SSOT for the grid / step budget / per-run cap the prompt
    renders from (no duplicated constants on the taskset)."""


class NanoGPTSpeedrunTaskset(
    vf.Taskset[NanoGPTSpeedrunTask, NanoGPTSpeedrunConfig, SpeedrunState]
):
    def load_tasks(self) -> list[NanoGPTSpeedrunTask]:
        tc = self.config.tools
        grid_str = ", ".join(_fmt_mult(m) for m in tc.grid)
        # Derive the budget narrative from the base inputs — no hardcoded minutes/counts in the prompt.
        n_points = len(tc.grid)
        run_seconds = tc.n_steps * self.config.ref_seconds_per_step
        grid_seconds = n_points * run_seconds
        grids_in_budget = self.config.budget_seconds / grid_seconds if grid_seconds > 0 else 0.0
        system_prompt = SYSTEM_PROMPT.format(
            grid=grid_str,
            num_grid_points=n_points,
            n_steps=tc.n_steps,
            vocab=VOCAB_SIZE,
            divergence_ceil=DIVERGENCE_CEIL,
            cap_minutes=tc.cap_seconds / 60.0,
            budget_minutes=self.config.budget_seconds / 60.0,
            run_minutes=run_seconds / 60.0,
            grid_minutes=grid_seconds / 60.0,
            grids_in_budget=grids_in_budget,
            run_tool=f"{SpeedrunToolset.TOOL_PREFIX}_run",
            status_tool=f"{SpeedrunToolset.TOOL_PREFIX}_status",
            submit_tool=f"{SpeedrunToolset.TOOL_PREFIX}_submit",
        )
        task_prompt = TASK_PROMPT.format(grid=grid_str, n_steps=tc.n_steps)
        return [
            NanoGPTSpeedrunTask(idx=i, prompt=task_prompt, system_prompt=system_prompt)
            for i in range(self.config.num_tasks)
        ]

    def tools(self, task: NanoGPTSpeedrunTask) -> list[vf.Toolset]:
        # Propagate the research budget into the toolset so the colocated `run`/`status` tools can
        # surface remaining time. The taskset config stays the SSOT (the prompt renders from it too);
        # the toolset just gets a copy of the one number it needs.
        cfg = self.config.tools.model_copy(
            update={"budget_seconds": self.config.budget_seconds}
        )
        return [SpeedrunToolset(cfg)]

    async def setup(self, task: NanoGPTSpeedrunTask, runtime: vf.Runtime) -> None:
        """Stage the reference `train.py` + frozen modules into the agent's workspace before it starts,
        so it opens from a working entrypoint and `import frozen_optimizer` resolves."""
        for name in _STAGED_FILES:
            await runtime.write(name, (_PKG / name).read_bytes())

    async def finalize(
        self, task: NanoGPTSpeedrunTask, trace: vf.Trace, runtime: vf.Runtime
    ) -> None:
        """Mirror the durable run/submission data into `trace.info` (state is transient — PLAN §8)."""
        st = trace.state
        trace.info["runs"] = list(st.runs.values())
        trace.info["num_runs"] = len(st.runs)
        trace.info["num_submits"] = st.n_submits
        trace.info["submitted"] = st.submitted
        trace.info["best_auc"] = st.best_auc if st.best_auc >= 0 else None
        trace.info["best_result"] = st.best_result or None
        trace.info["grid"] = list(self.config.tools.grid)
        trace.info["n_steps"] = self.config.tools.n_steps
        trace.info["budget_seconds"] = self.config.budget_seconds

    @vf.stop
    async def budget_or_submitted(self, trace: vf.Trace) -> bool:
        """End the rollout on a valid submission OR when the wall-clock research budget is exhausted
        (PLAN §11). The clock is stamped lazily at the first check (≈ the agent's first turn), so
        provisioning / queue time is excluded — matching §5's "time the work, not the infrastructure"."""
        st = trace.state
        if st.submitted:
            return True
        now = time.time()  # epoch, not monotonic — the box-side tools read started_at too (state.py)
        if st.started_at == 0.0:
            st.started_at = now  # first turn — start the research clock
            return False
        return (now - st.started_at) >= self.config.budget_seconds

    @vf.reward(weight=1.0)
    async def neg_auc(self, trace: vf.Trace) -> float:
        """Track B reward = −AUC of the LR-sensitivity curve (lower AUC = better). No valid submission
        scores the `no_submission_penalty` floor (PLAN §8; honor-system, no re-run gate in v1)."""
        auc = trace.state.best_auc
        if auc < 0:
            return -self.config.no_submission_penalty
        return -auc

    @vf.metric
    async def run_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """Aggregate session metrics (recorded, not summed)."""
        st = trace.state
        return {
            "num_runs": float(len(st.runs)),
            "num_submits": float(st.n_submits),
            "submitted": 1.0 if st.submitted else 0.0,
            "best_auc": st.best_auc,  # -1.0 when no valid submission
        }

    @vf.group_reward(weight=0.5)
    async def best_in_group(self, traces: list[vf.Trace]) -> list[float]:
        """Bonus for the lowest AUC across rollouts of the same task (relative RL signal)."""
        aucs = [t.state.best_auc if t.state.best_auc >= 0 else float("inf") for t in traces]
        best = min(aucs)
        if best == float("inf"):  # nobody submitted a valid bundle
            return [0.0] * len(traces)
        return [1.0 if a == best else 0.0 for a in aucs]
