"""nanogpt-speedrun: Minimize wall-clock time to reach a target validation loss on 8xH100.

Multi-turn environment where the agent iteratively submits training scripts,
analyzes results, and improves its approach. Tools provide submission to Modal
8xH100 infrastructure and a scratchpad for tracking hypotheses.
"""

from pathlib import Path

import verifiers.v1 as vf

from .prompts import SYSTEM_PROMPT, TASK_PROMPT
from .servers.speedrun import SpeedrunToolset, SpeedrunToolsetConfig
from .state import SpeedrunState

TARGET_LOSS = 3.28
BASELINE_TIME = 600.0
MAX_SUBMISSIONS = 10

BASELINE_SCRIPT = (Path(__file__).parent / "baseline.py").read_text()


class NanoGPTSpeedrunTask(vf.Task):
    target_loss: float
    baseline_time: float
    max_submissions: int


class NanoGPTSpeedrunConfig(vf.TasksetConfig):
    target_loss: float = TARGET_LOSS
    baseline_time: float = BASELINE_TIME
    max_submissions: int = MAX_SUBMISSIONS
    num_tasks: int = 100
    tools: SpeedrunToolsetConfig = SpeedrunToolsetConfig()


class NanoGPTSpeedrunTaskset(vf.Taskset[NanoGPTSpeedrunTask, NanoGPTSpeedrunConfig, SpeedrunState]):
    def load_tasks(self) -> list[NanoGPTSpeedrunTask]:
        return [
            NanoGPTSpeedrunTask(
                idx=i,
                prompt=TASK_PROMPT.format(
                    baseline=BASELINE_SCRIPT,
                    target_loss=self.config.target_loss,
                    baseline_time=self.config.baseline_time,
                    max_submissions=self.config.max_submissions,
                ),
                system_prompt=SYSTEM_PROMPT.format(
                    target_loss=self.config.target_loss,
                    baseline_time=self.config.baseline_time,
                    max_submissions=self.config.max_submissions,
                ),
                target_loss=self.config.target_loss,
                baseline_time=self.config.baseline_time,
                max_submissions=self.config.max_submissions,
            )
            for i in range(self.config.num_tasks)
        ]

    def tools(self, task: NanoGPTSpeedrunTask) -> list[vf.Toolset]:
        config = SpeedrunToolsetConfig(
            target_loss=task.target_loss,
            max_submissions=task.max_submissions,
        )
        return [SpeedrunToolset(config)]

    async def finalize(self, task: NanoGPTSpeedrunTask, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Persist structured run data into trace.info (state is transient and won't survive the dump)."""
        trace.info["runs"] = trace.state.get("runs", [])
        trace.info["scratchpad"] = trace.state.get("scratchpad", {})
        trace.info["best_time"] = trace.state.best_time if trace.state.best_time > 0 else None
        trace.info["best_run_id"] = trace.state.best_run_id or None
        trace.info["num_submissions"] = trace.state.num_submissions
        trace.info["num_successful"] = trace.state.num_successful

    @vf.stop
    async def budget_exhausted(self, trace: vf.Trace) -> bool:
        """Stop when all submissions are used."""
        return trace.state.num_submissions >= trace.state.max_submissions

    @vf.metric
    async def run_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """Record aggregate metrics from the session."""
        state = trace.state
        return {
            "num_submissions": float(state.num_submissions),
            "num_successful": float(state.num_successful),
            "num_errors": float(state.num_errors),
            "best_time": state.best_time if state.best_time > 0 else -1.0,
        }

    @vf.reward(weight=1.0)
    async def speed_reward(self, task: NanoGPTSpeedrunTask, trace: vf.Trace) -> float:
        """Reward based on best time to reach target loss across all runs."""
        state = trace.state
        best_time = state.best_time

        if best_time < 0:
            # No run reached target — check if any got close
            runs = state.get("runs", [])
            losses = [r["final_loss"] for r in runs if r.get("final_loss") is not None]
            if losses:
                best_loss = min(losses)
                gap = best_loss - task.target_loss
                if gap < 0.1:
                    return 0.05 + 0.1 * max(0, 1.0 - gap / 0.1)
            return 0.05 if runs else 0.0

        # Speedup relative to baseline
        speedup = task.baseline_time / max(best_time, 1.0)
        if speedup >= 1.0:
            return min(1.0, 0.3 + 0.7 * (speedup - 1.0) / speedup)
        else:
            return 0.1 + 0.2 * speedup

    @vf.group_reward(weight=0.5)
    async def fastest_in_group(self, traces: list[vf.Trace]) -> list[float]:
        """Bonus reward for the fastest run across rollouts of the same task."""
        times = []
        for t in traces:
            best = t.state.best_time
            times.append(best if best > 0 else float("inf"))

        if all(t == float("inf") for t in times):
            return [0.0] * len(traces)

        best_time = min(times)
        return [1.0 if t == best_time else 0.0 for t in times]
