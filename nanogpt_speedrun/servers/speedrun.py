"""MCP toolset for the nanogpt-speedrun environment.

Provides the Modal submission tool — the agent's way to run training scripts
on GPU hardware. Results are written to disk for inspection via bash.
"""

import hashlib
from pathlib import Path

import modal
import verifiers.v1 as vf

from ..state import SpeedrunState


class SpeedrunToolsetConfig(vf.ToolsetConfig):
    target_loss: float = 3.28
    max_submissions: int = 10


def _parse_output(output: str) -> dict:
    """Parse training output for final loss and wall time."""
    result = {"final_loss": None, "wall_time": None}
    for line in output.split("\n"):
        if "FINAL_VAL_LOSS:" in line:
            try:
                result["final_loss"] = float(line.split("FINAL_VAL_LOSS:")[1].strip())
            except (ValueError, IndexError):
                pass
        elif "WALL_TIME:" in line:
            try:
                result["wall_time"] = float(line.split("WALL_TIME:")[1].strip())
            except (ValueError, IndexError):
                pass
    return result


class SpeedrunToolset(vf.Toolset[SpeedrunToolsetConfig, SpeedrunState]):
    TOOL_PREFIX = "modal"

    @vf.tool(name="run_training")
    async def run_training(self, script_path: str, run_id: str, env: dict | None = None) -> str:
        """Submit a training script to execute on GPU via Modal.

        Reads the script from the given file path, sends it to Modal for
        execution via torchrun, and writes the full training log to
        runs/<run_id>.log. Returns a short summary of the result.

        Args:
            script_path: Path to the training script file (e.g. "train.py").
            run_id: Short identifier for this run (e.g. "muon-lr0.03-wd0.01").
            env: Optional dict of environment variables to pass to the training process.

        Returns:
            Summary of the run result. Full log is written to runs/<run_id>.log.
        """
        if self.state.num_submissions >= self.state.max_submissions:
            return (
                f"SUBMISSION LIMIT REACHED ({self.state.max_submissions} runs). "
                "No more submissions allowed."
            )

        # Read the script from disk
        path = Path(script_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return f"ERROR: File not found: {script_path}"
        try:
            training_script = path.read_text()
        except Exception as e:
            return f"ERROR: Could not read {script_path}: {e}"

        if not training_script.strip():
            return f"ERROR: {script_path} is empty"

        code_hash = hashlib.sha256(training_script.encode()).hexdigest()[:10]

        # Ensure runs/ directory exists
        runs_dir = Path("runs")
        runs_dir.mkdir(exist_ok=True)
        log_path = runs_dir / f"{run_id}.log"

        try:
            fn = modal.Function.from_name("nanogpt-speedrun", "run_training")
            output = await fn.remote.aio(training_script, env=env)
        except Exception as e:
            self.state.num_submissions += 1
            self.state.num_errors += 1
            error_msg = str(e)[:500]
            log_path.write_text(f"[ERROR]: {error_msg}")
            runs = self.state.get("runs", [])
            runs.append({"run_id": run_id, "code_hash": code_hash, "error": error_msg})
            self.state["runs"] = runs
            return f"RUN FAILED. Log: {log_path}\nError: {error_msg}"

        if output is None or "[ERROR]" in (output or ""):
            self.state.num_submissions += 1
            self.state.num_errors += 1
            log_path.write_text(output or "No output")
            runs = self.state.get("runs", [])
            runs.append({"run_id": run_id, "code_hash": code_hash, "error": output or "No output"})
            self.state["runs"] = runs
            return f"RUN FAILED. Log: {log_path}\n{(output or 'No output')[:500]}"

        # Write full log to disk
        log_path.write_text(output)

        parsed = _parse_output(output)
        self.state.num_submissions += 1

        reached_target = (
            parsed["final_loss"] is not None and parsed["final_loss"] <= self.config.target_loss
        )

        record = {
            "run_id": run_id,
            "code_hash": code_hash,
            "reached_target": reached_target,
            "final_loss": parsed["final_loss"],
            "wall_time": parsed["wall_time"],
            "log_path": str(log_path),
        }
        runs = self.state.get("runs", [])
        runs.append(record)
        self.state["runs"] = runs

        if reached_target and parsed["wall_time"] is not None:
            self.state.num_successful += 1
            if self.state.best_time < 0 or parsed["wall_time"] < self.state.best_time:
                self.state.best_time = parsed["wall_time"]
                self.state.best_run_id = run_id

        # Build summary
        lines = [
            f"Run '{run_id}' completed. ({self.state.num_submissions}/{self.state.max_submissions} submissions used)",
            f"Log: {log_path}",
            "",
        ]
        if reached_target:
            lines.append(f">>> TARGET REACHED in {parsed['wall_time']:.1f}s <<<")
            lines.append(f"Final val loss: {parsed['final_loss']:.5f} (target: {self.config.target_loss})")
        else:
            lines.append("Target NOT reached.")
            if parsed["final_loss"]:
                lines.append(f"Final val loss: {parsed['final_loss']:.5f} (target: {self.config.target_loss})")
        if parsed["wall_time"]:
            lines.append(f"Wall time: {parsed['wall_time']:.1f}s")
        if self.state.best_time > 0:
            lines.append(f"\nBest so far: {self.state.best_time:.1f}s (run '{self.state.best_run_id}')")
        lines.append(f"\nUse bash to inspect the full log: cat {log_path}")

        return "\n".join(lines)


if __name__ == "__main__":
    SpeedrunToolset.run()
