"""Track-B MCP toolset — the agent's surface: `run` + `submit` (ROADMAP Phase 4).

Two tools, no `sweep` macro (the sweep loop is the agent's): `run` trains the current
`train.py` at one LR multiplier on the warm box and ledgers the runner-emitted record; `submit`
scores a chosen full-grid bundle of those records into an AUC. Both are thin `@vf.tool` wrappers over
the already-GPU-validated surface — `training.run` and `submit.submit_bundle` (Test 2 drove the
IDENTICAL functions in the IDENTICAL on-box placement via a hand-written mock driver; this replaces
that driver with the real toolset).

Placement: the toolset is **colocated** — it runs inside the harness's own GPU-box
filesystem, so it can read the `train.py` the agent's bash/edit wrote. A `@vf.tool` gets no runtime
handle, so `run` lazily creates its own on-box **`SubprocessRuntime`** (cached on `self`, started
once, reused across all points so the box's inductor cache amortizes torch.compile to once) and hands
it to `training.run`. Records land in `self.state.runs` (the env-side ledger); a bash-launched run
creates no record and is not submittable ($LR_MULT / $RUN_ID stay runner-injected).
"""

import asyncio
import time
from pathlib import Path

import verifiers.v1 as vf

from ..state import SpeedrunState
from ..submit import GRID, N_STEPS_EXPECTED, TRAINING_TIME_CAP_S, submit_bundle
from ..training import run as training_run


class SpeedrunToolsetConfig(vf.ToolsetConfig):
    """Config for the Track-B toolset. Placement + the frozen sweep parameters the tools need."""

    colocated: bool = True
    """Share the harness's GPU-box filesystem (so `run` can read the agent's `train.py`) — effectively
    mandatory for this toolset. Overrides `ToolsetConfig`'s `False` default."""

    entrypoint: str = "train.py"
    """The file the agent edits and `run` trains — read fresh on every `run` call, so all grid points
    hash to the SAME `code_sha256` as long as the agent doesn't edit mid-sweep (a bundle must be
    code-consistent)."""

    n_steps: int = N_STEPS_EXPECTED
    """The frozen Track-B step budget (1000). `submit` requires every record to carry this; a reduced
    value is a cheaper POC knob but then the scored bundle must use the same value."""

    grid: tuple[float, ...] = GRID
    """The frozen LR-multiplier grid a submittable bundle must cover exactly (one record per point)."""

    cap_seconds: float = TRAINING_TIME_CAP_S
    """The per-run training-time admissibility cap (20 min); an over-cap point forfeits to the ceiling."""

    nproc_per_node: int = 1
    """`torchrun --nproc_per_node` — 1 on a 1×H100 warm box (the SubprocessRuntime has no `gpu` field
    to derive it from)."""

    run_timeout: float = 2400.0
    """Per-point training-poll deadline in seconds (default 40 min; the ~1000-step baseline is ~18 min).
    A point that blows past this yields a synthesized crash record (scores at the ceiling)."""

    poll_interval: float = 15.0
    """Seconds between on-box completion polls."""

    log_tail_chars: int = 4000
    """How much of the run's recovered log to surface back to the agent as feedback."""

    budget_seconds: float = 0.0
    """The wall-clock research budget `T`, injected by the taskset (SSOT lives on `NanoGPTSpeedrunConfig`)
    so the colocated `run`/`status` tools can surface remaining time. ``0`` = not surfaced
    (the manual-run / test path with no taskset to inject it)."""

    live_log_path: str = ""
    """Live-monitoring tap (a): when set, each `run` mirrors its training-log tail to THIS box path every
    poll, so an operator can `modal container exec <box> -- tail -F <path>` to watch a run in flight (the
    full append-only log is always at `runs/<run_id>/log.txt`). Box-side — the colocated tool writes it on
    the GPU box, not the host. ``""`` disables it (the default, so unit / manual runs never touch the fs);
    the taskset injects the real path, exactly like ``budget_seconds``."""


class SpeedrunToolset(vf.Toolset[SpeedrunToolsetConfig, SpeedrunState]):
    TOOL_PREFIX = "speedrun"

    async def _ensure_runtime(self):
        """Lazily create + start the on-box `SubprocessRuntime`, cached on `self` and reused across all
        `run` calls (so the box's `/tmp` inductor cache amortizes torch.compile to point #1 only).

        A `@vf.tool` gets no runtime handle, so we make one here. `SubprocessRuntime` is local
        (`is_local`, has `run_background`) — on the colocated GPU box it launches `torchrun` as a local
        subprocess that sees the GPU, the exact placement GPU-validated in Test 2. Tests inject a fake by
        pre-setting `self._runtime`, so this only builds the real runtime when none was provided.
        """
        rt = getattr(self, "_runtime", None)
        if rt is not None:
            return rt
        lock = getattr(self, "_runtime_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._runtime_lock = lock
        async with lock:
            rt = getattr(self, "_runtime", None)
            if rt is None:
                # Imported here (not at module scope) so `import nanogpt_speedrun` stays light and the
                # backend dep is only pulled where the box is actually provisioned.
                from verifiers.v1.runtimes import make_runtime
                from verifiers.v1.runtimes.subprocess import SubprocessConfig

                rt = make_runtime(SubprocessConfig(), name="speedrun-onbox")
                await rt.start()
                self._runtime = rt
        return rt

    @vf.tool(name="run")
    async def run_point(self, lr_mult: float = 1.0, run_id: str | None = None) -> str:
        """Train your current train.py at ONE learning-rate multiplier and record the result.

        Reads train.py from your workspace, runs it for the frozen step budget with the LR scaled by
        `lr_mult` (the frozen optimizer applies the multiplier — you never set it in code), and ledgers
        the official run record under a `run_id`. Returns that run_id, the measured final val loss +
        training time, how much of the grid you still need for a submittable bundle, and a tail of the
        training log (for your own guidance — the official numbers are the recorded ones).

        Run each grid multiplier once, all from the SAME train.py (edit only BETWEEN architectures, not
        between grid points — a bundle must be one architecture). Runs are sequential and each is
        ~15-20 min, so spend them deliberately.

        Args:
            lr_mult: the LR multiplier for this point. Submittable bundles need one run at each grid
                multiplier; off-grid values are allowed for exploration but can't go in a bundle.
            run_id: an optional short label for this run (e.g. "v3-1x"); auto-generated if omitted.

        Returns:
            A human summary incl. the `run_id` to reference in `submit`, plus the log tail.
        """
        path = Path(self.config.entrypoint)
        try:
            code = path.read_text()
        except OSError as e:
            return f"ERROR: could not read {self.config.entrypoint}: {e}"
        if not code.strip():
            return f"ERROR: {self.config.entrypoint} is empty — write your architecture there first."

        try:
            runtime = await self._ensure_runtime()
            record, logs = await training_run(
                runtime,
                code,
                lr_mult=lr_mult,
                ledger=self.state.runs,
                n_steps=self.config.n_steps,
                nproc_per_node=self.config.nproc_per_node,
                run_id=run_id,
                timeout=self.config.run_timeout,
                poll_interval=self.config.poll_interval,
                log_path=self.config.live_log_path or None,  # tap (a): box-side live tail, if enabled
            )
        except Exception as e:  # noqa: BLE001 — an infra failure must return, not crash the server
            return f"ERROR: run failed to launch: {type(e).__name__}: {e}"

        return self._format_run_summary(record, logs)

    @vf.tool
    async def submit(self, run_ids: list[str]) -> str:
        """Score a full-grid bundle of runs as your LR-sensitivity AUC (this ENDS your session).

        Pass one `run_id` per grid multiplier, all from the same architecture. The bundle is validated
        (covers the whole grid, one record per multiplier, all the same code) and scored: the AUC of the
        final val loss over log(LR multiplier). LOWER AUC = better + more LR-robust — that is your score.

        A malformed bundle (missing a grid point, mixed architectures, wrong step budget) is reported and
        is RESUBMITTABLE — it does not end the session. A valid submission does.

        Args:
            run_ids: the run ids (returned by `run`) that form the bundle — one per grid multiplier.

        Returns:
            Either the scored AUC + per-point curve (session complete), or a malformed-bundle reason.
        """
        self.state.n_submits += 1

        unknown = [rid for rid in run_ids if rid not in self.state.runs]
        if unknown:
            return (f"ERROR: unknown run_id(s): {unknown}. Only ids returned by `run` are submittable "
                    "(bash-launched runs create no record). Your session did NOT end.")

        records = [self.state.runs[rid] for rid in run_ids]
        result = submit_bundle(
            records,
            grid=self.config.grid,
            n_steps=self.config.n_steps,
            cap_seconds=self.config.cap_seconds,
        )
        if not result["valid"]:
            return (f"MALFORMED bundle (resubmittable — session did NOT end): {result['reason']}\n"
                    "Fix it (usually: run the missing grid multiplier, or make sure every run in the "
                    "bundle is the same unedited train.py) and submit again.")

        auc = result["auc"]
        if self.state.best_auc < 0 or auc < self.state.best_auc:
            self.state.best_auc = auc
            self.state.best_result = result
        self.state.submitted = True
        return self._format_submit_summary(result)

    @vf.tool
    async def status(self) -> str:
        """Check your research budget and progress WITHOUT spending any of it (free — no GPU).

        Returns how much wall-clock research budget remains, which grid multipliers you've already
        recorded vs. still need for a submittable bundle, and your best submitted AUC so far. Use it to
        decide whether to keep iterating on the architecture or commit the current grid to a submission.

        Returns:
            A human summary of remaining budget + grid coverage + best AUC.
        """
        budget = self._budget_line()
        lines = [budget if budget else "research budget: the clock starts on your first `run`."]
        missing = self._missing_grid()
        lines.append(
            f"ledger: {len(self.state.runs)} run(s) recorded; grid multipliers still needed for a "
            f"submittable bundle: {missing if missing else 'none — full grid ready to submit'}"
        )
        if self.state.best_auc >= 0:
            lines.append(f"best submitted AUC so far: {self.state.best_auc:.4f} (lower = better).")
        else:
            lines.append("best submitted AUC so far: none yet.")
        return "\n".join(lines)

    # ── formatting helpers (agent-facing feedback) ────────────────────────────────────────────────

    def _missing_grid(self) -> list[float]:
        """Grid multipliers not yet recorded in the ledger — what a submittable bundle still needs."""
        covered = {r["lr_mult"] for r in self.state.runs.values()}
        return [m for m in self.config.grid
                if not any(abs(m - c) <= 1e-9 for c in covered)]

    def _budget_line(self) -> str | None:
        """One-line remaining-research-budget readout, or None when the clock isn't available (no
        budget injected, or not yet stamped — the manual-run / test path with no taskset)."""
        total = self.config.budget_seconds
        started = self.state.started_at
        if total <= 0 or started <= 0:
            return None
        elapsed = max(0.0, time.time() - started)
        remaining = total - elapsed
        return (f"research budget: ~{remaining / 60:.0f} min left of ~{total / 60:.0f} min "
                f"(~{elapsed / 60:.0f} min spent; the clock counts everything on the box, "
                f"including your own thinking, and ends the session at 0).")

    def _format_run_summary(self, record: dict, logs: str) -> str:
        rid = record["run_id"]
        mult = record["lr_mult"]
        loss = record.get("final_val_loss")
        tt = record.get("training_time")
        lines = [f"run_id={rid}  lr_mult={mult}  n_steps={record['n_steps']}"]
        if loss is None:
            lines.append("RESULT: no result.json (crash / timeout / divergence) — this point would "
                         "score at the divergence ceiling if submitted.")
        else:
            lines.append(f"final_val_loss={loss:.4f}  training_time={tt}s  "
                         f"wall_time={record.get('wall_time')}s")
            if tt is not None and tt > self.config.cap_seconds:
                lines.append(f"WARNING: training_time {tt:.0f}s exceeds the "
                             f"{self.config.cap_seconds:.0f}s cap — this point forfeits to the ceiling "
                             "if submitted.")

        missing = self._missing_grid()
        lines.append(
            f"ledger: {len(self.state.runs)} run(s) recorded; grid multipliers still needed for a "
            f"submittable bundle: {missing if missing else 'none — ready to submit'}"
        )
        budget = self._budget_line()
        if budget:
            lines.append(budget)
        tail = logs[-self.config.log_tail_chars:] if logs else ""
        lines += ["", "--- log tail (your feedback; official numbers are the recorded ones) ---", tail]
        return "\n".join(lines)

    def _format_submit_summary(self, result: dict) -> str:
        lines = [
            f"SUBMITTED ✓  AUC over log(LR multiplier) = {result['auc']:.4f}  "
            f"(mean loss {result['mean_loss']:.4f}, {result['n_points']} points, "
            f"divergence ceil {result['divergence_ceil']:.4f}).",
            "Lower AUC = better + more LR-robust. Your session is complete.",
            "",
            "curve (final val loss vs LR multiplier):",
        ]
        for pt in result["curve"]:
            flags = []
            if pt["diverged"]:
                flags.append("diverged")
            if pt["over_cap"]:
                flags.append("over-cap")
            lines.append(
                f"  {pt['lr_mult']:>6}x  loss={pt['final_val_loss']}  "
                f"clipped={pt['clipped_loss']:.4f}  [{','.join(flags) or 'ok'}]"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    SpeedrunToolset.run()
