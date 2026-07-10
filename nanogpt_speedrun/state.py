"""Per-rollout mutable state for the nanogpt-speedrun environment (Track B).

`SpeedrunState` is the env-side ledger (PLAN §6): `run` writes each runner-emitted §6 record into
`runs` keyed by `run_id`, and `submit` scores a chosen bundle of those records into `best_result`.
It is a strict `vf.State` (extra fields forbidden, no dict-access / `.get`) — every field is typed
with a default, and the whole object is JSON-round-tripped through the framework's state channel on
each tool call (so keep every field JSON-serializable). Runs are sequential (one ~17-min tool call
per turn), so the channel's last-write-wins RMW never races. State is transient — `finalize` mirrors
the durable numbers into `trace.info` (PLAN §8).
"""

import verifiers.v1 as vf


class SpeedrunState(vf.State):
    """The run-record ledger + submission result for one rollout."""

    runs: dict[str, dict] = {}
    """The ledger: ``run_id -> result.json`` record. `run` writes exactly one entry per call
    (`training.run` does `ledger[run_id] = record`); only these tool-launched runs are submittable
    (a bash-launched run creates no entry — PLAN §6)."""

    n_submits: int = 0
    """Count of `submit` attempts, incl. malformed ones (observability; a malformed submit is
    resubmittable and does NOT end the session)."""

    submitted: bool = False
    """A VALID full-grid bundle was scored → the terminal `@stop` fires (PLAN §11). Only a valid
    submission flips this; a malformed one leaves it False so the agent can fix and resubmit."""

    best_auc: float = -1.0
    """The lowest AUC across the rollout's valid submissions; ``< 0`` means none yet (AUC is always
    positive). The `@reward` reads this: reward = ``-best_auc`` (lower AUC = better + more LR-robust)."""

    best_result: dict = {}
    """The full `submit_bundle` output (auc + curve + per-point flags) for the best valid submission —
    mirrored into `trace.info` by `finalize`."""

    started_at: float = 0.0
    """A wall-clock (epoch `time.time()`) timestamp stamped at the agent's first turn by the budget
    `@stop` (PLAN §11); ``0.0`` means unstamped. Epoch, not `monotonic`, on purpose: `@stop` runs
    host-side but the colocated toolset runs in the GPU box, and only the wall clock agrees across the
    two machines — so the `status`/`run` tools can compute remaining budget consistently with the
    host-side stop. Not the scored quantity — just the research-clock origin."""
