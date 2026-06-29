"""Per-rollout mutable state for the nanogpt-speedrun environment."""

import verifiers.v1 as vf


class SpeedrunState(vf.State):
    """Tracks the agent's progress across turns.

    Scalar fields synced via the framework's state channel.
    Complex data (run records, scratchpad) stored as dict entries via self.state[key].
    """

    num_submissions: int = 0
    max_submissions: int = 10
    best_time: float = -1.0
    best_run_id: str = ""
    num_errors: int = 0
    num_successful: int = 0
