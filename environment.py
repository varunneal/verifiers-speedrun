"""Root environment entry point for `prime eval run` compatibility.

This file supports both the v1 taskset interface (preferred) and the v0
load_environment bridge.
"""

from nanogpt_speedrun import NanoGPTSpeedrunTaskset

__all__ = ["NanoGPTSpeedrunTaskset"]
