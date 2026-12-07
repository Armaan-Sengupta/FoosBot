"""Reward computation and rule-layer constraints for foosball RL."""

from sim.rewards.constraints import (
    ConstraintConfig,
    ConstraintId,
    ConstraintTracker,
    TouchEvent,
)
from sim.rewards.engine import AnnealedRewardConfig, AnnealedRewardEngine

__all__ = [
    "AnnealedRewardConfig",
    "AnnealedRewardEngine",
    "ConstraintConfig",
    "ConstraintId",
    "ConstraintTracker",
    "TouchEvent",
]
