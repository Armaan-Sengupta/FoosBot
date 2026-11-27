"""GPU-accelerated MuJoCo MJX foosball environment, opponents, and PPO training stack."""

from sim.mjx.env import (
    MJXEnvConfig,
    MJXEnvState,
    MJXFoosballEnv,
    apply_action_mode_to_vel,
    mirror_action_from_away,
    mirror_obs_for_away,
)
from sim.mjx.ppo import MJXPPOConfig, train_mjx_ppo

__all__ = [
    "MJXEnvConfig",
    "MJXEnvState",
    "MJXFoosballEnv",
    "MJXPPOConfig",
    "apply_action_mode_to_vel",
    "mirror_action_from_away",
    "mirror_obs_for_away",
    "train_mjx_ppo",
]
