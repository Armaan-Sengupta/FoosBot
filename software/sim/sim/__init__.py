"""Foosball MuJoCo simulation and RL training package."""

__version__ = "0.1.0"

from sim.envs.env import ENV_VERSION, FoosballEnv

__all__ = ["FoosballEnv", "ENV_VERSION", "__version__"]
