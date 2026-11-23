"""Foosball MuJoCo simulation and RL training package."""

__version__ = "2.0.0"

from sim.actions import (
    ACTION_MODES,
    MACRO_SKILLS,
    HybridSkillActionWrapper,
    MacroActionWrapper,
    PositionPDActionWrapper,
    VelocityActionWrapper,
    wrap_action_mode,
)
from sim.classical import (
    ClassicalFoosballPolicy,
    InterceptPrediction,
    execute_rod_skill,
    predict_ball_intercept,
)
from sim.envs.env import ENV_VERSION, MODEL_VARIANTS, FoosballEnv, make_env
from sim.envs.spawn import SPAWN_MODES, BallSpawnConfig
from sim.events import EventDetector, SimEvents
from sim.eval import NumpyMLPPolicyAdapter, PolicyAdapter, SB3PolicyAdapter, CallablePolicyAdapter, evaluate_matchup
from sim.physics import DEFAULT_PHYSICS_CONFIG, DEFAULT_TABLE_SPEC, PhysicsConfig, TableSpec
from sim.rewards.v2 import AnnealedRewardConfig, AnnealedRewardEngine

__all__ = [
    "ACTION_MODES",
    "AnnealedRewardConfig",
    "AnnealedRewardEngine",
    "BallSpawnConfig",
    "CallablePolicyAdapter",
    "ClassicalFoosballPolicy",
    "DEFAULT_PHYSICS_CONFIG",
    "DEFAULT_TABLE_SPEC",
    "ENV_VERSION",
    "EventDetector",
    "FoosballEnv",
    "HybridSkillActionWrapper",
    "InterceptPrediction",
    "MACRO_SKILLS",
    "MODEL_VARIANTS",
    "MacroActionWrapper",
    "NumpyMLPPolicyAdapter",
    "PhysicsConfig",
    "PolicyAdapter",
    "PositionPDActionWrapper",
    "SB3PolicyAdapter",
    "SPAWN_MODES",
    "SimEvents",
    "TableSpec",
    "VelocityActionWrapper",
    "__version__",
    "evaluate_matchup",
    "execute_rod_skill",
    "make_env",
    "predict_ball_intercept",
    "wrap_action_mode",
]
