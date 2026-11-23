"""Evaluation and creativity analysis."""

from sim.eval.adapter import (
    CallablePolicyAdapter,
    NumpyMLPPolicyAdapter,
    PolicyAdapter,
    SB3PolicyAdapter,
    evaluate_matchup,
    resolve_vecnormalize_path,
)
from sim.eval.analysis import (
    CreativityReport,
    EpisodeEvents,
    analyze_episodes,
    cluster_ball_trajectories,
    counterfactual_would_be_illegal,
    tag_episode_from_infos,
)
from sim.eval.runner import (
    EVAL_SEEDS,
    baseline_compare,
    constraint_benchmark,
    evaluate_policy,
    save_report,
)

__all__ = [
    "CallablePolicyAdapter",
    "CreativityReport",
    "EpisodeEvents",
    "EVAL_SEEDS",
    "NumpyMLPPolicyAdapter",
    "PolicyAdapter",
    "SB3PolicyAdapter",
    "analyze_episodes",
    "baseline_compare",
    "cluster_ball_trajectories",
    "constraint_benchmark",
    "counterfactual_would_be_illegal",
    "evaluate_matchup",
    "evaluate_policy",
    "resolve_vecnormalize_path",
    "save_report",
    "tag_episode_from_infos",
]
