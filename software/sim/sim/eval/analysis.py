"""Event tagging and creativity / constraint analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeEvents:
    touches: list[str] = field(default_factory=list)
    wall_hits: int = 0
    passes: int = 0
    bank_shot: bool = False
    rebound_chain: int = 0
    home_goal: bool = False
    away_goal: bool = False
    goal_valid: bool = False
    violation_reasons: list[str] = field(default_factory=list)
    total_reward: float = 0.0
    steps: int = 0
    ball_path: list[list[float]] = field(default_factory=list)


def tag_episode_from_infos(infos: list[dict[str, Any]], rewards: list[float]) -> EpisodeEvents:
    ev = EpisodeEvents()
    if not infos:
        return ev
    last = infos[-1]
    ev.touches = list(last.get("touch_sequence", []))
    ev.wall_hits = int(last.get("wall_hits", 0))
    ev.passes = int(last.get("pass_count", 0))
    ev.home_goal = bool(last.get("home_goal", False))
    ev.away_goal = bool(last.get("away_goal", False))
    ev.goal_valid = bool(last.get("goal_valid", False))
    ev.violation_reasons = list(last.get("violation_reasons", []))
    ev.total_reward = float(sum(rewards))
    ev.steps = len(rewards)
    # Bank shot heuristic: wall hit occurred and then a valid/invalid home goal
    ev.bank_shot = ev.wall_hits > 0 and ev.home_goal
    # Rebound chain: count wall events in touch sequence
    ev.rebound_chain = sum(1 for t in ev.touches if t.startswith("wall:"))
    return ev


def counterfactual_would_be_illegal(info: dict[str, Any], constraint_id: str) -> bool:
    """Given terminal info from an unconstrained episode, ask if goal would violate constraint."""
    if not info.get("home_goal"):
        return False
    home_touches = int(info.get("home_touch_count", 0))
    passes = int(info.get("pass_count", 0))
    walls = int(info.get("wall_hits", 0))
    consecutive = int(info.get("consecutive_same_rod", 0))
    if constraint_id == "no_direct":
        return home_touches <= 1 and walls == 0
    if constraint_id == "require_pass":
        return passes < 1
    if constraint_id == "no_same_rod_spam":
        return consecutive > 3
    return False


@dataclass
class CreativityReport:
    n_episodes: int
    success_rate: float
    valid_goal_rate: float
    violation_rate: float
    mean_reward: float
    strategy_counts: dict[str, int]
    mean_passes: float
    bank_shot_rate: float
    unique_touch_patterns: int


def analyze_episodes(episodes: list[EpisodeEvents]) -> CreativityReport:
    n = len(episodes) or 1
    successes = sum(1 for e in episodes if e.goal_valid)
    home_goals = sum(1 for e in episodes if e.home_goal)
    violations = sum(1 for e in episodes if e.home_goal and not e.goal_valid)
    strategies: Counter[str] = Counter()
    patterns = set()
    for e in episodes:
        if e.goal_valid and e.passes >= 1:
            strategies["pass_then_score"] += 1
        elif e.goal_valid and e.bank_shot:
            strategies["bank_shot"] += 1
        elif e.goal_valid:
            strategies["direct_or_other"] += 1
        elif e.home_goal and not e.goal_valid:
            strategies["illegal_attempt"] += 1
        else:
            strategies["no_goal"] += 1
        patterns.add(tuple(e.touches[-8:]))
    return CreativityReport(
        n_episodes=len(episodes),
        success_rate=successes / n,
        valid_goal_rate=successes / n,
        violation_rate=violations / max(home_goals, 1),
        mean_reward=float(np.mean([e.total_reward for e in episodes])) if episodes else 0.0,
        strategy_counts=dict(strategies),
        mean_passes=float(np.mean([e.passes for e in episodes])) if episodes else 0.0,
        bank_shot_rate=sum(1 for e in episodes if e.bank_shot) / n,
        unique_touch_patterns=len(patterns),
    )


def cluster_ball_trajectories(
    episodes: list[EpisodeEvents], n_clusters: int = 3
) -> dict[str, Any]:
    """Lightweight trajectory diversity proxy via endpoint / path statistics."""
    if not episodes:
        return {"n_clusters": 0, "labels": [], "diversity": 0.0}
    feats = []
    for e in episodes:
        if e.ball_path:
            arr = np.asarray(e.ball_path, dtype=np.float64)
            feat = np.concatenate(
                [
                    arr[0, :2],
                    arr[-1, :2],
                    arr.mean(axis=0)[:2],
                    arr.std(axis=0)[:2],
                    [float(e.passes), float(e.wall_hits)],
                ]
            )
        else:
            feat = np.zeros(10)
        feats.append(feat)
    X = np.asarray(feats)
    # Simple k-means without sklearn dependency
    k = min(n_clusters, len(X))
    rng = np.random.default_rng(0)
    centers = X[rng.choice(len(X), size=k, replace=False)]
    labels = np.zeros(len(X), dtype=int)
    for _ in range(20):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        for i in range(k):
            mask = labels == i
            if mask.any():
                centers[i] = X[mask].mean(axis=0)
    # Diversity: entropy of cluster assignment
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    p = counts / counts.sum()
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return {
        "n_clusters": k,
        "labels": labels.tolist(),
        "cluster_sizes": counts.tolist(),
        "diversity_entropy": entropy,
    }
