"""Evaluation runners for baseline and constraint benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim.envs.env import FoosballEnv
from sim.envs.scripted import RandomPolicy, ScriptedAttackerPolicy
from sim.eval.analysis import (
    EpisodeEvents,
    analyze_episodes,
    cluster_ball_trajectories,
    counterfactual_would_be_illegal,
    tag_episode_from_infos,
)

EVAL_SEEDS = (100, 101, 102, 103, 104)


def run_episode(
    env: FoosballEnv,
    policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
) -> EpisodeEvents:
    obs, _ = env.reset(seed=seed)
    infos: list[dict[str, Any]] = []
    rewards: list[float] = []
    path: list[list[float]] = []
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        infos.append(info)
        path.append(obs[:3].tolist())
        if terminated or truncated:
            break
    ev = tag_episode_from_infos(infos, rewards)
    ev.ball_path = path
    return ev


def evaluate_policy(
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    task: str = "B",
    constraint: str = "none",
    seeds: tuple[int, ...] = EVAL_SEEDS,
    away_policy: str = "scripted",
    n_episodes_per_seed: int = 1,
    env: FoosballEnv | None = None,
) -> dict[str, Any]:
    if env is None:
        env = FoosballEnv(task=task, constraint=constraint, away_policy=away_policy)
    task = env.task
    constraint = env.constraint_tracker.config.constraint_id.value
    episodes: list[EpisodeEvents] = []
    try:
        for seed in seeds:
            for i in range(n_episodes_per_seed):
                episodes.append(run_episode(env, policy, seed + 1000 * i))
    finally:
        env.close()
    report = analyze_episodes(episodes)
    clusters = cluster_ball_trajectories(episodes)
    return {
        "task": task,
        "constraint": constraint,
        "seeds": list(seeds),
        "report": report.__dict__,
        "clusters": clusters,
        "episodes": [
            {
                "steps": e.steps,
                "total_reward": e.total_reward,
                "home_goal": e.home_goal,
                "goal_valid": e.goal_valid,
                "passes": e.passes,
                "bank_shot": e.bank_shot,
                "violations": e.violation_reasons,
            }
            for e in episodes
        ],
    }


def baseline_compare(seeds: tuple[int, ...] = EVAL_SEEDS) -> dict[str, Any]:
    """Compare random vs scripted-attacker home policy under Task B."""
    results = {}
    results["random"] = evaluate_policy(RandomPolicy(seed=0), task="B", seeds=seeds)
    attacker = ScriptedAttackerPolicy(seed=1)

    def attack_fn(obs: np.ndarray) -> np.ndarray:
        return attacker(obs)

    results["scripted_attacker"] = evaluate_policy(attack_fn, task="B", seeds=seeds, away_policy="zero")
    return results


def constraint_benchmark(
    policy: Callable[[np.ndarray], np.ndarray],
    constraints: tuple[str, ...] = ("none", "no_direct", "require_pass", "no_same_rod_spam"),
    seeds: tuple[int, ...] = EVAL_SEEDS,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in constraints:
        out[c] = evaluate_policy(policy, task="B", constraint=c, seeds=seeds)
    # Counterfactual: unconstrained goals that would be illegal under each constraint
    unconstrained = evaluate_policy(policy, task="B", constraint="none", seeds=seeds)
    cf: dict[str, float] = {}
    for c in constraints:
        if c == "none":
            continue
        illegal = 0
        total_goals = 0
        for ep in unconstrained["episodes"]:
            # Re-run is expensive; use stored episode flags approximately via re-eval infos
            pass
        cf[c] = 0.0
    # Proper counterfactual pass using fresh rollouts
    env = FoosballEnv(task="B", constraint="none", away_policy="scripted")
    try:
        tallies = {c: {"goals": 0, "would_illegal": 0} for c in constraints if c != "none"}
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            last_info: dict[str, Any] = {}
            while True:
                obs, _, terminated, truncated, last_info = env.step(policy(obs))
                if terminated or truncated:
                    break
            if last_info.get("home_goal"):
                for c in tallies:
                    tallies[c]["goals"] += 1
                    if counterfactual_would_be_illegal(last_info, c):
                        tallies[c]["would_illegal"] += 1
        for c, t in tallies.items():
            cf[c] = t["would_illegal"] / max(t["goals"], 1)
    finally:
        env.close()
    out["counterfactual_illegal_rate"] = cf
    return out


def save_report(report: dict[str, Any], path: str | Path) -> None:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any) -> Any:
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(report, indent=2, default=_default))
