"""State snapshot logging and deterministic rollout replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim.envs.env import FoosballEnv


class StateLogger:
    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.frames.clear()

    def log(self, env: FoosballEnv, action: np.ndarray, reward: float, info: dict[str, Any]) -> None:
        snap = env.snapshot()
        self.frames.append(
            {
                "step": snap["step"],
                "qpos": snap["qpos"].tolist(),
                "qvel": snap["qvel"].tolist(),
                "action": np.asarray(action, dtype=np.float32).tolist(),
                "reward": float(reward),
                "info": {
                    k: v
                    for k, v in info.items()
                    if isinstance(v, (int, float, bool, str, list))
                },
            }
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.frames, indent=2))


def replay_rollout(
    env: FoosballEnv,
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 100,
    max_steps: int | None = None,
    logger: StateLogger | None = None,
) -> dict[str, Any]:
    """Run a deterministic rollout and return summary metrics."""
    obs, info = env.reset(seed=seed, options={"reset_mode": "deterministic"})
    if logger:
        logger.reset()
    total_reward = 0.0
    steps = 0
    limit = max_steps or env.max_episode_steps
    last_info = info
    while steps < limit:
        action = policy(obs)
        obs, reward, terminated, truncated, last_info = env.step(action)
        total_reward += float(reward)
        steps += 1
        if logger:
            logger.log(env, action, float(reward), last_info)
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "steps": steps,
        "total_reward": total_reward,
        "home_goal": bool(last_info.get("home_goal", False)),
        "away_goal": bool(last_info.get("away_goal", False)),
        "goal_valid": bool(last_info.get("goal_valid", False)),
        "info": last_info,
    }
