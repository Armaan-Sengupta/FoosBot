"""Reward computation for foosball tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RewardConfig:
    goal_home: float = 1.0
    goal_away: float = -1.0
    ball_progress: float = 0.01
    alive: float = -0.0001
    invalid_goal_penalty: float = 0.0
    task: str = "B"  # A=progress, B=score, C=defend


class RewardComputer:
    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        self._prev_ball_x: float | None = None

    def reset(self, ball_x: float) -> None:
        self._prev_ball_x = float(ball_x)

    def compute(
        self,
        *,
        ball_x: float,
        home_goal: bool,
        away_goal: bool,
        goal_valid: bool,
        info: dict[str, Any],
    ) -> float:
        cfg = self.config
        reward = 0.0

        if self._prev_ball_x is not None and cfg.ball_progress != 0.0:
            # Task A always uses progress; Task B/C use it as shaping.
            if cfg.task in ("A", "B", "C"):
                progress_weight = cfg.ball_progress if cfg.task != "C" else -cfg.ball_progress
                reward += progress_weight * (ball_x - self._prev_ball_x)
        self._prev_ball_x = float(ball_x)

        reward += cfg.alive

        if home_goal:
            if goal_valid:
                reward += cfg.goal_home
                info["valid_home_goal"] = True
            else:
                reward += cfg.invalid_goal_penalty
                info["valid_home_goal"] = False
                info["invalid_home_goal"] = True
        if away_goal:
            # Task C: preventing away goals is primary; still apply penalty.
            reward += cfg.goal_away
            info["away_goal"] = True

        info["reward_components"] = {
            "total": reward,
            "task": cfg.task,
        }
        return float(reward)
