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
    # Dense shaping: reward for closing lateral gap between controlled rod and ball.
    ball_track: float = 0.0
    # Bonus each time the controlled (or any home) rod newly touches the ball.
    touch: float = 0.0
    task: str = "B"  # A=progress, B=score, C=defend


class RewardComputer:
    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        self._prev_ball_x: float | None = None
        self._prev_track_error: float | None = None

    def reset(self, ball_x: float, track_error: float | None = None) -> None:
        self._prev_ball_x = float(ball_x)
        self._prev_track_error = None if track_error is None else float(track_error)

    def compute(
        self,
        *,
        ball_x: float,
        home_goal: bool,
        away_goal: bool,
        goal_valid: bool,
        info: dict[str, Any],
        track_error: float | None = None,
        touched: bool = False,
    ) -> float:
        cfg = self.config
        reward = 0.0
        components: dict[str, float] = {}

        if self._prev_ball_x is not None and cfg.ball_progress != 0.0:
            # Task A always uses progress; Task B/C use it as shaping.
            if cfg.task in ("A", "B", "C"):
                progress_weight = cfg.ball_progress if cfg.task != "C" else -cfg.ball_progress
                progress = progress_weight * (ball_x - self._prev_ball_x)
                reward += progress
                components["ball_progress"] = progress
        self._prev_ball_x = float(ball_x)

        if track_error is not None and cfg.ball_track != 0.0:
            # Reward closing the lateral gap to the ball (follow along the rod axis).
            if self._prev_track_error is not None:
                track = cfg.ball_track * (self._prev_track_error - float(track_error))
                reward += track
                components["ball_track"] = track
            self._prev_track_error = float(track_error)
        elif track_error is not None:
            self._prev_track_error = float(track_error)

        if touched and cfg.touch != 0.0:
            reward += cfg.touch
            components["touch"] = cfg.touch

        reward += cfg.alive
        components["alive"] = cfg.alive

        if home_goal:
            if goal_valid:
                reward += cfg.goal_home
                components["goal_home"] = cfg.goal_home
                info["valid_home_goal"] = True
            else:
                reward += cfg.invalid_goal_penalty
                components["invalid_goal_penalty"] = cfg.invalid_goal_penalty
                info["valid_home_goal"] = False
                info["invalid_home_goal"] = True
        if away_goal:
            # Task C: preventing away goals is primary; still apply penalty.
            reward += cfg.goal_away
            components["goal_away"] = cfg.goal_away
            info["away_goal"] = True

        components["total"] = reward
        info["reward_components"] = {
            **components,
            "task": cfg.task,
            "track_error": track_error,
            "touched": touched,
        }
        return float(reward)
