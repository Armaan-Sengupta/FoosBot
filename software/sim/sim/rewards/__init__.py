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
    # Small bonus each time the controlled (or any home) rod newly touches the ball.
    touch: float = 0.0
    # Extra bonus on touch proportional to forward ball speed: touch_forward * max(0, ball_vx).
    touch_forward: float = 0.0
    # Penalty when the ball leaves the table (truncated OOB).
    oob_penalty: float = 0.0
    task: str = "B"  # A=progress, B=score, C=defend
    progress_sign: float | None = None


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
        ball_vx: float | None = None,
        oob: bool = False,
    ) -> float:
        cfg = self.config
        reward = 0.0
        components: dict[str, float] = {}

        if self._prev_ball_x is not None and cfg.ball_progress != 0.0:
            # Task A always uses progress; Task B/C use it as shaping.
            if cfg.task in ("A", "B", "C"):
                sign = (
                    float(cfg.progress_sign)
                    if cfg.progress_sign is not None
                    else (-1.0 if cfg.task == "C" else 1.0)
                )
                progress_weight = sign * cfg.ball_progress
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

        if touched:
            if cfg.touch != 0.0:
                reward += cfg.touch
                components["touch"] = cfg.touch
            if cfg.touch_forward != 0.0 and ball_vx is not None:
                forward_hit = cfg.touch_forward * max(0.0, float(ball_vx))
                reward += forward_hit
                components["touch_forward"] = forward_hit

        if oob and cfg.oob_penalty != 0.0:
            reward -= cfg.oob_penalty
            components["oob_penalty"] = -cfg.oob_penalty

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
            "ball_vx": ball_vx,
            "oob": oob,
        }
        return float(reward)
