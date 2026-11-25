"""Analytic 2D ball trajectory predictor with multi-bounce wall reflection and rolling friction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InterceptPrediction:
    """Result of predicting when and where the ball crosses a target x-plane."""

    will_reach: bool
    t_intercept: float
    y_intercept: float
    vy_at_intercept: float
    speed_at_intercept: float


def _solve_travel_time(delta: float, vel: float, accel: float) -> float:
    """Return earliest non-negative time to cover ``delta`` under constant ``accel``.

    Uses Citardauq's formula so ``accel == 0`` and tiny ``accel`` are exact without
    catastrophic cancellation. Returns ``inf`` if the ball stops or turns around
    before reaching ``delta``.
    """
    if abs(delta) <= 1e-9:
        return 0.0
    if delta * vel <= 0.0:
        return float("inf")
    disc = vel * vel + 2.0 * accel * delta
    if disc < 0.0:
        return float("inf")
    sgn = 1.0 if vel >= 0.0 else -1.0
    denom = vel + sgn * math.sqrt(disc)
    if abs(denom) <= 1e-12:
        return float("inf")
    t = (2.0 * delta) / denom
    return t if t >= 0.0 else float("inf")


def predict_ball_intercept(
    ball_x: float,
    ball_y: float,
    ball_vx: float,
    ball_vy: float,
    target_x: float,
    y_bound: float = 0.322,
    decel: float = 0.25,
    max_time: float = 1.5,
    restitution: float = 0.85,
    max_bounces: int = 32,
) -> InterceptPrediction:
    """Predict ball intercept at ``target_x`` with multi-bounce wall reflections.

    Models isotropic rolling deceleration ``dv/dt = -decel * v / |v|`` along
    free-flight segments and specular side-wall bounces at ``y = +/-y_bound``
    scaling ``vy`` by ``-restitution``.
    """
    bound = max(float(y_bound), 1e-6)
    decel = max(float(decel), 0.0)
    max_time = max(float(max_time), 0.0)
    restitution = max(float(restitution), 0.0)

    x_cur = float(ball_x)
    y_cur = float(np.clip(ball_y, -bound, bound))
    vx = float(ball_vx)
    vy = float(ball_vy)
    target_x = float(target_x)

    if not (math.isfinite(x_cur) and math.isfinite(y_cur) and math.isfinite(vx) and math.isfinite(vy)):
        return InterceptPrediction(False, float("inf"), 0.0, 0.0, 0.0)

    dx0 = target_x - x_cur
    speed0 = math.hypot(vx, vy)
    if abs(dx0) <= 1e-7:
        return InterceptPrediction(True, 0.0, y_cur, vy, speed0)
    if dx0 * vx <= 0.0 or max_time <= 0.0:
        return InterceptPrediction(False, float("inf"), y_cur, vy, speed0)

    t_cur = 0.0
    bounces = 0

    while True:
        speed = math.hypot(vx, vy)
        if speed <= 1e-9 or t_cur >= max_time:
            return InterceptPrediction(False, float("inf"), y_cur, vy, speed)

        if decel > 0.0:
            ax = -decel * (vx / speed)
            ay = -decel * (vy / speed)
            dt_stop = speed / decel
        else:
            ax = 0.0
            ay = 0.0
            dt_stop = float("inf")

        dt_limit = min(max_time - t_cur, dt_stop)
        dt_x = _solve_travel_time(target_x - x_cur, vx, ax)

        if abs(vy) <= 1e-9:
            dt_wall = float("inf")
            wall_y = y_cur
        else:
            wall_y = bound if vy > 0.0 else -bound
            dy_wall = wall_y - y_cur
            dt_wall = 0.0 if abs(dy_wall) <= 1e-12 else _solve_travel_time(dy_wall, vy, ay)

        if dt_x <= dt_wall and dt_x <= dt_limit and math.isfinite(dt_x):
            y_end = float(np.clip(y_cur + vy * dt_x + 0.5 * ay * dt_x * dt_x, -bound, bound))
            vx_end = vx + ax * dt_x
            vy_end = vy + ay * dt_x
            return InterceptPrediction(
                will_reach=True,
                t_intercept=float(t_cur + dt_x),
                y_intercept=y_end,
                vy_at_intercept=float(vy_end),
                speed_at_intercept=float(math.hypot(vx_end, vy_end)),
            )

        if dt_wall <= dt_limit and math.isfinite(dt_wall):
            vx_hit = vx + ax * dt_wall
            vy_hit = vy + ay * dt_wall
            if bounces >= max_bounces:
                return InterceptPrediction(
                    will_reach=False,
                    t_intercept=float("inf"),
                    y_intercept=float(wall_y),
                    vy_at_intercept=float(vy_hit),
                    speed_at_intercept=float(math.hypot(vx_hit, vy_hit)),
                )
            x_cur = x_cur + vx * dt_wall + 0.5 * ax * dt_wall * dt_wall
            y_cur = wall_y
            vx = vx_hit
            vy = -vy_hit * restitution
            t_cur += dt_wall
            bounces += 1
            continue

        y_end = float(np.clip(y_cur + vy * dt_limit + 0.5 * ay * dt_limit * dt_limit, -bound, bound))
        if dt_limit >= dt_stop:
            return InterceptPrediction(False, float("inf"), y_end, 0.0, 0.0)
        vx_end = vx + ax * dt_limit
        vy_end = vy + ay * dt_limit
        return InterceptPrediction(
            will_reach=False,
            t_intercept=float("inf"),
            y_intercept=y_end,
            vy_at_intercept=float(vy_end),
            speed_at_intercept=float(math.hypot(vx_end, vy_end)),
        )
