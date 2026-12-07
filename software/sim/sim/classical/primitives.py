"""Reusable per-rod foosball skill primitives returning normalized (slide_cmd, spin_cmd)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from sim.classical.predictor import predict_ball_intercept

# MuJoCo foot geometry relative to rod axis (table_v1 / ITSF specs).
_FOOT_LOCAL_X = 0.012
_FOOT_LOCAL_Z = -0.062875
_BALL_RADIUS = 0.018
_FOOT_HALF_Y = 0.010

# Ball center z (field top z=0; resting ball ≈ 0.018 m).
BALL_Z_HOP = 0.032  # Low bounce: align only, no whip strike.
BALL_Z_LIFT_MAX = 0.045  # Above this, skip proactive rod lift.
BALL_Z_AIRBORNE = 0.055  # High lob: calm hold, no strike/defend aggression.

ROD_SKILLS = ("defend", "block_lane", "clear", "clear_soft", "pass_to", "shoot", "shoot_soft", "catch", "lift")


def _wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _clamp_cmd(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return float(np.clip(val, -1.0, 1.0))


def _sanitize_cmd(slide_cmd: float, spin_cmd: float) -> tuple[float, float]:
    return (_clamp_cmd(slide_cmd), _clamp_cmd(spin_cmd))


def _parse_slide_limit(slide_limit: float | tuple[float, float] | Sequence[float]) -> tuple[float, float]:
    if isinstance(slide_limit, (int, float, np.floating, np.integer)):
        lim = abs(float(slide_limit))
        return (-lim, lim)
    lo, hi = float(slide_limit[0]), float(slide_limit[1])
    return (min(lo, hi), max(lo, hi))


def _foot_rel_x(rel_spin: float) -> float:
    """Horizontal offset of foot center along the kick direction for relative spin angle.

    In MuJoCo ``axis="0 1 0"``, rotating by ``theta`` around +Y shifts a point
    ``(x0, z0)`` to ``x = x0*cos(theta) + z0*sin(theta)``. Since ``z0 < 0``,
    ``rel_spin > 0`` cocks the foot behind the rod (``foot_rel_x < 0``).
    """
    return _FOOT_LOCAL_X * math.cos(rel_spin) + _FOOT_LOCAL_Z * math.sin(rel_spin)


def _hold_spin(
    target_rel_spin: float,
    rod_spin: float,
    rod_spin_vel: float,
    dir_sign: float,
    kp_spin: float = 4.0,
    kd_spin: float = 0.12,
    max_cmd: float = 0.85,
) -> float:
    rel_spin = _wrap_pi(rod_spin) * dir_sign
    rel_vel = rod_spin_vel * dir_sign
    err = _wrap_pi(target_rel_spin - rel_spin)
    cmd = float(np.clip(kp_spin * err - kd_spin * rel_vel, -max_cmd, max_cmd))
    return dir_sign * cmd


def _best_figure_target_slide(
    target_y: float,
    rod_slide: float,
    figure_ys: Sequence[float] | np.ndarray,
    slide_limit: float | tuple[float, float] | Sequence[float],
) -> tuple[float, float]:
    """Return ``(clamped_desired_slide, best_world_err)`` for the optimal figure."""
    lo, hi = _parse_slide_limit(slide_limit)
    figs = np.asarray(figure_ys, dtype=np.float64).reshape(-1)
    if figs.size == 0:
        figs = np.array([0.0], dtype=np.float64)

    best_slide = float(np.clip(rod_slide, lo, hi))
    best_cost = float("inf")
    best_err = float("inf")
    for fy in figs:
        s_req = float(np.clip(target_y - float(fy), lo, hi))
        err = abs(target_y - (float(fy) + s_req))
        # Prioritize zero tracking error, break ties by shortest travel from current slide.
        cost = err + 1e-3 * abs(s_req - rod_slide) + 1e-4 * abs(s_req)
        if cost < best_cost:
            best_cost = cost
            best_slide = s_req
            best_err = err
    return best_slide, best_err


def track_y(
    target_y: float,
    rod_slide: float,
    figure_ys: Sequence[float] | np.ndarray,
    slide_limit: float | tuple[float, float] | Sequence[float],
    rod_slide_vel: float = 0.0,
    kp: float = 8.0,
    kd: float = 0.35,
) -> tuple[float, float]:
    """Slide the best reachable figure on a rod to align with ``target_y``."""
    desired_slide, _ = _best_figure_target_slide(float(target_y), float(rod_slide), figure_ys, slide_limit)
    slide_cmd = kp * (desired_slide - float(rod_slide)) - kd * float(rod_slide_vel)
    return _sanitize_cmd(slide_cmd, 0.0)


def lift_out_of_way(
    rod_spin: float, rod_spin_vel: float = 0.0, max_cmd: float = 0.40
) -> tuple[float, float]:
    """Rotate rod smoothly toward horizontal (``+-pi/2``) so figures clear the ball."""
    spin = _wrap_pi(float(rod_spin))
    # -pi/2 gives slightly higher foot clearance (0.091 m vs 0.067 m), so break ties toward -pi/2.
    target = -0.5 * math.pi if spin <= 0.1 else 0.5 * math.pi
    err = _wrap_pi(target - spin)
    spin_cmd = float(np.clip(4.0 * err - 0.15 * float(rod_spin_vel), -max_cmd, max_cmd))
    return _sanitize_cmd(0.0, spin_cmd)


def block_goal(
    ball_x: float,
    ball_y: float,
    ball_vx: float,
    ball_vy: float,
    rod_x: float,
    rod_slide: float,
    figure_ys: Sequence[float] | np.ndarray,
    slide_limit: float | tuple[float, float] | Sequence[float],
    goal_x: float = -0.60,
    goal_half_w: float = 0.10,
    rod_slide_vel: float = 0.0,
    rod_spin: float = 0.0,
    rod_spin_vel: float = 0.0,
    direction: float = 1.0,
    max_bounces: int = 4,
    y_bound: float = 0.322,
    decel: float = 0.22,
    restitution: float = 0.65,
    kp: float = 8.0,
    kd: float = 0.35,
    lane_bias_y: float = 0.0,
    ball_z: float = 0.018,
    max_spin_cmd: float = 0.45,
) -> tuple[float, float]:
    """Position nearest figure along predicted intercept or goal-angle shot ray."""
    dir_sign = 1.0 if direction >= 0.0 else -1.0
    rel_x = (float(ball_x) - float(rod_x)) * dir_sign
    rel_vx = float(ball_vx) * dir_sign

    if float(ball_z) > BALL_Z_AIRBORNE:
        spin_cmd = float(np.clip(-0.08 * float(rod_spin_vel), -0.15, 0.15))
        if abs(rel_x) < 0.12:
            slide_cmd = float(np.clip(-0.25 * float(rod_slide_vel), -0.30, 0.30))
        else:
            slide_cmd, _ = track_y(
                float(ball_y),
                rod_slide,
                figure_ys,
                slide_limit,
                rod_slide_vel=rod_slide_vel,
                kp=0.5 * kp,
                kd=kd,
            )
        return _sanitize_cmd(slide_cmd, spin_cmd)

    target_y: float
    if rel_x > -0.01 and rel_vx < -0.05:
        if max_bounces <= 0:
            dt = min(abs(float(rod_x) - float(ball_x)) / max(abs(float(ball_vx)), 1e-6), 1.5)
            target_y = float(np.clip(ball_y + ball_vy * dt, -y_bound, y_bound))
        else:
            pred = predict_ball_intercept(
                ball_x,
                ball_y,
                ball_vx,
                ball_vy,
                target_x=rod_x,
                y_bound=y_bound,
                decel=decel,
                max_time=1.5,
                restitution=restitution,
                max_bounces=max_bounces,
            )
            if pred.will_reach:
                target_y = pred.y_intercept
            else:
                target_y = _shot_ray_y(ball_x, ball_y, rod_x, goal_x, goal_half_w, dir_sign)
    else:
        target_y = _shot_ray_y(ball_x, ball_y, rod_x, goal_x, goal_half_w, dir_sign)

    target_y = float(np.clip(target_y + lane_bias_y, -y_bound, y_bound))
    slide_cmd, _ = track_y(
        target_y,
        rod_slide,
        figure_ys,
        slide_limit,
        rod_slide_vel=rod_slide_vel,
        kp=kp,
        kd=kd,
    )
    # Keep foot low and slightly cocked behind rod for blocking + rapid clear readiness.
    spin_cmd = _hold_spin(0.22, rod_spin, rod_spin_vel, dir_sign, max_cmd=max_spin_cmd)
    return _sanitize_cmd(slide_cmd, spin_cmd)


def _shot_ray_y(
    ball_x: float,
    ball_y: float,
    rod_x: float,
    goal_x: float,
    goal_half_w: float,
    dir_sign: float,
) -> float:
    """Interpolate y along the threat cone from ball toward the defended goal mouth."""
    if (ball_x - rod_x) * dir_sign > 1e-3 and (rod_x - goal_x) * dir_sign > 1e-3:
        denom = ball_x - goal_x
        if abs(denom) > 1e-6:
            # Shade anchor slightly toward near post when ball is wide.
            goal_anchor_y = float(np.clip(0.25 * ball_y, -0.5 * goal_half_w, 0.5 * goal_half_w))
            t = float(np.clip((rod_x - goal_x) / denom, 0.0, 1.0))
            return goal_anchor_y + t * (float(ball_y) - goal_anchor_y)
    # Ball is behind rod: cover near goal mouth without crowding ball's back side.
    return float(np.clip(ball_y, -goal_half_w, goal_half_w))


def timed_kick(
    ball_x: float,
    ball_y: float,
    ball_vx: float,
    ball_vy: float,
    rod_x: float,
    rod_slide: float,
    rod_spin: float,
    figure_ys: Sequence[float] | np.ndarray,
    direction: float = 1.0,
    power: float = 1.0,
    slide_limit: float | tuple[float, float] | Sequence[float] = 0.12,
    rod_slide_vel: float = 0.0,
    rod_spin_vel: float = 0.0,
    aim_y_offset: float = 0.0,
    kp: float = 8.0,
    kd: float = 0.35,
    y_bound: float = 0.322,
    decel: float = 0.22,
    restitution: float = 0.65,
    max_bounces: int = 4,
    ball_z: float = 0.018,
    allow_back_unstick: bool = False,
) -> tuple[float, float]:
    """Align behind the ball, cock figure back on approach, and whip forward in strike zone.

    Avoids self-kicking backward whenever the ball is behind the rod (``rel_x < -0.03``),
    when the ball is airborne, or when the foot is currently swung ahead of the ball.
    """
    dir_sign = 1.0 if direction >= 0.0 else -1.0
    pwr = float(np.clip(power, 0.0, 1.0))
    rel_x = (float(ball_x) - float(rod_x)) * dir_sign
    rel_vx = float(ball_vx) * dir_sign
    rel_spin = _wrap_pi(float(rod_spin)) * dir_sign
    foot_rx = _foot_rel_x(rel_spin)
    speed_xy = math.hypot(float(ball_vx), float(ball_vy))
    is_slow = (speed_xy < 0.12) and (float(ball_z) <= 0.035)

    figs = np.asarray(figure_ys, dtype=np.float64).reshape(-1)
    if figs.size == 0:
        figs = np.array([0.0], dtype=np.float64)
    lat_err = float(np.min(np.abs((figs + float(rod_slide)) - float(ball_y))))

    # Airborne high-lob guard: hold calm to avoid swatting a flying ball out of bounds.
    if float(ball_z) > BALL_Z_AIRBORNE:
        spin_cmd = float(np.clip(-0.08 * float(rod_spin_vel), -0.15, 0.15))
        if abs(rel_x) < 0.12:
            slide_cmd = float(np.clip(-0.25 * float(rod_slide_vel), -0.30, 0.30))
        else:
            slide_cmd, _ = track_y(
                float(ball_y),
                rod_slide,
                figs,
                slide_limit,
                rod_slide_vel=rod_slide_vel,
                kp=0.5 * kp,
                kd=kd,
            )
        return _sanitize_cmd(slide_cmd, spin_cmd)

    # Predict intercept slightly in front of rod when ball is approaching from front.
    target_y = float(ball_y)
    if rel_x > 0.05 and rel_vx < -0.05:
        if max_bounces <= 0:
            dt = min((rel_x - 0.025) / max(abs(rel_vx), 0.2), 0.35)
            target_y = float(np.clip(ball_y + ball_vy * dt, -y_bound, y_bound))
        else:
            pred = predict_ball_intercept(
                ball_x,
                ball_y,
                ball_vx,
                ball_vy,
                target_x=rod_x + 0.025 * dir_sign,
                y_bound=y_bound,
                decel=decel,
                max_time=0.6,
                restitution=restitution,
                max_bounces=max_bounces,
            )
            if pred.will_reach:
                target_y = pred.y_intercept
    elif rel_x >= -0.03 and rel_x <= 0.06 and abs(ball_vy) > 0.05:
        # Tiny lead compensation for 10 ms control step.
        target_y = float(np.clip(ball_y + 0.018 * ball_vy, -y_bound, y_bound))

    desired_y = float(np.clip(target_y + aim_y_offset, -y_bound, y_bound))
    slide_cmd, _ = track_y(
        desired_y,
        rod_slide,
        figs,
        slide_limit,
        rod_slide_vel=rod_slide_vel,
        kp=kp,
        kd=kd,
    )

    # Low-bounce guard: align laterally without whipping a hopping ball.
    if float(ball_z) > BALL_Z_HOP:
        spin_cmd = _hold_spin(0.10, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.30)
        return _sanitize_cmd(slide_cmd, spin_cmd)

    # 1. Ball is behind the rod: never back-kick into own half!
    #    Non-GK rods may gently nudge a dead ball trapped right behind the rod back into play.
    if allow_back_unstick and is_slow and speed_xy < 0.08 and -0.060 <= rel_x < -0.025:
        offset_y = 0.012 if float(ball_y) < 0.0 else -0.012
        unstick_y = float(np.clip(float(ball_y) + offset_y, -y_bound, y_bound))
        slide_cmd, _ = track_y(
            unstick_y,
            rod_slide,
            figs,
            slide_limit,
            rod_slide_vel=rod_slide_vel,
            kp=kp,
            kd=kd,
        )
        spin_cmd = (
            _hold_spin(0.95, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.45)
            if rel_spin < 0.85
            else -dir_sign * 0.35
        )
        return _sanitize_cmd(slide_cmd, spin_cmd)

    if rel_x < -0.03:
        if rel_x > -0.10 and rel_vx > 0.05:
            # Ball is rolling forward from behind; lift clear over top so it enters strike zone.
            _, spin_cmd = lift_out_of_way(rod_spin, rod_spin_vel=rod_spin_vel)
            return _sanitize_cmd(slide_cmd, spin_cmd)
        if rel_x > -0.08 and lat_err < 0.04 and rel_spin < 1.15:
            # Foot is low near ball behind rod: rotate forward/up smoothly away from ball.
            return _sanitize_cmd(slide_cmd, -dir_sign * 0.35)
        spin_cmd = _hold_spin(0.55, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.6)
        return _sanitize_cmd(slide_cmd, spin_cmd)

    # 2. Strike x-window: [-0.03, +0.06] (extended to +0.062 for slow balls) along kick direction.
    if -0.03 <= rel_x <= (0.062 if is_slow else 0.06):
        # If foot is currently swung ahead of the ball, dodge cleanly or arrest follow-through without uppercutting.
        if rel_spin < -0.06 or (foot_rx > rel_x + 0.008 and lat_err < 0.045):
            if is_slow:
                dodge_y = float(np.clip(float(ball_y) + (0.048 if ball_y <= 0.0 else -0.048), -y_bound, y_bound))
                slide_cmd, _ = track_y(
                    dodge_y,
                    rod_slide,
                    figs,
                    slide_limit,
                    rod_slide_vel=rod_slide_vel,
                    kp=kp,
                    kd=kd,
                )
                if lat_err < 0.036:
                    spin_cmd = _hold_spin(-0.15, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.25)
                else:
                    spin_cmd = _hold_spin(0.72, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.80)
                return _sanitize_cmd(slide_cmd, spin_cmd)
            if foot_rx > rel_x + 0.008 and lat_err < 0.045:
                if lat_err < 0.038:
                    dodge_y = float(ball_y) + (0.045 if ball_y < 0.0 else -0.045)
                    slide_cmd, _ = track_y(
                        dodge_y,
                        rod_slide,
                        figs,
                        slide_limit,
                        rod_slide_vel=rod_slide_vel,
                        kp=kp,
                        kd=kd,
                    )
                    spin_cmd = _hold_spin(-0.22, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.25)
                    return _sanitize_cmd(slide_cmd, spin_cmd)
                return _sanitize_cmd(slide_cmd, -dir_sign * 0.35)
            spin_cmd = _hold_spin(-0.22, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.35)
            return _sanitize_cmd(slide_cmd, spin_cmd)

        strike_lat_tol = _BALL_RADIUS + _FOOT_HALF_Y + 0.002  # 0.030 m
        if rel_x <= 0.045 and lat_err <= strike_lat_tol and foot_rx <= rel_x + 0.006:
            return _sanitize_cmd(slide_cmd, -dir_sign * pwr)
        if is_slow and rel_x <= 0.062 and lat_err <= 0.036 and foot_rx <= rel_x + 0.012:
            poke_pwr = min(pwr, 0.55) if rel_x > 0.045 else pwr
            return _sanitize_cmd(slide_cmd, -dir_sign * poke_pwr)

        # Still sliding into lateral alignment: hold cocked behind ball.
        cock_angle = 0.72 if rel_x < 0.015 else 0.55
        spin_cmd = _hold_spin(cock_angle, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.85)
        return _sanitize_cmd(slide_cmd, spin_cmd)

    # 3. Approaching from front (0.06 < rel_x <= 0.22): cock figure back ready to fire.
    if 0.06 < rel_x <= 0.22:
        cock_angle = 0.62 if rel_vx < -0.05 else 0.45
        spin_cmd = _hold_spin(cock_angle, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.8)
        return _sanitize_cmd(slide_cmd, spin_cmd)

    # 4. Ball far in front: hold ready neutral/slightly cocked posture.
    spin_cmd = _hold_spin(0.30, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.6)
    return _sanitize_cmd(slide_cmd, spin_cmd)


def execute_rod_skill(
    skill: str,
    ball_x: float = 0.0,
    ball_y: float = 0.0,
    ball_vx: float = 0.0,
    ball_vy: float = 0.0,
    rod_x: float = 0.0,
    rod_slide: float = 0.0,
    rod_spin: float = 0.0,
    figure_ys: Sequence[float] | np.ndarray = (0.0,),
    slide_limit: float | tuple[float, float] | Sequence[float] = 0.12,
    rod_slide_vel: float = 0.0,
    rod_spin_vel: float = 0.0,
    direction: float = 1.0,
    target_y: float | None = None,
    goal_x: float = -0.60,
    goal_half_w: float = 0.10,
    power: float = 1.0,
    max_bounces: int = 4,
    y_bound: float = 0.322,
    decel: float = 0.22,
    restitution: float = 0.65,
    kp: float = 8.0,
    kd: float = 0.35,
    ball_z: float = 0.018,
) -> tuple[float, float]:
    """Dispatch high-level per-rod skill command to normalized ``(slide_cmd, spin_cmd)``.

    Supported skills: ``defend``, ``block_lane``, ``clear``, ``pass_to``, ``shoot``,
    ``catch``, ``lift``.
    """
    name = str(skill).strip().lower()
    if name not in ROD_SKILLS:
        raise ValueError(f"Unknown rod skill {skill!r}. Expected one of {ROD_SKILLS}.")

    dir_sign = 1.0 if direction >= 0.0 else -1.0
    rel_x = (float(ball_x) - float(rod_x)) * dir_sign
    rel_vx = float(ball_vx) * dir_sign

    if name == "lift":
        return lift_out_of_way(rod_spin, rod_spin_vel=rod_spin_vel)

    if name == "defend":
        figs = np.asarray(figure_ys, dtype=np.float64).reshape(-1)
        if figs.size == 0:
            figs = np.array([0.0], dtype=np.float64)
        lat_err = float(np.min(np.abs((figs + float(rod_slide)) - float(ball_y))))
        if -0.025 <= rel_x <= 0.06 and lat_err <= 0.045:
            return timed_kick(
                ball_x,
                ball_y,
                ball_vx,
                ball_vy,
                rod_x,
                rod_slide,
                rod_spin,
                figs,
                direction=dir_sign,
                power=min(1.0, 0.9 * power),
                slide_limit=slide_limit,
                rod_slide_vel=rod_slide_vel,
                rod_spin_vel=rod_spin_vel,
                kp=kp,
                kd=kd,
                y_bound=y_bound,
                decel=decel,
                restitution=restitution,
                max_bounces=max_bounces,
                ball_z=ball_z,
            )
        return block_goal(
            ball_x,
            ball_y,
            ball_vx,
            ball_vy,
            rod_x,
            rod_slide,
            figs,
            slide_limit,
            goal_x=goal_x,
            goal_half_w=goal_half_w,
            rod_slide_vel=rod_slide_vel,
            rod_spin=rod_spin,
            rod_spin_vel=rod_spin_vel,
            direction=dir_sign,
            max_bounces=max_bounces,
            y_bound=y_bound,
            decel=decel,
            restitution=restitution,
            kp=kp,
            kd=kd,
            ball_z=ball_z,
        )

    if name == "block_lane":
        lane_y = float(target_y) if target_y is not None else float(ball_y)
        if target_y is None and rel_x > 0.02 and rel_vx < -0.05:
            pred = predict_ball_intercept(
                ball_x,
                ball_y,
                ball_vx,
                ball_vy,
                target_x=rod_x,
                y_bound=y_bound,
                decel=decel,
                max_time=1.0,
                restitution=restitution,
                max_bounces=max(1, max_bounces),
            )
            if pred.will_reach:
                lane_y = pred.y_intercept
        slide_cmd, _ = track_y(
            lane_y,
            rod_slide,
            figure_ys,
            slide_limit,
            rod_slide_vel=rod_slide_vel,
            kp=kp,
            kd=kd,
        )
        spin_cmd = _hold_spin(0.20, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.6)
        return _sanitize_cmd(slide_cmd, spin_cmd)

    if name in ("clear", "clear_soft"):
        eff_power = power if name == "clear" else min(power, 0.60)
        aim_offset = 0.0
        if target_y is not None:
            aim_offset = float(np.clip((float(ball_y) - float(target_y)) * 0.025, -0.008, 0.008))
        return timed_kick(
            ball_x,
            ball_y,
            ball_vx,
            ball_vy,
            rod_x,
            rod_slide,
            rod_spin,
            figure_ys,
            direction=dir_sign,
            power=eff_power,
            slide_limit=slide_limit,
            rod_slide_vel=rod_slide_vel,
            rod_spin_vel=rod_spin_vel,
            aim_y_offset=aim_offset,
            kp=kp,
            kd=kd,
            y_bound=y_bound,
            decel=decel,
            restitution=restitution,
            max_bounces=max_bounces,
            ball_z=ball_z,
        )

    if name == "pass_to":
        aim_offset = 0.0
        if target_y is not None:
            aim_offset = float(np.clip((float(ball_y) - float(target_y)) * 0.03, -0.009, 0.009))
        return timed_kick(
            ball_x,
            ball_y,
            ball_vx,
            ball_vy,
            rod_x,
            rod_slide,
            rod_spin,
            figure_ys,
            direction=dir_sign,
            power=min(power, 0.68),
            slide_limit=slide_limit,
            rod_slide_vel=rod_slide_vel,
            rod_spin_vel=rod_spin_vel,
            aim_y_offset=aim_offset,
            kp=kp,
            kd=kd,
            y_bound=y_bound,
            decel=decel,
            restitution=restitution,
            max_bounces=max_bounces,
            ball_z=ball_z,
        )

    if name in ("shoot", "shoot_soft"):
        eff_power = power if name == "shoot" else min(power, 0.58)
        goal_y = float(target_y) if target_y is not None else (-0.075 if ball_y >= 0.0 else 0.075)
        aim_offset = float(np.clip((float(ball_y) - goal_y) * 0.025, -0.008, 0.008))
        return timed_kick(
            ball_x,
            ball_y,
            ball_vx,
            ball_vy,
            rod_x,
            rod_slide,
            rod_spin,
            figure_ys,
            direction=dir_sign,
            power=eff_power,
            slide_limit=slide_limit,
            rod_slide_vel=rod_slide_vel,
            rod_spin_vel=rod_spin_vel,
            aim_y_offset=aim_offset,
            kp=kp,
            kd=kd,
            y_bound=y_bound,
            decel=decel,
            restitution=restitution,
            max_bounces=max_bounces,
            ball_z=ball_z,
        )

    # name == "catch"
    catch_y = float(ball_y)
    if rel_x > 0.02 and rel_vx < -0.05:
        pred = predict_ball_intercept(
            ball_x,
            ball_y,
            ball_vx,
            ball_vy,
            target_x=rod_x + 0.015 * dir_sign,
            y_bound=y_bound,
            decel=decel,
            max_time=1.0,
            restitution=restitution,
            max_bounces=max(1, max_bounces),
        )
        if pred.will_reach:
            catch_y = pred.y_intercept
    slide_cmd, _ = track_y(
        catch_y,
        rod_slide,
        figure_ys,
        slide_limit,
        rod_slide_vel=rod_slide_vel,
        kp=kp,
        kd=kd,
    )
    # Cushion incoming pace forward slightly, then pin lightly once ball slows.
    cushion_angle = -0.32 if rel_vx < -0.4 else 0.30
    spin_cmd = _hold_spin(cushion_angle, rod_spin, rod_spin_vel, dir_sign, max_cmd=0.55)
    return _sanitize_cmd(slide_cmd, spin_cmd)
