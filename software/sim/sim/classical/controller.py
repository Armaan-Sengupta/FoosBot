"""Classical multi-rod foosball controller supporting home/away mirroring, v1/v2 obs, and difficulty tiers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from sim.classical.predictor import predict_ball_intercept
from sim.classical.primitives import (
    BALL_Z_LIFT_MAX,
    _hold_spin,
    block_goal,
    lift_out_of_way,
    timed_kick,
    track_y,
)

ROD_NAMES = ("gk", "def", "mid", "fwd")

# ITSF / table_v1 & table_v2 defaults when configure_from_model is not called.
_DEFAULT_ROD_X: dict[str, dict[str, float]] = {
    "home": {"gk": -0.525, "def": -0.375, "mid": -0.075, "fwd": 0.225},
    "away": {"gk": 0.525, "def": 0.375, "mid": 0.075, "fwd": -0.225},
}
_DEFAULT_FIGURE_YS: dict[str, tuple[float, ...]] = {
    "gk": (0.0,),
    "def": (-0.13, 0.13),
    "mid": (-0.24, -0.12, 0.0, 0.12, 0.24),
    "fwd": (-0.20, 0.0, 0.20),
}
_DEFAULT_SLIDE_LIMITS: dict[str, tuple[float, float]] = {
    "gk": (-0.11, 0.11),
    "def": (-0.185, 0.185),
    "mid": (-0.08, 0.08),
    "fwd": (-0.12, 0.12),
}


@dataclass(frozen=True)
class _DifficultyProfile:
    max_bounces: int
    kp_slide_phys: float
    kd_slide_phys: float
    power: float
    use_rod_lift: bool
    corner_aim: bool
    gk_def_overlap: bool
    alt_bank_aim: bool = False
    press_bias: float = 0.0
    upright_cock: bool = False


_DIFFICULTIES: dict[str, _DifficultyProfile] = {
    "easy": _DifficultyProfile(
        max_bounces=0,
        kp_slide_phys=5.4,
        kd_slide_phys=0.45,
        power=0.40,
        use_rod_lift=False,
        corner_aim=False,
        gk_def_overlap=False,
    ),
    "medium": _DifficultyProfile(
        max_bounces=1,
        kp_slide_phys=9.6,
        kd_slide_phys=0.50,
        power=0.55,
        use_rod_lift=False,
        corner_aim=False,
        gk_def_overlap=False,
    ),
    "hard": _DifficultyProfile(
        max_bounces=4,
        kp_slide_phys=13.5,
        kd_slide_phys=0.55,
        power=0.60,
        use_rod_lift=True,
        corner_aim=True,
        gk_def_overlap=True,
    ),
    "hard_alt": _DifficultyProfile(
        max_bounces=4,
        kp_slide_phys=14.0,
        kd_slide_phys=0.58,
        power=0.62,
        use_rod_lift=False,
        corner_aim=True,
        gk_def_overlap=False,
        alt_bank_aim=True,
        press_bias=0.10,
        upright_cock=True,
    ),
}

_DIFFICULTY_ALIASES = {
    "easy": "easy",
    "med": "medium",
    "medium": "medium",
    "hard": "hard",
    "hard_alt": "hard_alt",
    "hard_val": "hard_alt",
}


class ClassicalFoosballPolicy:
    """Deterministic classical AI foosball controller for home or away team."""

    def __init__(
        self,
        team: str = "home",
        difficulty: str = "hard",
        v_slide_max: float = 1.5,
        w_spin_max: float = 40.0,
        obs_spin_encoding: str = "auto",
        max_active_rods: int = 2,
    ) -> None:
        team_norm = str(team).strip().lower()
        if team_norm not in ("home", "away"):
            raise ValueError(f"team must be 'home' or 'away', got {team!r}")
        diff_norm = _DIFFICULTY_ALIASES.get(str(difficulty).strip().lower())
        if diff_norm is None:
            raise ValueError(f"difficulty must be easy|medium|hard, got {difficulty!r}")
        enc_norm = str(obs_spin_encoding).strip().lower()
        if enc_norm not in ("auto", "angle", "raw", "v1", "sincos", "sin_cos", "v2"):
            raise ValueError(f"Unsupported obs_spin_encoding {obs_spin_encoding!r}")

        self.team = team_norm
        self.difficulty = diff_norm
        self.profile = _DIFFICULTIES[diff_norm]
        self.v_slide_max = max(float(v_slide_max), 1e-3)
        self.w_spin_max = max(float(w_spin_max), 1e-3)
        self.obs_spin_encoding = enc_norm
        self.max_active_rods = int(max_active_rods)

        # Geometry defaults (overwritten cleanly by configure_from_model).
        self.rod_x: dict[str, dict[str, float]] = {
            t: dict(_DEFAULT_ROD_X[t]) for t in ("home", "away")
        }
        self.figure_ys: dict[str, dict[str, np.ndarray]] = {
            t: {r: np.array(_DEFAULT_FIGURE_YS[r], dtype=np.float64) for r in ROD_NAMES}
            for t in ("home", "away")
        }
        self.slide_limits: dict[str, dict[str, tuple[float, float]]] = {
            t: {r: _DEFAULT_SLIDE_LIMITS[r] for r in ROD_NAMES} for t in ("home", "away")
        }
        self.y_bound: float = 0.322
        self.field_half_x: float = 0.60
        self.goal_half_w: float = 0.10
        self.last_decision: dict[str, Any] = {}

    def reset(self, seed: int | None = None) -> None:
        """Reset interface matching scripted/random policies (stateless controller)."""
        del seed

    def configure_from_model(self, model: mujoco.MjModel) -> None:
        """Extract exact rod positions, figure y-offsets, slide ranges, and bounds from MuJoCo."""
        for t in ("home", "away"):
            for r in ROD_NAMES:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{t}_{r}_rod")
                if bid >= 0:
                    self.rod_x[t][r] = float(model.body_pos[bid][0])

                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{t}_{r}_slide")
                if jid >= 0:
                    lo, hi = model.jnt_range[jid]
                    self.slide_limits[t][r] = (float(min(lo, hi)), float(max(lo, hi)))

                prefix = f"{t}_{r}_p"
                ys: list[float] = []
                for gid in range(model.ngeom):
                    gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    if gname.startswith(prefix) and not gname.endswith("_foot"):
                        ys.append(float(model.geom_pos[gid][1]))
                if ys:
                    self.figure_ys[t][r] = np.unique(np.round(ys, 5))

        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        ball_r = float(model.geom_size[ball_id][0]) if ball_id >= 0 else 0.018
        if floor_id >= 0:
            self.field_half_x = float(model.geom_size[floor_id][0])
            self.y_bound = float(model.geom_size[floor_id][1] - ball_r)

        goal_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "goal_away")
        if goal_id >= 0:
            self.goal_half_w = float(model.site_size[goal_id][1])

    def _detect_per_rod_dim(self, obs_len: int) -> int:
        if self.obs_spin_encoding in ("angle", "raw", "v1"):
            return 4
        if self.obs_spin_encoding in ("sincos", "sin_cos", "v2"):
            return 5
        if obs_len == 42:
            return 4
        if obs_len == 50:
            return 5
        rem = obs_len - 10
        if rem > 0 and rem % 8 == 0 and (rem // 8) in (4, 5):
            return rem // 8
        raise ValueError(
            f"Expected 42-D (v1) or 50-D (v2) full observation, got length {obs_len}."
        )

    def _unpack_obs(
        self, obs: np.ndarray
    ) -> tuple[float, float, float, float, list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
        """Parse observation and mirror into canonical home coordinates (+x attack)."""
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        per_rod = self._detect_per_rod_dim(arr.shape[0])

        bx, by = float(arr[0]), float(arr[1])
        bvx, bvy = float(arr[3]), float(arr[4])

        def _parse_team(start: int, spin_sign: float) -> list[tuple[float, float, float, float]]:
            rods: list[tuple[float, float, float, float]] = []
            for i in range(4):
                base = start + per_rod * i
                if per_rod == 4:
                    slide = float(arr[base])
                    spin = float(arr[base + 1])
                    slide_v = float(arr[base + 2])
                    spin_v = float(arr[base + 3])
                else:
                    slide = float(arr[base])
                    sin_s = float(arr[base + 1])
                    cos_s = float(arr[base + 2])
                    spin = math.atan2(sin_s, cos_s)
                    slide_v = float(arr[base + 3])
                    spin_v = float(arr[base + 4])
                rods.append((slide, spin * spin_sign, slide_v, spin_v * spin_sign))
            return rods

        home_start = 6
        away_start = 6 + 4 * per_rod
        if self.team == "home":
            my_rods = _parse_team(home_start, 1.0)
            opp_rods = _parse_team(away_start, 1.0)
            return bx, by, bvx, bvy, my_rods, opp_rods

        # Mirror away state onto canonical home (+x attack) coordinates.
        my_rods = _parse_team(away_start, -1.0)
        opp_rods = _parse_team(home_start, -1.0)
        return -bx, by, -bvx, bvy, my_rods, opp_rods

    def _canonical_rod_geom(self, side: str, rod: str) -> tuple[float, np.ndarray, tuple[float, float]]:
        """Return ``(rod_x, figure_ys, slide_limit)`` in canonical home coordinates."""
        if self.team == "home":
            src = "home" if side == "my" else "away"
            rx = self.rod_x[src][rod]
        else:
            src = "away" if side == "my" else "home"
            rx = -self.rod_x[src][rod]
        return rx, self.figure_ys[src][rod], self.slide_limits[src][rod]

    def _choose_open_goal_y(self, ball_y: float, opp_gk_slide: float, opp_def_slide: float) -> float:
        """Select the least-covered corner inside the opponent goal mouth."""
        if not self.profile.corner_aim:
            return 0.0
        opp_def_figs = self._canonical_rod_geom("opp", "def")[1] + opp_def_slide
        opp_gk_figs = self._canonical_rod_geom("opp", "gk")[1] + opp_gk_slide
        if self.profile.alt_bank_aim:
            best_y = 0.0
            best_clearance = -1.0
            cross_pref = -0.088 if ball_y >= 0.0 else 0.088
            for candidate in (-0.088, 0.088, 0.0):
                gk_clear = float(np.min(np.abs(opp_gk_figs - candidate)))
                def_clear = float(np.min(np.abs(opp_def_figs - candidate)))
                cross_bonus = 0.015 if candidate == cross_pref else 0.0
                score = 1.1 * gk_clear + 0.25 * def_clear + cross_bonus
                if score > best_clearance:
                    best_clearance = score
                    best_y = candidate
            return best_y
        best_y = 0.0
        best_clearance = -1.0
        for candidate in (-0.075, 0.075, 0.0):
            gk_clear = float(np.min(np.abs(opp_gk_figs - candidate)))
            def_clear = float(np.min(np.abs(opp_def_figs - candidate)))
            # Weight GK clearance highest since GK guards the goal mouth directly.
            score = gk_clear + 0.35 * def_clear - 0.05 * abs(candidate - ball_y)
            if score > best_clearance:
                best_clearance = score
                best_y = candidate
        return best_y

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        bx, by, bvx, bvy, my_rods, opp_rods = self._unpack_obs(obs)
        bz = float(np.asarray(obs, dtype=np.float64).reshape(-1)[2])
        prof = self.profile

        # Convert physical PD gains to normalized slide command space.
        kp = prof.kp_slide_phys / self.v_slide_max
        kd = prof.kd_slide_phys / self.v_slide_max
        clear_power = min(prof.power, 0.54)
        speed_xy = math.hypot(bvx, bvy)
        slow_dead = (speed_xy < 0.08) and (bz <= 0.035)

        opp_gk_slide = opp_rods[0][0]
        opp_def_slide = opp_rods[1][0]
        goal_x_def = -self.field_half_x
        open_goal_y = self._choose_open_goal_y(by, opp_gk_slide, opp_def_slide)

        # Check whether a back-line rod is actively clearing/shooting through front rods.
        gk_x, gk_figs, gk_lim = self._canonical_rod_geom("my", "gk")
        def_x, def_figs, def_lim = self._canonical_rod_geom("my", "def")
        mid_x, mid_figs, mid_lim = self._canonical_rod_geom("my", "mid")
        fwd_x, fwd_figs, fwd_lim = self._canonical_rod_geom("my", "fwd")

        def _should_lift(rod_x: float, speed_thresh: float) -> bool:
            if not prof.use_rod_lift or bz > BALL_Z_LIFT_MAX:
                return False
            if bx >= rod_x - 0.06 or bvx <= speed_thresh:
                return False
            # Lift if ball trajectory crosses near this rod within 0.65 s.
            pred = predict_ball_intercept(
                bx,
                by,
                bvx,
                bvy,
                target_x=rod_x,
                y_bound=self.y_bound,
                max_time=0.65,
                max_bounces=prof.max_bounces,
            )
            return pred.will_reach

        action = np.zeros(8, dtype=np.float32)

        # 1. Goalkeeper (gk)
        gk_slide, gk_spin, gk_sv, gk_wv = my_rods[0]
        gk_lat = float(np.min(np.abs((gk_figs + gk_slide) - by)))
        if -0.025 <= (bx - gk_x) <= 0.065 and gk_lat <= 0.045:
            # Clear toward a wing away from center congestion.
            clear_aim = 0.006 if by < 0.0 else -0.006
            s_cmd, w_cmd = timed_kick(
                bx, by, bvx, bvy, gk_x, gk_slide, gk_spin, gk_figs,
                direction=1.0, power=clear_power, slide_limit=gk_lim,
                rod_slide_vel=gk_sv, rod_spin_vel=gk_wv, aim_y_offset=clear_aim,
                kp=kp, kd=kd, y_bound=self.y_bound, max_bounces=prof.max_bounces,
                ball_z=bz,
            )
            gk_mode = "clear_kick"
        elif bx < gk_x - 0.025:
            # Ball behind GK: sidestep or lift clear so GK never knocks it into own goal.
            dodge_y = by + (0.05 if by <= 0.0 else -0.05)
            s_cmd, _ = track_y(dodge_y, gk_slide, gk_figs, gk_lim, rod_slide_vel=gk_sv, kp=kp, kd=kd)
            _, w_cmd = lift_out_of_way(gk_spin, rod_spin_vel=gk_wv)
            gk_mode = "dodge_lift"
        else:
            s_cmd, w_cmd = block_goal(
                bx, by, bvx, bvy, gk_x, gk_slide, gk_figs, gk_lim,
                goal_x=goal_x_def, goal_half_w=self.goal_half_w,
                rod_slide_vel=gk_sv, rod_spin=gk_spin, rod_spin_vel=gk_wv,
                direction=1.0, max_bounces=prof.max_bounces, y_bound=self.y_bound,
                kp=kp, kd=kd, ball_z=bz,
            )
            gk_mode = "block_goal"
        action[0], action[1] = s_cmd, w_cmd

        # 2. Defense (def)
        def_slide, def_spin, def_sv, def_wv = my_rods[1]
        def_lat = float(np.min(np.abs((def_figs + def_slide) - by)))
        if _should_lift(def_x, 0.35):
            s_cmd, _ = track_y(0.0, def_slide, def_figs, def_lim, rod_slide_vel=def_sv, kp=0.5 * kp, kd=kd)
            _, w_cmd = lift_out_of_way(def_spin, rod_spin_vel=def_wv)
            def_mode = "lift_clear"
        elif (
            (-0.025 <= (bx - def_x) <= 0.065 and def_lat <= 0.045)
            or (slow_dead and -0.060 <= (bx - def_x) <= 0.062)
        ):
            clear_aim = (0.006 if by >= 0.0 else -0.006) if prof.corner_aim else 0.0
            s_cmd, w_cmd = timed_kick(
                bx, by, bvx, bvy, def_x, def_slide, def_spin, def_figs,
                direction=1.0, power=clear_power, slide_limit=def_lim,
                rod_slide_vel=def_sv, rod_spin_vel=def_wv, aim_y_offset=clear_aim,
                kp=kp, kd=kd, y_bound=self.y_bound, max_bounces=prof.max_bounces,
                ball_z=bz, allow_back_unstick=True,
            )
            def_mode = "clear_kick"
        else:
            # Hard tier: stagger Def slightly away from GK's coverage when ball is upfield.
            lane_bias = 0.0
            if prof.gk_def_overlap and bx > -0.15 and bvx > -0.6:
                lane_bias = -0.045 if by >= 0.0 else 0.045
            s_cmd, w_cmd = block_goal(
                bx, by, bvx, bvy, def_x, def_slide, def_figs, def_lim,
                goal_x=goal_x_def, goal_half_w=self.goal_half_w,
                rod_slide_vel=def_sv, rod_spin=def_spin, rod_spin_vel=def_wv,
                direction=1.0, max_bounces=prof.max_bounces, y_bound=self.y_bound,
                kp=kp, kd=kd, lane_bias_y=lane_bias, ball_z=bz,
            )
            def_mode = "block_stagger" if lane_bias != 0.0 else "block_goal"
        action[2], action[3] = s_cmd, w_cmd

        # 3. Midfield (mid)
        mid_slide, mid_spin, mid_sv, mid_wv = my_rods[2]
        mid_rel_x = bx - mid_x
        mid_pred = (
            predict_ball_intercept(
                bx, by, bvx, bvy, target_x=mid_x, y_bound=self.y_bound,
                max_time=0.45, max_bounces=max(1, prof.max_bounces),
            )
            if (mid_rel_x > 0.03 and bvx < -0.1)
            else None
        )
        if _should_lift(mid_x, 0.40):
            s_cmd, _ = track_y(by, mid_slide, mid_figs, mid_lim, rod_slide_vel=mid_sv, kp=0.5 * kp, kd=kd)
            _, w_cmd = lift_out_of_way(mid_spin, rod_spin_vel=mid_wv)
            mid_mode = "lift_clear"
        elif (
            -0.03 <= mid_rel_x <= 0.16
            or (slow_dead and -0.060 <= mid_rel_x <= 0.062)
            or (mid_pred is not None and mid_pred.will_reach)
        ):
            aim_gain = 0.035 if prof.alt_bank_aim else 0.025
            aim_lim = 0.013 if prof.alt_bank_aim else 0.008
            mid_pwr = min(prof.power, 0.52) if prof.alt_bank_aim else prof.power
            aim_offset = float(np.clip((by - open_goal_y) * aim_gain, -aim_lim, aim_lim)) if prof.corner_aim else 0.0
            s_cmd, w_cmd = timed_kick(
                bx, by, bvx, bvy, mid_x, mid_slide, mid_spin, mid_figs,
                direction=1.0, power=mid_pwr, slide_limit=mid_lim,
                rod_slide_vel=mid_sv, rod_spin_vel=mid_wv, aim_y_offset=aim_offset,
                kp=kp, kd=kd, y_bound=self.y_bound, max_bounces=prof.max_bounces,
                ball_z=bz, allow_back_unstick=True,
            )
            mid_mode = "timed_kick"
        elif mid_rel_x > 0.16:
            # Press / intercept opponent midfield or forward clears.
            s_cmd, w_cmd = block_goal(
                bx, by, bvx, bvy, mid_x, mid_slide, mid_figs, mid_lim,
                goal_x=goal_x_def, goal_half_w=self.goal_half_w,
                rod_slide_vel=mid_sv, rod_spin=mid_spin, rod_spin_vel=mid_wv,
                direction=1.0, max_bounces=prof.max_bounces, y_bound=self.y_bound,
                kp=kp, kd=kd, ball_z=bz,
            )
            mid_mode = "press_block"
        else:
            # Ball behind midfield moving slowly: hold clear lane or prep for pass.
            s_cmd, _ = track_y(by, mid_slide, mid_figs, mid_lim, rod_slide_vel=mid_sv, kp=0.75 * kp, kd=kd)
            w_cmd = _hold_spin(0.55 if prof.use_rod_lift else 0.25, mid_spin, mid_wv, 1.0, max_cmd=0.45)
            mid_mode = "hold_lane"
        action[4], action[5] = s_cmd, w_cmd

        # 4. Forward (fwd)
        fwd_slide, fwd_spin, fwd_sv, fwd_wv = my_rods[3]
        fwd_rel_x = bx - fwd_x
        fwd_pred = (
            predict_ball_intercept(
                bx, by, bvx, bvy, target_x=fwd_x, y_bound=self.y_bound,
                max_time=0.50, max_bounces=max(1, prof.max_bounces),
            )
            if (fwd_rel_x > 0.03 and bvx < -0.05)
            else None
        )
        if _should_lift(fwd_x, 0.55):
            # Let fast clears/shots from our back rods sail straight through toward goal!
            s_cmd, _ = track_y(0.0, fwd_slide, fwd_figs, fwd_lim, rod_slide_vel=fwd_sv, kp=0.5 * kp, kd=kd)
            _, w_cmd = lift_out_of_way(fwd_spin, rod_spin_vel=fwd_wv)
            fwd_mode = "lift_clear"
        elif (
            -0.03 <= fwd_rel_x <= 0.18
            or (slow_dead and -0.060 <= fwd_rel_x <= 0.062)
            or (fwd_pred is not None and fwd_pred.will_reach)
        ):
            aim_gain = 0.042 if prof.alt_bank_aim else 0.03
            aim_lim = 0.013 if prof.alt_bank_aim else 0.009
            aim_offset = float(np.clip((by - open_goal_y) * aim_gain, -aim_lim, aim_lim)) if prof.corner_aim else 0.0
            s_cmd, w_cmd = timed_kick(
                bx, by, bvx, bvy, fwd_x, fwd_slide, fwd_spin, fwd_figs,
                direction=1.0, power=prof.power, slide_limit=fwd_lim,
                rod_slide_vel=fwd_sv, rod_spin_vel=fwd_wv, aim_y_offset=aim_offset,
                kp=kp, kd=kd, y_bound=self.y_bound, max_bounces=prof.max_bounces,
                ball_z=bz, allow_back_unstick=True,
            )
            fwd_mode = "shoot_kick"
        elif fwd_rel_x > 0.18:
            # Intercept opponent GK/Def clears along predicted return line.
            s_cmd, w_cmd = block_goal(
                bx, by, bvx, bvy, fwd_x, fwd_slide, fwd_figs, fwd_lim,
                goal_x=goal_x_def, goal_half_w=self.goal_half_w,
                rod_slide_vel=fwd_sv, rod_spin=fwd_spin, rod_spin_vel=fwd_wv,
                direction=1.0, max_bounces=prof.max_bounces, y_bound=self.y_bound,
                kp=kp, kd=kd, ball_z=bz,
            )
            fwd_mode = "press_block"
        else:
            # Ball in back/midfield: track open receiving lane and cock high for one-timer.
            target_recv_y = by
            if bvx > 0.05:
                pass_pred = predict_ball_intercept(
                    bx, by, bvx, bvy, target_x=fwd_x, y_bound=self.y_bound,
                    max_time=0.8, max_bounces=max(1, prof.max_bounces),
                )
                if pass_pred.will_reach:
                    target_recv_y = pass_pred.y_intercept
            s_cmd, _ = track_y(target_recv_y, fwd_slide, fwd_figs, fwd_lim, rod_slide_vel=fwd_sv, kp=0.85 * kp, kd=kd)
            # Cock high behind (+1.1 rad) if ball is coming forward slowly so it passes under, then fires!
            if prof.upright_cock:
                cock_target = 0.85 if (bvx > 0.10 and fwd_rel_x > -0.25) else 0.35
            else:
                cock_target = 1.15 if (bvx > 0.10 and fwd_rel_x > -0.25) else 0.50
            w_cmd = _hold_spin(cock_target, fwd_spin, fwd_wv, 1.0, max_cmd=0.7)
            fwd_mode = "receive_cock"
        action[6], action[7] = s_cmd, w_cmd

        # Enforce human-like simultaneous rod limit (top-K by ball urgency in canonical frame).
        if 0 < self.max_active_rods < 4:
            rod_xs = (gk_x, def_x, mid_x, fwd_x)
            bx_pred = float(np.clip(bx + 0.12 * bvx, -0.58, 0.58))
            cmd_mags = [float(np.hypot(action[2 * i], action[2 * i + 1])) for i in range(4)]
            tie_eps = (4e-6, 3e-6, 2e-6, 1e-6)
            scores = np.empty(4, dtype=np.float64)
            for i in range(4):
                dist_eff = min(abs(bx - rod_xs[i]), abs(bx_pred - rod_xs[i]))
                def_bonus = (0.30 if i == 0 else (0.15 if i == 1 else 0.0)) if (bvx < -0.35 and bx < 0.0) else 0.0
                press_bonus = prof.press_bias if (i >= 2 and bx > -0.15 and bvx > -0.50) else 0.0
                unstick_bonus = 0.15 if (slow_dead and abs(bx - rod_xs[i]) <= 0.062) else 0.0
                scores[i] = -dist_eff + def_bonus + press_bonus + unstick_bonus + 0.02 * min(cmd_mags[i], 1.0) + tie_eps[i]
            top_indices = set(int(idx) for idx in np.argsort(scores)[-self.max_active_rods :])
            active_mask = [i in top_indices for i in range(4)]
            for i in range(4):
                if not active_mask[i]:
                    action[2 * i] = 0.0
                    action[2 * i + 1] = 0.0
        else:
            active_mask = [True, True, True, True]

        # Mirror spin command sign back to world frame for away team.
        if self.team == "away":
            action[1::2] = -action[1::2]

        out = np.clip(action, -1.0, 1.0).astype(np.float32)
        modes = (gk_mode, def_mode, mid_mode, fwd_mode)
        self.last_decision = {
            "team": self.team,
            "difficulty": self.difficulty,
            "open_goal_y": float(open_goal_y),
            "max_active_rods": self.max_active_rods,
            "active_rods": [ROD_NAMES[i] for i in range(4) if active_mask[i]],
            "rods": {
                rod: {
                    "mode": modes[i],
                    "slide_cmd": float(out[2 * i]),
                    "spin_cmd": float(out[2 * i + 1]),
                }
                for i, rod in enumerate(ROD_NAMES)
            },
        }
        return out
