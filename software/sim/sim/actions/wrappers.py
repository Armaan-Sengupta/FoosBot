"""Swappable ActionWrappers (Tracks A/B/C/D) over velocity-actuated FoosballEnv."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.classical.primitives import ROD_SKILLS, execute_rod_skill
from sim.envs.env import ROD_NAMES, wrap_pi

ACTION_MODES: tuple[str, ...] = ("vel", "vel_pair", "pos_pd", "hybrid", "macro")
ROD_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),  # (gk, def)
    (0, 2),  # (gk, mid)
    (0, 3),  # (gk, fwd)
    (1, 2),  # (def, mid)
    (1, 3),  # (def, fwd)
    (2, 3),  # (mid, fwd)
)
PAIR_MASKS_4: np.ndarray = np.array(
    [
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)
PAIR_MASKS_8: np.ndarray = np.repeat(PAIR_MASKS_4, 2, axis=1).astype(np.float32)
MACRO_SKILLS: tuple[str, ...] = (
    "defend",
    "block_lane",
    "clear",
    "pass_to",
    "shoot",
    "catch",
    "lift",
)

DEFAULT_SLIDE_RANGES: dict[str, tuple[float, float]] = {
    "gk": (-0.11, 0.11),
    "def": (-0.185, 0.185),
    "mid": (-0.08, 0.08),
    "fwd": (-0.12, 0.12),
}
DEFAULT_ROD_XS: dict[str, float] = {
    "gk": -0.525,
    "def": -0.375,
    "mid": -0.075,
    "fwd": 0.225,
}
DEFAULT_FIGURE_YS: dict[str, np.ndarray] = {
    "gk": np.array([0.0]),
    "def": np.array([-0.13, 0.13]),
    "mid": np.array([-0.24, -0.12, 0.0, 0.12, 0.24]),
    "fwd": np.array([-0.20, 0.0, 0.20]),
}
_STRIKE_SKILL_PARAMS: dict[str, tuple[float, float]] = {
    "clear": (1.0, 0.70),
    "clear_soft": (0.60, 0.55),
    "pass_to": (0.65, 0.55),
    "shoot": (1.0, 0.80),
    "shoot_soft": (0.58, 0.55),
}


class _BaseFoosballActionWrapper(gym.ActionWrapper):
    """Shared state-reading and joint-metadata helpers over FoosballEnv."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base = env.unwrapped
        control_rod = getattr(base, "control_rod", None)
        self.control_rod: str | None = control_rod
        self.controlled_rods: tuple[str, ...] = (
            (control_rod,) if control_rod is not None else ROD_NAMES
        )
        self.n_rods = len(self.controlled_rods)
        self.v_slide_max = float(getattr(base, "v_slide_max", 1.5))
        self.w_spin_max = float(getattr(base, "w_spin_max", 40.0))
        if hasattr(base, "agent_team"):
            self._team = str(base.agent_team)
        else:
            is_swap = (
                getattr(base, "task", "B") == "C"
                and getattr(base, "control_rod", None) is None
                and getattr(base, "away_policy_name", "scripted") == "scripted"
            )
            self._team = "away" if is_swap else "home"
        self._last_obs: np.ndarray | None = None

        self._joint_adrs: dict[str, tuple[int, int, int, int]] = {}
        self._slide_ranges: dict[str, tuple[float, float]] = {}
        self._rod_xs: dict[str, float] = {}
        self._figure_ys: dict[str, np.ndarray] = {}
        self._init_mujoco_meta(base)

    def _init_mujoco_meta(self, base: Any) -> None:
        model = getattr(base, "model", None)
        for rod in self.controlled_rods:
            self._slide_ranges[rod] = DEFAULT_SLIDE_RANGES[rod]
            base_x = DEFAULT_ROD_XS[rod]
            self._rod_xs[rod] = -base_x if self._team == "away" else base_x
            self._figure_ys[rod] = DEFAULT_FIGURE_YS[rod]

            if model is None:
                continue
            slide_name = f"{self._team}_{rod}_slide"
            spin_name = f"{self._team}_{rod}_spin"
            s_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, slide_name)
            r_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spin_name)
            if s_jid >= 0 and r_jid >= 0:
                self._joint_adrs[rod] = (
                    int(model.jnt_qposadr[s_jid]),
                    int(model.jnt_qposadr[r_jid]),
                    int(model.jnt_dofadr[s_jid]),
                    int(model.jnt_dofadr[r_jid]),
                )
                lo, hi = model.jnt_range[s_jid]
                if hi > lo:
                    self._slide_ranges[rod] = (float(lo), float(hi))
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self._team}_{rod}_rod")
            if bid >= 0:
                self._rod_xs[rod] = float(model.body_pos[bid][0])
            if hasattr(base, "_figure_ys"):
                self._figure_ys[rod] = np.asarray(base._figure_ys(self._team, rod), dtype=np.float64)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(self.action(action))
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def _read_rod_states(self) -> list[tuple[float, float, float, float]]:
        """Return (slide, wrapped_spin, slide_vel, spin_vel) per controlled rod."""
        base = self.env.unwrapped
        data = getattr(base, "data", None)
        if data is not None and len(self._joint_adrs) == self.n_rods:
            states: list[tuple[float, float, float, float]] = []
            for rod in self.controlled_rods:
                sq, rq, sv, rv = self._joint_adrs[rod]
                states.append(
                    (
                        float(data.qpos[sq]),
                        wrap_pi(float(data.qpos[rq])),
                        float(data.qvel[sv]),
                        float(data.qvel[rv]),
                    )
                )
            return states
        return self._read_rod_states_from_obs()

    def _read_rod_states_from_obs(self) -> list[tuple[float, float, float, float]]:
        obs = self._last_obs
        if obs is None:
            return [(0.0, 0.0, 0.0, 0.0) for _ in self.controlled_rods]
        obs_len = obs.shape[0]
        # v2 obs uses 5 floats per rod (slide, sin, cos, slide_v, spin_v) -> 15-D reduced or 50-D full.
        stride = 5 if (obs_len in (15, 50) or obs_len >= 50) else 4
        if obs_len <= 15:  # reduced one-rod obs: ball(6) + rod(4 or 5) + goals(4)
            vals = obs[6 : 6 + stride]
            if stride == 5:
                spin = float(np.arctan2(vals[1], vals[2]))
                return [(float(vals[0]), spin, float(vals[3]), float(vals[4]))]
            return [(float(vals[0]), wrap_pi(float(vals[1])), float(vals[2]), float(vals[3]))]

        team_offset = 6 + (4 * stride if self._team == "away" else 0)
        states: list[tuple[float, float, float, float]] = []
        for rod in self.controlled_rods:
            idx = ROD_NAMES.index(rod)
            base_i = team_offset + idx * stride
            if stride == 5:
                spin = float(np.arctan2(obs[base_i + 1], obs[base_i + 2]))
                states.append((float(obs[base_i]), spin, float(obs[base_i + 3]), float(obs[base_i + 4])))
            else:
                states.append(
                    (
                        float(obs[base_i]),
                        wrap_pi(float(obs[base_i + 1])),
                        float(obs[base_i + 2]),
                        float(obs[base_i + 3]),
                    )
                )
        return states

    def _read_ball_kinematics(self) -> tuple[float, float, float, float]:
        """Return (ball_x, ball_y, ball_vx, ball_vy) from MuJoCo data or obs."""
        base = self.env.unwrapped
        if hasattr(base, "_ball_pos") and hasattr(base, "_ball_vel"):
            pos = base._ball_pos()
            vel = base._ball_vel()
            return float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1])
        if self._last_obs is not None and self._last_obs.shape[0] >= 6:
            return (
                float(self._last_obs[0]),
                float(self._last_obs[1]),
                float(self._last_obs[3]),
                float(self._last_obs[4]),
            )
        return 0.0, 0.0, 0.0, 0.0

    def _read_ball_z(self) -> float:
        """Return ball vertical height from MuJoCo data or obs."""
        base = self.env.unwrapped
        if hasattr(base, "_ball_pos"):
            return float(base._ball_pos()[2])
        if self._last_obs is not None and self._last_obs.shape[0] >= 3:
            return float(self._last_obs[2])
        return 0.018

    def _norm_to_slide(self, rod: str, slide_norm: float) -> float:
        lo, hi = self._slide_ranges[rod]
        clipped = float(np.clip(slide_norm, -1.0, 1.0))
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        return mid + clipped * half

    def _pd_slide_cmd(
        self,
        target_slide: float,
        slide: float,
        slide_vel: float,
        kp_slide: float,
        kd_slide: float,
    ) -> float:
        v_des = kp_slide * (target_slide - slide) - kd_slide * slide_vel
        return float(np.clip(v_des / max(self.v_slide_max, 1e-6), -1.0, 1.0))

    def _pd_spin_cmd(
        self,
        target_angle: float,
        angle: float,
        spin_vel: float,
        kp_spin: float,
        kd_spin: float,
    ) -> float:
        err = wrap_pi(target_angle - angle)
        w_des = kp_spin * err - kd_spin * spin_vel
        return float(np.clip(w_des / max(self.w_spin_max, 1e-6), -1.0, 1.0))


class VelocityActionWrapper(gym.ActionWrapper):
    """Track B: clipped [-1, 1] velocity pass-through."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        shape = env.action_space.shape
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=shape, dtype=np.float32)

    def action(self, action: Any) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32).reshape(self.action_space.shape)
        return np.clip(arr, -1.0, 1.0)


class PositionPDActionWrapper(_BaseFoosballActionWrapper):
    """Track A: normalized [slide_norm, angle_norm] targets tracked via PD velocity control."""

    def __init__(
        self,
        env: gym.Env,
        *,
        kp_slide: float = 10.0,
        kd_slide: float = 0.1,
        kp_spin: float = 30.0,
        kd_spin: float = 0.1,
    ) -> None:
        super().__init__(env)
        self.kp_slide = float(kp_slide)
        self.kd_slide = float(kd_slide)
        self.kp_spin = float(kp_spin)
        self.kd_spin = float(kd_spin)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_rods * 2,), dtype=np.float32
        )

    def action(self, action: Any) -> np.ndarray:
        targets = np.clip(
            np.asarray(action, dtype=np.float32).reshape(self.n_rods, 2), -1.0, 1.0
        )
        states = self._read_rod_states()
        out = np.empty(self.n_rods * 2, dtype=np.float32)
        for i, rod in enumerate(self.controlled_rods):
            slide, angle, slide_v, spin_v = states[i]
            target_slide = self._norm_to_slide(rod, float(targets[i, 0]))
            target_angle = float(targets[i, 1]) * np.pi
            out[2 * i] = self._pd_slide_cmd(
                target_slide, slide, slide_v, self.kp_slide, self.kd_slide
            )
            out[2 * i + 1] = self._pd_spin_cmd(
                target_angle, angle, spin_v, self.kp_spin, self.kd_spin
            )
        return np.clip(out, -1.0, 1.0)


class HybridSkillActionWrapper(_BaseFoosballActionWrapper):
    """Track C: normalized per-rod [target_slide_norm, kick_or_tilt] skill interface."""

    def __init__(
        self,
        env: gym.Env,
        *,
        kp_slide: float = 10.0,
        kd_slide: float = 0.1,
        kp_spin: float = 30.0,
        kd_spin: float = 0.1,
        kick_threshold: float = 0.3,
        tilt_threshold: float = -0.3,
        cock_angle: float = -0.75,
        max_cock_steps: int = 5,
    ) -> None:
        super().__init__(env)
        self.kp_slide = float(kp_slide)
        self.kd_slide = float(kd_slide)
        self.kp_spin = float(kp_spin)
        self.kd_spin = float(kd_spin)
        self.kick_threshold = float(kick_threshold)
        self.tilt_threshold = float(tilt_threshold)
        self.cock_angle = float(cock_angle)
        self.max_cock_steps = int(max_cock_steps)
        self._kick_dir = -1.0 if self._team == "away" else 1.0
        self._strike_phase = ["idle"] * self.n_rods
        self._cock_steps = [0] * self.n_rods
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_rods * 2,), dtype=np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._strike_phase = ["idle"] * self.n_rods
        self._cock_steps = [0] * self.n_rods
        return super().reset(seed=seed, options=options)

    def _compute_spin_skill(
        self, idx: int, cmd: float, angle: float, spin_v: float
    ) -> float:
        if cmd > self.kick_threshold:
            strength = float(np.clip((cmd - self.kick_threshold) / (1.0 - self.kick_threshold), 0.1, 1.0))
            cock_target = self._kick_dir * self.cock_angle
            phase = self._strike_phase[idx]
            if phase == "idle":
                if self._kick_dir * angle > 0.6 * self.cock_angle:
                    self._strike_phase[idx] = "cocking"
                    self._cock_steps[idx] = 0
                else:
                    self._strike_phase[idx] = "whipping"

            if self._strike_phase[idx] == "cocking":
                self._cock_steps[idx] += 1
                reached_cock = self._kick_dir * angle <= self.cock_angle * 0.75
                if reached_cock or self._cock_steps[idx] >= self.max_cock_steps:
                    self._strike_phase[idx] = "whipping"
                else:
                    return self._pd_spin_cmd(
                        cock_target, angle, spin_v, self.kp_spin, self.kd_spin
                    )

            if self._kick_dir * angle >= 0.85:
                self._strike_phase[idx] = "idle"
            return float(np.clip(self._kick_dir * strength, -1.0, 1.0))

        self._strike_phase[idx] = "idle"
        self._cock_steps[idx] = 0
        if cmd < self.tilt_threshold:
            tilt_target = 0.5 * np.pi if angle >= 0.0 else -0.5 * np.pi
            return self._pd_spin_cmd(tilt_target, angle, spin_v, self.kp_spin, self.kd_spin)
        return self._pd_spin_cmd(0.0, angle, spin_v, self.kp_spin, self.kd_spin)

    def action(self, action: Any) -> np.ndarray:
        cmds = np.clip(
            np.asarray(action, dtype=np.float32).reshape(self.n_rods, 2), -1.0, 1.0
        )
        states = self._read_rod_states()
        out = np.empty(self.n_rods * 2, dtype=np.float32)
        for i, rod in enumerate(self.controlled_rods):
            slide, angle, slide_v, spin_v = states[i]
            target_slide = self._norm_to_slide(rod, float(cmds[i, 0]))
            out[2 * i] = self._pd_slide_cmd(
                target_slide, slide, slide_v, self.kp_slide, self.kd_slide
            )
            out[2 * i + 1] = self._compute_spin_skill(i, float(cmds[i, 1]), angle, spin_v)
        return np.clip(out, -1.0, 1.0)


class MacroActionWrapper(_BaseFoosballActionWrapper):
    """Track D: discrete tactical macro-actions stepped over decision_skip low-level steps."""

    def __init__(
        self,
        env: gym.Env,
        *,
        decision_skip: int = 10,
        skills: Sequence[str] = MACRO_SKILLS,
        skill_executor: Callable[[int, str, gym.Env], Sequence[float] | np.ndarray] | None = None,
        kp_slide: float = 10.0,
        kd_slide: float = 0.1,
        kp_spin: float = 30.0,
        kd_spin: float = 0.1,
        skill_power: float = 1.0,
    ) -> None:
        super().__init__(env)
        if decision_skip < 1:
            raise ValueError(f"decision_skip must be >= 1, got {decision_skip}")
        self.decision_skip = int(decision_skip)
        self.skills = tuple(str(s) for s in skills)
        if not self.skills:
            raise ValueError("skills must be non-empty")
        self.kp_slide = float(kp_slide)
        self.kd_slide = float(kd_slide)
        self.kp_spin = float(kp_spin)
        self.kd_spin = float(kd_spin)
        self.skill_power = float(skill_power)
        self._kick_dir = -1.0 if self._team == "away" else 1.0
        self.skill_executor = skill_executor if skill_executor is not None else self._default_skill_executor

        n_skills = len(self.skills)
        if self.n_rods == 1:
            self.action_space = spaces.Discrete(n_skills)
        else:
            self.action_space = spaces.MultiDiscrete([n_skills] * self.n_rods)

    def _decode_skills(self, action: Any) -> list[str]:
        if self.n_rods == 1:
            idx = int(np.asarray(action).item())
            if idx < 0 or idx >= len(self.skills):
                raise ValueError(f"Discrete skill index {idx} out of range [0, {len(self.skills)})")
            return [self.skills[idx]]
        idxs = np.asarray(action, dtype=np.int64).reshape(self.n_rods)
        out: list[str] = []
        for idx in idxs:
            val = int(idx)
            if val < 0 or val >= len(self.skills):
                raise ValueError(f"Skill index {val} out of range [0, {len(self.skills)})")
            out.append(self.skills[val])
        return out

    def _best_slide_for_y(self, rod: str, target_y: float) -> float:
        lo, hi = self._slide_ranges[rod]
        fig_ys = self._figure_ys[rod]
        candidates = np.clip(target_y - fig_ys, lo, hi)
        errors = np.abs((candidates + fig_ys) - target_y)
        return float(candidates[int(np.argmin(errors))])

    def _builtin_skill_cmd(
        self,
        rod: str,
        skill: str,
        rod_state: tuple[float, float, float, float],
        ball: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        slide, angle, slide_v, spin_v = rod_state
        ball_x, ball_y, ball_vx, ball_vy = ball
        rod_x = self._rod_xs[rod]
        fig_ys = self._figure_ys[rod]
        in_strike_x = -0.04 <= self._kick_dir * (ball_x - rod_x) <= 0.06
        lateral_err = float(np.min(np.abs(ball_y - (fig_ys + slide))))
        in_strike_zone = in_strike_x and lateral_err <= 0.045

        target_y = ball_y
        if skill in _STRIKE_SKILL_PARAMS:
            whip_power, cock_angle = _STRIKE_SKILL_PARAMS[skill]
            if in_strike_zone:
                spin_cmd = float(-whip_power * self._kick_dir)
            else:
                spin_cmd = self._pd_spin_cmd(
                    cock_angle * self._kick_dir, angle, spin_v, self.kp_spin, self.kd_spin
                )
        elif skill == "defend":
            if self._kick_dir * ball_vx < -0.05 and abs(ball_vx) > 1e-4:
                dt = max(0.0, (rod_x - ball_x) / ball_vx)
                target_y = float(np.clip(ball_y + ball_vy * dt, -0.32, 0.32))
            spin_cmd = self._pd_spin_cmd(0.0, angle, spin_v, self.kp_spin, self.kd_spin)
        elif skill == "catch":
            tilt = -0.35 * self._kick_dir if self._kick_dir * (ball_x - rod_x) > 0.0 else 0.0
            spin_cmd = self._pd_spin_cmd(tilt, angle, spin_v, self.kp_spin, self.kd_spin)
        elif skill == "lift":
            tilt = 0.5 * np.pi if angle >= 0.0 else -0.5 * np.pi
            spin_cmd = self._pd_spin_cmd(tilt, angle, spin_v, self.kp_spin, self.kd_spin)
        else:
            # Includes "block_lane" and any unknown skill fallback: hold vertical.
            spin_cmd = self._pd_spin_cmd(0.0, angle, spin_v, self.kp_spin, self.kd_spin)

        target_slide = self._best_slide_for_y(rod, target_y)
        slide_cmd = self._pd_slide_cmd(target_slide, slide, slide_v, self.kp_slide, self.kd_slide)
        return float(np.clip(slide_cmd, -1.0, 1.0)), float(np.clip(spin_cmd, -1.0, 1.0))

    def _default_skill_executor(
        self,
        rod_idx: int,
        skill_name: str,
        _env_ref: gym.Env,
    ) -> np.ndarray:
        rod = ROD_NAMES[rod_idx]
        state_idx = self.controlled_rods.index(rod) if rod in self.controlled_rods else 0
        slide, angle, slide_v, spin_v = self._read_rod_states()[state_idx]
        ball_x, ball_y, ball_vx, ball_vy = self._read_ball_kinematics()
        norm_name = str(skill_name).strip().lower()
        if norm_name in ROD_SKILLS:
            kp_norm = self.kp_slide / max(self.v_slide_max, 1e-6)
            kd_norm = max(self.kd_slide / max(self.v_slide_max, 1e-6), 0.25)
            goal_x = -0.60 if self._kick_dir > 0.0 else 0.60
            s_cmd, w_cmd = execute_rod_skill(
                norm_name,
                ball_x=ball_x,
                ball_y=ball_y,
                ball_vx=ball_vx,
                ball_vy=ball_vy,
                rod_x=self._rod_xs[rod],
                rod_slide=slide,
                rod_spin=angle,
                figure_ys=self._figure_ys[rod],
                slide_limit=self._slide_ranges[rod],
                rod_slide_vel=slide_v,
                rod_spin_vel=spin_v,
                direction=self._kick_dir,
                goal_x=goal_x,
                power=self.skill_power,
                kp=kp_norm,
                kd=kd_norm,
                ball_z=self._read_ball_z(),
            )
            return np.array([s_cmd, w_cmd], dtype=np.float32)
        s_cmd, w_cmd = self._builtin_skill_cmd(
            rod, skill_name, (slide, angle, slide_v, spin_v), (ball_x, ball_y, ball_vx, ball_vy)
        )
        return np.array([s_cmd, w_cmd], dtype=np.float32)

    def action(self, action: Any) -> np.ndarray:
        skill_names = self._decode_skills(action)
        out = np.empty(self.n_rods * 2, dtype=np.float32)
        for i, (rod, skill_name) in enumerate(zip(self.controlled_rods, skill_names)):
            rod_idx = ROD_NAMES.index(rod)
            cmd = np.asarray(
                self.skill_executor(rod_idx, skill_name, self.env), dtype=np.float32
            ).reshape(2)
            out[2 * i : 2 * i + 2] = np.clip(cmd, -1.0, 1.0)
        return out

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        total_reward = 0.0
        obs = self._last_obs
        info: dict[str, Any] = {}
        terminated = False
        truncated = False
        steps_run = 0
        for _ in range(self.decision_skip):
            low_action = self.action(action)
            obs, reward, terminated, truncated, info = self.env.step(low_action)
            self._last_obs = np.asarray(obs, dtype=np.float32)
            total_reward += float(reward)
            steps_run += 1
            if terminated or truncated:
                break
        info = dict(info)
        info["macro_steps"] = steps_run
        assert obs is not None
        return obs, total_reward, terminated, truncated, info


class VelPairActionWrapper(gym.Wrapper):
    """Explicit 2-rod pair selector + 8-D velocity wrapper with cooldown and obs feedback.

    Action format: ``[pair_idx, v_0..v_7]`` (shape ``(9,)``), where ``pair_idx``
    in ``0..5`` indexes :data:`ROD_PAIRS` and only the two selected rods' velocity
    commands reach the underlying environment.

    Observation format: appends 5 features to the base observation:
    4 binary bits indicating which rods are currently active, plus 1 normalized
    cooldown timer in ``[0.0, 1.0]``.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        pair_switch_cooldown_steps: int = 10,
        pair_switch_penalty: float = 0.002,
        inactive_rod_settle_max_cmd: float = 0.0,
    ) -> None:
        super().__init__(env)
        base = env.unwrapped
        if getattr(base, "control_rod", None) is not None:
            raise ValueError("VelPairActionWrapper requires full-table 4-rod control (control_rod=None).")
        self.pair_switch_cooldown_steps = max(0, int(pair_switch_cooldown_steps))
        self.pair_switch_penalty = abs(float(pair_switch_penalty))
        self.inactive_rod_settle_max_cmd = max(0.0, float(inactive_rod_settle_max_cmd))
        self._w_spin_max = float(getattr(base, "w_spin_max", 40.0))
        team = str(getattr(base, "agent_team", "home"))
        self._spin_adrs: dict[int, tuple[int, int]] = {}
        model = getattr(base, "model", None)
        if model is not None:
            for i, rod in enumerate(ROD_NAMES):
                r_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{team}_{rod}_spin")
                if r_jid >= 0:
                    self._spin_adrs[i] = (
                        int(model.jnt_qposadr[r_jid]),
                        int(model.jnt_dofadr[r_jid]),
                    )

        base_obs_space = env.observation_space
        assert isinstance(base_obs_space, spaces.Box)
        low_obs = np.concatenate(
            [np.asarray(base_obs_space.low, dtype=np.float32), np.zeros((5,), dtype=np.float32)]
        )
        high_obs = np.concatenate(
            [np.asarray(base_obs_space.high, dtype=np.float32), np.ones((5,), dtype=np.float32)]
        )
        self.observation_space = spaces.Box(low=low_obs, high=high_obs, dtype=np.float32)

        low_act = np.array([0.0] + [-1.0] * 8, dtype=np.float32)
        high_act = np.array([float(len(ROD_PAIRS) - 1)] + [1.0] * 8, dtype=np.float32)
        self.action_space = spaces.Box(low=low_act, high=high_act, dtype=np.float32)

        self._active_pair: int = 0
        self._pair_cooldown: int = 0
        self._step_count: int = 0
        self._ep_pair_switches: int = 0

    def _augment_obs(self, base_obs: np.ndarray) -> np.ndarray:
        denom = float(max(1, self.pair_switch_cooldown_steps))
        cd_norm = float(self._pair_cooldown) / denom
        extra = np.concatenate(
            [PAIR_MASKS_4[self._active_pair], np.array([cd_norm], dtype=np.float32)]
        )
        return np.concatenate([np.asarray(base_obs, dtype=np.float32), extra]).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._active_pair = 0
        self._pair_cooldown = 0
        self._step_count = 0
        self._ep_pair_switches = 0
        out_info = dict(info)
        out_info["active_pair"] = self._active_pair
        out_info["pair_cooldown"] = self._pair_cooldown
        out_info["pair_switches"] = self._ep_pair_switches
        return self._augment_obs(obs), out_info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        arr = np.asarray(action, dtype=np.float32).reshape(9)
        req_pair = int(np.clip(np.rint(arr[0]), 0, len(ROD_PAIRS) - 1))
        vel_8d = np.clip(arr[1:9], -1.0, 1.0).astype(np.float32)

        can_switch = self._pair_cooldown == 0
        eff_pair = req_pair if can_switch else self._active_pair
        switched = can_switch and (eff_pair != self._active_pair)
        charged_switch = switched and (self._step_count > 0)

        if switched:
            next_cooldown = self.pair_switch_cooldown_steps
        else:
            next_cooldown = max(self._pair_cooldown - 1, 0)

        masked_vel = (vel_8d * PAIR_MASKS_8[eff_pair]).astype(np.float32)
        if self.inactive_rod_settle_max_cmd > 0.0:
            max_cmd = self.inactive_rod_settle_max_cmd
            base = self.env.unwrapped
            data = getattr(base, "data", None)
            w_spin_max = max(self._w_spin_max, 1e-6)
            active_mask = PAIR_MASKS_4[eff_pair]
            for i in range(len(ROD_NAMES)):
                if active_mask[i] != 0.0:
                    continue
                if data is not None and i in self._spin_adrs:
                    rq, rv = self._spin_adrs[i]
                    spin = float(data.qpos[rq])
                    spin_v = float(data.qvel[rv])
                else:
                    spin, spin_v = 0.0, 0.0
                w_des = 8.0 * wrap_pi(-spin) - 0.08 * spin_v
                masked_vel[2 * i] = 0.0
                masked_vel[2 * i + 1] = float(np.clip(w_des / w_spin_max, -max_cmd, max_cmd))
        self._active_pair = eff_pair
        self._pair_cooldown = next_cooldown
        self._step_count += 1
        if charged_switch:
            self._ep_pair_switches += 1

        base_obs, reward, terminated, truncated, info = self.env.step(masked_vel)
        total_reward = float(reward) - (self.pair_switch_penalty if charged_switch else 0.0)
        out_info = dict(info)
        out_info["active_pair"] = self._active_pair
        out_info["pair_cooldown"] = self._pair_cooldown
        out_info["pair_switches"] = self._ep_pair_switches
        return self._augment_obs(base_obs), total_reward, terminated, truncated, out_info


def wrap_action_mode(env: gym.Env, mode: str = "vel", **kwargs: Any) -> gym.ActionWrapper | gym.Wrapper:
    """Wrap a velocity-actuated FoosballEnv with the requested control track wrapper."""
    norm_mode = str(mode).strip().lower()
    if norm_mode == "vel":
        return VelocityActionWrapper(env, **kwargs)
    if norm_mode == "vel_pair":
        return VelPairActionWrapper(env, **kwargs)
    if norm_mode == "pos_pd":
        return PositionPDActionWrapper(env, **kwargs)
    if norm_mode == "hybrid":
        return HybridSkillActionWrapper(env, **kwargs)
    if norm_mode == "macro":
        return MacroActionWrapper(env, **kwargs)
    raise ValueError(f"Unknown action mode {mode!r}. Expected one of {ACTION_MODES}.")
