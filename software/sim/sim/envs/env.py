"""Gymnasium Foosball environment backed by MuJoCo."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.envs.scripted import ScriptedAwayPolicy
from sim.envs.spawn import BallSpawnConfig, resolve_spawn_call, resolve_target_rod
from sim.rewards import RewardComputer, RewardConfig
from sim.rewards.constraints import ConstraintConfig, ConstraintId, ConstraintTracker

ENV_VERSION = "1.4.0"
MODEL_PATH = Path(__file__).resolve().parent.parent / "mujoco_models" / "table_v1.xml"

# Four rods per team: goalkeeper, defense, midfield, forward. Each contributes slide then spin.
ROD_NAMES = ("gk", "def", "mid", "fwd")
N_RODS_PER_TEAM = len(ROD_NAMES)
ACTION_DIM = N_RODS_PER_TEAM * 2
# Full obs: ball pos/vel (6) + 8 rods * (slide, spin, slide vel, spin vel) + two goal xy vectors
OBS_DIM = 6 + (N_RODS_PER_TEAM * 2) * 4 + 4
# Reduced one-rod obs: ball pos/vel (6) + controlled rod (4) + two goal xy vectors (4)
OBS_DIM_REDUCED = 6 + 4 + 4

HOME_ACTUATOR_IDX = list(range(ACTION_DIM))
AWAY_ACTUATOR_IDX = list(range(ACTION_DIM, 2 * ACTION_DIM))


def _player_geoms(team: str) -> dict[str, str]:
    """Map figure and foot geom names to the short rod id (gk|def|mid|fwd)."""
    counts = {"gk": 1, "def": 2, "mid": 5, "fwd": 3}
    geoms: dict[str, str] = {}
    for rod, n in counts.items():
        for i in range(n):
            geoms[f"{team}_{rod}_p{i}"] = rod
            geoms[f"{team}_{rod}_p{i}_foot"] = rod
    return geoms


HOME_PLAYER_GEOMS = _player_geoms("home")
AWAY_PLAYER_GEOMS = _player_geoms("away")
WALL_PREFIXES = ("wall_", "end_", "floor", "goal_")


def _team_joint_names(team: str) -> tuple[str, ...]:
    names: list[str] = []
    for rod in ROD_NAMES:
        names.append(f"{team}_{rod}_slide")
        names.append(f"{team}_{rod}_spin")
    return tuple(names)


HOME_JOINTS = _team_joint_names("home")
AWAY_JOINTS = _team_joint_names("away")
ALL_JOINTS = HOME_JOINTS + AWAY_JOINTS


def wrap_pi(x: float) -> float:
    return float((x + np.pi) % (2 * np.pi) - np.pi)


class FoosballEnv(gym.Env):
    """Foosball-v1: home team controls 4 rods (slide + spin each).

    Set ``control_rod`` to one of ``gk|def|mid|fwd`` for a one-rod curriculum:
    action space becomes 2-D and observations shrink to ball + that rod + goals.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        *,
        frame_skip: int = 20,
        max_episode_steps: int = 1000,
        task: str = "B",
        constraint: str = "none",
        reset_mode: str = "random",
        spawn: BallSpawnConfig | None = None,
        v_slide_max: float = 0.8,
        w_spin_max: float = 25.0,
        away_policy: str = "scripted",  # scripted | zero | none
        away_park: str = "none",  # none | open_goal — static offset when away is held still
        domain_rand: bool = False,
        control_rod: str | None = None,
        control_rods: list[str] | None = None,
        drill: str | None = None,
        finish_breadcrumbs: bool = False,
        feed_offset: float = 0.05,
        obs_mode: str | None = None,  # full | reduced | None=auto
        require_slide: bool | None = None,
        slide_offset_range: tuple[float, float] | list[float] | None = None,
        ball_track: float = 0.0,
        touch: float = 0.0,
        touch_forward: float = 0.0,
        oob_penalty: float = 0.0,
        ball_progress: float | None = None,
        render_mode: str | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.env_version = ENV_VERSION
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.task = task
        if control_rod is not None:
            rod = str(control_rod).strip().lower()
            if rod not in ROD_NAMES:
                raise ValueError(f"control_rod must be one of {ROD_NAMES}, got {control_rod!r}")
            self.control_rod: str | None = rod
        else:
            self.control_rod = None
        self.active_rods = tuple(control_rods) if control_rods is not None else (
            (self.control_rod,) if self.control_rod else ROD_NAMES
        )
        if control_rods is not None and (
            control_rod or not control_rods or len(set(control_rods)) != len(control_rods)
            or any(r not in ROD_NAMES for r in control_rods) or task == "C"
        ):
            raise ValueError("Supply distinct home control_rods for task A or B")
        if drill not in (None, "contact", "finish", "pass_finish"):
            raise ValueError("Unknown drill")
        self.drill = drill
        self.finish_breadcrumbs = finish_breadcrumbs
        self.feed_offset = float(feed_offset)
        if not 0 <= self.feed_offset <= 0.1:
            raise ValueError("feed_offset must be between 0 and 0.1 metres")
        if obs_mode is None:
            obs_mode = "reduced" if self.control_rod is not None else "full"
        if obs_mode not in ("full", "reduced"):
            raise ValueError(f"obs_mode must be 'full' or 'reduced', got {obs_mode!r}")
        if obs_mode == "reduced" and self.control_rod is None:
            raise ValueError("obs_mode='reduced' requires control_rod to be set")
        self.obs_mode = obs_mode
        # An explicit spawn config supplies the default mode, unless reset_mode
        # was set to something other than the historical default.
        if spawn is None:
            if self.control_rod is not None and reset_mode == "random":
                # One-rod practice defaults to ball near the controlled rod.
                spawn = BallSpawnConfig(mode="rod_targeted", target_rod=f"home_{self.control_rod}")
            else:
                spawn = BallSpawnConfig(mode=reset_mode)
                if self.control_rod is not None and spawn.mode in ("rod_targeted", "curriculum_interception"):
                    spawn = replace(spawn, target_rod=f"home_{self.control_rod}")
        elif reset_mode != "random":
            spawn = replace(spawn, mode=reset_mode)
        if require_slide is not None:
            spawn = replace(spawn, require_slide=bool(require_slide))
        if slide_offset_range is not None:
            lo, hi = float(slide_offset_range[0]), float(slide_offset_range[1])
            spawn = replace(spawn, slide_offset_range=(lo, hi))
        self.spawn = spawn
        self.reset_mode = spawn.mode
        self.v_slide_max = v_slide_max
        self.w_spin_max = w_spin_max
        self.away_policy_name = away_policy
        park = str(away_park).strip().lower()
        if park not in ("none", "open_goal"):
            raise ValueError(f"away_park must be 'none' or 'open_goal', got {away_park!r}")
        self.away_park = park
        self.domain_rand = domain_rand
        self.render_mode = render_mode

        path = Path(model_path) if model_path else MODEL_PATH
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self._default_body_mass = self.model.body_mass.copy()
        self._default_geom_friction = self.model.geom_friction.copy()

        self._ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self._ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self._goal_home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_home")
        self._goal_away_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_away")

        self._joint_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ALL_JOINTS
        }
        self._geom_id_to_meta: dict[int, tuple[str, str]] = {}
        for gname, rod in HOME_PLAYER_GEOMS.items():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            self._geom_id_to_meta[gid] = ("home", rod)
        for gname, rod in AWAY_PLAYER_GEOMS.items():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            self._geom_id_to_meta[gid] = ("away", rod)

        action_dim = 2 * len(self.active_rods)
        obs_dim = OBS_DIM_REDUCED if self.obs_mode == "reduced" else OBS_DIM
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        reward_cfg = RewardConfig(
            task=task,
            ball_track=float(ball_track),
            touch=float(touch),
            touch_forward=float(touch_forward),
            oob_penalty=float(oob_penalty),
        )
        if ball_progress is not None:
            reward_cfg.ball_progress = float(ball_progress)
        self.reward_computer = RewardComputer(reward_cfg)
        self.constraint_tracker = ConstraintTracker(
            ConstraintConfig(constraint_id=ConstraintId(constraint))
        )
        self._away_policy = ScriptedAwayPolicy() if away_policy == "scripted" else None
        self._step_count = 0
        self._ep_touch_count = 0
        self._ep_track_sum = 0.0
        self._ep_track_n = 0
        self._ep_initial_track_error = 0.0
        self._ep_track_error_at_touch = float("nan")
        self._ep_time_to_touch = float("nan")
        self._spawn_cross_y = 0.0
        self._spawn_cross_gap = 0.0
        self._viewer = None
        self._renderer: mujoco.Renderer | None = None

        # Goal half-sizes from model sites
        self._goal_home_pos = self.model.site_pos[self._goal_home_id].copy()
        self._goal_home_size = self.model.site_size[self._goal_home_id].copy()
        self._goal_away_pos = self.model.site_pos[self._goal_away_id].copy()
        self._goal_away_size = self.model.site_size[self._goal_away_id].copy()

        floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        half = self.model.geom_size[floor_id]
        margin = ball_r + 0.02
        self._play_x = float(half[0] - margin)
        self._play_y = float(half[1] - margin)
        self._rod_body_ids = {
            (team, rod): mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{team}_{rod}_rod")
            for team in ("home", "away")
            for rod in ROD_NAMES
        }
        ball_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self._ball_qadr = int(self.model.jnt_qposadr[ball_jnt])
        self._ball_vadr = int(self.model.jnt_dofadr[ball_jnt])

    def _qpos_adr(self, joint_name: str) -> int:
        jid = self._joint_ids[joint_name]
        return int(self.model.jnt_qposadr[jid])

    def _qvel_adr(self, joint_name: str) -> int:
        jid = self._joint_ids[joint_name]
        return int(self.model.jnt_dofadr[jid])

    def _ball_pos(self) -> np.ndarray:
        return self.data.xpos[self._ball_body_id].copy()

    def _ball_vel(self) -> np.ndarray:
        # Free joint: body 6-DOF velocity in qvel; use cvel for world linear vel
        return self.data.cvel[self._ball_body_id][3:].copy()

    def _in_goal(self, pos: np.ndarray, goal_pos: np.ndarray, goal_size: np.ndarray) -> bool:
        return bool(np.all(np.abs(pos - goal_pos) <= goal_size + 1e-4))

    def _rod_state(self, team: str, rod: str) -> list[float]:
        slide_name = f"{team}_{rod}_slide"
        spin_name = f"{team}_{rod}_spin"
        slide = float(self.data.qpos[self._qpos_adr(slide_name)])
        spin = wrap_pi(float(self.data.qpos[self._qpos_adr(spin_name)]))
        slide_v = float(self.data.qvel[self._qvel_adr(slide_name)])
        spin_v = float(self.data.qvel[self._qvel_adr(spin_name)])
        return [slide, spin, slide_v, spin_v]

    def _get_obs_full(self) -> np.ndarray:
        ball_p = self._ball_pos()
        ball_v = self._ball_vel()
        rods = []
        for name in ALL_JOINTS:
            q = float(self.data.qpos[self._qpos_adr(name)])
            v = float(self.data.qvel[self._qvel_adr(name)])
            if "spin" in name:
                q = wrap_pi(q)
            rods.extend([q, v])

        # joints are stored as [slide, slide_v, spin, spin_v] per rod.
        # Spec packs each rod as slide, spin, slide_v, spin_v.
        packed = []
        for i in range(0, len(rods), 4):
            slide, slide_v, spin, spin_v = rods[i : i + 4]
            packed.extend([slide, spin, slide_v, spin_v])

        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        return np.concatenate(
            [ball_p, ball_v, np.asarray(packed, dtype=np.float64), home_goal_xy, away_goal_xy]
        ).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        if self.obs_mode == "full":
            return self._get_obs_full()
        assert self.control_rod is not None
        ball_p = self._ball_pos()
        ball_v = self._ball_vel()
        rod = self._rod_state("home", self.control_rod)
        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        return np.concatenate(
            [ball_p, ball_v, np.asarray(rod, dtype=np.float64), home_goal_xy, away_goal_xy]
        ).astype(np.float32)

    def _expand_home_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != 2 * len(self.active_rods):
            raise ValueError(f"Expected two commands per rod in {self.active_rods}")
        full = np.zeros(ACTION_DIM, dtype=np.float32)
        for i, rod in enumerate(self.active_rods):
            idx = 2 * ROD_NAMES.index(rod)
            full[idx:idx + 2] = action[2*i:2*i + 2]
        return full

    def _track_error(self, team: str, rod: str) -> float:
        """Lateral distance from ball to the nearest figure on ``rod``."""
        return float(abs(self._signed_track_error(team, rod)))

    def _signed_track_error(self, team: str, rod: str) -> float:
        """Signed lateral gap ball_y − nearest_figure_y (positive ⇒ need +slide)."""
        ball_y = float(self._ball_pos()[1])
        slide = float(self.data.qpos[self._qpos_adr(f"{team}_{rod}_slide")])
        figure_ys = self._figure_ys(team, rod)
        deltas = ball_y - (figure_ys + slide)
        return float(deltas[int(np.argmin(np.abs(deltas)))])

    def _apply_domain_rand(self) -> None:
        if not self.domain_rand:
            return
        assert self.np_random is not None
        # Ball mass, narrow band around the 25 g match ball.
        ball_mass = float(self.np_random.uniform(0.022, 0.028))
        self.model.body_mass[self._ball_body_id] = ball_mass
        # Friction jitter on ball + floor
        scale = float(self.np_random.uniform(0.85, 1.15))
        self.model.geom_friction[:] = self._default_geom_friction * scale

    def _set_ctrl(self, home_action: np.ndarray, away_action: np.ndarray) -> None:
        home = np.clip(self._expand_home_action(home_action), -1.0, 1.0).astype(np.float64)
        away = np.clip(np.asarray(away_action, dtype=np.float32), -1.0, 1.0).astype(np.float64)
        if away.shape[0] != ACTION_DIM:
            raise ValueError(f"Expected away action dim {ACTION_DIM}, got {away.shape[0]}")
        scale = np.tile(
            np.array([self.v_slide_max, self.w_spin_max], dtype=np.float64),
            N_RODS_PER_TEAM,
        )
        self.data.ctrl[HOME_ACTUATOR_IDX] = home * scale
        self.data.ctrl[AWAY_ACTUATOR_IDX] = away * scale

    def _scan_contacts(self) -> None:
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            other = None
            if g1 == self._ball_geom_id:
                other = g2
            elif g2 == self._ball_geom_id:
                other = g1
            if other is None:
                continue
            if other in self._geom_id_to_meta:
                team, rod = self._geom_id_to_meta[other]
                self.constraint_tracker.record_touch(rod, team, self._step_count)
            else:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if name.startswith(WALL_PREFIXES) or name in ("floor",):
                    self.constraint_tracker.record_touch(name or "wall", "wall", self._step_count)

    def _oob(self, pos: np.ndarray) -> bool:
        # Field ends at x=+/-0.60; goals extend to about +/-0.72.
        return bool(abs(pos[0]) > 0.90 or abs(pos[1]) > 0.50 or pos[2] < -0.05 or pos[2] > 0.35)

    def _uniform(self, low: float, high: float) -> float:
        assert self.np_random is not None
        return float(self.np_random.uniform(low, high))

    def _y_limit(self, requested: float) -> float:
        return float(min(abs(requested), self._play_y))

    def _figure_ys(self, team: str, rod: str) -> np.ndarray:
        prefix = f"{team}_{rod}_p"
        ys: list[float] = []
        for gid in self._geom_id_to_meta:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith(prefix) and not name.endswith("_foot"):
                ys.append(float(self.model.geom_pos[gid][1]))
        if not ys:
            return np.zeros(1)
        return np.unique(np.round(ys, 5))

    def _rod_x(self, team: str, rod: str) -> float:
        return float(self.model.body_pos[self._rod_body_ids[(team, rod)]][0])

    def _lane_room(self, rod_x: float, travel_sign: float, clearance: float) -> float:
        """Open distance on the side the ball travels from, short of the next rod."""
        xs = sorted(float(self.model.body_pos[bid][0]) for bid in self._rod_body_ids.values())
        if travel_sign > 0:
            bounds = [x for x in xs if x < rod_x - 1e-4]
            bound = bounds[-1] if bounds else -self._play_x
            gap = rod_x - bound
        else:
            bounds = [x for x in xs if x > rod_x + 1e-4]
            bound = bounds[0] if bounds else self._play_x
            gap = bound - rod_x
        return gap - clearance

    def _sample_ball(self, cfg: BallSpawnConfig) -> tuple[np.ndarray, np.ndarray, str | None]:
        """Return ball xy, free-joint velocity (6,), and canonical rod name if any."""
        self._spawn_cross_y = 0.0
        self._spawn_cross_gap = 0.0
        if cfg.mode in ("standard", "deterministic"):
            return np.zeros(2), np.zeros(6), None
        if cfg.mode == "random":
            ball_xy, ball_v = self._sample_random_center()
            return ball_xy, ball_v, None
        if cfg.mode == "rod_targeted":
            return self._sample_rod_targeted(cfg)
        if cfg.mode == "curriculum_interception":
            return self._sample_curriculum(cfg)
        raise ValueError(f"Unknown spawn mode {cfg.mode!r}.")

    def _sample_random_center(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.np_random is not None
        # Stay between the two 3-rod lines (x = +/-0.09) so the ball does not spawn inside a figure.
        ball_xy = self.np_random.uniform(low=[-0.04, -0.10], high=[0.04, 0.10])
        ball_v = np.zeros(6)
        ball_v[:2] = self.np_random.uniform(-0.3, 0.3, size=2)
        for name in ALL_JOINTS:
            if not name.endswith("_slide"):
                continue
            jid = self._joint_ids[name]
            lo, hi = self.model.jnt_range[jid]
            span = 0.3 * (hi - lo)
            self.data.qpos[self._qpos_adr(name)] = float(self.np_random.uniform(-span, span))
        return ball_xy, ball_v

    def _sample_rod_targeted(self, cfg: BallSpawnConfig) -> tuple[np.ndarray, np.ndarray, str]:
        team, rod = resolve_target_rod(cfg.target_rod)
        rod_x = self._rod_x(team, rod)
        front = 1.0 if team == "home" else -1.0
        y_lim = self._y_limit(cfg.y_limit)
        figure_y = float(self.np_random.choice(self._figure_ys(team, rod)))
        ball_y = float(np.clip(figure_y + self._uniform(-cfg.aim_y_jitter, cfg.aim_y_jitter), -y_lim, y_lim))
        room = self._lane_room(rod_x, travel_sign=-front, clearance=0.06)
        lo, hi = cfg.x_offset_range
        hi = min(hi, max(room, 0.05))
        lo = min(lo, hi)
        offset = self._uniform(lo, hi) if hi > lo else hi
        ball_x = rod_x + front * offset
        aim = np.array([rod_x - ball_x, figure_y - ball_y], dtype=np.float64)
        norm = float(np.linalg.norm(aim))
        direction = aim / max(norm, 1e-8)
        speed = self._uniform(*cfg.speed_range)
        ball_v = np.zeros(6)
        ball_v[0] = direction[0] * speed
        ball_v[1] = direction[1] * speed
        return np.array([ball_x, ball_y]), ball_v, f"{team}_{rod}"

    def _slide_range(self, team: str, rod: str) -> tuple[float, float]:
        jid = self._joint_ids[f"{team}_{rod}_slide"]
        lo, hi = self.model.jnt_range[jid]
        return float(lo), float(hi)

    def _sample_cross_y(self, cfg: BallSpawnConfig, team: str, rod: str, y_lim: float) -> float:
        """Choose the y where the ball should cross the rod line.

        Default: near a randomly chosen figure (small jitter) — a frozen rod can
        often touch. With ``require_slide``, offset that figure by a sampled slide
        so contact needs a linear rod move; which figure is chosen is still random.
        """
        figure_ys = self._figure_ys(team, rod)
        figure_y = float(self.np_random.choice(figure_ys))
        if not cfg.require_slide:
            return float(np.clip(figure_y + self._uniform(-cfg.cross_y_jitter, cfg.cross_y_jitter), -y_lim, y_lim))

        slide_lo, slide_hi = self._slide_range(team, rod)
        off_lo, off_hi = cfg.slide_offset_range
        # Reachable offsets for this figure that stay on the table.
        candidates: list[float] = []
        for sign in (-1.0, 1.0):
            lo = max(off_lo, 0.0)
            hi = off_hi
            # Clip to joint range for this sign.
            if sign < 0:
                hi = min(hi, abs(min(slide_lo, 0.0)))
            else:
                hi = min(hi, max(slide_hi, 0.0))
            if hi < lo:
                continue
            for _ in range(8):
                mag = self._uniform(lo, hi) if hi > lo else hi
                y_cross = figure_y + sign * mag
                if abs(y_cross) > y_lim:
                    continue
                # Stationary rod (slide=0) should miss: stay clear of every figure.
                if min(abs(y_cross - fy) for fy in figure_ys) < off_lo * 0.8:
                    continue
                candidates.append(float(y_cross))
                break
        if candidates:
            return float(self.np_random.choice(np.asarray(candidates, dtype=np.float64)))
        # Fallback: push as far as the joint allows off a random figure.
        sign = 1.0 if slide_hi >= abs(slide_lo) else -1.0
        mag = min(max(off_lo, 0.05), abs(slide_hi if sign > 0 else slide_lo))
        return float(np.clip(figure_y + sign * mag, -y_lim, y_lim))

    def _sample_curriculum(self, cfg: BallSpawnConfig) -> tuple[np.ndarray, np.ndarray, str]:
        team, rod = resolve_target_rod(cfg.target_rod)
        rod_x = self._rod_x(team, rod)
        y_lim = self._y_limit(cfg.y_limit)
        min_clear = 0.05
        sides = [sign for sign in (1.0, -1.0) if self._lane_room(rod_x, sign, clearance=0.06) >= min_clear]
        if not sides:
            sides = [1.0]
        direction = float(self.np_random.choice(np.asarray(sides, dtype=np.float64)))
        room = max(self._lane_room(rod_x, direction, clearance=0.06), min_clear)
        lo, hi = cfg.cross_offset_range
        hi = min(hi, room)
        lo = min(max(lo, min_clear), hi)
        offset = self._uniform(lo, hi) if hi > lo else hi
        theta = self._uniform(*cfg.angle_range)
        speed = self._uniform(*cfg.intercept_speed_range)
        vx = direction * speed * float(np.cos(theta))
        vy = speed * float(np.sin(theta))
        y_cross = self._sample_cross_y(cfg, team, rod, y_lim)
        figure_ys = self._figure_ys(team, rod)
        # Gap a frozen rod (slide=0) would have when the ball reaches the rod line.
        self._spawn_cross_y = float(y_cross)
        self._spawn_cross_gap = float(np.min(np.abs(y_cross - figure_ys)))
        ball_x = rod_x - direction * offset
        ball_y = float(np.clip(y_cross - vy * (offset / max(abs(vx), 1e-6)), -y_lim, y_lim))
        ball_v = np.zeros(6)
        ball_v[0] = vx
        ball_v[1] = vy
        return np.array([ball_x, ball_y]), ball_v, f"{team}_{rod}"

    def _park_away_rods(self) -> None:
        """Shift static away rods so they are not blocking the +x goal mouth."""
        if self.away_park != "open_goal":
            return
        for rod in ROD_NAMES:
            name = f"away_{rod}_slide"
            _lo, hi = self._slide_range("away", rod)
            self.data.qpos[self._qpos_adr(name)] = hi
            self.data.qvel[self._qvel_adr(name)] = 0.0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        cfg = resolve_spawn_call(options, self.spawn)

        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[:] = self._default_body_mass
        self.model.geom_friction[:] = self._default_geom_friction
        self._apply_domain_rand()

        # Zero rod joints. Random mode jitters slides while sampling the ball.
        for name in self._joint_ids:
            self.data.qpos[self._qpos_adr(name)] = 0.0
            self.data.qvel[self._qvel_adr(name)] = 0.0

        self.ever_attempted = False
        self.pass_attempted = self.received = self.shot_ready = False
        if self.drill:
            rod = "mid" if self.drill == "pass_finish" else "fwd"
            target_rod = f"home_{rod}"
            if rod == "mid":
                self.data.qpos[self._qpos_adr("away_mid_slide")] = 0.06
            lane = 0.12 if rod == "mid" else self.np_random.choice([-self.feed_offset, self.feed_offset])
            ball_xy = [self._rod_x("home", rod) + self._uniform(0.064, 0.080),
                       lane + self._uniform(-0.008, 0.008)]
            ball_v = np.zeros(6)
            ball_v[0] = -self._uniform(0.28, 0.38)
        else:
            ball_xy, ball_v, target_rod = self._sample_ball(cfg)
        self._park_away_rods()

        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        adr, dadr = self._ball_qadr, self._ball_vadr
        self.data.qpos[adr : adr + 3] = [ball_xy[0], ball_xy[1], ball_r]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dadr : dadr + 6] = ball_v

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._ep_touch_count = 0
        self._ep_track_sum = 0.0
        self._ep_track_n = 0
        self._ep_track_error_at_touch = float("nan")
        self._ep_time_to_touch = float("nan")
        self.constraint_tracker.reset()
        track_rod = self.control_rod or "fwd"
        initial_track = self._track_error("home", track_rod)
        self.best_feed_error = float(initial_track)
        self.forward_contact = False
        self._ep_initial_track_error = float(initial_track)
        self.reward_computer.reset(
            float(self._ball_pos()[0]),
            track_error=initial_track,
        )
        if self._away_policy is not None:
            self._away_policy.reset(seed)

        obs = self._get_obs()
        info = {
            "env_version": self.env_version,
            "task": self.task,
            "spawn_mode": cfg.mode,
            "target_rod": target_rod,
            "control_rod": self.control_rod,
            "obs_mode": self.obs_mode,
            "away_park": self.away_park,
            "require_slide": bool(cfg.require_slide),
            "spawn_cross_y": float(self._spawn_cross_y),
            "spawn_cross_gap": float(self._spawn_cross_gap),
            "track_error": float(initial_track),
            "track_err": float(initial_track),
            "track_err0": float(initial_track),
            "track_err_touch": float("nan"),
            "t_touch": float("nan"),
            **self.constraint_tracker.info_snapshot(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        # Scripted away always consumes the full 42-D observation layout.
        obs_full = self._get_obs_full()
        if self.away_policy_name == "scripted" and self._away_policy is not None:
            away = self._away_policy(obs_full)
        else:
            away = np.zeros(ACTION_DIM, dtype=np.float32)

        touches_before = len(self.constraint_tracker.touches)

        # Task C: agent is defender — swap roles: action drives away rods, scripted attacks home.
        if self.task == "C":
            if self.control_rod is not None:
                raise NotImplementedError("Task C with control_rod is not supported yet")
            self._set_ctrl(away, np.asarray(action, dtype=np.float32))
        else:
            self._set_ctrl(np.asarray(action, dtype=np.float32), away)

        previous_x = float(self._ball_pos()[0])
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._scan_contacts()

        self._step_count += 1
        ball = self._ball_pos()
        home_goal = self._in_goal(ball, self._goal_home_pos, self._goal_home_size)
        away_goal = self._in_goal(ball, self._goal_away_pos, self._goal_away_size)
        oob = self._oob(ball)

        constraint_eval = (
            self.constraint_tracker.evaluate_home_goal()
            if home_goal
            else {"goal_valid": False, **self.constraint_tracker.info_snapshot()}
        )
        goal_valid = bool(home_goal and constraint_eval.get("goal_valid", False))
        if home_goal and self.constraint_tracker.config.constraint_id == ConstraintId.NONE:
            goal_valid = True
            constraint_eval["goal_valid"] = True

        new_touches = self.constraint_tracker.touches[touches_before:]
        if self.control_rod is not None:
            touched = any(t.team == "home" and t.rod == self.control_rod for t in new_touches)
            track_rod = self.control_rod
        else:
            touched = any(t.team == "home" for t in new_touches)
            track_rod = "fwd"
        if touched:
            self._ep_touch_count += 1
            if not np.isfinite(self._ep_time_to_touch):
                self._ep_time_to_touch = float(self._step_count)
                self._ep_track_error_at_touch = float(self._track_error("home", track_rod))
        track_error = self._track_error("home", track_rod)
        self._ep_track_sum += float(track_error)
        self._ep_track_n += 1
        ball_vx = float(self._ball_vel()[0])
        ball_vy = float(self._ball_vel()[1])

        info: dict[str, Any] = {
            "env_version": self.env_version,
            "step": self._step_count,
            # Episode-end values for SB3 Monitor info_keywords (final step wins).
            "home_goal": float(home_goal),
            "away_goal": float(away_goal),
            "oob": float(oob),
            # Per-step contact flag for shaping / diagnose; cumulative for Monitor.
            "touched": float(self._ep_touch_count > 0),
            "touch_count": float(self._ep_touch_count),
            "control_rod": self.control_rod,
            "obs_mode": self.obs_mode,
            "track_error": track_error,
            # Sticky episode aggregates for Monitor (final step wins).
            "track_err": float(self._ep_track_sum / max(self._ep_track_n, 1)),
            "track_err0": float(self._ep_initial_track_error),
            "track_err_touch": float(self._ep_track_error_at_touch),
            "t_touch": float(self._ep_time_to_touch),
            "ball_x": float(ball[0]),
            "ball_y": float(ball[1]),
            "ball_vx": ball_vx,
            "ball_vy": ball_vy,
            "step_touched": touched,
            **constraint_eval,
            **self.constraint_tracker.info_snapshot(),
        }
        reward = self.reward_computer.compute(
            ball_x=float(ball[0]),
            home_goal=home_goal,
            away_goal=away_goal,
            goal_valid=goal_valid if home_goal else False,
            info=info,
            track_error=track_error,
            touched=touched,
            ball_vx=ball_vx,
            oob=oob,
        )

        contact_alignment = info["reward_components"].get("ball_track", 0.0)
        shot = False
        if self.drill:
            was_received = self.received
            for event in new_touches:
                if event.team == "away":
                    self.pass_attempted = self.shot_ready = False
                elif self.drill == "pass_finish" and event.team == "home" and event.rod == "mid":
                    self.pass_attempted = ball_vx > 0.2
                    self.ever_attempted |= self.pass_attempted
                    self.shot_ready = False
                elif event.team == "home" and event.rod == "fwd":
                    self.received |= self.pass_attempted
                    self.shot_ready = self.drill == "finish" or self.pass_attempted
            gate_x = self._rod_x("home", "fwd") + 0.10
            shot = bool(self.shot_ready and previous_x < gate_x <= ball[0]
                        and abs(ball[1]) < 0.16 and not oob)
            info.update(pass_attempted=self.ever_attempted,
                        received=self.received, gate_shot=shot)
            reward = float(shot) + 0.2 * (self.received and not was_received)
            info["reward_components"] = {"total": reward, "gate": float(shot)}
        if self.drill == "finish" and self.finish_breadcrumbs:
            approach = first_touch = 0.0
            if not self.forward_contact:
                gain = max(0.0, self.best_feed_error - track_error)
                approach = 2.0 * gain
                self.best_feed_error = min(self.best_feed_error, track_error)
                if any(event.team == "home" and event.rod == "fwd" for event in new_touches):
                    self.forward_contact = True
                    first_touch = 0.2
            reward = approach + first_touch + float(shot)
            info["reward_components"] = {"ball_track": approach, "touch": first_touch,
                                         "gate": float(shot), "total": reward}
        contact_success = self.drill == "contact" and touched
        if self.drill == "contact":
            # Reward closing the lateral gap before the first forward touch.
            alignment = contact_alignment
            reward = float(contact_success) + alignment
            info["reward_components"] = {"total": reward, "touch": float(contact_success),
                                         "ball_track": alignment}
        terminated = bool(home_goal or away_goal or shot or contact_success)
        truncated = bool(self._step_count >= self.max_episode_steps or oob)
        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera=-1)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco.viewer import launch_passive

                self._viewer = launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        self._renderer = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "step": self._step_count,
            "constraint": self.constraint_tracker.info_snapshot(),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        self.data.ctrl[:] = snap["ctrl"]
        self._step_count = int(snap["step"])
        mujoco.mj_forward(self.model, self.data)


def make_env(**kwargs: Any) -> FoosballEnv:
    return FoosballEnv(**kwargs)
