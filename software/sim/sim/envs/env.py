"""Gymnasium Foosball environment backed by MuJoCo."""

from __future__ import annotations

from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.envs.scripted import ScriptedAwayPolicy
from sim.rewards import RewardComputer, RewardConfig
from sim.rewards.constraints import ConstraintConfig, ConstraintId, ConstraintTracker

ENV_VERSION = "1.1.0"
MODEL_PATH = Path(__file__).resolve().parent.parent / "mujoco_models" / "table_v1.xml"

# Four rods per team: goalkeeper, defense, midfield, forward. Each contributes slide then spin.
ROD_NAMES = ("gk", "def", "mid", "fwd")
N_RODS_PER_TEAM = len(ROD_NAMES)
ACTION_DIM = N_RODS_PER_TEAM * 2
# ball pos/vel (6) + 8 rods * (slide, spin, slide vel, spin vel) + two goal xy vectors
OBS_DIM = 6 + (N_RODS_PER_TEAM * 2) * 4 + 4

HOME_ACTUATOR_IDX = list(range(ACTION_DIM))
AWAY_ACTUATOR_IDX = list(range(ACTION_DIM, 2 * ACTION_DIM))


def _player_geoms(team: str) -> dict[str, str]:
    """Map figure and foot geom names to the rod that carries them."""
    counts = {"gk": 1, "def": 2, "mid": 5, "fwd": 3}
    geoms: dict[str, str] = {}
    for rod, n in counts.items():
        for i in range(n):
            geoms[f"{team}_{rod}_p{i}"] = f"{team}_{rod}"
            geoms[f"{team}_{rod}_p{i}_foot"] = f"{team}_{rod}"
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
    """Foosball-v1: home team controls 4 rods (slide + spin each)."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        *,
        frame_skip: int = 20,
        max_episode_steps: int = 1000,
        task: str = "B",
        constraint: str = "none",
        reset_mode: str = "random",
        v_slide_max: float = 0.8,
        w_spin_max: float = 25.0,
        away_policy: str = "scripted",  # scripted | zero | none
        domain_rand: bool = False,
        render_mode: str | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.env_version = ENV_VERSION
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.task = task
        self.reset_mode = reset_mode
        self.v_slide_max = v_slide_max
        self.w_spin_max = w_spin_max
        self.away_policy_name = away_policy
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

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self.reward_computer = RewardComputer(RewardConfig(task=task))
        self.constraint_tracker = ConstraintTracker(
            ConstraintConfig(constraint_id=ConstraintId(constraint))
        )
        self._away_policy = ScriptedAwayPolicy() if away_policy == "scripted" else None
        self._step_count = 0
        self._viewer = None
        self._renderer: mujoco.Renderer | None = None

        # Goal half-sizes from model sites
        self._goal_home_pos = self.model.site_pos[self._goal_home_id].copy()
        self._goal_home_size = self.model.site_size[self._goal_home_id].copy()
        self._goal_away_pos = self.model.site_pos[self._goal_away_id].copy()
        self._goal_away_size = self.model.site_size[self._goal_away_id].copy()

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

    def _get_obs(self) -> np.ndarray:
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
        obs = np.concatenate(
            [ball_p, ball_v, np.asarray(packed, dtype=np.float64), home_goal_xy, away_goal_xy]
        ).astype(np.float32)
        return obs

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
        home = np.clip(home_action, -1.0, 1.0).astype(np.float64)
        away = np.clip(away_action, -1.0, 1.0).astype(np.float64)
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

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        reset_mode = options.get("reset_mode", self.reset_mode)

        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[:] = self._default_body_mass
        self.model.geom_friction[:] = self._default_geom_friction
        self._apply_domain_rand()

        # Zero rod joints
        for name in self._joint_ids:
            self.data.qpos[self._qpos_adr(name)] = 0.0
            self.data.qvel[self._qvel_adr(name)] = 0.0

        # Ball freejoint: find qpos address
        ball_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        adr = int(self.model.jnt_qposadr[ball_jnt])
        dadr = int(self.model.jnt_dofadr[ball_jnt])

        if reset_mode == "deterministic":
            ball_xy = np.array([0.0, 0.0])
            ball_v = np.zeros(6)
        else:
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

        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        self.data.qpos[adr : adr + 3] = [ball_xy[0], ball_xy[1], ball_r]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dadr : dadr + 6] = ball_v

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self.constraint_tracker.reset()
        self.reward_computer.reset(float(self._ball_pos()[0]))
        if self._away_policy is not None:
            self._away_policy.reset(seed)

        obs = self._get_obs()
        info = {
            "env_version": self.env_version,
            "task": self.task,
            **self.constraint_tracker.info_snapshot(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        obs_before = self._get_obs()
        if self.away_policy_name == "scripted" and self._away_policy is not None:
            away = self._away_policy(obs_before)
        elif self.away_policy_name == "zero":
            away = np.zeros(ACTION_DIM, dtype=np.float32)
        else:
            away = np.zeros(ACTION_DIM, dtype=np.float32)

        # Task C: agent is defender — swap roles: action drives away rods, scripted attacks home.
        if self.task == "C":
            self._set_ctrl(away, np.asarray(action, dtype=np.float32))
        else:
            self._set_ctrl(np.asarray(action, dtype=np.float32), away)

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

        info: dict[str, Any] = {
            "env_version": self.env_version,
            "step": self._step_count,
            "home_goal": home_goal,
            "away_goal": away_goal,
            "oob": oob,
            **constraint_eval,
            **self.constraint_tracker.info_snapshot(),
        }
        reward = self.reward_computer.compute(
            ball_x=float(ball[0]),
            home_goal=home_goal,
            away_goal=away_goal,
            goal_valid=goal_valid if home_goal else False,
            info=info,
        )

        terminated = bool(home_goal or away_goal)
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
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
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
