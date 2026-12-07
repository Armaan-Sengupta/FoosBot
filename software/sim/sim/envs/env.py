"""Gymnasium Foosball environment backed by MuJoCo."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.scripted import ScriptedAwayPolicy
from sim.envs.spawn import BallSpawnConfig, resolve_spawn_call, resolve_target_rod
from sim.events.detector import HOME_ROD_XS, EventDetector
from sim.events.skills import SkillEventTracker, TASK_MODES
from sim.rewards import RewardComputer, RewardConfig
from sim.rewards.constraints import ConstraintConfig, ConstraintId, ConstraintTracker
from sim.rewards.v2 import AnnealedRewardConfig, AnnealedRewardEngine

ENV_VERSION = "2.0.0"
MODELS_DIR = Path(__file__).resolve().parent.parent / "mujoco_models"
MODEL_VARIANTS: dict[str, Path] = {
    "v2": MODELS_DIR / "table_v2.xml",
    "v1": MODELS_DIR / "table_v1.xml",
    "single_rod": MODELS_DIR / "table_single_rod.xml",
}
MODEL_PATH = MODEL_VARIANTS["v2"]

# Four rods per team: goalkeeper, defense, midfield, forward. Each contributes slide then spin.
ROD_NAMES = ("gk", "def", "mid", "fwd")
N_RODS_PER_TEAM = len(ROD_NAMES)
ACTION_DIM = N_RODS_PER_TEAM * 2
# v1 angle encoding: 4 floats per rod (slide, spin, slide_v, spin_v)
# Opponent-rod observation masking (ablation): "pos" hides opponent slide + rotation (rotation 0 rad),
# "all" also hides their slide/spin velocities. Observation shape never changes.
OPP_OBS_MASK_MODES = ("none", "pos", "all")

OBS_DIM_V1 = 6 + (N_RODS_PER_TEAM * 2) * 4 + 4
OBS_DIM_REDUCED_V1 = 6 + 4 + 4
# v2 sincos encoding: 5 floats per rod (slide, sin(spin), cos(spin), slide_v, spin_v)
OBS_DIM_V2 = 6 + (N_RODS_PER_TEAM * 2) * 5 + 4
OBS_DIM_REDUCED_V2 = 6 + 5 + 4
OBS_DIM = OBS_DIM_V2
OBS_DIM_REDUCED = OBS_DIM_REDUCED_V2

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


def _player_fig_geoms(team: str) -> dict[str, tuple[int, int]]:
    """Map figure and foot geom names to (rod_idx 0..3, fig_idx 0..4)."""
    counts = {"gk": 1, "def": 2, "mid": 5, "fwd": 3}
    geoms: dict[str, tuple[int, int]] = {}
    for r_idx, rod in enumerate(ROD_NAMES):
        for i in range(counts[rod]):
            geoms[f"{team}_{rod}_p{i}"] = (r_idx, i)
            geoms[f"{team}_{rod}_p{i}_foot"] = (r_idx, i)
    return geoms


HOME_PLAYER_GEOMS = _player_geoms("home")
AWAY_PLAYER_GEOMS = _player_geoms("away")
HOME_PLAYER_FIG_GEOMS = _player_fig_geoms("home")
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


class _MirroredNPZAwayPolicy:
    """Pure-NumPy canonical away wrapper for .npz checkpoints (never imports JAX)."""

    _ROD_OBS_FLIP = np.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    _ACT_FLIP = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)

    def __init__(self, checkpoint_path: Path) -> None:
        from sim.eval.adapter import NumpyMLPPolicyAdapter

        self._adapter = NumpyMLPPolicyAdapter(checkpoint_path)

    def reset(self, seed: int | None = None) -> None:
        self._adapter.reset(seed)

    def __call__(self, obs_50d: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs_50d, dtype=np.float32)
        ball = obs[:6].copy()
        ball[0] = -ball[0]
        ball[3] = -ball[3]
        home_r = (obs[26:46].reshape(4, 5) * self._ROD_OBS_FLIP).reshape(20)
        away_r = (obs[6:26].reshape(4, 5) * self._ROD_OBS_FLIP).reshape(20)
        g = obs[46:50]
        goals = np.array([-g[2], g[3], -g[0], g[1]], dtype=np.float32)
        m_obs = np.concatenate([ball, home_r, away_r, goals])
        act = np.asarray(self._adapter.act(m_obs), dtype=np.float32)
        return np.clip(act * self._ACT_FLIP, -1.0, 1.0)


class _MixedAwayPolicy:
    """Samples one away policy per episode from a weighted roster (pure NumPy)."""

    def __init__(self, weighted_policies: list[tuple[float, Any]]) -> None:
        total = sum(w for w, _ in weighted_policies)
        self._probs = np.array([w / total for w, _ in weighted_policies], dtype=np.float64)
        self._policies = [p for _, p in weighted_policies]
        self._rng = np.random.default_rng()
        self._seeded_once = False
        self._active = self._policies[0]

    def reset(self, seed: int | None = None) -> None:
        if seed is not None and not self._seeded_once:
            self._rng = np.random.default_rng(int(seed))
            self._seeded_once = True
        idx = int(self._rng.choice(len(self._policies), p=self._probs))
        self._active = self._policies[idx]
        if hasattr(self._active, "reset"):
            try:
                self._active.reset(seed)
            except TypeError:
                self._active.reset()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self._active(obs)


class FoosballEnv(gym.Env):
    """Foosball-v2: home team controls 4 rods (slide + spin each).

    Set ``control_rod`` to one of ``gk|def|mid|fwd`` for a one-rod curriculum:
    action space becomes 2-D and observations shrink to ball + that rod + goals.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        *,
        frame_skip: int = 20,
        max_episode_steps: int = 3000,
        dead_ball_reserve_steps: int = 150,
        dead_ball_unreachable_steps: int | None = None,
        dead_ball_reachable_steps: int | None = None,
        oob_fault_loss: bool = True,
        task: str = "B",
        constraint: str = "none",
        reset_mode: str = "random",
        spawn: BallSpawnConfig | None = None,
        v_slide_max: float = 1.5,
        w_spin_max: float = 40.0,
        away_policy: str = "scripted",  # classical_easy|classical_medium|classical_hard|scripted|zero|none
        domain_rand: bool = False,
        control_rod: str | None = None,
        obs_mode: str | None = None,  # full | reduced | None=auto
        obs_spin_encoding: str = "sincos",  # sincos | angle
        reward_mode: str = "v2",  # v2 | v1
        model_variant: str = "v2",  # v2 | v1 | single_rod
        ball_track: float | None = None,
        touch: float | None = None,
        touch_forward: float | None = None,
        oob_penalty: float | None = None,
        timeout_penalty: float | None = None,
        ball_progress: float | None = None,
        max_active_rods: int = 2,
        move_slide_penalty: float = 0.0,
        move_spin_penalty: float = 0.0,
        soft_trap_reward: float = 0.0,
        trap_max_speed: float = 0.35,
        trap_max_rel_speed: float = 0.50,
        carry_reward: float = 0.0,
        action_rate_penalty: float = 0.0,
        spin_zero_cross_penalty: float = 0.0,
        idle_rod_penalty: float = 0.0,
        no_contact_spin_dist: float = 0.12,
        dead_ball_stall_penalty: float = 0.0,
        home_goal_reward: float | None = None,
        goal_away: float | None = None,
        own_goal_penalty: float | None = None,
        slide_cmd_ema_alpha: float = 1.0,
        spin_cmd_ema_alpha: float = 0.45,
        spin_cmd_max_slew: float = 0.35,
        task_mode: str = "game_baseline",
        latency_obs: bool = False,
        opp_obs_mask: str = "none",  # none | pos | all: hide the opponent rods from the home policy obs
        latency_steps: int = 0,
        latency_min_steps: int = 1,
        latency_max_steps: int = 3,
        obs_noise_ball_pos: float = 0.0015,
        obs_noise_ball_vel: float = 0.025,
        obs_noise_rod_slide: float = 0.001,
        obs_noise_rod_vel: float = 0.025,
        ctrl_scale_jitter: float = 0.06,
        oob_extra_penalty: float = 0.35,
        render_mode: str | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.env_version = ENV_VERSION
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.dead_ball_reserve_steps = max(0, int(dead_ball_reserve_steps))
        self.dead_ball_unreachable_steps = (
            max(0, int(dead_ball_unreachable_steps)) if dead_ball_unreachable_steps is not None else 50
        )
        self.dead_ball_reachable_steps = (
            max(0, int(dead_ball_reachable_steps)) if dead_ball_reachable_steps is not None else 200
        )
        self.max_active_rods = max(0, int(max_active_rods))
        self.move_slide_penalty = float(move_slide_penalty)
        self.move_spin_penalty = float(move_spin_penalty)
        self.soft_trap_reward = float(soft_trap_reward)
        self.trap_max_speed = float(trap_max_speed)
        self.trap_max_rel_speed = float(trap_max_rel_speed)
        self.carry_reward = float(carry_reward)
        self.action_rate_penalty = float(action_rate_penalty)
        self.spin_zero_cross_penalty = float(spin_zero_cross_penalty)
        self.idle_rod_penalty = float(idle_rod_penalty)
        self.no_contact_spin_dist = float(no_contact_spin_dist)
        self.dead_ball_stall_penalty = float(dead_ball_stall_penalty)
        self.slide_cmd_ema_alpha = float(np.clip(slide_cmd_ema_alpha, 0.0, 1.0))
        self.spin_cmd_ema_alpha = float(np.clip(spin_cmd_ema_alpha, 0.0, 1.0))
        self.spin_cmd_max_slew = float(spin_cmd_max_slew)
        tm_norm = str(task_mode).strip().lower()
        if tm_norm not in TASK_MODES:
            raise ValueError(f"task_mode must be one of {TASK_MODES}, got {task_mode!r}")
        self.task_mode = tm_norm
        self.latency_obs = bool(latency_obs)
        opp_mask_norm = str(opp_obs_mask).strip().lower()
        if opp_mask_norm not in OPP_OBS_MASK_MODES:
            raise ValueError(f"opp_obs_mask must be one of {OPP_OBS_MASK_MODES}, got {opp_obs_mask!r}")
        self.opp_obs_mask = opp_mask_norm
        self.latency_steps = max(0, min(3, int(latency_steps)))
        self.latency_min_steps = max(0, min(3, int(latency_min_steps)))
        self.latency_max_steps = max(self.latency_min_steps, min(3, int(latency_max_steps)))
        self.obs_noise_ball_pos = float(obs_noise_ball_pos)
        self.obs_noise_ball_vel = float(obs_noise_ball_vel)
        self.obs_noise_rod_slide = float(obs_noise_rod_slide)
        self.obs_noise_rod_vel = float(obs_noise_rod_vel)
        self.ctrl_scale_jitter = float(ctrl_scale_jitter)
        self.oob_extra_penalty = float(oob_extra_penalty)
        self._ctrl_scale = np.ones(2, dtype=np.float64)
        self._ep_obs_delay = 0
        self._ep_act_delay = 0
        self._obs_delay_buf: list[np.ndarray] = []
        self._act_delay_buf: list[np.ndarray] = []
        task_norm = str(task).strip().upper()
        if task_norm not in ("A", "B", "C"):
            raise ValueError(f"task must be 'A', 'B', or 'C', got {task!r}")
        self.task = task_norm

        if control_rod is not None:
            rod = str(control_rod).strip().lower()
            if rod not in ROD_NAMES:
                raise ValueError(f"control_rod must be one of {ROD_NAMES}, got {control_rod!r}")
            self.control_rod: str | None = rod
        else:
            self.control_rod = None

        if obs_mode is None:
            obs_mode = "reduced" if self.control_rod is not None else "full"
        if obs_mode not in ("full", "reduced"):
            raise ValueError(f"obs_mode must be 'full' or 'reduced', got {obs_mode!r}")
        if obs_mode == "reduced" and self.control_rod is None:
            raise ValueError("obs_mode='reduced' requires control_rod to be set")
        self.obs_mode = obs_mode

        enc_norm = str(obs_spin_encoding).strip().lower()
        if enc_norm not in ("sincos", "angle"):
            raise ValueError(f"obs_spin_encoding must be 'sincos' or 'angle', got {obs_spin_encoding!r}")
        self.obs_spin_encoding = enc_norm

        rew_norm = str(reward_mode).strip().lower()
        if rew_norm not in ("v2", "v1"):
            raise ValueError(f"reward_mode must be 'v2' or 'v1', got {reward_mode!r}")
        self.reward_mode = rew_norm

        var_norm = str(model_variant).strip().lower()
        if var_norm not in MODEL_VARIANTS:
            raise ValueError(f"model_variant must be one of {tuple(MODEL_VARIANTS)}, got {model_variant!r}")
        self.model_variant = var_norm
        if model_path is None and self.model_variant == "single_rod" and self.control_rod not in (None, "gk"):
            raise ValueError(
                f"model_variant='single_rod' only includes home_gk, incompatible with control_rod={self.control_rod!r}"
            )

        # An explicit spawn config supplies the default mode, unless reset_mode
        # was set to something other than the historical default.
        if spawn is None:
            if self.control_rod is not None and reset_mode == "random":
                # One-rod practice defaults to ball near the controlled rod.
                spawn = BallSpawnConfig(mode="rod_targeted", target_rod=f"home_{self.control_rod}")
            else:
                spawn = BallSpawnConfig(mode=reset_mode)
                if self.control_rod is not None and spawn.mode in (
                    "rod_targeted",
                    "curriculum_interception",
                    "goalie_shots",
                ):
                    spawn = replace(spawn, target_rod=f"home_{self.control_rod}")
        elif reset_mode != "random":
            spawn = replace(spawn, mode=reset_mode)
        self.spawn = spawn
        self.reset_mode = spawn.mode
        self.v_slide_max = float(v_slide_max)
        self.w_spin_max = float(w_spin_max)
        self.away_policy_name = str(away_policy).strip().lower()
        self.domain_rand = domain_rand
        self.render_mode = render_mode

        path = Path(model_path) if model_path is not None else MODEL_VARIANTS[self.model_variant]
        self.model_path = path
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self._default_body_mass = self.model.body_mass.copy()
        self._default_geom_friction = self.model.geom_friction.copy()

        self._ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self._ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self._goal_home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_home")
        self._goal_away_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_away")

        self._joint_ids: dict[str, int] = {}
        for name in ALL_JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self._joint_ids[name] = int(jid)

        self._geom_id_to_meta: dict[int, tuple[str, str]] = {}
        self._geom_id_to_home_fig: dict[int, tuple[int, int]] = {}
        for gname, rod in HOME_PLAYER_GEOMS.items():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self._geom_id_to_meta[int(gid)] = ("home", rod)
                if gname in HOME_PLAYER_FIG_GEOMS:
                    self._geom_id_to_home_fig[int(gid)] = HOME_PLAYER_FIG_GEOMS[gname]
        for gname, rod in AWAY_PLAYER_GEOMS.items():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self._geom_id_to_meta[int(gid)] = ("away", rod)
        self._wall_pos_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wall_pos_y")
        self._wall_neg_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wall_neg_y")
        self.skill_tracker = SkillEventTracker()

        self._home_actuators: list[tuple[int, int]] = []
        self._away_actuators: list[tuple[int, int]] = []
        for rod in ROD_NAMES:
            for team, target_list in (("home", self._home_actuators), ("away", self._away_actuators)):
                s_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{team}_{rod}_slide_act")
                r_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{team}_{rod}_spin_act")
                target_list.append((int(s_aid), int(r_aid)))

        action_dim = 2 if self.control_rod is not None else ACTION_DIM
        if self.obs_mode == "reduced":
            obs_dim = OBS_DIM_REDUCED_V2 if self.obs_spin_encoding == "sincos" else OBS_DIM_REDUCED_V1
        else:
            obs_dim = OBS_DIM_V2 if self.obs_spin_encoding == "sincos" else OBS_DIM_V1
            if self.latency_obs:
                obs_dim += 4 * ACTION_DIM + 2 * len(ROD_NAMES) + 6
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Only swap home/away actuators for full-table Task C vs scripted opponent.
        self._swap_roles = (
            self.task == "C" and self.control_rod is None and self.away_policy_name == "scripted"
        )
        progress_sign = -1.0 if self._swap_roles else 1.0

        reward_cfg = RewardConfig(
            task=self.task,
            ball_track=0.0 if ball_track is None else float(ball_track),
            touch=0.0 if touch is None else float(touch),
            touch_forward=0.0 if touch_forward is None else float(touch_forward),
            oob_penalty=0.0 if oob_penalty is None else float(oob_penalty),
            progress_sign=progress_sign,
        )
        if ball_progress is not None:
            reward_cfg.ball_progress = float(ball_progress)
        self.reward_computer = RewardComputer(reward_cfg)

        if self.reward_mode == "v2":
            v2_cfg = AnnealedRewardConfig(task=self.task, progress_sign=progress_sign)
            v2_cfg.oob_fault_loss = bool(oob_fault_loss)
            if ball_track is not None:
                v2_cfg.ball_track = float(ball_track)
            if touch is not None:
                v2_cfg.touch = float(touch)
            if touch_forward is not None:
                v2_cfg.touch_forward = float(touch_forward)
            if oob_penalty is not None:
                v2_cfg.oob_penalty = float(oob_penalty)
            if timeout_penalty is not None:
                v2_cfg.timeout_penalty = float(timeout_penalty)
            if ball_progress is not None:
                v2_cfg.ball_progress = float(ball_progress)
            v2_cfg.move_slide_penalty = float(move_slide_penalty)
            v2_cfg.move_spin_penalty = float(move_spin_penalty)
            v2_cfg.soft_trap_reward = float(soft_trap_reward)
            v2_cfg.trap_max_speed = float(trap_max_speed)
            v2_cfg.trap_max_rel_speed = float(trap_max_rel_speed)
            v2_cfg.carry_reward = float(carry_reward)
            v2_cfg.action_rate_penalty = float(action_rate_penalty)
            v2_cfg.spin_zero_cross_penalty = float(spin_zero_cross_penalty)
            v2_cfg.idle_rod_penalty = float(idle_rod_penalty)
            v2_cfg.dead_ball_stall_penalty = float(self.dead_ball_stall_penalty)
            if home_goal_reward is not None:
                v2_cfg.goal_home = float(home_goal_reward)
            if goal_away is not None:
                v2_cfg.goal_away = float(goal_away)
            if own_goal_penalty is not None:
                v2_cfg.own_goal_penalty = float(own_goal_penalty)
            self.reward_engine: AnnealedRewardEngine | None = AnnealedRewardEngine(v2_cfg)
        else:
            self.reward_engine = None

        self.constraint_tracker = ConstraintTracker(
            ConstraintConfig(constraint_id=ConstraintId(constraint))
        )

        # Goal half-sizes from model sites
        self._goal_home_pos = self.model.site_pos[self._goal_home_id].copy()
        self._goal_home_size = self.model.site_size[self._goal_home_id].copy()
        self._goal_away_pos = self.model.site_pos[self._goal_away_id].copy()
        self._goal_away_size = self.model.site_size[self._goal_away_id].copy()

        self._floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        half = self.model.geom_size[self._floor_id]
        margin = ball_r + 0.02
        self._play_x = float(half[0] - margin)
        self._play_y = float(half[1] - margin)
        self._rod_body_ids: dict[tuple[str, str], int] = {}
        for team in ("home", "away"):
            for rod in ROD_NAMES:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{team}_{rod}_rod")
                if bid >= 0:
                    self._rod_body_ids[(team, rod)] = int(bid)

        home_rod_xs = [
            float(self.model.body_pos[self._rod_body_ids[("home", rod)]][0])
            for rod in ROD_NAMES
            if ("home", rod) in self._rod_body_ids
        ]
        self._team_reach_rods: dict[str, list[tuple[float, np.ndarray, float, float]]] = {
            "home": [],
            "away": [],
        }
        for team in ("home", "away"):
            for rod in ROD_NAMES:
                if (team, rod) not in self._rod_body_ids:
                    continue
                rod_x = float(self.model.body_pos[self._rod_body_ids[(team, rod)]][0])
                fig_ys = self._figure_ys(team, rod)
                sj_name = f"{team}_{rod}_slide"
                if sj_name in self._joint_ids:
                    lo, hi = self.model.jnt_range[self._joint_ids[sj_name]]
                    slide_lo, slide_hi = float(lo), float(hi)
                else:
                    slide_lo, slide_hi = 0.0, 0.0
                self._team_reach_rods[team].append((rod_x, fig_ys, slide_lo, slide_hi))
        self.event_detector = EventDetector(
            away_goal_x=float(half[0]),
            home_goal_x=-float(half[0]),
            default_rod_xs=home_rod_xs or HOME_ROD_XS,
        )

        self._away_policy = self._build_away_policy(self.away_policy_name)
        self._step_count = 0
        self._ep_touch_count = 0
        self._dead_ball_steps = 0
        self._ep_dead_reserves = 0
        self._ep_gap_dead_reserves = 0
        self._ep_home_stall_faults = 0
        self._ep_away_stall_faults = 0
        self._ep_home_dead_ball_resets = 0
        self._ep_home_dead_ball_resets = 0
        self._ep_slide_m = 0.0
        self._ep_spin_rad = 0.0
        self._prev_home_vel = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_slide_cmd = np.zeros(len(ROD_NAMES), dtype=np.float64)
        self._prev_spin_cmd = np.zeros(len(ROD_NAMES), dtype=np.float64)
        self._ep_own_goal = False
        self._possession_trapped = False
        self._ep_trap_count = 0
        self._ep_home_touch_events = 0
        self._ep_possession_segments = 0
        self._ep_home_possession_steps = 0
        self._ep_delta_a_l2: list[float] = []
        self._prev_ball_y = 0.0
        self._prev_last_team: str | None = None
        self._viewer = None
        self._renderer: mujoco.Renderer | None = None

        ball_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self._ball_qadr = int(self.model.jnt_qposadr[ball_jnt])
        self._ball_vadr = int(self.model.jnt_dofadr[ball_jnt])

    @property
    def agent_team(self) -> str:
        """Team whose rods the RL agent directly actuates ('home' or 'away')."""
        return "away" if self._swap_roles else "home"

    def set_anneal_progress(self, frac: float) -> float:
        """Update v2 reward shaping annealing progress in [0.0, 1.0]."""
        if self.reward_engine is not None:
            return self.reward_engine.set_anneal_progress(frac)
        return 1.0

    def _build_away_policy(self, policy_name: str) -> Any:
        name = str(policy_name).strip().lower()
        if name in ("zero", "none"):
            return None
        if name == "scripted":
            return ScriptedAwayPolicy()
        classical_map = {
            "classical_easy": "easy",
            "classical_medium": "medium",
            "classical_med": "medium",
            "classical_hard": "hard",
        }
        if name in classical_map:
            pol = ClassicalFoosballPolicy(
                team="away",
                difficulty=classical_map[name],
                v_slide_max=self.v_slide_max,
                w_spin_max=self.w_spin_max,
                obs_spin_encoding=self.obs_spin_encoding,
            )
            pol.configure_from_model(self.model)
            return pol
        if name == "mixed_r4":
            hard = ClassicalFoosballPolicy(
                team="away",
                difficulty="hard",
                v_slide_max=self.v_slide_max,
                w_spin_max=self.w_spin_max,
                obs_spin_encoding=self.obs_spin_encoding,
            )
            hard.configure_from_model(self.model)
            med = ClassicalFoosballPolicy(
                team="away",
                difficulty="medium",
                v_slide_max=self.v_slide_max,
                w_spin_max=self.w_spin_max,
                obs_spin_encoding=self.obs_spin_encoding,
            )
            med.configure_from_model(self.model)
            npz_path = Path(__file__).resolve().parents[2] / "runs" / "round3_gpu1" / "r3_vel_bc_selfplay_direct" / "best_policy.npz"
            if npz_path.exists():
                return _MixedAwayPolicy([(0.50, hard), (0.20, med), (0.30, _MirroredNPZAwayPolicy(npz_path))])
            return _MixedAwayPolicy([(0.75, hard), (0.25, med)])
        raise ValueError(
            f"Unknown away_policy {policy_name!r}; expected one of "
            "('classical_easy', 'classical_medium', 'classical_hard', 'scripted', 'mixed_r4', 'zero', 'none')."
        )

    def set_away_policy(self, policy: Any) -> None:
        """Attach an away policy callable, named preset string, or None."""
        if isinstance(policy, str):
            norm = policy.strip().lower()
            self._away_policy = self._build_away_policy(norm)
            self.away_policy_name = norm
        elif policy is None:
            self._away_policy = None
            self.away_policy_name = "zero"
        else:
            self._away_policy = policy
            self.away_policy_name = "custom"
        self._swap_roles = (
            self.task == "C" and self.control_rod is None and self.away_policy_name == "scripted"
        )
        progress_sign = -1.0 if self._swap_roles else 1.0
        self.reward_computer.config.progress_sign = progress_sign
        if self.reward_engine is not None:
            self.reward_engine.config.progress_sign = progress_sign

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
        if slide_name not in self._joint_ids or spin_name not in self._joint_ids:
            return [0.0, 0.0, 0.0, 0.0]
        slide = float(self.data.qpos[self._qpos_adr(slide_name)])
        spin = wrap_pi(float(self.data.qpos[self._qpos_adr(spin_name)]))
        slide_v = float(self.data.qvel[self._qvel_adr(slide_name)])
        spin_v = float(self.data.qvel[self._qvel_adr(spin_name)])
        return [slide, spin, slide_v, spin_v]

    def _encode_rod_state(self, team: str, rod: str) -> list[float]:
        slide, spin, slide_v, spin_v = self._rod_state(team, rod)
        if self.obs_spin_encoding == "sincos":
            return [slide, float(np.sin(spin)), float(np.cos(spin)), slide_v, spin_v]
        return [slide, spin, slide_v, spin_v]

    def _get_obs_full(self) -> np.ndarray:
        ball_p = self._ball_pos()
        ball_v = self._ball_vel()
        packed: list[float] = []
        for team in ("home", "away"):
            for rod in ROD_NAMES:
                packed.extend(self._encode_rod_state(team, rod))

        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        return np.concatenate(
            [ball_p, ball_v, np.asarray(packed, dtype=np.float64), home_goal_xy, away_goal_xy]
        ).astype(np.float32)

    def _pack_latency_obs(self, obs_base: np.ndarray) -> np.ndarray:
        if not self.latency_obs or self.obs_mode != "full":
            return obs_base
        prev_ball_6 = self._obs_delay_buf[min(self._ep_obs_delay + 1, 3)][:6].astype(np.float32)
        act_buf_flat = np.concatenate(self._act_delay_buf, axis=0).astype(np.float32)
        slide_ema = self._prev_slide_cmd.astype(np.float32)
        spin_ema = self._prev_spin_cmd.astype(np.float32)
        return np.concatenate([obs_base, act_buf_flat, slide_ema, spin_ema, prev_ball_6]).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        if self.obs_mode == "full":
            return self._get_obs_full()
        assert self.control_rod is not None
        ball_p = self._ball_pos()
        ball_v = self._ball_vel()
        rod = self._encode_rod_state("home", self.control_rod)
        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        return np.concatenate(
            [ball_p, ball_v, np.asarray(rod, dtype=np.float64), home_goal_xy, away_goal_xy]
        ).astype(np.float32)

    def _expand_home_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self.control_rod is None:
            if action.shape[0] != ACTION_DIM:
                raise ValueError(f"Expected action dim {ACTION_DIM}, got {action.shape[0]}")
            return action
        if action.shape[0] != 2:
            raise ValueError(f"Expected one-rod action dim 2, got {action.shape[0]}")
        full = np.zeros(ACTION_DIM, dtype=np.float32)
        idx = ROD_NAMES.index(self.control_rod) * 2
        full[idx : idx + 2] = action
        return full

    def _track_error(self, team: str, rod: str) -> float:
        """Lateral distance from ball to the nearest figure on ``rod``."""
        ball_y = float(self._ball_pos()[1])
        slide_name = f"{team}_{rod}_slide"
        slide = float(self.data.qpos[self._qpos_adr(slide_name)]) if slide_name in self._joint_ids else 0.0
        figure_ys = self._figure_ys(team, rod)
        return float(np.min(np.abs(ball_y - (figure_ys + slide))))

    def _apply_domain_rand(self) -> None:
        if not self.domain_rand:
            self._ctrl_scale = np.ones(2, dtype=np.float64)
            ep_lat = self.latency_steps
            self._ep_obs_delay = (ep_lat + 1) // 2
            self._ep_act_delay = ep_lat // 2
            return
        assert self.np_random is not None
        # Ball mass, narrow band around the 25 g match ball.
        ball_mass = float(self.np_random.uniform(0.022, 0.028))
        self.model.body_mass[self._ball_body_id] = ball_mass
        # Friction jitter on ball + floor
        scale = float(self.np_random.uniform(0.85, 1.15))
        self.model.geom_friction[:] = self._default_geom_friction * scale
        j = abs(self.ctrl_scale_jitter)
        self._ctrl_scale = np.array(
            [
                float(self.np_random.uniform(1.0 - j, 1.0 + j)),
                float(self.np_random.uniform(1.0 - j, 1.0 + j)),
            ],
            dtype=np.float64,
        )
        ep_lat = int(self.np_random.integers(self.latency_min_steps, self.latency_max_steps + 1))
        self._ep_obs_delay = (ep_lat + 1) // 2
        self._ep_act_delay = ep_lat // 2

    def _mask_opp_rods(self, obs: np.ndarray) -> np.ndarray:
        """Zero the opponent rods in the home policy obs (slide 0, rotation 0 rad); same shape out."""
        if self.opp_obs_mask == "none" or self.obs_mode != "full":
            return obs
        n_rods = len(ROD_NAMES)
        per_rod = 5 if self.obs_spin_encoding == "sincos" else 4
        start = 6 + n_rods * per_rod
        block = obs[start : start + n_rods * per_rod].reshape(n_rods, per_rod)
        block[:, 0] = 0.0  # linear position
        if self.obs_spin_encoding == "sincos":
            block[:, 1] = 0.0  # sin(0)
            block[:, 2] = 1.0  # cos(0)
            if self.opp_obs_mask == "all":
                block[:, 3:] = 0.0
        else:
            block[:, 1] = 0.0  # rotation angle
            if self.opp_obs_mask == "all":
                block[:, 2:] = 0.0
        return obs

    def _get_obs_maybe_noisy(self) -> np.ndarray:
        obs = self._get_obs()
        if not self.domain_rand or self.np_random is None:
            return self._mask_opp_rods(obs.copy())
        out = obs.copy()
        out[:3] += self.obs_noise_ball_pos * self.np_random.standard_normal(3).astype(np.float32)
        out[3:6] += self.obs_noise_ball_vel * self.np_random.standard_normal(3).astype(np.float32)
        if self.obs_mode == "full" and out.shape[0] >= 46:
            scales = np.array(
                [self.obs_noise_rod_slide, 0.01, 0.01, self.obs_noise_rod_vel, self.obs_noise_rod_vel * 5.0],
                dtype=np.float32,
            )
            rod_noise = (self.np_random.standard_normal((8, 5)).astype(np.float32) * scales).reshape(40)
            out[6:46] += rod_noise
        return self._mask_opp_rods(out)

    def _apply_max_active_rods(self, vec_8d: np.ndarray) -> np.ndarray:
        """Keep only top ``max_active_rods`` rods active by normalized command norm; zero others."""
        k = self.max_active_rods
        if k <= 0 or k >= 4 or self.control_rod is not None:
            return vec_8d
        cmds = vec_8d.reshape(4, 2).copy()
        tie_eps = np.array([0.0, 1e-7, 2e-7, 3e-7], dtype=np.float64)
        scores = np.hypot(cmds[:, 0], cmds[:, 1]) + tie_eps
        top_idx = np.argsort(scores)[-k:]
        mask = np.zeros(4, dtype=bool)
        mask[top_idx] = True
        cmds[~mask] = 0.0
        return cmds.reshape(8)

    def _set_ctrl(self, home_action: np.ndarray, away_action: np.ndarray) -> np.ndarray:
        home = self._apply_max_active_rods(
            np.clip(self._expand_home_action(home_action), -1.0, 1.0).astype(np.float64)
        )
        slide_target = home[0::2].copy()
        slide_filtered = (
            self.slide_cmd_ema_alpha * slide_target
            + (1.0 - self.slide_cmd_ema_alpha) * self._prev_slide_cmd
        )
        self._prev_slide_cmd = slide_filtered.copy()

        spin_target = home[1::2].copy()
        spin_ema = self.spin_cmd_ema_alpha * spin_target + (1.0 - self.spin_cmd_ema_alpha) * self._prev_spin_cmd
        if self.spin_cmd_max_slew > 0.0:
            spin_filtered = self._prev_spin_cmd + np.clip(
                spin_ema - self._prev_spin_cmd, -self.spin_cmd_max_slew, self.spin_cmd_max_slew
            )
        else:
            spin_filtered = spin_ema
        self._prev_spin_cmd = spin_filtered.copy()
        home_exec = home.copy()
        home_exec[0::2] = slide_filtered
        home_exec[1::2] = spin_filtered

        away_raw = np.clip(np.asarray(away_action, dtype=np.float32), -1.0, 1.0).astype(np.float64)
        if away_raw.shape[0] != ACTION_DIM:
            raise ValueError(f"Expected away action dim {ACTION_DIM}, got {away_raw.shape[0]}")
        away = self._apply_max_active_rods(away_raw)
        s_max = self.v_slide_max * float(self._ctrl_scale[0])
        w_max = self.w_spin_max * float(self._ctrl_scale[1])
        for i, (s_aid, r_aid) in enumerate(self._home_actuators):
            if s_aid >= 0:
                self.data.ctrl[s_aid] = home_exec[2 * i] * s_max
            if r_aid >= 0:
                self.data.ctrl[r_aid] = home_exec[2 * i + 1] * w_max
        for i, (s_aid, r_aid) in enumerate(self._away_actuators):
            if s_aid >= 0:
                self.data.ctrl[s_aid] = away[2 * i] * self.v_slide_max
            if r_aid >= 0:
                self.data.ctrl[r_aid] = away[2 * i + 1] * self.w_spin_max
        return home

    def _scan_contacts(self) -> None:
        step_idx = self._step_count + 1
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if float(contact.dist) > 1e-4:
                continue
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
                self.event_detector.record_contact(team, rod, step_idx)
                if other in self._geom_id_to_home_fig:
                    r_i, f_i = self._geom_id_to_home_fig[other]
                    self.skill_tracker.record_home_figure_contact(r_i, f_i)
                elif team == "away":
                    self.skill_tracker.record_away_contact()
            else:
                if other == self._wall_pos_y_id:
                    self.skill_tracker.record_sidewall_contact(1)
                elif other == self._wall_neg_y_id:
                    self.skill_tracker.record_sidewall_contact(2)
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if name.startswith(WALL_PREFIXES) or name in ("floor",):
                    part = name or "wall"
                    self.constraint_tracker.record_touch(part, "wall", self._step_count)
                    self.event_detector.record_contact("wall", part, step_idx)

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

    def _is_ball_reachable(self, ball_pos: np.ndarray, team: str) -> bool:
        """Return whether ``team`` can geometrically reach ``ball_pos`` with any rod."""
        if float(ball_pos[2]) > 0.055:
            return False
        bx = float(ball_pos[0])
        by = float(ball_pos[1])
        for rod_x, fig_ys, slide_lo, slide_hi in self._team_reach_rods.get(team, ()):
            if abs(bx - rod_x) <= 0.060:
                reach_ys = fig_ys + np.clip(by - fig_ys, slide_lo, slide_hi)
                if float(np.min(np.abs(by - reach_ys))) <= 0.024:
                    return True
        return False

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
        if cfg.mode in ("standard", "deterministic"):
            return np.zeros(2), np.zeros(6), None
        if cfg.mode == "random":
            ball_xy, ball_v = self._sample_random_center()
            return ball_xy, ball_v, None
        if cfg.mode == "rod_targeted":
            return self._sample_rod_targeted(cfg)
        if cfg.mode == "curriculum_interception":
            return self._sample_curriculum(cfg)
        if cfg.mode == "goalie_shots":
            return self._sample_goalie_shot(cfg)
        if cfg.mode in ("drill_dribble", "drill_bank", "drill_pass"):
            return self._sample_skill_drill(cfg.mode)
        raise ValueError(f"Unknown spawn mode {cfg.mode!r}.")

    def _sample_skill_drill(self, mode: str) -> tuple[np.ndarray, np.ndarray, str]:
        """Spawn ball directly at a random figure on the target rod for skill drills."""
        assert self.np_random is not None
        for name, jid in self._joint_ids.items():
            if not name.endswith("_slide"):
                continue
            lo, hi = self.model.jnt_range[jid]
            span = 0.25 * (hi - lo)
            self.data.qpos[self._qpos_adr(name)] = float(self.np_random.uniform(-span, span))

        if mode == "drill_dribble":
            rod = "fwd" if float(self.np_random.random()) < 0.70 else "mid"
        elif mode == "drill_bank":
            rod = "fwd" if float(self.np_random.random()) < 0.65 else "def"
        else:
            rod = "mid"

        rod_x = self._rod_x("home", rod)
        s_name = f"home_{rod}_slide"
        lo, hi = self.model.jnt_range[self._joint_ids[s_name]]
        s0 = float(self.np_random.uniform(0.45 * lo, 0.45 * hi))
        self.data.qpos[self._qpos_adr(s_name)] = s0
        figs = self._figure_ys("home", rod)
        fig_y = float(self.np_random.choice(figs)) + s0
        ball_x = rod_x + float(self.np_random.uniform(0.030, 0.042))
        y_jit = 0.018 if mode == "drill_bank" else 0.012
        ball_y = float(np.clip(fig_y + self.np_random.uniform(-y_jit, y_jit), -0.28, 0.28))
        ball_v = np.zeros(6)
        ball_v[0] = float(self.np_random.uniform(-0.24, 0.04 if mode == "drill_bank" else -0.05))
        ball_v[1] = float(self.np_random.uniform(-0.16, 0.16))
        return np.array([ball_x, ball_y]), ball_v, f"home_{rod}"

    def _sample_random_center(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.np_random is not None
        # Stay between the two 3-rod lines (x = +/-0.09) so the ball does not spawn inside a figure.
        ball_xy = self.np_random.uniform(low=[-0.04, -0.10], high=[0.04, 0.10])
        ball_v = np.zeros(6)
        vx_sign = float(self.np_random.choice(np.array([-1.0, 1.0])))
        ball_v[0] = vx_sign * float(self.np_random.uniform(0.18, 0.38))
        ball_v[1] = float(self.np_random.uniform(-0.35, 0.35))
        for name, jid in self._joint_ids.items():
            if not name.endswith("_slide"):
                continue
            lo, hi = self.model.jnt_range[jid]
            span = 0.3 * (hi - lo)
            self.data.qpos[self._qpos_adr(name)] = float(self.np_random.uniform(-span, span))
        return ball_xy, ball_v

    def _sample_goalie_shot(self, cfg: BallSpawnConfig) -> tuple[np.ndarray, np.ndarray, str]:
        """Spawn ball in front of home_gk firing direct, angled, or side-wall-bank shots at -x."""
        assert self.np_random is not None
        x_lo, x_hi = float(cfg.goalie_shot_x_range[0]), float(cfg.goalie_shot_x_range[1])
        other_xs = [
            float(self.model.body_pos[bid][0])
            for (team, rod), bid in self._rod_body_ids.items()
            if not (team == "home" and rod == "gk")
        ]
        ball_x = self._uniform(x_lo, x_hi)
        if other_xs:
            for _ in range(32):
                cand_x = self._uniform(x_lo, x_hi)
                if all(abs(cand_x - rx) >= 0.045 for rx in other_xs):
                    ball_x = cand_x
                    break

        floor_half = self.model.geom_size[self._floor_id]
        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        y_lim = self._y_limit(cfg.goalie_shot_y_limit)
        goal_half = max(float(self._goal_away_size[1]) - 0.015, 0.05)
        y_target = self._uniform(-goal_half, goal_half)
        x_goal = -float(floor_half[0]) + 0.02

        if float(self.np_random.random()) < cfg.goalie_shot_bank_prob:
            # Method-of-images side-wall bank shot with ~0.80 lateral bounce retention.
            wall_sign = float(self.np_random.choice(np.array([-1.0, 1.0])))
            y_wall = wall_sign * (float(floor_half[1]) - ball_r)
            ball_y = self._uniform(-min(y_lim, 0.24), min(y_lim, 0.24))
            if abs(y_wall - ball_y) < 0.08:
                ball_y = float(np.clip(ball_y - wall_sign * 0.12, -y_lim, y_lim))
            d1 = abs(y_wall - ball_y)
            d2 = abs(y_wall - y_target) / 0.80
            x_bounce = ball_x + (x_goal - ball_x) * (d1 / max(d1 + d2, 1e-6))
            aim = np.array([x_bounce - ball_x, y_wall - ball_y], dtype=np.float64)
        else:
            if float(self.np_random.random()) < 0.5:
                # Direct shot mostly straight along x into the goal mouth.
                ball_y = float(np.clip(y_target + self._uniform(-0.04, 0.04), -y_lim, y_lim))
            else:
                # Angled shot crossing diagonally into the goal mouth.
                ball_y = self._uniform(-y_lim, y_lim)
            aim = np.array([x_goal - ball_x, y_target - ball_y], dtype=np.float64)

        direction = aim / max(float(np.linalg.norm(aim)), 1e-8)
        speed = self._uniform(*cfg.goalie_shot_speed_range)
        ball_v = np.zeros(6)
        ball_v[0] = direction[0] * speed
        ball_v[1] = direction[1] * speed
        target_rod = f"home_{self.control_rod}" if self.control_rod is not None else "home_gk"
        return np.array([ball_x, ball_y]), ball_v, target_rod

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
        figure_y = float(self.np_random.choice(self._figure_ys(team, rod)))
        y_cross = float(np.clip(figure_y + self._uniform(-cfg.cross_y_jitter, cfg.cross_y_jitter), -y_lim, y_lim))
        ball_x = rod_x - direction * offset
        ball_y = float(np.clip(y_cross - vy * (offset / max(abs(vx), 1e-6)), -y_lim, y_lim))
        ball_v = np.zeros(6)
        ball_v[0] = vx
        ball_v[1] = vy
        return np.array([ball_x, ball_y]), ball_v, f"{team}_{rod}"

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

        ball_xy, ball_v, target_rod = self._sample_ball(cfg)

        ball_r = float(self.model.geom_size[self._ball_geom_id][0])
        adr, dadr = self._ball_qadr, self._ball_vadr
        self.data.qpos[adr : adr + 3] = [ball_xy[0], ball_xy[1], ball_r]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dadr : dadr + 6] = ball_v

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._ep_touch_count = 0
        self._dead_ball_steps = 0
        self._ep_dead_reserves = 0
        self._ep_gap_dead_reserves = 0
        self._ep_home_stall_faults = 0
        self._ep_away_stall_faults = 0
        self._ep_home_dead_ball_resets = 0
        self._ep_home_dead_ball_resets = 0
        self._ep_slide_m = 0.0
        self._ep_spin_rad = 0.0
        self._prev_home_vel = np.zeros(ACTION_DIM, dtype=np.float64)
        self._prev_slide_cmd = np.zeros(len(ROD_NAMES), dtype=np.float64)
        self._prev_spin_cmd = np.zeros(len(ROD_NAMES), dtype=np.float64)
        self._ep_own_goal = False
        self._possession_trapped = False
        self._ep_trap_count = 0
        self._ep_home_touch_events = 0
        self._ep_possession_segments = 0
        self._ep_home_possession_steps = 0
        self._ep_delta_a_l2 = []
        self._prev_ball_y = float(self._ball_pos()[1])
        self._prev_last_team = None
        self.constraint_tracker.reset()
        self.event_detector.reset()
        self.skill_tracker.reset()
        track_rod = self.control_rod or "fwd"
        init_ball_x = float(self._ball_pos()[0])
        init_track_err = self._track_error("home", track_rod)
        self.reward_computer.reset(init_ball_x, track_error=init_track_err)
        if self.reward_engine is not None:
            self.reward_engine.reset(init_ball_x, track_error=init_track_err)
        if self._away_policy is not None and hasattr(self._away_policy, "reset"):
            self._away_policy.reset(seed)

        obs0 = self._get_obs_maybe_noisy()
        self._obs_delay_buf = [obs0.copy() for _ in range(4)]
        act_dim = 2 if self.control_rod is not None else ACTION_DIM
        self._act_delay_buf = [np.zeros(act_dim, dtype=np.float32) for _ in range(4)]
        obs = self._pack_latency_obs(self._obs_delay_buf[self._ep_obs_delay].copy())
        anneal_scale = self.reward_engine.shaping_scale if self.reward_engine is not None else 1.0
        info = {
            "env_version": self.env_version,
            "task": self.task,
            "task_mode": self.task_mode,
            "spawn_mode": cfg.mode,
            "target_rod": target_rod,
            "control_rod": self.control_rod,
            "obs_mode": self.obs_mode,
            "obs_spin_encoding": self.obs_spin_encoding,
            "reward_mode": self.reward_mode,
            "model_variant": self.model_variant,
            "agent_team": self.agent_team,
            "anneal_scale": float(anneal_scale),
            "ep_latency_steps": int(self._ep_obs_delay + self._ep_act_delay),
            **self.constraint_tracker.info_snapshot(),
            **self.event_detector.to_info_dict(cumulative=True),
            **self.skill_tracker.to_info_dict(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        obs_full = self._get_obs_full()
        if self._away_policy is not None:
            away = np.asarray(self._away_policy(obs_full), dtype=np.float32)
        else:
            away = np.zeros(ACTION_DIM, dtype=np.float32)

        touches_before = len(self.constraint_tracker.touches)
        raw_action_arr = np.asarray(action, dtype=np.float32)
        self._act_delay_buf = [raw_action_arr.copy(), *self._act_delay_buf[:3]]
        action_arr = self._act_delay_buf[self._ep_act_delay]

        # Role swap only for full-table Task C vs scripted opponent; single-rod Task C stays on home_<rod>.
        if self._swap_roles:
            self._set_ctrl(away, action_arr)
            home_cmd_8d = self._apply_max_active_rods(
                np.clip(self._expand_home_action(away), -1.0, 1.0).astype(np.float64)
            )
            home_action_applied = away
        else:
            home_cmd_8d = self._set_ctrl(action_arr, away)
            home_action_applied = action_arr

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            self._scan_contacts()

        self._step_count += 1
        ball = self._ball_pos()
        ball_vel = self._ball_vel()
        home_goal = self._in_goal(ball, self._goal_home_pos, self._goal_home_size)
        away_goal = self._in_goal(ball, self._goal_away_pos, self._goal_away_size)
        oob = self._oob(ball)

        home_stall_fault = False
        home_dead_ball_stall = False
        if (
            self.dead_ball_reserve_steps > 0
            and self.control_rod is None
            and not home_goal
            and not away_goal
            and not oob
        ):
            speed_xy = float(np.hypot(ball_vel[0], ball_vel[1]))
            home_reach = self._is_ball_reachable(ball, "home")
            away_reach = False if self.model_variant == "single_rod" else self._is_ball_reachable(ball, "away")
            any_reach = home_reach or away_reach
            is_dead = (speed_xy < 0.035) if any_reach else (speed_xy < 0.05)
            reserve_limit = self.dead_ball_reachable_steps if any_reach else self.dead_ball_unreachable_steps
            if is_dead:
                self._dead_ball_steps += 1
            else:
                self._dead_ball_steps = 0
            if reserve_limit > 0 and self._dead_ball_steps >= reserve_limit:
                home_stall_fault = bool(home_reach)
                home_dead_ball_stall = bool(
                    home_reach
                    or self.event_detector._last_team_touch == "home"
                    or float(ball[0]) < 0.0
                )
                if home_dead_ball_stall:
                    self._ep_home_dead_ball_resets += 1
                if home_stall_fault:
                    self._ep_home_stall_faults += 1
                if away_reach:
                    self._ep_away_stall_faults += 1
                if not any_reach:
                    self._ep_gap_dead_reserves += 1
                side = float(self.np_random.choice(np.array([-1.0, 1.0]))) if self.np_random is not None else 1.0
                rx = self._uniform(-0.03, 0.03) if self.np_random is not None else 0.0
                rvx = self._uniform(-0.15, 0.15) if self.np_random is not None else 0.0
                rvy = self._uniform(0.7, 1.0) if self.np_random is not None else 0.85
                ball_r = float(self.model.geom_size[self._ball_geom_id][0])
                self.data.qpos[self._ball_qadr : self._ball_qadr + 3] = [rx, side * 0.26, ball_r]
                self.data.qpos[self._ball_qadr + 3 : self._ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[self._ball_vadr : self._ball_vadr + 6] = [rvx, -side * rvy, 0.0, 0.0, 0.0, 0.0]
                mujoco.mj_forward(self.model, self.data)
                ball = self._ball_pos()
                ball_vel = self._ball_vel()
                self._dead_ball_steps = 0
                self._ep_dead_reserves += 1
                self.skill_tracker.clear_possession_on_reserve()
        else:
            self._dead_ball_steps = 0

        is_timeout = bool(
            self._step_count >= self.max_episode_steps and not home_goal and not away_goal and not oob
        )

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
            controlled_rod_x: float | list[float] = self._rod_x("home", self.control_rod)
        else:
            touched = any(t.team == "home" for t in new_touches)
            track_rod = "fwd"
            controlled_rod_x = [
                self._rod_x("home", r) for r in ROD_NAMES if ("home", r) in self._rod_body_ids
            ]
        if touched:
            self._ep_touch_count += 1
        track_error = self._track_error("home", track_rod)
        ball_vx = float(ball_vel[0])

        prev_drib_total = self.skill_tracker.ep_dribble_adj + self.skill_tracker.ep_dribble_skip
        prev_pass_53 = self.skill_tracker.ep_pass_5_to_3
        prev_catch_53 = self.skill_tracker.ep_pass_5_to_3_catch
        prev_team_code = 1 if self.event_detector._last_team_touch == "home" else (2 if self.event_detector._last_team_touch == "away" else 0)

        events = self.event_detector.step(
            ball,
            ball_vel,
            home_action_applied,
            step=self._step_count,
            home_goal=home_goal,
            away_goal=away_goal,
            oob=oob,
            timeout=is_timeout,
            controlled_rod_x=controlled_rod_x,
        )
        skill_ev = self.skill_tracker.step(
            step_count=self._step_count,
            ball_pos=ball,
            ball_vel=ball_vel,
            last_team_touch=prev_team_code,
            home_goal=home_goal,
        )
        anneal_scale = self.reward_engine.shaping_scale if self.reward_engine is not None else 1.0

        dt_ctrl = float(self.frame_skip) * float(self.model.opt.timestep)
        target_rods = [self.control_rod] if self.control_rod is not None else list(ROD_NAMES)
        rod_slide_delta = 0.0
        rod_spin_delta = 0.0
        for rname in target_rods:
            sn = f"home_{rname}_slide"
            rn = f"home_{rname}_spin"
            if sn in self._joint_ids and rn in self._joint_ids:
                rod_slide_delta += abs(float(self.data.qvel[self._qvel_adr(sn)])) * dt_ctrl
                rod_spin_delta += abs(float(self.data.qvel[self._qvel_adr(rn)])) * dt_ctrl
        self._ep_slide_m += rod_slide_delta
        self._ep_spin_rad += rod_spin_delta

        info: dict[str, Any] = {
            "env_version": self.env_version,
            "step": self._step_count,
            # Episode-end values for SB3 Monitor info_keywords (final step wins).
            "home_goal": float(home_goal),
            "away_goal": float(away_goal),
            "oob": float(oob),
            "oob_fault_team": events.oob_fault_team,
            "oob_home_fault": float(oob and events.oob_fault_team == "home"),
            "oob_away_fault": float(oob and events.oob_fault_team == "away"),
            # Per-step contact flag for shaping / diagnose; cumulative for Monitor.
            "touched": float(self._ep_touch_count > 0),
            "touch_count": float(self._ep_touch_count),
            "dead_ball_reserves": float(self._ep_dead_reserves),
            "dead_ball_reserves_gap": float(self._ep_gap_dead_reserves),
            "dead_ball_reserves_home": float(self._ep_home_stall_faults),
            "dead_ball_reserves_away": float(self._ep_away_stall_faults),
            "home_reachable_stall_fault": float(home_stall_fault),
            "home_stall_faults": float(self._ep_home_stall_faults),
            "ep_slide_m": float(self._ep_slide_m),
            "ep_spin_rad": float(self._ep_spin_rad),
            "anneal_scale": float(anneal_scale),
            "control_rod": self.control_rod,
            "obs_mode": self.obs_mode,
            "obs_spin_encoding": self.obs_spin_encoding,
            "reward_mode": self.reward_mode,
            "model_variant": self.model_variant,
            "agent_team": self.agent_team,
            "track_error": track_error,
            "ball_vx": ball_vx,
            "step_touched": touched,
            "step_events": events.to_info_dict(),
            **constraint_eval,
            **self.constraint_tracker.info_snapshot(),
            **self.event_detector.to_info_dict(cumulative=True),
            **self.skill_tracker.to_info_dict(),
        }
        if self.reward_engine is not None:
            delta_a = home_cmd_8d - self._prev_home_vel
            delta_a_sq = float(np.sum(delta_a * delta_a))
            delta_a_l2 = float(np.sqrt(delta_a_sq))
            self._ep_delta_a_l2.append(delta_a_l2)

            spin_cmd = home_cmd_8d[1::2]
            prev_spin = self._prev_home_vel[1::2]
            zc_mask = (spin_cmd * prev_spin < 0.0) & (np.abs(spin_cmd) > 0.05) & (np.abs(prev_spin) > 0.05)
            spin_zero_crossings = float(np.sum(zc_mask))

            ball_speed = float(np.linalg.norm(ball_vel[:3]))
            ball_vy = float(ball_vel[1])
            home_touch_rods = [t.rod for t in new_touches if t.team == "home"]
            away_touched = any(t.team == "away" for t in new_touches)

            idle_rod_cmd_sq = 0.0
            for idx, rname in enumerate(target_rods):
                r_idx = ROD_NAMES.index(rname)
                rx = self._rod_x("home", rname)
                if abs(float(ball[0]) - rx) > self.no_contact_spin_dist and (rname not in home_touch_rods):
                    idle_rod_cmd_sq += float(home_cmd_8d[2 * r_idx] ** 2 + home_cmd_8d[2 * r_idx + 1] ** 2)

            if away_touched and not touched:
                self._possession_trapped = False
            if home_stall_fault or (self._ep_dead_reserves > 0 and self._dead_ball_steps == 0 and self.skill_tracker.last_fig_rod < 0):
                self._possession_trapped = False

            soft_trap_score = 0.0
            if touched:
                self._ep_home_touch_events += 1
                if ball_speed < self.trap_max_speed:
                    self._ep_trap_count += 1
                    if not self._possession_trapped:
                        touch_rod = home_touch_rods[0] if home_touch_rods else (self.control_rod or "fwd")
                        sn = f"home_{touch_rod}_slide"
                        rn = f"home_{touch_rod}_spin"
                        v_slide = float(self.data.qvel[self._qvel_adr(sn)]) if sn in self._joint_ids else 0.0
                        v_spin = float(self.data.qvel[self._qvel_adr(rn)]) if rn in self._joint_ids else 0.0
                        v_foot_x = v_spin * (-0.060375)
                        v_foot_y = v_slide
                        rel_speed = float(np.hypot(ball_vx - v_foot_x, ball_vy - v_foot_y))
                        v_ball_term = float(np.clip(1.0 - ball_speed / max(self.trap_max_speed, 1e-6), 0.0, 1.0))
                        rel_term = float(np.clip(1.0 - rel_speed / max(self.trap_max_rel_speed, 1e-6), 0.0, 1.0))
                        soft_trap_score = 0.5 * (v_ball_term + rel_term)
                        self._possession_trapped = True

            last_team = self.event_detector._last_team_touch
            last_rod = self.event_detector._last_home_rod
            if last_team == "home":
                self._ep_home_possession_steps += 1
                if self._prev_last_team != "home":
                    self._ep_possession_segments += 1
            self._prev_last_team = last_team

            carry_disp = 0.0
            if last_team == "home" and last_rod is not None and ("home", last_rod) in self._rod_body_ids:
                rx = self._rod_x("home", last_rod)
                if abs(float(ball[0]) - rx) <= 0.065:
                    sn = f"home_{last_rod}_slide"
                    v_slide = float(self.data.qvel[self._qvel_adr(sn)]) if sn in self._joint_ids else 0.0
                    if abs(v_slide) > 0.05 and (ball_vy * v_slide) > 0.0:
                        align = float(np.clip(1.0 - abs(ball_vy - v_slide) / max(abs(v_slide), 0.25), 0.0, 1.0))
                        carry_disp = align * abs(float(ball[1]) - self._prev_ball_y)

            self._prev_home_vel = home_cmd_8d.copy()
            self._prev_ball_y = float(ball[1])

            reward, reward_components = self.reward_engine.compute(
                events,
                ball_x=float(ball[0]),
                track_error=track_error,
                ball_vx=ball_vx,
                goal_valid=goal_valid if home_goal else True,
                rod_slide_delta=rod_slide_delta,
                rod_spin_delta=rod_spin_delta,
                soft_trap_score=soft_trap_score,
                carry_disp=carry_disp,
                delta_a_sq=delta_a_sq,
                spin_zero_crossings=spin_zero_crossings,
                idle_rod_cmd_sq=idle_rod_cmd_sq,
            )
            if events.own_goal:
                self._ep_own_goal = True
            reward_components["own_goal_rate"] = 1.0 if self._ep_own_goal else 0.0
            reward_components["home_dead_ball_resets"] = float(self._ep_home_dead_ball_resets)
            if home_dead_ball_stall and self.dead_ball_stall_penalty != 0.0:
                db_stall_pen = -abs(self.dead_ball_stall_penalty)
                reward += db_stall_pen
                reward_components["dead_ball_stall_penalty"] = db_stall_pen
            else:
                reward_components["dead_ball_stall_penalty"] = 0.0
            reward_components["trap_rate"] = float(self._ep_trap_count) / float(max(1, self._ep_home_touch_events))
            reward_components["mean_possession_duration"] = (
                float(self._ep_home_possession_steps) * dt_ctrl / float(max(1, self._ep_possession_segments))
            )
            reward_components["p99_delta_a"] = (
                float(np.percentile(self._ep_delta_a_l2, 99.0)) if self._ep_delta_a_l2 else 0.0
            )
            if oob and events.oob_fault_team == "home" and self.oob_extra_penalty > 0.0:
                reward -= abs(self.oob_extra_penalty)
            # Apply skill drill or goal-gated skilled gameplay reward adjustments
            if self.task_mode == "game_skilled":
                if home_goal:
                    drib_bonus = 0.50 if skill_ev.goal_with_skip_dribble else (0.35 if skill_ev.goal_with_adj_dribble else 0.0)
                    pb_bonus = 0.40 if (skill_ev.goal_with_pass_53 or skill_ev.goal_with_bank) else 0.0
                    reward += drib_bonus + pb_bonus
                    reward_components["skill_goal_bonus"] = drib_bonus + pb_bonus
            elif self.task_mode == "drill_dribble":
                base_term = (1.5 if home_goal else 0.0) + (-1.0 if away_goal else 0.0)
                if oob and events.oob_fault_team == "home":
                    base_term -= 1.35
                elif oob and events.oob_fault_team == "away":
                    base_term += 1.0
                if is_timeout:
                    base_term -= 0.35
                step_drib = skill_ev.dribble_adj or skill_ev.dribble_skip
                r_drib = 0.25 if (step_drib and prev_drib_total == 0) else (0.35 if (step_drib and prev_drib_total == 1) else 0.0)
                if skill_ev.dribble_skip and prev_drib_total < 2:
                    r_drib += 0.15
                reward = float(base_term + r_drib - self.move_slide_penalty * rod_slide_delta - self.move_spin_penalty * rod_spin_delta)
            elif self.task_mode == "drill_bank":
                wb = skill_ev.wall_contacts_after_home_touch
                r_goal_b = (2.0 if wb >= 2 else (1.5 if wb == 1 else 0.0)) if home_goal else 0.0
                base_term = r_goal_b + (-1.0 if away_goal else 0.0)
                if oob and events.oob_fault_team == "home":
                    base_term -= 1.35
                if is_timeout:
                    base_term -= 0.30
                r_shape = 0.0
                if skill_ev.sidewall_bounce and ball_vx > 0.45 and self.skill_tracker.ep_first_forward_bank_shaping == 0:
                    self.skill_tracker.ep_first_forward_bank_shaping = 1
                    r_shape = 0.10 * float(anneal_scale)
                reward = float(base_term + r_shape - self.move_slide_penalty * rod_slide_delta - self.move_spin_penalty * rod_spin_delta)
            elif self.task_mode == "drill_pass":
                r_p53 = 0.60 if (skill_ev.pass_5_to_3 and prev_pass_53 == 0) else 0.0
                r_c53 = (
                    0.75 + 0.25 * max(0.0, 1.0 - skill_ev.catch_speed_mps / 0.35)
                    if (skill_ev.pass_5_to_3_catch and prev_catch_53 == 0)
                    else 0.0
                )
                r_goal_p = (1.50 if self.skill_tracker.ep_pass_5_to_3 > 0 else 0.20) if home_goal else 0.0
                base_term = r_goal_p + (-1.0 if away_goal else 0.0)
                if oob and events.oob_fault_team == "home":
                    base_term -= 1.35
                if is_timeout:
                    base_term -= 0.30
                reward = float(base_term + r_p53 + r_c53 - self.move_slide_penalty * rod_slide_delta - self.move_spin_penalty * rod_spin_delta)

            info["reward_components"] = reward_components
            if home_goal:
                info["valid_home_goal"] = bool(goal_valid)
                if not goal_valid:
                    info["invalid_home_goal"] = True
        else:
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

        terminated = bool(home_goal or away_goal or oob)
        truncated = bool(self._step_count >= self.max_episode_steps and not terminated)
        new_obs = self._get_obs_maybe_noisy()
        self._obs_delay_buf = [new_obs, *self._obs_delay_buf[:3]]
        obs = self._pack_latency_obs(self._obs_delay_buf[self._ep_obs_delay].copy())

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
                from mujoco import viewer as mj_viewer

                self._viewer = mj_viewer.launch_passive(self.model, self.data)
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
