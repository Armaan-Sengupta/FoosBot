"""Pure-JAX MuJoCo MJX Foosball environment with v2 parity."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from sim.actions.wrappers import PAIR_MASKS_4, PAIR_MASKS_8
from sim.envs.env import (
    AWAY_PLAYER_GEOMS,
    HOME_PLAYER_FIG_GEOMS,
    HOME_PLAYER_GEOMS,
    MODEL_VARIANTS,
    ROD_NAMES,
    WALL_PREFIXES,
)
from sim.events.skills import (
    DEBOUNCE_MIN_DIST_M,
    DEBOUNCE_MIN_STEPS,
    PASS_CATCH_MAX_SPEED,
    PASS_CATCH_WINDOW_STEPS,
    SIDEWALL_DEBOUNCE_STEPS,
    SKILL_ROLLING_WINDOW_STEPS,
    TASK_MODES,
)

PAIR_MASKS_4_JAX = jnp.asarray(PAIR_MASKS_4, dtype=jnp.float32)
PAIR_MASKS_8_JAX = jnp.asarray(PAIR_MASKS_8, dtype=jnp.float32)

DEFAULT_SLIDE_LIMITS_ARR = np.array(
    [
        [-0.11, 0.11],
        [-0.185, 0.185],
        [-0.08, 0.08],
        [-0.12, 0.12],
    ],
    dtype=np.float32,
)
DEFAULT_ROD_XS_ARR = np.array([-0.525, -0.375, -0.075, 0.225], dtype=np.float32)
DEFAULT_FIGURE_YS_PAD = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.13, 0.13, 0.13, 0.13, 0.13],
        [-0.24, -0.12, 0.0, 0.12, 0.24],
        [-0.20, 0.0, 0.20, 0.20, 0.20],
    ],
    dtype=np.float32,
)
DEFAULT_FIGURE_COUNTS = np.array([1, 2, 5, 3], dtype=np.int32)
# Masks of valid figure entries in DEFAULT_FIGURE_YS_PAD
DEFAULT_FIGURE_VALID = np.array(
    [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [True, True, True, True, True],
        [True, True, True, False, False],
    ],
    dtype=bool,
)


@dataclass(frozen=True)
class MJXEnvConfig:
    """Configuration for GPU MuJoCo MJX Foosball environment."""

    model_variant: str = "v2"  # "v2" | "single_rod"
    control_rod: str | None = None  # None | "gk" | "def" | "mid" | "fwd"
    obs_mode: str | None = None  # None -> "reduced" if control_rod else "full"
    task: str = "B"  # "A" | "B" | "C"
    task_mode: str = "game_baseline"  # "game_baseline" | "game_skilled" | "drill_dribble" | "drill_bank" | "drill_pass"
    action_mode: str = "vel"  # "vel" | "vel_pair" | "pos_pd" | "hybrid"
    reset_mode: str = "random"  # "random" | "rod_targeted" | "goalie_shots" | "drill_dribble" | "drill_bank" | "drill_pass"
    frame_skip: int = 20
    max_episode_steps: int = 3000
    dead_ball_reserve_steps: int = 150
    dead_ball_unreachable_steps: int = 50
    dead_ball_reachable_steps: int = 200
    v_slide_max: float = 1.5
    w_spin_max: float = 40.0
    max_active_rods: int = 2
    pair_switch_cooldown_steps: int = 10
    pair_switch_penalty: float = 0.002
    inactive_rod_settle_max_cmd: float = 0.0
    domain_rand: bool = False
    latency_obs: bool = False
    opp_obs_mask: str = "none"  # none | pos | all: hide opponent rods from the home policy obs
    fixed_latency_steps: int = 0
    latency_min_steps: int = 1
    latency_max_steps: int = 3
    tactical_spawn_prob: float = 0.0
    tactical_finish_bonus: float = 0.0
    debounce_steps: int = DEBOUNCE_MIN_STEPS
    debounce_dist_m: float = DEBOUNCE_MIN_DIST_M
    skill_rolling_window_steps: int = SKILL_ROLLING_WINDOW_STEPS

    # MJX solver tuning (kept close to CPU implicitfast/pyramidal)
    mjx_iterations: int = 4
    mjx_ls_iterations: int = 4

    # PD / Hybrid wrapper parameters matching sim/actions/wrappers.py
    kp_slide: float = 10.0
    kd_slide: float = 0.1
    kp_spin: float = 30.0
    kd_spin: float = 0.1
    kick_threshold: float = 0.3
    tilt_threshold: float = -0.3
    cock_angle: float = -0.75
    max_cock_steps: int = 5

    # Reward parameters matching AnnealedRewardConfig
    goal_home: float = 1.0
    goal_away: float = -1.0
    ball_progress: float = 0.02
    ball_track: float = 0.08
    touch: float = 0.02
    touch_forward: float = 0.05
    shot_on_target: float = 0.08
    save_block: float = 0.15
    pass_completed: float = 0.05
    soft_trap_reward: float = 0.0
    trap_max_speed: float = 0.35
    trap_max_rel_speed: float = 0.50
    carry_reward: float = 0.0
    alive: float = -0.0001
    oob_fault_loss: bool = True
    oob_penalty: float = 0.25
    timeout_penalty: float = 0.50
    stall_penalty: float = 0.005
    reachable_stall_fault_penalty: float = 0.0
    dead_ball_stall_penalty: float = 0.0
    stall_penalty_reachable_only: bool = True
    spin_spam_penalty: float = 0.002
    own_goal_penalty: float = 0.30
    oob_extra_penalty: float = 0.0
    airborne_penalty: float = 0.0
    move_slide_penalty: float = 0.0
    move_spin_penalty: float = 0.0
    no_contact_spin_penalty: float = 0.0
    no_contact_spin_dist: float = 0.12
    action_rate_penalty: float = 0.0
    spin_zero_cross_penalty: float = 0.0
    idle_rod_penalty: float = 0.0
    slide_cmd_ema_alpha: float = 1.0
    spin_cmd_ema_alpha: float = 0.45
    spin_cmd_max_slew: float = 0.35
    upright_rod_penalty: float = 0.0
    upright_rod_angle_deg: float = 65.0
    upright_rod_anneal_end: float = 0.50
    min_shaping_scale: float = 0.05

    # EventDetector thresholds matching sim/events/detector.py
    stall_speed_threshold: float = 0.03
    stall_threshold_steps: int = 50
    spin_spam_threshold: float = 0.75
    spin_spam_steps: int = 15
    spin_spam_ball_dist: float = 0.15
    cooldown_steps: int = 5
    shot_target_y: float = 0.12
    shot_min_vx: float = 0.6
    save_target_y: float = 0.14
    save_max_prev_vx: float = -0.4
    save_min_post_vx: float = -0.1

    # Domain randomization amplitudes when domain_rand=True (gentle hardware DR)
    obs_noise_ball_pos: float = 0.0015
    obs_noise_ball_vel: float = 0.025
    obs_noise_rod_slide: float = 0.001
    obs_noise_rod_vel: float = 0.025
    ctrl_scale_jitter: float = 0.06


class MJXEnvState(NamedTuple):
    """Immutable JAX PyTree state for MJXFoosballEnv."""

    data: mjx.Data
    rng: jax.Array
    step_count: jax.Array
    ep_return: jax.Array
    ep_touch_count: jax.Array
    last_team_touch: jax.Array  # 0=none, 1=home, 2=away
    last_home_rod: jax.Array  # -1 or 0..3
    last_uncooled_rod_step: jax.Array  # shape (4,)
    prev_ball_pos: jax.Array  # shape (3,)
    prev_ball_vel: jax.Array  # shape (3,)
    prev_ball_x: jax.Array
    prev_track_error: jax.Array
    stall_steps: jax.Array
    spin_spam_steps: jax.Array
    prev_stalled: jax.Array
    prev_spin_spam: jax.Array
    ep_save_block: jax.Array
    ep_shot_on_target: jax.Array
    ep_pass_completed: jax.Array
    ep_own_goal: jax.Array
    ep_spin_spam: jax.Array
    home_strike_phase: jax.Array  # shape (4,) 0=idle, 1=cocking, 2=whipping
    home_cock_steps: jax.Array  # shape (4,)
    away_strike_phase: jax.Array  # shape (4,)
    away_cock_steps: jax.Array  # shape (4,)
    ctrl_scale: jax.Array  # shape (2,) slide_scale, spin_scale
    dead_ball_steps: jax.Array
    ep_slide_m: jax.Array
    ep_spin_rad: jax.Array
    active_pair: jax.Array
    pair_cooldown: jax.Array
    ep_pair_switches: jax.Array
    away_active_pair: jax.Array
    away_pair_cooldown: jax.Array
    ep_dead_reserves: jax.Array
    ep_dead_reserves_gap: jax.Array
    ep_dead_reserves_home: jax.Array
    ep_dead_reserves_away: jax.Array
    ep_home_dead_ball_resets: jax.Array
    # Latency buffers & delays (1-3 control steps = 10-30 ms)
    obs_delay_buf: jax.Array  # shape (4, obs_dim)
    act_delay_buf: jax.Array  # shape (4, action_dim)
    obs_delay_steps: jax.Array
    act_delay_steps: jax.Array
    # Debounced per-figure skill tracking & 2.5s rolling skill buffer
    last_fig_rod: jax.Array
    last_fig_idx: jax.Array
    last_fig_step: jax.Array
    last_fig_ball_xy: jax.Array  # shape (2,)
    last_sidewall_id: jax.Array
    last_sidewall_step: jax.Array
    wall_contacts_after_home_touch: jax.Array
    pending_pass_catch: jax.Array
    pass_53_step: jax.Array
    last_adj_dribble_step: jax.Array
    last_skip_dribble_step: jax.Array
    last_pass_53_step: jax.Array
    last_bank_step: jax.Array
    ep_dribble_adj: jax.Array
    ep_dribble_skip: jax.Array
    ep_dribble_3bar_12: jax.Array
    ep_dribble_3bar_23: jax.Array
    ep_dribble_3bar_13: jax.Array
    ep_dribble_5bar: jax.Array
    ep_pass_5_to_3: jax.Array
    ep_pass_5_to_3_catch: jax.Array
    ep_sidewall_bounces: jax.Array
    ep_max_shot_wall_bounces: jax.Array
    ep_bank_shaped: jax.Array
    ep_goal_adj_dribble: jax.Array
    ep_goal_skip_dribble: jax.Array
    ep_goal_pass_53: jax.Array
    ep_goal_bank: jax.Array
    ep_goal_multi_bank: jax.Array
    ep_skill_assisted_goal: jax.Array
    ep_home_possession_steps: jax.Array
    prev_home_vel: jax.Array  # shape (8,)
    prev_slide_cmd: jax.Array  # shape (4,)
    prev_spin_cmd: jax.Array  # shape (4,)
    possession_trapped: jax.Array  # bool
    ep_trap_count: jax.Array  # int32
    ep_home_touch_events: jax.Array  # int32
    ep_possession_segments: jax.Array  # int32
    prev_ball_y: jax.Array  # float32
    carry_3bar_dist: jax.Array  # float32
    last_3bar_carry_step: jax.Array  # int32
    last_pass_53_catch_step: jax.Array  # int32


def _cap_top_k_rods_jax(vec_8d: jax.Array, max_active: int) -> jax.Array:
    """Keep top ``max_active`` rods by normalized command norm and zero the remaining rods."""
    if max_active <= 0 or max_active >= 4:
        return vec_8d
    cmds = vec_8d.reshape(4, 2)
    tie_eps = jnp.array([0.0, 1e-7, 2e-7, 3e-7], dtype=jnp.float32)
    scores = jnp.hypot(cmds[:, 0], cmds[:, 1]) + tie_eps
    kth = jnp.sort(scores)[4 - max_active]
    active_mask = scores >= kth
    return jnp.where(active_mask[:, None], cmds, 0.0).reshape(8)


def wrap_pi_jax(x: jax.Array) -> jax.Array:
    return (x + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def mirror_obs_for_away(obs_50d: jax.Array) -> jax.Array:
    """Mirror 50-D full v2 obs from world frame to away team's canonical home frame.

    Supports both shape (50,) and batched (..., 50).
    """
    ball = obs_50d[..., :6]
    home_rods = obs_50d[..., 6:26].reshape(obs_50d.shape[:-1] + (4, 5))
    away_rods = obs_50d[..., 26:46].reshape(obs_50d.shape[:-1] + (4, 5))
    goals = obs_50d[..., 46:50]

    # Mirror ball x and vx (y and z unchanged)
    ball_m = ball.at[..., 0].set(-ball[..., 0]).at[..., 3].set(-ball[..., 3])

    # Swap home<->away rod blocks and negate sin(spin) [idx 1] and spin_v [idx 4]
    rod_flip = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=obs_50d.dtype)
    new_home = (away_rods * rod_flip).reshape(obs_50d.shape[:-1] + (20,))
    new_away = (home_rods * rod_flip).reshape(obs_50d.shape[:-1] + (20,))

    # Swap goal_home_xy <-> goal_away_xy and negate dx
    new_goals = jnp.stack(
        [-goals[..., 2], goals[..., 3], -goals[..., 0], goals[..., 1]],
        axis=-1,
    )
    return jnp.concatenate([ball_m, new_home, new_away, new_goals], axis=-1)


def mirror_action_from_away(vel_action_8d: jax.Array) -> jax.Array:
    """Convert canonical home-frame 8-D velocity commands back to world away-team frame."""
    flip = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=vel_action_8d.dtype)
    return jnp.clip(vel_action_8d * flip, -1.0, 1.0)


def apply_action_mode_to_vel(
    action: jax.Array,
    rod_states: jax.Array,  # shape (..., n_rods, 4): (slide, wrapped_spin, slide_v, spin_v)
    slide_limits: jax.Array,  # shape (n_rods, 2)
    v_slide_max: float,
    w_spin_max: float,
    action_mode: str,
    strike_phase: jax.Array,  # shape (..., n_rods) int32
    cock_steps: jax.Array,  # shape (..., n_rods) int32
    *,
    kp_slide: float = 10.0,
    kd_slide: float = 0.1,
    kp_spin: float = 30.0,
    kd_spin: float = 0.1,
    kick_threshold: float = 0.3,
    tilt_threshold: float = -0.3,
    cock_angle: float = -0.75,
    max_cock_steps: int = 5,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Convert policy actions (vel|pos_pd|hybrid) into normalized [-1, 1] velocity commands."""
    mode = str(action_mode).strip().lower()
    batch_shape = rod_states.shape[:-2]
    n_rods = rod_states.shape[-2]
    cmds = jnp.clip(action.reshape(batch_shape + (n_rods, 2)), -1.0, 1.0)

    if mode in ("vel", "vel_pair"):
        return cmds.reshape(batch_shape + (n_rods * 2,)), strike_phase, cock_steps

    slide = rod_states[..., 0]
    angle = rod_states[..., 1]
    slide_v = rod_states[..., 2]
    spin_v = rod_states[..., 3]

    lo = slide_limits[..., 0]
    hi = slide_limits[..., 1]
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    target_slide = mid + cmds[..., 0] * half
    v_des = kp_slide * (target_slide - slide) - kd_slide * slide_v
    slide_vel_cmd = jnp.clip(v_des / max(v_slide_max, 1e-6), -1.0, 1.0)

    if mode == "pos_pd":
        target_angle = cmds[..., 1] * jnp.pi
        err = wrap_pi_jax(target_angle - angle)
        w_des = kp_spin * err - kd_spin * spin_v
        spin_vel_cmd = jnp.clip(w_des / max(w_spin_max, 1e-6), -1.0, 1.0)
        out = jnp.stack([slide_vel_cmd, spin_vel_cmd], axis=-1)
        return out.reshape(batch_shape + (n_rods * 2,)), strike_phase, cock_steps

    if mode == "hybrid":
        spin_in = cmds[..., 1]
        is_kick = spin_in > kick_threshold
        is_tilt = spin_in < tilt_threshold

        # Kick state machine (dir = +1.0 in canonical frame)
        strength = jnp.clip((spin_in - kick_threshold) / max(1.0 - kick_threshold, 1e-6), 0.1, 1.0)
        phase_was_idle = strike_phase == 0
        need_cock = angle > (0.6 * cock_angle)
        phase_kick_init = jnp.where(
            phase_was_idle,
            jnp.where(need_cock, 1, 2),
            strike_phase,
        )
        steps_kick_init = jnp.where(phase_was_idle & need_cock, 0, cock_steps)

        is_cocking = phase_kick_init == 1
        steps_next = jnp.where(is_cocking, steps_kick_init + 1, steps_kick_init)
        reached_cock = angle <= (cock_angle * 0.75)
        done_cocking = is_cocking & (reached_cock | (steps_next >= max_cock_steps))
        phase_after_cock = jnp.where(done_cocking, 2, phase_kick_init)

        cock_err = wrap_pi_jax(cock_angle - angle)
        cock_cmd = jnp.clip((kp_spin * cock_err - kd_spin * spin_v) / max(w_spin_max, 1e-6), -1.0, 1.0)

        finished_whip = (phase_after_cock == 2) & (angle >= 0.85)
        phase_kick_final = jnp.where(finished_whip, 0, phase_after_cock)
        kick_spin_cmd = jnp.where(phase_after_cock == 1, cock_cmd, strength)

        # Tilt or ready hold
        tilt_target = jnp.where(angle >= 0.0, 0.5 * jnp.pi, -0.5 * jnp.pi)
        hold_target = jnp.where(is_tilt, tilt_target, 0.0)
        hold_err = wrap_pi_jax(hold_target - angle)
        hold_cmd = jnp.clip((kp_spin * hold_err - kd_spin * spin_v) / max(w_spin_max, 1e-6), -1.0, 1.0)

        spin_vel_cmd = jnp.where(is_kick, kick_spin_cmd, hold_cmd)
        new_phase = jnp.where(is_kick, phase_kick_final, 0)
        new_steps = jnp.where(is_kick, steps_next, 0)
        out = jnp.stack([slide_vel_cmd, spin_vel_cmd], axis=-1)
        return out.reshape(batch_shape + (n_rods * 2,)), new_phase, new_steps

    raise ValueError(f"Unsupported MJX action_mode {action_mode!r}; expected vel|vel_pair|pos_pd|hybrid.")


class MJXFoosballEnv:
    """Vectorizable pure-JAX MuJoCo MJX foosball environment."""

    def __init__(self, config: MJXEnvConfig | None = None) -> None:
        self.cfg = config or MJXEnvConfig()
        var = str(self.cfg.model_variant).strip().lower()
        if var not in ("v2", "single_rod"):
            raise ValueError(f"MJX supports 'v2' or 'single_rod' XML (primitive geometry), got {var!r}")
        if self.cfg.control_rod is not None:
            rod = str(self.cfg.control_rod).strip().lower()
            if rod not in ROD_NAMES:
                raise ValueError(f"control_rod must be one of {ROD_NAMES}, got {self.cfg.control_rod!r}")
            self.control_rod: str | None = rod
            self.control_rod_idx = ROD_NAMES.index(rod)
        else:
            self.control_rod = None
            self.control_rod_idx = -1

        if var == "single_rod" and self.control_rod not in (None, "gk"):
            raise ValueError(f"model_variant='single_rod' only supports control_rod='gk', got {self.control_rod!r}")

        obs_mode = self.cfg.obs_mode
        if obs_mode is None:
            obs_mode = "reduced" if self.control_rod is not None else "full"
        if obs_mode not in ("full", "reduced"):
            raise ValueError(f"obs_mode must be 'full' or 'reduced', got {obs_mode!r}")
        if obs_mode == "reduced" and self.control_rod is None:
            raise ValueError("obs_mode='reduced' requires control_rod to be set")
        self.obs_mode = obs_mode

        self.task = str(self.cfg.task).strip().upper()
        self.task_mode = str(self.cfg.task_mode).strip().lower()
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"task_mode must be one of {TASK_MODES}, got {self.cfg.task_mode!r}")
        self.action_mode = str(self.cfg.action_mode).strip().lower()
        self.reset_mode = str(self.cfg.reset_mode).strip().lower()
        if self.action_mode == "vel_pair":
            if self.control_rod is not None or self.obs_mode != "full":
                raise ValueError("action_mode='vel_pair' requires full-table 4-rod control and obs_mode='full'.")
            self.base_obs_dim = 55
            self.action_dim = 9
            self.latency_obs = False
            self.obs_dim = self.base_obs_dim
        else:
            self.base_obs_dim = 15 if self.obs_mode == "reduced" else 50
            self.action_dim = 2 if self.control_rod is not None else 8
            self.latency_obs = bool(self.cfg.latency_obs) and (self.obs_mode == "full")
            self.obs_dim = self.base_obs_dim + (4 * self.action_dim + 4 + 4 + 6) if self.latency_obs else self.base_obs_dim

        self.opp_obs_mask = str(self.cfg.opp_obs_mask).strip().lower()
        if self.opp_obs_mask not in ("none", "pos", "all"):
            raise ValueError(f"opp_obs_mask must be one of none|pos|all, got {self.cfg.opp_obs_mask!r}")

        self.model_path: Path = MODEL_VARIANTS[var]
        mj_model = mujoco.MjModel.from_xml_path(str(self.model_path))

        # Tune MJX solver iterations and prune non-ball collision pairs via bitmasking.
        mj_model.opt.iterations = int(self.cfg.mjx_iterations)
        mj_model.opt.ls_iterations = int(self.cfg.mjx_ls_iterations)
        # MJX implicitfast does not support global fluid viscosity; replace with equivalent Stokes damping on ball DOFs.
        visc = float(mj_model.opt.viscosity)
        if visc > 0.0:
            mj_model.opt.viscosity = 0.0
            ball_jnt_tmp = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free"))
            ball_vadr_tmp = int(mj_model.jnt_dofadr[ball_jnt_tmp])
            ball_geom_tmp = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
            ball_r_tmp = float(mj_model.geom_size[ball_geom_tmp][0])
            mj_model.dof_damping[ball_vadr_tmp : ball_vadr_tmp + 3] += 6.0 * np.pi * visc * ball_r_tmp
            mj_model.dof_damping[ball_vadr_tmp + 3 : ball_vadr_tmp + 6] += 8.0 * np.pi * visc * (ball_r_tmp ** 3)

        ball_geom_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
        for gid in range(mj_model.ngeom):
            if gid == ball_geom_id:
                mj_model.geom_contype[gid] = 1
                mj_model.geom_conaffinity[gid] = 2
            elif mj_model.geom_contype[gid] != 0 or mj_model.geom_conaffinity[gid] != 0:
                mj_model.geom_contype[gid] = 2
                mj_model.geom_conaffinity[gid] = 1

        self.mj_model = mj_model
        self.mjx_model = mjx.put_model(mj_model)
        self._init_data = mjx.make_data(self.mjx_model)

        # Static index extraction
        self._ball_body_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "ball"))
        self._ball_geom_id = ball_geom_id
        ball_jnt = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free"))
        self._ball_qadr = int(mj_model.jnt_qposadr[ball_jnt])
        self._ball_vadr = int(mj_model.jnt_dofadr[ball_jnt])
        self._ball_r = float(mj_model.geom_size[ball_geom_id][0])

        goal_home_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "goal_home"))
        goal_away_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "goal_away"))
        self._goal_home_pos = jnp.asarray(mj_model.site_pos[goal_home_id], dtype=jnp.float32)
        self._goal_home_size = jnp.asarray(mj_model.site_size[goal_home_id], dtype=jnp.float32)
        self._goal_away_pos = jnp.asarray(mj_model.site_pos[goal_away_id], dtype=jnp.float32)
        self._goal_away_size = jnp.asarray(mj_model.site_size[goal_away_id], dtype=jnp.float32)

        floor_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self._floor_half = np.array(mj_model.geom_size[floor_id], dtype=np.float32)

        # Rod joint/actuator mappings (padded for single_rod using valid masks)
        home_sq, home_rq, home_sv, home_rv = [], [], [], []
        home_sact, home_ract = [], []
        home_valid = []
        away_sq, away_rq, away_sv, away_rv = [], [], [], []
        away_sact, away_ract = [], []
        away_valid = []
        home_slide_lims = []
        home_rod_xs = []
        away_rod_xs = []

        for idx, rod in enumerate(ROD_NAMES):
            # Home
            sj = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"home_{rod}_slide")
            rj = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"home_{rod}_spin")
            sa = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{rod}_slide_act")
            ra = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{rod}_spin_act")
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"home_{rod}_rod")
            if sj >= 0 and rj >= 0:
                home_sq.append(int(mj_model.jnt_qposadr[sj]))
                home_rq.append(int(mj_model.jnt_qposadr[rj]))
                home_sv.append(int(mj_model.jnt_dofadr[sj]))
                home_rv.append(int(mj_model.jnt_dofadr[rj]))
                home_sact.append(int(sa))
                home_ract.append(int(ra))
                home_valid.append(True)
                home_slide_lims.append(list(mj_model.jnt_range[sj]))
                home_rod_xs.append(float(mj_model.body_pos[bid][0]))
            else:
                home_sq.append(0)
                home_rq.append(0)
                home_sv.append(0)
                home_rv.append(0)
                home_sact.append(0)
                home_ract.append(0)
                home_valid.append(False)
                home_slide_lims.append(list(DEFAULT_SLIDE_LIMITS_ARR[idx]))
                home_rod_xs.append(float(DEFAULT_ROD_XS_ARR[idx]))

            # Away
            asj = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"away_{rod}_slide")
            arj = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"away_{rod}_spin")
            asa = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"away_{rod}_slide_act")
            ara = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"away_{rod}_spin_act")
            abid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"away_{rod}_rod")
            if asj >= 0 and arj >= 0:
                away_sq.append(int(mj_model.jnt_qposadr[asj]))
                away_rq.append(int(mj_model.jnt_qposadr[arj]))
                away_sv.append(int(mj_model.jnt_dofadr[asj]))
                away_rv.append(int(mj_model.jnt_dofadr[arj]))
                away_sact.append(int(asa))
                away_ract.append(int(ara))
                away_valid.append(True)
                away_rod_xs.append(float(mj_model.body_pos[abid][0]))
            else:
                away_sq.append(0)
                away_rq.append(0)
                away_sv.append(0)
                away_rv.append(0)
                away_sact.append(0)
                away_ract.append(0)
                away_valid.append(False)
                away_rod_xs.append(float(-DEFAULT_ROD_XS_ARR[idx]))

        self._home_sq = jnp.asarray(home_sq, dtype=jnp.int32)
        self._home_rq = jnp.asarray(home_rq, dtype=jnp.int32)
        self._home_sv = jnp.asarray(home_sv, dtype=jnp.int32)
        self._home_rv = jnp.asarray(home_rv, dtype=jnp.int32)
        self._home_sact = jnp.asarray(home_sact, dtype=jnp.int32)
        self._home_ract = jnp.asarray(home_ract, dtype=jnp.int32)
        self._home_valid = jnp.asarray(home_valid, dtype=bool)
        self._home_slide_lims = jnp.asarray(home_slide_lims, dtype=jnp.float32)
        self._home_rod_xs = jnp.asarray(home_rod_xs, dtype=jnp.float32)
        self._away_rod_xs = jnp.asarray(away_rod_xs, dtype=jnp.float32)
        all_rod_xs_list: list[float] = []
        for team in ("home", "away"):
            for rod in ROD_NAMES:
                bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{team}_{rod}_rod")
                if bid >= 0:
                    all_rod_xs_list.append(float(mj_model.body_pos[bid][0]))
        self._all_rod_xs = jnp.asarray(all_rod_xs_list or list(DEFAULT_ROD_XS_ARR), dtype=jnp.float32)

        self._away_sq = jnp.asarray(away_sq, dtype=jnp.int32)
        self._away_rq = jnp.asarray(away_rq, dtype=jnp.int32)
        self._away_sv = jnp.asarray(away_sv, dtype=jnp.int32)
        self._away_rv = jnp.asarray(away_rv, dtype=jnp.int32)
        self._away_sact = jnp.asarray(away_sact, dtype=jnp.int32)
        self._away_ract = jnp.asarray(away_ract, dtype=jnp.int32)
        self._away_valid = jnp.asarray(away_valid, dtype=bool)
        self._has_away_rods = bool(any(away_valid))

        self._all_slide_qadrs = jnp.asarray(
            [home_sq[i] for i in range(4) if home_valid[i]]
            + [away_sq[i] for i in range(4) if away_valid[i]],
            dtype=jnp.int32,
        )
        self._all_slide_spans = jnp.asarray(
            [0.3 * (mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"home_{ROD_NAMES[i]}_slide")][1] - mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"home_{ROD_NAMES[i]}_slide")][0]) for i in range(4) if home_valid[i]]
            + [0.3 * (mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"away_{ROD_NAMES[i]}_slide")][1] - mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"away_{ROD_NAMES[i]}_slide")][0]) for i in range(4) if away_valid[i]],
            dtype=jnp.float32,
        )

        # Contact geom lookup tables: team (0=other, 1=home, 2=away, 3=wall_not_floor), rod (0..3, -1), fig (0..4, -1), sidewall (0, 1=+y, 2=-y)
        geom_team = np.zeros(mj_model.ngeom, dtype=np.int32)
        geom_rod = np.full(mj_model.ngeom, -1, dtype=np.int32)
        geom_fig = np.full(mj_model.ngeom, -1, dtype=np.int32)
        geom_sidewall = np.zeros(mj_model.ngeom, dtype=np.int32)
        for gid in range(mj_model.ngeom):
            gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname in HOME_PLAYER_GEOMS:
                geom_team[gid] = 1
                geom_rod[gid] = ROD_NAMES.index(HOME_PLAYER_GEOMS[gname])
                if gname in HOME_PLAYER_FIG_GEOMS:
                    geom_fig[gid] = HOME_PLAYER_FIG_GEOMS[gname][1]
            elif gname in AWAY_PLAYER_GEOMS:
                geom_team[gid] = 2
                geom_rod[gid] = ROD_NAMES.index(AWAY_PLAYER_GEOMS[gname])
            elif (gname.startswith(WALL_PREFIXES) or gname.startswith("ramp_")) and "floor" not in gname and not gname.startswith("goal_"):
                geom_team[gid] = 3
                if gname == "wall_pos_y":
                    geom_sidewall[gid] = 1
                elif gname == "wall_neg_y":
                    geom_sidewall[gid] = 2
        self._geom_team = jnp.asarray(geom_team, dtype=jnp.int32)
        self._geom_rod = jnp.asarray(geom_rod, dtype=jnp.int32)
        self._geom_fig = jnp.asarray(geom_fig, dtype=jnp.int32)
        self._geom_sidewall = jnp.asarray(geom_sidewall, dtype=jnp.int32)

        self._fig_ys_pad = jnp.asarray(DEFAULT_FIGURE_YS_PAD, dtype=jnp.float32)
        self._fig_valid = jnp.asarray(DEFAULT_FIGURE_VALID, dtype=bool)
        self._fig_counts = jnp.asarray(DEFAULT_FIGURE_COUNTS, dtype=jnp.int32)

    def _is_ball_reachable_jax(
        self,
        ball_p: jax.Array,
        rod_xs: jax.Array,
        rod_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Return scalar bool indicating whether any masked rod can reach ``ball_p``."""
        in_z = ball_p[2] <= 0.055
        in_x = jnp.abs(ball_p[0] - rod_xs) <= 0.060
        clipped_y = self._fig_ys_pad + jnp.clip(
            ball_p[1] - self._fig_ys_pad,
            self._home_slide_lims[:, 0:1],
            self._home_slide_lims[:, 1:2],
        )
        in_y = jnp.min(jnp.where(self._fig_valid, jnp.abs(ball_p[1] - clipped_y), 1e9), axis=1) <= 0.024
        rod_reach = in_x & in_y
        if rod_mask is not None:
            rod_reach = rod_reach & rod_mask
        return in_z & jnp.any(rod_reach)

    def _read_rod_states(self, data: mjx.Data, team: str) -> jax.Array:
        """Return (4, 4) float32: [slide, wrapped_spin, slide_v, spin_v]."""
        if team == "home":
            sq, rq, sv, rv, valid = self._home_sq, self._home_rq, self._home_sv, self._home_rv, self._home_valid
        else:
            sq, rq, sv, rv, valid = self._away_sq, self._away_rq, self._away_sv, self._away_rv, self._away_valid

        slide = jnp.where(valid, data.qpos[sq], 0.0)
        spin = jnp.where(valid, wrap_pi_jax(data.qpos[rq]), 0.0)
        slide_v = jnp.where(valid, data.qvel[sv], 0.0)
        spin_v = jnp.where(valid, data.qvel[rv], 0.0)
        return jnp.stack([slide, spin, slide_v, spin_v], axis=-1)

    def _encode_rods_5d(self, data: mjx.Data, team: str) -> jax.Array:
        """Return (4, 5) float32: [slide, sin(spin), cos(spin), slide_v, spin_v]."""
        st = self._read_rod_states(data, team)
        slide = st[:, 0]
        spin = st[:, 1]
        slide_v = st[:, 2]
        spin_v = st[:, 3]
        return jnp.stack([slide, jnp.sin(spin), jnp.cos(spin), slide_v, spin_v], axis=-1)

    def get_obs_full(self, data: mjx.Data) -> jax.Array:
        """Return 50-D full v2 kinematic observation."""
        ball_p = data.xpos[self._ball_body_id]
        ball_v = data.qvel[self._ball_vadr : self._ball_vadr + 3]
        home_enc = self._encode_rods_5d(data, "home").reshape(-1)
        away_enc = self._encode_rods_5d(data, "away").reshape(-1)
        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        return jnp.concatenate([ball_p, ball_v, home_enc, away_enc, home_goal_xy, away_goal_xy]).astype(jnp.float32)

    def _mask_opp_rods(self, obs_50d: jax.Array) -> jax.Array:
        """Zero the opponent rods in the home policy obs (slide 0, rotation 0 rad); same shape out."""
        if self.opp_obs_mask == "none":
            return obs_50d
        opp = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float32), (4, 5))
        if self.opp_obs_mask == "pos":
            opp = opp.at[:, 3:].set(obs_50d[26:46].reshape(4, 5)[:, 3:])
        return obs_50d.at[26:46].set(opp.reshape(-1))

    def _append_pair_obs(self, obs_50d: jax.Array, active_pair: jax.Array, pair_cooldown: jax.Array) -> jax.Array:
        denom = jnp.float32(max(1, int(self.cfg.pair_switch_cooldown_steps)))
        cd_norm = pair_cooldown.astype(jnp.float32) / denom
        extra = jnp.concatenate([PAIR_MASKS_4_JAX[active_pair], jnp.array([cd_norm], dtype=jnp.float32)], axis=-1)
        return jnp.concatenate([obs_50d, extra], axis=-1).astype(jnp.float32)

    def get_obs(
        self,
        data: mjx.Data,
        rng: jax.Array | None = None,
        *,
        active_pair: jax.Array | None = None,
        pair_cooldown: jax.Array | None = None,
    ) -> jax.Array:
        """Return policy observation (50-D, 55-D vel_pair, or 15-D reduced) with optional sensor noise."""
        if self.obs_mode == "full":
            obs = self.get_obs_full(data)
            if self.cfg.domain_rand and rng is not None:
                k1, k2, k3 = jax.random.split(rng, 3)
                obs = obs.at[:3].add(self.cfg.obs_noise_ball_pos * jax.random.normal(k1, (3,)))
                obs = obs.at[3:6].add(self.cfg.obs_noise_ball_vel * jax.random.normal(k2, (3,)))
                rod_noise = jax.random.normal(k3, (8, 5)) * jnp.array(
                    [self.cfg.obs_noise_rod_slide, 0.01, 0.01, self.cfg.obs_noise_rod_vel, self.cfg.obs_noise_rod_vel * 5.0],
                    dtype=jnp.float32,
                )
                obs = obs.at[6:46].add(rod_noise.reshape(-1))
            obs = self._mask_opp_rods(obs)
            if self.action_mode == "vel_pair":
                ap = jnp.int32(0) if active_pair is None else active_pair
                cd = jnp.int32(0) if pair_cooldown is None else pair_cooldown
                return self._append_pair_obs(obs, ap, cd)
            return obs

        ball_p = data.xpos[self._ball_body_id]
        ball_v = data.qvel[self._ball_vadr : self._ball_vadr + 3]
        rod_5d = self._encode_rods_5d(data, "home")[self.control_rod_idx]
        home_goal_xy = self._goal_home_pos[:2] - ball_p[:2]
        away_goal_xy = self._goal_away_pos[:2] - ball_p[:2]
        obs = jnp.concatenate([ball_p, ball_v, rod_5d, home_goal_xy, away_goal_xy]).astype(jnp.float32)
        if self.cfg.domain_rand and rng is not None:
            k1, k2, k3 = jax.random.split(rng, 3)
            obs = obs.at[:3].add(self.cfg.obs_noise_ball_pos * jax.random.normal(k1, (3,)))
            obs = obs.at[3:6].add(self.cfg.obs_noise_ball_vel * jax.random.normal(k2, (3,)))
            rod_noise = jax.random.normal(k3, (5,)) * jnp.array(
                [self.cfg.obs_noise_rod_slide, 0.01, 0.01, self.cfg.obs_noise_rod_vel, self.cfg.obs_noise_rod_vel * 5.0],
                dtype=jnp.float32,
            )
            obs = obs.at[6:11].add(rod_noise)
        return obs

    def _pack_latency_obs(
        self,
        obs_buf: jax.Array,
        obs_delay_steps: jax.Array,
        act_delay_buf: jax.Array,
        prev_slide_cmd: jax.Array,
        prev_spin_cmd: jax.Array,
    ) -> jax.Array:
        obs_base = obs_buf[obs_delay_steps]
        if not self.latency_obs:
            return obs_base
        prev_ball_6 = obs_buf[jnp.minimum(obs_delay_steps + 1, 3), :6]
        return jnp.concatenate(
            [obs_base, act_delay_buf.reshape(-1), prev_slide_cmd, prev_spin_cmd, prev_ball_6],
            axis=-1,
        ).astype(jnp.float32)

    def _track_error(self, data: mjx.Data, rod_idx: int) -> jax.Array:
        ball_y = data.xpos[self._ball_body_id][1]
        slide = data.qpos[self._home_sq[rod_idx]]
        fig_ys = self._fig_ys_pad[rod_idx] + slide
        dists = jnp.where(self._fig_valid[rod_idx], jnp.abs(ball_y - fig_ys), 1e9)
        return jnp.min(dists)

    def _sample_ball(self, rng: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return (ball_xy(2,), ball_vel(6,), slide_jitter(n_valid,))."""
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
        n_slides = int(self._all_slide_qadrs.shape[0])

        if self.reset_mode == "goalie_shots":
            # Direct, angled, or method-of-images side-wall bank shot toward home goal (-x)
            x_lo, x_hi = -0.35, 0.15
            cand_xs = jax.random.uniform(k1, (8,), minval=x_lo, maxval=x_hi)
            # Filter away from other rods [-0.375, -0.225, -0.075, 0.075, 0.225]
            other_xs = jnp.array([-0.375, -0.225, -0.075, 0.075, 0.225], dtype=jnp.float32)
            clear = jnp.all(jnp.abs(cand_xs[:, None] - other_xs[None, :]) >= 0.045, axis=1)
            best_i = jnp.argmax(clear)
            ball_x = cand_xs[best_i]

            y_lim = 0.28
            goal_half = 0.085
            y_target = jax.random.uniform(k2, (), minval=-goal_half, maxval=goal_half)
            x_goal = -float(self._floor_half[0]) + 0.02

            is_bank = jax.random.uniform(k3, ()) < 0.35
            wall_sign = jnp.where(jax.random.uniform(k4, ()) < 0.5, -1.0, 1.0)
            y_wall = wall_sign * (float(self._floor_half[1]) - self._ball_r)
            ball_y_bank_raw = jax.random.uniform(k5, (), minval=-0.24, maxval=0.24)
            ball_y_bank = jnp.where(
                jnp.abs(y_wall - ball_y_bank_raw) < 0.08,
                jnp.clip(ball_y_bank_raw - wall_sign * 0.12, -y_lim, y_lim),
                ball_y_bank_raw,
            )
            d1 = jnp.abs(y_wall - ball_y_bank)
            d2 = jnp.abs(y_wall - y_target) / 0.80
            x_bounce = ball_x + (x_goal - ball_x) * (d1 / jnp.maximum(d1 + d2, 1e-6))
            aim_bank = jnp.array([x_bounce - ball_x, y_wall - ball_y_bank], dtype=jnp.float32)

            k5a, k5b = jax.random.split(k5)
            is_direct = jax.random.uniform(k5a, ()) < 0.5
            ball_y_direct = jnp.clip(y_target + jax.random.uniform(k5b, (), minval=-0.04, maxval=0.04), -y_lim, y_lim)
            ball_y_diag = jax.random.uniform(k5b, (), minval=-y_lim, maxval=y_lim)
            ball_y_str = jnp.where(is_direct, ball_y_direct, ball_y_diag)
            aim_str = jnp.array([x_goal - ball_x, y_target - ball_y_str], dtype=jnp.float32)

            ball_y = jnp.where(is_bank, ball_y_bank, ball_y_str)
            aim = jnp.where(is_bank, aim_bank, aim_str)
            direction = aim / jnp.maximum(jnp.linalg.norm(aim), 1e-8)
            speed = jax.random.uniform(k6, (), minval=1.5, maxval=4.0)
            ball_v = jnp.array([direction[0] * speed, direction[1] * speed, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            return jnp.array([ball_x, ball_y], dtype=jnp.float32), ball_v, jnp.zeros(n_slides, dtype=jnp.float32)

        if self.reset_mode == "rod_targeted":
            rod_idx = self.control_rod_idx if self.control_rod_idx >= 0 else 3
            rod_x = self._home_rod_xs[rod_idx]
            n_figs = int(DEFAULT_FIGURE_COUNTS[rod_idx])
            fig_i = jax.random.randint(k1, (), 0, n_figs)
            fig_y = self._fig_ys_pad[rod_idx, fig_i]
            ball_y = jnp.clip(fig_y + jax.random.uniform(k2, (), minval=-0.04, maxval=0.04), -0.28, 0.28)
            offset = jax.random.uniform(k3, (), minval=0.055, maxval=0.09)
            ball_x = rod_x + offset
            aim = jnp.array([rod_x - ball_x, fig_y - ball_y], dtype=jnp.float32)
            direction = aim / jnp.maximum(jnp.linalg.norm(aim), 1e-8)
            speed = jax.random.uniform(k4, (), minval=0.5, maxval=2.0)
            ball_v = jnp.array([direction[0] * speed, direction[1] * speed, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            return jnp.array([ball_x, ball_y], dtype=jnp.float32), ball_v, jnp.zeros(n_slides, dtype=jnp.float32)

        if self.reset_mode in ("drill_dribble", "drill_bank", "drill_pass"):
            slide_jitter = jax.random.uniform(k5, (n_slides,), minval=-1.0, maxval=1.0) * (self._all_slide_spans * (0.25 / 0.30))
            if self.reset_mode == "drill_dribble":
                rod_idx = jnp.where(jax.random.uniform(k1, ()) < 0.70, jnp.int32(3), jnp.int32(2))
                y_jit = 0.012
                vx_hi = -0.05
            elif self.reset_mode == "drill_bank":
                rod_idx = jnp.where(jax.random.uniform(k1, ()) < 0.65, jnp.int32(3), jnp.int32(1))
                y_jit = 0.018
                vx_hi = 0.04
            else:
                rod_idx = jnp.int32(2)
                y_jit = 0.012
                vx_hi = -0.04

            k2a, k2b, k3a, k3b = jax.random.split(k2, 4)
            lo = self._home_slide_lims[rod_idx, 0]
            hi = self._home_slide_lims[rod_idx, 1]
            s0 = jax.random.uniform(k2a, (), minval=0.45 * lo, maxval=0.45 * hi)
            slide_jitter = slide_jitter.at[rod_idx].set(s0)
            f_cnt = self._fig_counts[rod_idx]
            fig_i = jnp.minimum(jnp.floor(jax.random.uniform(k2b, ()) * f_cnt.astype(jnp.float32)).astype(jnp.int32), f_cnt - 1)
            fig_y = self._fig_ys_pad[rod_idx, fig_i] + s0
            ball_x = self._home_rod_xs[rod_idx] + jax.random.uniform(k3a, (), minval=0.030, maxval=0.042)
            ball_y = jnp.clip(fig_y + jax.random.uniform(k3b, (), minval=-y_jit, maxval=y_jit), -0.28, 0.28)
            vx = jax.random.uniform(k3, (), minval=-0.24, maxval=vx_hi)
            vy = jax.random.uniform(k4, (), minval=-0.16, maxval=0.16)
            ball_v = jnp.array([vx, vy, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            return jnp.array([ball_x, ball_y], dtype=jnp.float32), ball_v, slide_jitter

        # Default: random center spawn (with optional mixed tactical spawns: 3-bar attack / 5->3 pass)
        ball_x = jax.random.uniform(k1, (), minval=-0.04, maxval=0.04)
        ball_y = jax.random.uniform(k2, (), minval=-0.10, maxval=0.10)
        k3s, k3m = jax.random.split(k3, 2)
        vx_sign = jnp.where(jax.random.uniform(k3s, ()) < 0.5, -1.0, 1.0)
        vx = vx_sign * jax.random.uniform(k3m, (), minval=0.18, maxval=0.38)
        vy = jax.random.uniform(k4, (), minval=-0.35, maxval=0.35)
        k5_base, k5_tac = jax.random.split(k5, 2)
        slide_jitter = jax.random.uniform(k5_base, (n_slides,), minval=-1.0, maxval=1.0) * self._all_slide_spans
        ball_xy = jnp.array([ball_x, ball_y], dtype=jnp.float32)
        ball_v = jnp.array([vx, vy, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        tac_prob = float(self.cfg.tactical_spawn_prob)
        if tac_prob > 0.0:
            kt_sel, kt_mode, kt_s, kt_fig, kt_dx, kt_dy, kt_vx, kt_vy = jax.random.split(k5_tac, 8)
            use_tac = jax.random.uniform(kt_sel, ()) < jnp.float32(tac_prob)
            # 50/50 split between 3-bar attack (rod 3) and 5->3 pass setup (rod 2)
            t_rod_idx = jnp.where(jax.random.uniform(kt_mode, ()) < 0.5, jnp.int32(3), jnp.int32(2))
            lo = self._home_slide_lims[t_rod_idx, 0]
            hi = self._home_slide_lims[t_rod_idx, 1]
            s0 = jax.random.uniform(kt_s, (), minval=0.45 * lo, maxval=0.45 * hi)
            t_slide_jitter = slide_jitter.at[t_rod_idx].set(s0)
            f_cnt = self._fig_counts[t_rod_idx]
            fig_i = jnp.minimum(
                jnp.floor(jax.random.uniform(kt_fig, ()) * f_cnt.astype(jnp.float32)).astype(jnp.int32),
                f_cnt - 1,
            )
            fig_y = self._fig_ys_pad[t_rod_idx, fig_i] + s0
            t_bx = self._home_rod_xs[t_rod_idx] + jax.random.uniform(kt_dx, (), minval=0.025, maxval=0.040)
            t_by = jnp.clip(fig_y + jax.random.uniform(kt_dy, (), minval=-0.015, maxval=0.015), -0.28, 0.28)
            t_vx = jax.random.uniform(kt_vx, (), minval=-0.18, maxval=0.04)
            t_vy = jax.random.uniform(kt_vy, (), minval=-0.15, maxval=0.15)
            t_ball_xy = jnp.array([t_bx, t_by], dtype=jnp.float32)
            t_ball_v = jnp.array([t_vx, t_vy, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            ball_xy = jnp.where(use_tac, t_ball_xy, ball_xy)
            ball_v = jnp.where(use_tac, t_ball_v, ball_v)
            slide_jitter = jnp.where(use_tac, t_slide_jitter, slide_jitter)

        return ball_xy, ball_v, slide_jitter

    def reset(self, rng: jax.Array) -> tuple[MJXEnvState, jax.Array]:
        """Reset one environment instance."""
        k_ball, k_dr, k_obs, k_next = jax.random.split(rng, 4)
        ball_xy, ball_v, slide_jitter = self._sample_ball(k_ball)

        qpos = jnp.zeros_like(self._init_data.qpos)
        qvel = jnp.zeros_like(self._init_data.qvel)
        qpos = qpos.at[self._all_slide_qadrs].set(slide_jitter)
        qpos = qpos.at[self._ball_qadr : self._ball_qadr + 3].set(
            jnp.array([ball_xy[0], ball_xy[1], self._ball_r], dtype=jnp.float32)
        )
        qpos = qpos.at[self._ball_qadr + 3 : self._ball_qadr + 7].set(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        )
        qvel = qvel.at[self._ball_vadr : self._ball_vadr + 6].set(ball_v)

        data = self._init_data.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=jnp.zeros_like(self._init_data.ctrl),
        )
        data = mjx.forward(self.mjx_model, data)

        track_rod = self.control_rod_idx if self.control_rod_idx >= 0 else 3
        init_ball_p = data.xpos[self._ball_body_id]
        init_ball_v = data.qvel[self._ball_vadr : self._ball_vadr + 3]
        init_track_err = self._track_error(data, track_rod)

        if self.cfg.domain_rand:
            ks, kr, k_lat = jax.random.split(k_dr, 3)
            j = self.cfg.ctrl_scale_jitter
            ctrl_scale = jnp.array(
                [
                    jax.random.uniform(ks, (), minval=1.0 - j, maxval=1.0 + j),
                    jax.random.uniform(kr, (), minval=1.0 - j, maxval=1.0 + j),
                ],
                dtype=jnp.float32,
            )
            lat_lo = max(0, min(3, int(self.cfg.latency_min_steps)))
            lat_hi = max(lat_lo, min(3, int(self.cfg.latency_max_steps)))
            ep_lat = jax.random.randint(k_lat, (), lat_lo, lat_hi + 1).astype(jnp.int32)
        else:
            ctrl_scale = jnp.ones(2, dtype=jnp.float32)
            ep_lat = jnp.int32(max(0, min(3, int(self.cfg.fixed_latency_steps))))

        obs_delay_steps = (ep_lat + 1) // 2
        act_delay_steps = ep_lat // 2
        obs0 = self.get_obs(data, k_obs, active_pair=jnp.int32(0), pair_cooldown=jnp.int32(0))
        obs_delay_buf = jnp.broadcast_to(obs0[None, :], (4, self.base_obs_dim)).astype(jnp.float32)
        act_delay_buf = jnp.zeros((4, self.action_dim), dtype=jnp.float32)
        init_slide_cmd = jnp.zeros((4,), dtype=jnp.float32)
        init_spin_cmd = jnp.zeros((4,), dtype=jnp.float32)
        obs = self._pack_latency_obs(obs_delay_buf, obs_delay_steps, act_delay_buf, init_slide_cmd, init_spin_cmd)

        state = MJXEnvState(
            data=data,
            rng=k_next,
            step_count=jnp.int32(0),
            ep_return=jnp.float32(0.0),
            ep_touch_count=jnp.int32(0),
            last_team_touch=jnp.int32(0),
            last_home_rod=jnp.int32(-1),
            last_uncooled_rod_step=jnp.full((4,), -1000, dtype=jnp.int32),
            prev_ball_pos=init_ball_p,
            prev_ball_vel=init_ball_v,
            prev_ball_x=init_ball_p[0],
            prev_track_error=init_track_err,
            stall_steps=jnp.int32(0),
            spin_spam_steps=jnp.int32(0),
            prev_stalled=jnp.bool_(False),
            prev_spin_spam=jnp.bool_(False),
            ep_save_block=jnp.int32(0),
            ep_shot_on_target=jnp.int32(0),
            ep_pass_completed=jnp.int32(0),
            ep_own_goal=jnp.int32(0),
            ep_spin_spam=jnp.int32(0),
            home_strike_phase=jnp.zeros((4,), dtype=jnp.int32),
            home_cock_steps=jnp.zeros((4,), dtype=jnp.int32),
            away_strike_phase=jnp.zeros((4,), dtype=jnp.int32),
            away_cock_steps=jnp.zeros((4,), dtype=jnp.int32),
            ctrl_scale=ctrl_scale,
            dead_ball_steps=jnp.int32(0),
            ep_slide_m=jnp.float32(0.0),
            ep_spin_rad=jnp.float32(0.0),
            active_pair=jnp.int32(0),
            pair_cooldown=jnp.int32(0),
            ep_pair_switches=jnp.int32(0),
            away_active_pair=jnp.int32(0),
            away_pair_cooldown=jnp.int32(0),
            ep_dead_reserves=jnp.int32(0),
            ep_dead_reserves_gap=jnp.int32(0),
            ep_dead_reserves_home=jnp.int32(0),
            ep_dead_reserves_away=jnp.int32(0),
            ep_home_dead_ball_resets=jnp.int32(0),
            obs_delay_buf=obs_delay_buf,
            act_delay_buf=act_delay_buf,
            obs_delay_steps=obs_delay_steps,
            act_delay_steps=act_delay_steps,
            last_fig_rod=jnp.int32(-1),
            last_fig_idx=jnp.int32(-1),
            last_fig_step=jnp.int32(-1000),
            last_fig_ball_xy=jnp.zeros((2,), dtype=jnp.float32),
            last_sidewall_id=jnp.int32(0),
            last_sidewall_step=jnp.int32(-1000),
            wall_contacts_after_home_touch=jnp.int32(0),
            pending_pass_catch=jnp.bool_(False),
            pass_53_step=jnp.int32(-10000),
            last_adj_dribble_step=jnp.int32(-10000),
            last_skip_dribble_step=jnp.int32(-10000),
            last_pass_53_step=jnp.int32(-10000),
            last_bank_step=jnp.int32(-10000),
            ep_dribble_adj=jnp.int32(0),
            ep_dribble_skip=jnp.int32(0),
            ep_dribble_3bar_12=jnp.int32(0),
            ep_dribble_3bar_23=jnp.int32(0),
            ep_dribble_3bar_13=jnp.int32(0),
            ep_dribble_5bar=jnp.int32(0),
            ep_pass_5_to_3=jnp.int32(0),
            ep_pass_5_to_3_catch=jnp.int32(0),
            ep_sidewall_bounces=jnp.int32(0),
            ep_max_shot_wall_bounces=jnp.int32(0),
            ep_bank_shaped=jnp.int32(0),
            ep_goal_adj_dribble=jnp.int32(0),
            ep_goal_skip_dribble=jnp.int32(0),
            ep_goal_pass_53=jnp.int32(0),
            ep_goal_bank=jnp.int32(0),
            ep_goal_multi_bank=jnp.int32(0),
            ep_skill_assisted_goal=jnp.int32(0),
            ep_home_possession_steps=jnp.int32(0),
            prev_home_vel=jnp.zeros((8,), dtype=jnp.float32),
            prev_slide_cmd=jnp.zeros((4,), dtype=jnp.float32),
            prev_spin_cmd=jnp.zeros((4,), dtype=jnp.float32),
            possession_trapped=jnp.bool_(False),
            ep_trap_count=jnp.int32(0),
            ep_home_touch_events=jnp.int32(0),
            ep_possession_segments=jnp.int32(0),
            prev_ball_y=init_ball_p[1],
            carry_3bar_dist=jnp.float32(0.0),
            last_3bar_carry_step=jnp.int32(-10000),
            last_pass_53_catch_step=jnp.int32(-10000),
        )
        return state, obs

    def _expand_home_action(self, home_action: jax.Array) -> jax.Array:
        if self.control_rod_idx < 0:
            return home_action.reshape(8)
        full = jnp.zeros((4, 2), dtype=jnp.float32)
        full = full.at[self.control_rod_idx].set(home_action.reshape(2))
        return full.reshape(8)

    def _set_ctrl_data(self, data: mjx.Data, home_vel: jax.Array, away_vel: jax.Array, ctrl_scale: jax.Array) -> mjx.Data:
        ctrl = data.ctrl
        hv = home_vel.reshape(4, 2)
        av = away_vel.reshape(4, 2)
        slide_vmax = self.cfg.v_slide_max * ctrl_scale[0]
        spin_wmax = self.cfg.w_spin_max * ctrl_scale[1]

        # Apply home actuators (masked by _home_valid for single_rod)
        h_s_vals = jnp.where(self._home_valid, hv[:, 0] * slide_vmax, ctrl[self._home_sact])
        h_r_vals = jnp.where(self._home_valid, hv[:, 1] * spin_wmax, ctrl[self._home_ract])
        ctrl = ctrl.at[self._home_sact].set(h_s_vals)
        ctrl = ctrl.at[self._home_ract].set(h_r_vals)

        # Apply away actuators if present (single_rod has _has_away_rods == False)
        if self._has_away_rods:
            a_s_vals = jnp.where(self._away_valid, av[:, 0] * self.cfg.v_slide_max, ctrl[self._away_sact])
            a_r_vals = jnp.where(self._away_valid, av[:, 1] * self.cfg.w_spin_max, ctrl[self._away_ract])
            ctrl = ctrl.at[self._away_sact].set(a_s_vals)
            ctrl = ctrl.at[self._away_ract].set(a_r_vals)

        return data.replace(ctrl=ctrl)

    def _extract_contacts(
        self, d: mjx.Data
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        g0 = d.contact.geom[:, 0]
        g1 = d.contact.geom[:, 1]
        active = (d.contact.dist <= 1e-4) & (g0 >= 0) & (g1 >= 0)
        b0 = (g0 == self._ball_geom_id) & active
        b1 = (g1 == self._ball_geom_id) & active
        hit = b0 | b1
        other = jnp.where(b0, g1, jnp.where(b1, g0, 0))
        teams = jnp.where(hit, self._geom_team[other], 0)
        rods = jnp.where(hit, self._geom_rod[other], -1)
        figs = jnp.where(hit, self._geom_fig[other], -1)
        sws = jnp.where(hit, self._geom_sidewall[other], 0)
        h_touch = jnp.any(teams == 1)
        a_touch = jnp.any(teams == 2)
        w_bank = jnp.any(teams == 3)
        rod_hits = jnp.array([jnp.any((teams == 1) & (rods == r)) for r in range(4)], dtype=bool)
        fig_hits = jnp.any(
            (teams[:, None, None] == 1)
            & (rods[:, None, None] == jnp.arange(4, dtype=jnp.int32)[None, :, None])
            & (figs[:, None, None] == jnp.arange(5, dtype=jnp.int32)[None, None, :]),
            axis=0,
        )
        sw_hits = jnp.array([jnp.any(sws == 1), jnp.any(sws == 2)], dtype=bool)
        return h_touch, a_touch, w_bank, rod_hits, fig_hits, sw_hits

    def step(
        self,
        state: MJXEnvState,
        home_action: jax.Array,
        away_vel_action: jax.Array,
        anneal_progress: jax.Array | float = 0.0,
        new_away_strike_phase: jax.Array | None = None,
        new_away_cock_steps: jax.Array | None = None,
        new_away_active_pair: jax.Array | None = None,
        new_away_pair_cooldown: jax.Array | None = None,
    ) -> tuple[MJXEnvState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        """Advance environment by frame_skip physics steps and auto-reset on done."""
        home_rod_states = self._read_rod_states(state.data, "home")

        home_action_in = jnp.asarray(home_action, dtype=jnp.float32).reshape(self.action_dim)
        new_act_buf = jnp.concatenate([home_action_in[None, :], state.act_delay_buf[:3]], axis=0)
        delayed_home_action = new_act_buf[state.act_delay_steps]

        max_active = int(self.cfg.max_active_rods)

        if self.action_mode == "vel_pair":
            arr = jnp.asarray(delayed_home_action, dtype=jnp.float32).reshape(9)
            req_pair = jnp.clip(jnp.rint(arr[0]), 0, 5).astype(jnp.int32)
            vel_raw = jnp.clip(arr[1:9], -1.0, 1.0).astype(jnp.float32)

            can_switch = state.pair_cooldown == 0
            eff_pair = jnp.where(can_switch, req_pair, state.active_pair)
            switched = can_switch & (eff_pair != state.active_pair)
            charged_switch = switched & (state.step_count > 0)
            next_cooldown = jnp.where(
                switched,
                jnp.int32(max(0, int(self.cfg.pair_switch_cooldown_steps))),
                jnp.maximum(state.pair_cooldown - 1, 0),
            )
            if self.cfg.inactive_rod_settle_max_cmd > 0.0:
                max_cmd = jnp.float32(abs(self.cfg.inactive_rod_settle_max_cmd))
                h_spin = home_rod_states[:, 1]
                h_spin_v = home_rod_states[:, 3]
                settle_spin = jnp.clip(
                    (8.0 * wrap_pi_jax(-h_spin) - 0.08 * h_spin_v) / jnp.float32(max(float(self.cfg.w_spin_max), 1e-6)),
                    -max_cmd,
                    max_cmd,
                )
                settle_8d = jnp.stack([jnp.zeros((4,), dtype=jnp.float32), settle_spin], axis=-1).reshape(8)
                mask_8 = PAIR_MASKS_8_JAX[eff_pair]
                home_vel_8d = jnp.where(mask_8 > 0.5, vel_raw, settle_8d).astype(jnp.float32)
            else:
                home_vel_8d = (vel_raw * PAIR_MASKS_8_JAX[eff_pair]).astype(jnp.float32)
            new_h_phase = state.home_strike_phase
            new_h_csteps = state.home_cock_steps
        else:
            home_raw = jnp.clip(delayed_home_action, -1.0, 1.0).astype(jnp.float32)
            eff_pair = state.active_pair
            switched = jnp.bool_(False)
            charged_switch = jnp.bool_(False)
            next_cooldown = state.pair_cooldown

            if self.control_rod_idx >= 0:
                r_idx = self.control_rod_idx
                vel_2d, phase_1, csteps_1 = apply_action_mode_to_vel(
                    home_raw,
                    home_rod_states[r_idx : r_idx + 1],
                    self._home_slide_lims[r_idx : r_idx + 1],
                    self.cfg.v_slide_max,
                    self.cfg.w_spin_max,
                    self.action_mode,
                    state.home_strike_phase[r_idx : r_idx + 1],
                    state.home_cock_steps[r_idx : r_idx + 1],
                    kp_slide=self.cfg.kp_slide,
                    kd_slide=self.cfg.kd_slide,
                    kp_spin=self.cfg.kp_spin,
                    kd_spin=self.cfg.kd_spin,
                    kick_threshold=self.cfg.kick_threshold,
                    tilt_threshold=self.cfg.tilt_threshold,
                    cock_angle=self.cfg.cock_angle,
                    max_cock_steps=self.cfg.max_cock_steps,
                )
                home_vel_8d = self._expand_home_action(vel_2d)
                new_h_phase = state.home_strike_phase.at[r_idx].set(phase_1[0])
                new_h_csteps = state.home_cock_steps.at[r_idx].set(csteps_1[0])
            else:
                home_vel_8d, new_h_phase, new_h_csteps = apply_action_mode_to_vel(
                    home_raw,
                    home_rod_states,
                    self._home_slide_lims,
                    self.cfg.v_slide_max,
                    self.cfg.w_spin_max,
                    self.action_mode,
                    state.home_strike_phase,
                    state.home_cock_steps,
                    kp_slide=self.cfg.kp_slide,
                    kd_slide=self.cfg.kd_slide,
                    kp_spin=self.cfg.kp_spin,
                    kd_spin=self.cfg.kd_spin,
                    kick_threshold=self.cfg.kick_threshold,
                    tilt_threshold=self.cfg.tilt_threshold,
                    cock_angle=self.cfg.cock_angle,
                    max_cock_steps=self.cfg.max_cock_steps,
                )

            if self.control_rod_idx < 0:
                home_vel_8d = _cap_top_k_rods_jax(home_vel_8d, max_active)

        away_vel_8d = jnp.clip(away_vel_action.reshape(8), -1.0, 1.0).astype(jnp.float32)
        if self.control_rod_idx < 0 and self.action_mode != "vel_pair":
            away_vel_8d = _cap_top_k_rods_jax(away_vel_8d, max_active)

        # Slide command EMA smoothing
        slide_target = home_vel_8d[0::2]
        alpha_slide = jnp.float32(min(max(float(self.cfg.slide_cmd_ema_alpha), 0.0), 1.0))
        slide_filtered = alpha_slide * slide_target + (1.0 - alpha_slide) * state.prev_slide_cmd

        # Spin command EMA + slew rate limiting
        spin_target = home_vel_8d[1::2]
        alpha_ema = jnp.float32(min(max(float(self.cfg.spin_cmd_ema_alpha), 0.0), 1.0))
        spin_ema = alpha_ema * spin_target + (1.0 - alpha_ema) * state.prev_spin_cmd
        if self.cfg.spin_cmd_max_slew > 0.0:
            max_slew = jnp.float32(self.cfg.spin_cmd_max_slew)
            spin_filtered = state.prev_spin_cmd + jnp.clip(
                spin_ema - state.prev_spin_cmd, -max_slew, max_slew
            )
        else:
            spin_filtered = spin_ema
        home_vel_8d_exec = home_vel_8d.at[0::2].set(slide_filtered).at[1::2].set(spin_filtered)

        data_ctrl = self._set_ctrl_data(state.data, home_vel_8d_exec, away_vel_8d, state.ctrl_scale)

        def _substep(carry, _):
            d, ht, at, wb, r_hits, f_hits, sw_hits = carry
            d_next = mjx.step(self.mjx_model, d)
            ht_s, at_s, wb_s, rh_s, fh_s, swh_s = self._extract_contacts(d_next)
            return (d_next, ht | ht_s, at | at_s, wb | wb_s, r_hits | rh_s, f_hits | fh_s, sw_hits | swh_s), None

        init_carry = (
            data_ctrl,
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.zeros((4,), dtype=bool),
            jnp.zeros((4, 5), dtype=bool),
            jnp.zeros((2,), dtype=bool),
        )
        (data_next, h_touch, a_touch, wall_bank, rod_hits, fig_hits, sw_hits), _ = jax.lax.scan(
            _substep, init_carry, None, length=int(self.cfg.frame_skip)
        )

        step_count = state.step_count + 1
        ball_p = data_next.xpos[self._ball_body_id]
        ball_v = data_next.qvel[self._ball_vadr : self._ball_vadr + 3]

        home_goal = jnp.all(jnp.abs(ball_p - self._goal_home_pos) <= (self._goal_home_size + 1e-4))
        away_goal = jnp.all(jnp.abs(ball_p - self._goal_away_pos) <= (self._goal_away_size + 1e-4))
        oob = (
            (jnp.abs(ball_p[0]) > 0.90)
            | (jnp.abs(ball_p[1]) > 0.50)
            | (ball_p[2] < -0.05)
            | (ball_p[2] > 0.35)
        )

        # ITSF dead-ball auto-reserve when stranded in unreachable gaps or stalled in reach
        k_res, k_reset, k_obs, k_next = jax.random.split(state.rng, 4)
        home_mask = (
            (jnp.arange(4) == self.control_rod_idx)
            if self.control_rod_idx >= 0
            else self._home_valid
        )
        home_reach = self._is_ball_reachable_jax(ball_p, self._home_rod_xs, rod_mask=home_mask)
        if self.cfg.model_variant == "single_rod":
            away_reach = jnp.bool_(False)
        else:
            away_reach = self._is_ball_reachable_jax(ball_p, self._away_rod_xs, rod_mask=self._away_valid)
        any_reach = home_reach | away_reach

        if self.cfg.dead_ball_reserve_steps > 0 and self.control_rod_idx < 0:
            speed_xy = jnp.hypot(ball_v[0], ball_v[1])
            limit = jnp.where(
                any_reach,
                jnp.int32(self.cfg.dead_ball_reachable_steps),
                jnp.int32(self.cfg.dead_ball_unreachable_steps),
            )
            is_dead = (
                (~home_goal)
                & (~away_goal)
                & (~oob)
                & jnp.where(any_reach, speed_xy < 0.035, speed_xy < 0.05)
            )
            dead_ball_steps = jnp.where(is_dead, state.dead_ball_steps + 1, 0)
            do_reserve = (limit > 0) & (dead_ball_steps >= limit)
            home_stall_fault = do_reserve & home_reach
            home_dead_ball_stall = do_reserve & (home_reach | (state.last_team_touch == 1) | (ball_p[0] < 0.0))

            def _do_reserve(d: mjx.Data) -> mjx.Data:
                k1, k2, k3, k4 = jax.random.split(k_res, 4)
                side = jnp.where(jax.random.uniform(k1, ()) < 0.5, -1.0, 1.0)
                rx = jax.random.uniform(k2, (), minval=-0.03, maxval=0.03)
                rvx = jax.random.uniform(k3, (), minval=-0.15, maxval=0.15)
                rvy = jax.random.uniform(k4, (), minval=0.7, maxval=1.0)
                qp = d.qpos.at[self._ball_qadr : self._ball_qadr + 3].set(
                    jnp.array([rx, side * 0.26, self._ball_r], dtype=jnp.float32)
                )
                qp = qp.at[self._ball_qadr + 3 : self._ball_qadr + 7].set(
                    jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
                )
                qv = d.qvel.at[self._ball_vadr : self._ball_vadr + 6].set(
                    jnp.array([rvx, -side * rvy, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
                )
                return mjx.forward(self.mjx_model, d.replace(qpos=qp, qvel=qv))

            data_next = jax.lax.cond(do_reserve, _do_reserve, lambda d: d, data_next)
            dead_ball_steps = jnp.where(do_reserve, jnp.int32(0), dead_ball_steps)
            ball_p = data_next.xpos[self._ball_body_id]
            ball_v = data_next.qvel[self._ball_vadr : self._ball_vadr + 3]
        else:
            dead_ball_steps = jnp.int32(0)
            do_reserve = jnp.bool_(False)
            home_stall_fault = jnp.bool_(False)
            home_dead_ball_stall = jnp.bool_(False)

        ep_dead_reserves = state.ep_dead_reserves + jnp.int32(do_reserve)
        ep_dead_reserves_gap = state.ep_dead_reserves_gap + jnp.int32(do_reserve & (~any_reach))
        ep_dead_reserves_home = state.ep_dead_reserves_home + jnp.int32(do_reserve & home_reach)
        ep_dead_reserves_away = state.ep_dead_reserves_away + jnp.int32(do_reserve & away_reach)
        ep_home_dead_ball_resets = state.ep_home_dead_ball_resets + jnp.int32(home_dead_ball_stall)

        is_timeout = (step_count >= self.cfg.max_episode_steps) & (~home_goal) & (~away_goal) & (~oob)

        # EventDetector parity logic
        any_rod_idx = jnp.argmax(rod_hits)
        pass_completed = h_touch & (state.last_home_rod >= 0) & jnp.any(rod_hits & (jnp.arange(4) != state.last_home_rod))

        new_last_team = jnp.where(h_touch, 1, jnp.where(a_touch, 2, state.last_team_touch))
        new_last_home_rod = jnp.where(h_touch, any_rod_idx, jnp.where(a_touch, -1, state.last_home_rod))

        # Debounced Per-Figure Contact & Skill Event Tracking (100% parity with SkillEventTracker)
        ball_xy = ball_p[:2]
        has_fig_hit = jnp.any(fig_hits)
        flat_fig = jnp.argmax(fig_hits.reshape(20)).astype(jnp.int32)
        hit_rod = flat_fig // 5
        hit_fig = flat_fig % 5

        first_fig_hit = has_fig_hit & (state.last_fig_rod < 0)
        same_fig_hit = has_fig_hit & (state.last_fig_rod == hit_rod) & (state.last_fig_idx == hit_fig)
        diff_fig_hit = has_fig_hit & (state.last_fig_rod >= 0) & (~same_fig_hit)

        dt_fig = step_count - state.last_fig_step
        dist_fig = jnp.linalg.norm(ball_xy - state.last_fig_ball_xy)
        debounced = (dt_fig >= int(self.cfg.debounce_steps)) | (dist_fig >= float(self.cfg.debounce_dist_m))
        valid_transfer = diff_fig_hit & debounced

        same_rod_transfer = valid_transfer & (hit_rod == state.last_fig_rod)
        fig_diff = jnp.abs(hit_fig - state.last_fig_idx)
        dribble_adj = same_rod_transfer & (fig_diff == 1)
        dribble_skip = same_rod_transfer & (fig_diff >= 2)

        is_3bar = same_rod_transfer & (hit_rod == 3)
        f_lo = jnp.minimum(state.last_fig_idx, hit_fig)
        f_hi = jnp.maximum(state.last_fig_idx, hit_fig)
        dribble_3bar_12 = is_3bar & (f_lo == 0) & (f_hi == 1)
        dribble_3bar_23 = is_3bar & (f_lo == 1) & (f_hi == 2)
        dribble_3bar_13 = is_3bar & (f_lo == 0) & (f_hi == 2)
        dribble_5bar = same_rod_transfer & (hit_rod == 2)

        pass_5_to_3 = valid_transfer & (state.last_fig_rod == 2) & (hit_rod == 3)

        update_fig_state = first_fig_hit | same_fig_hit | valid_transfer
        clear_possession = do_reserve | (a_touch & (~has_fig_hit))

        next_last_fig_rod = jnp.where(
            clear_possession,
            jnp.int32(-1),
            jnp.where(update_fig_state, hit_rod, state.last_fig_rod),
        )
        next_last_fig_idx = jnp.where(
            clear_possession,
            jnp.int32(-1),
            jnp.where(update_fig_state, hit_fig, state.last_fig_idx),
        )
        next_last_fig_step = jnp.where(update_fig_state, step_count, state.last_fig_step)
        next_last_fig_xy = jnp.where(update_fig_state, ball_xy, state.last_fig_ball_xy)

        # Sidewall bounces after home touch (debounced per sidewall)
        wall_base = jnp.where(has_fig_hit | clear_possession, jnp.int32(0), state.wall_contacts_after_home_touch)
        sw_prev_id = jnp.where(has_fig_hit | clear_possession, jnp.int32(0), state.last_sidewall_id)
        has_sw = sw_hits[0] | sw_hits[1]
        sw_id = jnp.where(sw_hits[0], jnp.int32(1), jnp.where(sw_hits[1], jnp.int32(2), jnp.int32(0)))
        is_new_sw = (
            (new_last_team == 1)
            & (~clear_possession)
            & has_sw
            & ((sw_id != sw_prev_id) | ((step_count - state.last_sidewall_step) >= SIDEWALL_DEBOUNCE_STEPS))
        )
        next_wall_bounces = wall_base + jnp.int32(is_new_sw)
        next_last_sw_id = jnp.where(is_new_sw, sw_id, sw_prev_id)
        next_last_sw_step = jnp.where(is_new_sw, step_count, state.last_sidewall_step)

        # Cushioned 3-bar catch (< 0.35 m/s) within window after 5->3 pass
        speed = jnp.linalg.norm(ball_v)
        cand_pending_catch = jnp.where(
            clear_possession,
            jnp.bool_(False),
            jnp.where(pass_5_to_3, jnp.bool_(True), state.pending_pass_catch),
        )
        cand_pass53_step = jnp.where(pass_5_to_3, step_count, state.pass_53_step)
        within_catch_win = (step_count - cand_pass53_step) <= PASS_CATCH_WINDOW_STEPS
        near_3bar = (jnp.abs(ball_p[0] - 0.225) <= 0.065) & (ball_p[2] <= 0.035)
        pass_5_to_3_catch = cand_pending_catch & (new_last_team == 1) & within_catch_win & near_3bar & (speed < PASS_CATCH_MAX_SPEED)
        expire_catch = (~within_catch_win) | (new_last_team != 1) | (jnp.abs(ball_p[0] - 0.225) > 0.10)
        next_pending_catch = jnp.where(pass_5_to_3_catch | expire_catch, jnp.bool_(False), cand_pending_catch)

        # Rolling 2.5s skill timestamps (cleared on opponent touch or reserve)
        next_adj_drib_step = jnp.where(
            clear_possession, jnp.int32(-10000), jnp.where(dribble_adj, step_count, state.last_adj_dribble_step)
        )
        next_skip_drib_step = jnp.where(
            clear_possession, jnp.int32(-10000), jnp.where(dribble_skip, step_count, state.last_skip_dribble_step)
        )
        next_pass53_roll_step = jnp.where(
            clear_possession, jnp.int32(-10000), jnp.where(pass_5_to_3, step_count, state.last_pass_53_step)
        )
        next_bank_roll_step = jnp.where(
            clear_possession, jnp.int32(-10000), jnp.where(is_new_sw, step_count, state.last_bank_step)
        )

        win_steps = int(self.cfg.skill_rolling_window_steps)
        goal_adj_drib = home_goal & ((step_count - next_adj_drib_step) <= win_steps)
        goal_skip_drib = home_goal & ((step_count - next_skip_drib_step) <= win_steps)
        goal_pass53 = home_goal & ((step_count - next_pass53_roll_step) <= win_steps)
        goal_bank = home_goal & ((next_wall_bounces >= 1) | ((step_count - next_bank_roll_step) <= win_steps))
        goal_multi_bank = home_goal & (next_wall_bounces >= 2)
        goal_skill_any = goal_adj_drib | goal_skip_drib | goal_pass53 | goal_bank

        # Touch cooldown per rod
        uncooled_mask = rod_hits & ((step_count - state.last_uncooled_rod_step) >= self.cfg.cooldown_steps)
        uncooled_hit = jnp.any(uncooled_mask)
        new_last_uncooled = jnp.where(uncooled_mask, step_count, state.last_uncooled_rod_step)
        touch_cooldown_active = h_touch & (~uncooled_hit)

        # Shot on target
        vx = ball_v[0]
        x = ball_p[0]
        dt_shot = (0.60 - x) / jnp.maximum(vx, 1e-6)
        y_shot = ball_p[1] + ball_v[1] * dt_shot
        shot_on_target = h_touch & (vx >= self.cfg.shot_min_vx) & (x <= 0.60) & (jnp.abs(y_shot) <= self.cfg.shot_target_y)

        # Save block
        pvx = state.prev_ball_vel[0]
        px = state.prev_ball_pos[0]
        dt_save = (-0.60 - px) / jnp.minimum(pvx, -1e-6)
        y_save = state.prev_ball_pos[1] + state.prev_ball_vel[1] * dt_save
        save_block = (
            h_touch
            & (rod_hits[0] | rod_hits[1])
            & (pvx <= self.cfg.save_max_prev_vx)
            & (px >= -0.60)
            & (dt_save >= 0.0)
            & (jnp.abs(y_save) <= self.cfg.save_target_y)
            & (vx > self.cfg.save_min_post_vx)
        )

        own_goal = away_goal & (new_last_team == 1)

        stall_steps = jnp.where(speed < self.cfg.stall_speed_threshold, state.stall_steps + 1, 0)
        ball_stalled = stall_steps >= self.cfg.stall_threshold_steps

        if self.control_rod_idx >= 0:
            rod_spin_cmd = jnp.abs(home_vel_8d[2 * self.control_rod_idx + 1])
            rod_dist = jnp.abs(ball_p[0] - self._home_rod_xs[self.control_rod_idx])
            is_spinning_far = (rod_spin_cmd > self.cfg.spin_spam_threshold) & (rod_dist > self.cfg.spin_spam_ball_dist)
        else:
            rod_spin_cmds = jnp.abs(home_vel_8d[1::2])
            rod_dists = jnp.abs(ball_p[0] - self._home_rod_xs)
            is_spinning_far = jnp.any(
                (rod_spin_cmds > self.cfg.spin_spam_threshold) & (rod_dists > self.cfg.spin_spam_ball_dist)
            )
        spin_spam_steps = jnp.where(
            is_spinning_far,
            state.spin_spam_steps + 1,
            0,
        )
        spin_spam = spin_spam_steps >= self.cfg.spin_spam_steps

        # AnnealedRewardEngine parity + Skill Drill / Goal-Gated Gameplay Rewards
        ap = jnp.clip(jnp.asarray(anneal_progress, dtype=jnp.float32), 0.0, 1.0)
        scale = 1.0 - ap * (1.0 - self.cfg.min_shaping_scale)
        progress_sign = -1.0 if (self.task == "C" and self.control_rod_idx < 0) else 1.0

        track_rod = self.control_rod_idx if self.control_rod_idx >= 0 else 3
        track_error = self._track_error(data_next, track_rod)

        r_progress = scale * progress_sign * self.cfg.ball_progress * (ball_p[0] - state.prev_ball_x)
        r_track = scale * self.cfg.ball_track * (state.prev_track_error - track_error)
        r_touch = jnp.where(h_touch & (~touch_cooldown_active), scale * self.cfg.touch, 0.0)
        r_touch_fwd = jnp.where(h_touch, scale * self.cfg.touch_forward * jnp.maximum(0.0, vx), 0.0)
        r_shot = jnp.where(shot_on_target, scale * self.cfg.shot_on_target, 0.0)
        r_save = jnp.where(save_block, scale * self.cfg.save_block, 0.0)
        r_pass = jnp.where(pass_completed, scale * self.cfg.pass_completed, 0.0)

        oob_home_fault = oob & (new_last_team == 1)
        oob_away_fault = oob & (new_last_team == 2)

        r_goal_h = jnp.where(home_goal, self.cfg.goal_home, 0.0)
        if float(self.cfg.own_goal_penalty) != 0.0:
            r_goal_a = jnp.where(away_goal & (~own_goal), self.cfg.goal_away, 0.0)
        else:
            r_goal_a = jnp.where(away_goal, self.cfg.goal_away, 0.0)
        if self.cfg.oob_fault_loss:
            r_oob = jnp.where(
                oob_home_fault,
                self.cfg.goal_away - abs(self.cfg.oob_extra_penalty),
                jnp.where(oob_away_fault, self.cfg.goal_home, jnp.where(oob, -abs(self.cfg.oob_penalty), 0.0)),
            )
        else:
            r_oob = jnp.where(oob, -abs(self.cfg.oob_penalty), 0.0)
        r_timeout = jnp.where(is_timeout, -abs(self.cfg.timeout_penalty), 0.0)
        stall_cond = (ball_stalled & home_reach) if self.cfg.stall_penalty_reachable_only else ball_stalled
        r_stall = jnp.where(stall_cond, -abs(self.cfg.stall_penalty), 0.0)
        r_stall_fault = jnp.where(
            home_stall_fault,
            -jnp.float32(abs(self.cfg.reachable_stall_fault_penalty)),
            jnp.float32(0.0),
        )
        r_dead_ball_stall = jnp.where(
            home_dead_ball_stall,
            -jnp.float32(abs(self.cfg.dead_ball_stall_penalty)),
            jnp.float32(0.0),
        )
        r_spam = jnp.where(spin_spam, -abs(self.cfg.spin_spam_penalty), 0.0)
        r_own = jnp.where(own_goal, -abs(self.cfg.own_goal_penalty), 0.0)
        r_airborne = jnp.where(
            (new_last_team == 1) & (ball_p[2] > 0.08),
            -abs(self.cfg.airborne_penalty),
            0.0,
        )

        dt_ctrl = jnp.float32(float(self.cfg.frame_skip) * float(self.mj_model.opt.timestep))
        home_rods_next = self._read_rod_states(data_next, "home")
        if self.control_rod_idx >= 0:
            r_sv = jnp.abs(home_rods_next[self.control_rod_idx, 2])
            r_wv = jnp.abs(home_rods_next[self.control_rod_idx, 3])
            rod_far = (jnp.abs(ball_p[0] - self._home_rod_xs[self.control_rod_idx]) > self.cfg.no_contact_spin_dist) & (~rod_hits[self.control_rod_idx])
            r_wv_far = jnp.where(rod_far, r_wv, jnp.float32(0.0))
        else:
            r_sv = jnp.sum(jnp.abs(home_rods_next[:, 2]))
            r_wv = jnp.sum(jnp.abs(home_rods_next[:, 3]))
            rods_far = (jnp.abs(ball_p[0] - self._home_rod_xs) > self.cfg.no_contact_spin_dist) & (~rod_hits)
            r_wv_far = jnp.sum(jnp.where(rods_far, jnp.abs(home_rods_next[:, 3]), jnp.float32(0.0)))
        delta_slide = r_sv * dt_ctrl
        delta_spin = r_wv * dt_ctrl
        delta_far_spin = r_wv_far * dt_ctrl
        r_move = -(
            jnp.float32(abs(self.cfg.move_slide_penalty)) * delta_slide
            + jnp.float32(abs(self.cfg.move_spin_penalty)) * delta_spin
            + jnp.float32(abs(self.cfg.no_contact_spin_penalty)) * delta_far_spin
        )
        r_switch = jnp.where(
            charged_switch,
            -jnp.float32(abs(self.cfg.pair_switch_penalty)),
            jnp.float32(0.0),
        )
        thresh_rad = jnp.float32(math.radians(abs(self.cfg.upright_rod_angle_deg)))
        home_spins = wrap_pi_jax(
            home_rods_next[self.control_rod_idx, 1]
            if self.control_rod_idx >= 0
            else home_rods_next[:, 1]
        )
        upright_rod_s = jnp.sum((jnp.abs(home_spins) > thresh_rad).astype(jnp.float32)) * dt_ctrl
        early_upright_scale = jnp.clip(
            1.0 - ap / jnp.float32(max(float(self.cfg.upright_rod_anneal_end), 1e-6)),
            0.0,
            1.0,
        )
        r_upright = -jnp.float32(abs(self.cfg.upright_rod_penalty)) * early_upright_scale * upright_rod_s

        # Smoothness & anti-twitch penalties: ||Delta a||^2, spin zero-crossing, idle-rod
        delta_a = home_vel_8d - state.prev_home_vel
        delta_a_sq = jnp.sum(delta_a * delta_a)
        delta_a_l2 = jnp.sqrt(jnp.maximum(delta_a_sq, jnp.float32(1e-12)))
        r_action_rate = -jnp.float32(abs(self.cfg.action_rate_penalty)) * delta_a_sq

        spin_cmd_curr = home_vel_8d[1::2]
        spin_cmd_prev = state.prev_home_vel[1::2]
        zc_mask = (spin_cmd_curr * spin_cmd_prev < 0.0) & (jnp.abs(spin_cmd_curr) > 0.05) & (jnp.abs(spin_cmd_prev) > 0.05)
        r_zero_cross = -jnp.float32(abs(self.cfg.spin_zero_cross_penalty)) * jnp.sum(zc_mask.astype(jnp.float32))

        cmds_4x2 = home_vel_8d.reshape(4, 2)
        if self.control_rod_idx >= 0:
            idle_mask = jnp.arange(4) == self.control_rod_idx
            idle_far = (jnp.abs(ball_p[0] - self._home_rod_xs) > self.cfg.no_contact_spin_dist) & (~rod_hits) & idle_mask
        else:
            idle_far = (jnp.abs(ball_p[0] - self._home_rod_xs) > self.cfg.no_contact_spin_dist) & (~rod_hits)
        idle_cmd_sq = jnp.sum(jnp.where(idle_far, cmds_4x2[:, 0] ** 2 + cmds_4x2[:, 1] ** 2, jnp.float32(0.0)))
        r_idle_rod = -jnp.float32(abs(self.cfg.idle_rod_penalty)) * idle_cmd_sq

        # Soft-trap reward (capped once per possession)
        trap_max_spd = jnp.float32(max(float(self.cfg.trap_max_speed), 1e-6))
        trap_max_rel = jnp.float32(max(float(self.cfg.trap_max_rel_speed), 1e-6))
        touch_rod_idx = jnp.clip(any_rod_idx, 0, 3)
        touch_v_slide = home_rods_next[touch_rod_idx, 2]
        touch_v_spin = home_rods_next[touch_rod_idx, 3]
        v_foot_x = touch_v_spin * jnp.float32(-0.060375)
        v_foot_y = touch_v_slide
        rel_speed = jnp.hypot(ball_v[0] - v_foot_x, ball_v[1] - v_foot_y)
        v_ball_term = jnp.clip(1.0 - speed / trap_max_spd, 0.0, 1.0)
        rel_term = jnp.clip(1.0 - rel_speed / trap_max_rel, 0.0, 1.0)
        trap_quality = jnp.float32(0.5) * (v_ball_term + rel_term)

        base_trapped = jnp.where(clear_possession, jnp.bool_(False), state.possession_trapped)
        is_post_contact_trap = h_touch & (speed < trap_max_spd)
        emit_soft_trap = is_post_contact_trap & (~base_trapped)
        r_soft_trap = jnp.where(
            emit_soft_trap,
            scale * jnp.float32(self.cfg.soft_trap_reward) * trap_quality,
            jnp.float32(0.0),
        )
        next_possession_trapped = base_trapped | emit_soft_trap

        # Lateral ball-carry shaping while in home possession
        poss_rod_idx = jnp.clip(new_last_home_rod, 0, 3)
        poss_rod_x = self._home_rod_xs[poss_rod_idx]
        poss_v_slide = home_rods_next[poss_rod_idx, 2]
        in_poss_near = (new_last_team == 1) & (new_last_home_rod >= 0) & (jnp.abs(ball_p[0] - poss_rod_x) <= 0.065)
        dy_ball = jnp.abs(ball_p[1] - state.prev_ball_y)
        carry_align = jnp.clip(1.0 - jnp.abs(ball_v[1] - poss_v_slide) / jnp.maximum(jnp.abs(poss_v_slide), 0.25), 0.0, 1.0)
        carry_active = in_poss_near & (jnp.abs(poss_v_slide) > 0.05) & ((ball_v[1] * poss_v_slide) > 0.0)
        r_carry = jnp.where(
            carry_active,
            scale * jnp.float32(self.cfg.carry_reward) * carry_align * dy_ball,
            jnp.float32(0.0),
        )

        # Track lateral 3-bar carry (> 4cm) and 5->3 pass catch for goal-gated tactical_finish_bonus (1.0s window)
        on_3bar_carry = carry_active & (poss_rod_idx == 3)
        carry_3bar_dist = jnp.where(
            clear_possession | (new_last_home_rod != 3),
            jnp.float32(0.0),
            state.carry_3bar_dist + jnp.where(on_3bar_carry, dy_ball, jnp.float32(0.0)),
        )
        last_3bar_carry_step = jnp.where(
            carry_3bar_dist >= jnp.float32(0.04),
            step_count,
            state.last_3bar_carry_step,
        )
        last_pass_53_catch_step = jnp.where(
            pass_5_to_3_catch,
            step_count,
            state.last_pass_53_catch_step,
        )
        tactical_win_steps = jnp.int32(max(1, int(round(1.0 / max(float(self.cfg.frame_skip) * float(self.mj_model.opt.timestep), 1e-6)))))
        tactical_finish_goal = home_goal & (
            ((step_count - last_3bar_carry_step) <= tactical_win_steps)
            | ((step_count - last_pass_53_catch_step) <= tactical_win_steps)
        )
        r_tactical_finish = jnp.where(
            tactical_finish_goal,
            jnp.float32(self.cfg.tactical_finish_bonus),
            jnp.float32(0.0),
        )

        r_reg = (
            self.cfg.alive
            + r_oob
            + r_timeout
            + r_stall
            + r_stall_fault
            + r_dead_ball_stall
            + r_spam
            + r_own
            + r_airborne
            + r_move
            + r_switch
            + r_upright
            + r_action_rate
            + r_zero_cross
            + r_idle_rod
        )

        prev_drib_total = state.ep_dribble_adj + state.ep_dribble_skip
        step_drib = dribble_adj | dribble_skip
        ep_bank_shaped_next = state.ep_bank_shaped

        if self.task_mode == "game_skilled":
            # Strict Goal-Gated Bonus Rule: 0.0 immediate per-touch dribbling reward in gameplay.
            drib_goal_bonus = jnp.where(goal_skip_drib, 0.50, jnp.where(goal_adj_drib, 0.35, 0.0))
            pb_goal_bonus = jnp.where(goal_pass53 | goal_bank, 0.40, 0.0)
            r_skill_goal = jnp.where(home_goal, drib_goal_bonus + pb_goal_bonus, 0.0) + r_tactical_finish
            reward = (
                r_progress
                + r_track
                + r_shot
                + r_save
                + r_soft_trap
                + r_carry
                + r_goal_h
                + r_skill_goal
                + r_goal_a
                + r_reg
            ).astype(jnp.float32)
        elif self.task_mode == "drill_dribble":
            # Cap transfer shaping to at most 2 debounced transfers per episode (+0.25 t1, +0.35 t2, +0.15 skip, 0.0 for t3+)
            r_t1 = jnp.where(step_drib & (prev_drib_total == 0), 0.25, 0.0)
            r_t2 = jnp.where(step_drib & (prev_drib_total == 1), 0.35, 0.0)
            r_skip_b = jnp.where(dribble_skip & (prev_drib_total < 2), 0.15, 0.0)
            r_drill_goal = jnp.where(home_goal, 1.50, 0.0)
            reward = (
                0.25 * (r_progress + r_shot)
                + r_t1
                + r_t2
                + r_skip_b
                + r_soft_trap
                + r_carry
                + r_drill_goal
                + r_goal_a
                + r_reg
            ).astype(jnp.float32)
        elif self.task_mode == "drill_bank":
            # Reward goals with >=1 sidewall bounce (+1.5, +2.0 for >=2), 0.0 for straight goals
            r_bank_goal = jnp.where(
                home_goal,
                jnp.where(next_wall_bounces >= 2, 2.00, jnp.where(next_wall_bounces == 1, 1.50, 0.0)),
                0.0,
            )
            first_fwd_bank = is_new_sw & (vx > 0.45) & (state.ep_bank_shaped == 0)
            ep_bank_shaped_next = state.ep_bank_shaped + jnp.int32(first_fwd_bank)
            r_bank_shape = jnp.where(first_fwd_bank, scale * 0.10, 0.0)
            reward = (r_bank_goal + r_bank_shape + r_soft_trap + r_carry + r_goal_a + r_reg).astype(jnp.float32)
        elif self.task_mode == "drill_pass":
            # Clean 5->3 pass + kinetic energy damping (|v_ball| < 0.35 m/s) on 3-bar reception + finish
            r_p53 = jnp.where(pass_5_to_3 & (state.ep_pass_5_to_3 == 0), 0.60, 0.0)
            r_c53 = jnp.where(
                pass_5_to_3_catch & (state.ep_pass_5_to_3_catch == 0),
                0.75 + 0.25 * jnp.clip(1.0 - speed / PASS_CATCH_MAX_SPEED, 0.0, 1.0),
                0.0,
            )
            had_pass = (state.ep_pass_5_to_3 + jnp.int32(pass_5_to_3)) > 0
            r_pass_goal = jnp.where(home_goal, jnp.where(had_pass, 1.50, 0.20), 0.0)
            reward = (0.20 * r_progress + r_p53 + r_c53 + r_soft_trap + r_carry + r_pass_goal + r_goal_a + r_reg).astype(jnp.float32)
        else:
            # game_baseline: pure game rewards without skill bonuses (matching game_skilled non-skill terms)
            reward = (
                r_progress
                + r_track
                + r_touch
                + r_touch_fwd
                + r_shot
                + r_save
                + r_pass
                + r_soft_trap
                + r_carry
                + r_goal_h
                + r_goal_a
                + r_reg
            ).astype(jnp.float32)

        terminated = home_goal | away_goal | oob
        truncated = (step_count >= self.cfg.max_episode_steps) & (~terminated)
        done = terminated | truncated

        ep_return = state.ep_return + reward
        ep_touch_count = state.ep_touch_count + jnp.where(
            rod_hits[self.control_rod_idx] if self.control_rod_idx >= 0 else h_touch, 1, 0
        )
        ep_save_block = state.ep_save_block + jnp.int32(save_block)
        ep_shot_on_target = state.ep_shot_on_target + jnp.int32(shot_on_target)
        ep_pass_completed = state.ep_pass_completed + jnp.int32(pass_completed)
        ep_own_goal = state.ep_own_goal + jnp.int32(own_goal)
        ep_spin_spam = state.ep_spin_spam + jnp.int32(spin_spam & (~state.prev_spin_spam))
        ep_pair_switches = state.ep_pair_switches + jnp.int32(charged_switch)

        ep_dribble_adj = state.ep_dribble_adj + jnp.int32(dribble_adj)
        ep_dribble_skip = state.ep_dribble_skip + jnp.int32(dribble_skip)
        ep_dribble_3bar_12 = state.ep_dribble_3bar_12 + jnp.int32(dribble_3bar_12)
        ep_dribble_3bar_23 = state.ep_dribble_3bar_23 + jnp.int32(dribble_3bar_23)
        ep_dribble_3bar_13 = state.ep_dribble_3bar_13 + jnp.int32(dribble_3bar_13)
        ep_dribble_5bar = state.ep_dribble_5bar + jnp.int32(dribble_5bar)
        ep_pass_5_to_3 = state.ep_pass_5_to_3 + jnp.int32(pass_5_to_3)
        ep_pass_5_to_3_catch = state.ep_pass_5_to_3_catch + jnp.int32(pass_5_to_3_catch)
        ep_sidewall_bounces = state.ep_sidewall_bounces + jnp.int32(is_new_sw)
        ep_max_shot_wall_bounces = jnp.maximum(state.ep_max_shot_wall_bounces, next_wall_bounces)
        ep_goal_adj_dribble = state.ep_goal_adj_dribble + jnp.int32(goal_adj_drib)
        ep_goal_skip_dribble = state.ep_goal_skip_dribble + jnp.int32(goal_skip_drib)
        ep_goal_pass_53 = state.ep_goal_pass_53 + jnp.int32(goal_pass53)
        ep_goal_bank = state.ep_goal_bank + jnp.int32(goal_bank)
        ep_goal_multi_bank = state.ep_goal_multi_bank + jnp.int32(goal_multi_bank)
        ep_skill_assisted_goal = state.ep_skill_assisted_goal + jnp.int32(goal_skill_any)
        ep_home_possession_steps = state.ep_home_possession_steps + jnp.int32(new_last_team == 1)
        ep_trap_count = state.ep_trap_count + jnp.int32(is_post_contact_trap)
        ep_home_touch_events = state.ep_home_touch_events + jnp.int32(h_touch)
        new_poss_seg = (new_last_team == 1) & (state.last_team_touch != 1)
        ep_possession_segments = state.ep_possession_segments + jnp.int32(new_poss_seg)

        obs_raw_next = self.get_obs(data_next, k_obs, active_pair=eff_pair, pair_cooldown=next_cooldown)
        new_obs_buf = jnp.concatenate([obs_raw_next[None, :], state.obs_delay_buf[:3]], axis=0)
        obs_running = self._pack_latency_obs(
            new_obs_buf, state.obs_delay_steps, new_act_buf, slide_filtered, spin_filtered
        )

        running_state = MJXEnvState(
            data=data_next,
            rng=k_next,
            step_count=step_count,
            ep_return=ep_return,
            ep_touch_count=ep_touch_count,
            last_team_touch=new_last_team,
            last_home_rod=new_last_home_rod,
            last_uncooled_rod_step=new_last_uncooled,
            prev_ball_pos=ball_p,
            prev_ball_vel=ball_v,
            prev_ball_x=ball_p[0],
            prev_track_error=track_error,
            stall_steps=stall_steps,
            spin_spam_steps=spin_spam_steps,
            prev_stalled=ball_stalled,
            prev_spin_spam=spin_spam,
            ep_save_block=ep_save_block,
            ep_shot_on_target=ep_shot_on_target,
            ep_pass_completed=ep_pass_completed,
            ep_own_goal=ep_own_goal,
            ep_spin_spam=ep_spin_spam,
            home_strike_phase=new_h_phase,
            home_cock_steps=new_h_csteps,
            away_strike_phase=(
                state.away_strike_phase if new_away_strike_phase is None else new_away_strike_phase
            ),
            away_cock_steps=(
                state.away_cock_steps if new_away_cock_steps is None else new_away_cock_steps
            ),
            ctrl_scale=state.ctrl_scale,
            dead_ball_steps=dead_ball_steps,
            ep_slide_m=state.ep_slide_m + delta_slide,
            ep_spin_rad=state.ep_spin_rad + delta_spin,
            active_pair=eff_pair,
            pair_cooldown=next_cooldown,
            ep_pair_switches=ep_pair_switches,
            away_active_pair=(
                state.away_active_pair if new_away_active_pair is None else new_away_active_pair
            ),
            away_pair_cooldown=(
                state.away_pair_cooldown if new_away_pair_cooldown is None else new_away_pair_cooldown
            ),
            ep_dead_reserves=ep_dead_reserves,
            ep_dead_reserves_gap=ep_dead_reserves_gap,
            ep_dead_reserves_home=ep_dead_reserves_home,
            ep_dead_reserves_away=ep_dead_reserves_away,
            ep_home_dead_ball_resets=ep_home_dead_ball_resets,
            obs_delay_buf=new_obs_buf,
            act_delay_buf=new_act_buf,
            obs_delay_steps=state.obs_delay_steps,
            act_delay_steps=state.act_delay_steps,
            last_fig_rod=next_last_fig_rod,
            last_fig_idx=next_last_fig_idx,
            last_fig_step=next_last_fig_step,
            last_fig_ball_xy=next_last_fig_xy,
            last_sidewall_id=next_last_sw_id,
            last_sidewall_step=next_last_sw_step,
            wall_contacts_after_home_touch=next_wall_bounces,
            pending_pass_catch=next_pending_catch,
            pass_53_step=cand_pass53_step,
            last_adj_dribble_step=next_adj_drib_step,
            last_skip_dribble_step=next_skip_drib_step,
            last_pass_53_step=next_pass53_roll_step,
            last_bank_step=next_bank_roll_step,
            ep_dribble_adj=ep_dribble_adj,
            ep_dribble_skip=ep_dribble_skip,
            ep_dribble_3bar_12=ep_dribble_3bar_12,
            ep_dribble_3bar_23=ep_dribble_3bar_23,
            ep_dribble_3bar_13=ep_dribble_3bar_13,
            ep_dribble_5bar=ep_dribble_5bar,
            ep_pass_5_to_3=ep_pass_5_to_3,
            ep_pass_5_to_3_catch=ep_pass_5_to_3_catch,
            ep_sidewall_bounces=ep_sidewall_bounces,
            ep_max_shot_wall_bounces=ep_max_shot_wall_bounces,
            ep_bank_shaped=ep_bank_shaped_next,
            ep_goal_adj_dribble=ep_goal_adj_dribble,
            ep_goal_skip_dribble=ep_goal_skip_dribble,
            ep_goal_pass_53=ep_goal_pass_53,
            ep_goal_bank=ep_goal_bank,
            ep_goal_multi_bank=ep_goal_multi_bank,
            ep_skill_assisted_goal=ep_skill_assisted_goal,
            ep_home_possession_steps=ep_home_possession_steps,
            prev_home_vel=home_vel_8d,
            prev_slide_cmd=slide_filtered,
            prev_spin_cmd=spin_filtered,
            possession_trapped=next_possession_trapped,
            ep_trap_count=ep_trap_count,
            ep_home_touch_events=ep_home_touch_events,
            ep_possession_segments=ep_possession_segments,
            prev_ball_y=ball_p[1],
            carry_3bar_dist=carry_3bar_dist,
            last_3bar_carry_step=last_3bar_carry_step,
            last_pass_53_catch_step=last_pass_53_catch_step,
        )

        # Auto-reset branch for terminated/truncated environments
        reset_state, reset_obs = self.reset(k_reset)

        next_state = jax.tree.map(lambda r_s, c_s: jnp.where(done, r_s, c_s), reset_state, running_state)
        next_obs = jnp.where(done, reset_obs, obs_running)

        metrics = {
            "done": done.astype(jnp.float32),
            "home_goal": home_goal.astype(jnp.float32),
            "away_goal": away_goal.astype(jnp.float32),
            "oob": oob.astype(jnp.float32),
            "oob_home_fault": oob_home_fault.astype(jnp.float32),
            "oob_away_fault": oob_away_fault.astype(jnp.float32),
            "ep_return": ep_return,
            "ep_len": step_count.astype(jnp.float32),
            "touched": (ep_touch_count > 0).astype(jnp.float32),
            "save_block": (ep_save_block > 0).astype(jnp.float32),
            "shot_on_target": (ep_shot_on_target > 0).astype(jnp.float32),
            "pass_completed": (ep_pass_completed > 0).astype(jnp.float32),
            "own_goal": (ep_own_goal > 0).astype(jnp.float32),
            "spin_spam": (ep_spin_spam > 0).astype(jnp.float32),
            "ep_slide_m": state.ep_slide_m + delta_slide,
            "ep_spin_rad": state.ep_spin_rad + delta_spin,
            "ep_pair_switches": ep_pair_switches.astype(jnp.float32),
            "home_reachable_stall_fault": home_stall_fault.astype(jnp.float32),
            "ep_dead_reserves": ep_dead_reserves.astype(jnp.float32),
            "ep_dead_reserves_gap": ep_dead_reserves_gap.astype(jnp.float32),
            "ep_dead_reserves_home": ep_dead_reserves_home.astype(jnp.float32),
            "ep_dead_reserves_away": ep_dead_reserves_away.astype(jnp.float32),
            "home_dead_ball_resets": ep_home_dead_ball_resets.astype(jnp.float32),
            "dribble_adj": (ep_dribble_adj > 0).astype(jnp.float32),
            "dribble_skip": (ep_dribble_skip > 0).astype(jnp.float32),
            "dribble_3bar_12": (ep_dribble_3bar_12 > 0).astype(jnp.float32),
            "dribble_3bar_23": (ep_dribble_3bar_23 > 0).astype(jnp.float32),
            "dribble_3bar_13": (ep_dribble_3bar_13 > 0).astype(jnp.float32),
            "dribble_5bar": (ep_dribble_5bar > 0).astype(jnp.float32),
            "ep_dribble_total": (ep_dribble_adj + ep_dribble_skip).astype(jnp.float32),
            "pass_5_to_3": (ep_pass_5_to_3 > 0).astype(jnp.float32),
            "pass_5_to_3_catch": (ep_pass_5_to_3_catch > 0).astype(jnp.float32),
            "sidewall_bounce": (ep_sidewall_bounces > 0).astype(jnp.float32),
            "goal_adj_dribble": (ep_goal_adj_dribble > 0).astype(jnp.float32),
            "goal_skip_dribble": (ep_goal_skip_dribble > 0).astype(jnp.float32),
            "goal_pass_53": (ep_goal_pass_53 > 0).astype(jnp.float32),
            "goal_bank": (ep_goal_bank > 0).astype(jnp.float32),
            "goal_multi_bank": (ep_goal_multi_bank > 0).astype(jnp.float32),
            "skill_assisted_goal": (ep_skill_assisted_goal > 0).astype(jnp.float32),
            "tactical_finish_goal": tactical_finish_goal.astype(jnp.float32),
            "home_possession_s": ep_home_possession_steps.astype(jnp.float32) * dt_ctrl,
            "trap_rate": ep_trap_count.astype(jnp.float32) / jnp.maximum(ep_home_touch_events.astype(jnp.float32), jnp.float32(1.0)),
            "mean_possession_duration": (ep_home_possession_steps.astype(jnp.float32) * dt_ctrl)
            / jnp.maximum(ep_possession_segments.astype(jnp.float32), jnp.float32(1.0)),
            "step_delta_a_l2": delta_a_l2,
        }
        return next_state, next_obs, reward, done, metrics
