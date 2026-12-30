"""Pure-JAX batched opponent policies for GPU MuJoCo MJX training and self-play."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from sim.mjx.env import (
    DEFAULT_FIGURE_VALID,
    DEFAULT_FIGURE_YS_PAD,
    DEFAULT_ROD_XS_ARR,
    DEFAULT_SLIDE_LIMITS_ARR,
    PAIR_MASKS_4_JAX,
    PAIR_MASKS_8_JAX,
    apply_action_mode_to_vel,
    mirror_action_from_away,
    mirror_obs_for_away,
    wrap_pi_jax,
)

_ROD_XS = jnp.asarray(DEFAULT_ROD_XS_ARR, dtype=jnp.float32)
_SLIDE_LIMS = jnp.asarray(DEFAULT_SLIDE_LIMITS_ARR, dtype=jnp.float32)
_FIG_YS = jnp.asarray(DEFAULT_FIGURE_YS_PAD, dtype=jnp.float32)
_FIG_VALID = jnp.asarray(DEFAULT_FIGURE_VALID, dtype=bool)


def zero_opponent(obs_50d: jax.Array, rng: jax.Array) -> jax.Array:
    """Zero-action stationary opponent."""
    del rng
    return jnp.zeros(obs_50d.shape[:-1] + (8,), dtype=jnp.float32)


def scripted_opponent(obs_50d: jax.Array, rng: jax.Array) -> jax.Array:
    """Pure-JAX equivalent of ScriptedAwayPolicy (lateral track + spin when ball_x > 0)."""
    ball_x = obs_50d[..., 0]
    ball_y = obs_50d[..., 1]
    away_rods = obs_50d[..., 26:46].reshape(obs_50d.shape[:-1] + (4, 5))
    slides = away_rods[..., 0]

    slide_cmds = jnp.clip((ball_y[..., None] - slides) * 4.0, -1.0, 1.0)
    rand_sign = jnp.where(jax.random.uniform(rng, ball_x.shape) < 0.5, -1.0, 1.0)
    spin_val = jnp.where(ball_x > 0.0, 0.6 * rand_sign, 0.0)
    spin_cmds = jnp.broadcast_to(spin_val[..., None], slide_cmds.shape)
    return jnp.stack([slide_cmds, spin_cmds], axis=-1).reshape(obs_50d.shape[:-1] + (8,)).astype(jnp.float32)


def _best_slide_for_y_jax(rod_idx: int, target_y: jax.Array, cur_slide: jax.Array) -> jax.Array:
    lo, hi = _SLIDE_LIMS[rod_idx, 0], _SLIDE_LIMS[rod_idx, 1]
    figs = _FIG_YS[rod_idx]
    valid = _FIG_VALID[rod_idx]
    s_req = jnp.clip(target_y[..., None] - figs, lo, hi)
    err = jnp.abs(target_y[..., None] - (figs + s_req))
    cost = err + 1e-3 * jnp.abs(s_req - cur_slide[..., None]) + 1e-4 * jnp.abs(s_req)
    cost = jnp.where(valid, cost, 1e9)
    best_i = jnp.argmin(cost, axis=-1)
    return jnp.take_along_axis(s_req, best_i[..., None], axis=-1)[..., 0]


def _predict_intercept_y_jax(
    bx: jax.Array,
    by: jax.Array,
    bvx: jax.Array,
    bvy: jax.Array,
    target_x: jax.Array,
    *,
    y_bound: float = 0.322,
    restitution: float = 0.65,
    max_time: float = 1.0,
    max_bounces: int = 4,
) -> tuple[jax.Array, jax.Array]:
    """Branchless multi-bounce wall-reflection intercept predictor using triangle-wave unfolding."""
    approaching = ((target_x - bx) * bvx) > 0.0
    dt_raw = jnp.where(jnp.abs(bvx) > 1e-4, (target_x - bx) / jnp.where(jnp.abs(bvx) > 1e-4, bvx, 1.0), 1e6)
    will_reach = approaching & (dt_raw >= 0.0) & (dt_raw <= max_time)
    dt = jnp.clip(dt_raw, 0.0, max_time)

    # Unfolded y position + reflection parity
    y_unfolded = by + bvy * dt
    period = 2.0 * y_bound
    shifted = y_unfolded + y_bound
    n_bounces = jnp.floor(shifted / period)
    rem = shifted - n_bounces * period
    odd = (jnp.abs(n_bounces) % 2.0) > 0.5
    # Damped bounce approximation: clamp bounce count & apply restitution to lateral overshoot
    y_folded = jnp.where(odd, y_bound - rem, -y_bound + rem)
    damp = restitution ** jnp.minimum(jnp.abs(n_bounces), float(max_bounces))
    y_pred = jnp.clip(y_folded * damp + (1.0 - damp) * 0.0, -y_bound, y_bound)
    return will_reach, jnp.where(will_reach, y_pred, by)


def _hold_spin_jax(target_rel_spin: jax.Array, spin: jax.Array, spin_v: jax.Array, max_cmd: float = 0.85) -> jax.Array:
    err = wrap_pi_jax(target_rel_spin - spin)
    return jnp.clip(4.0 * err - 0.12 * spin_v, -max_cmd, max_cmd)


def sample_classical_style(rng: jax.Array, batch_shape: tuple[int, ...]) -> jax.Array:
    """Sample per-episode opponent style vectors (..., 6) for randomized classical play.

    Dimensions:
      0: kp_scale in [0.75, 1.25] (reaction speed / PD stiffness)
      1: power_scale in [0.70, 1.15] (shot/clear power)
      2: aim_bias in [-0.08, +0.08] (lateral goal aim preference)
      3: aggression in [-0.20, +0.20] (negative = defensive camp, positive = upfield press)
      4: strike_win_delta in [-0.012, +0.012] (early vs deep strike window timing)
      5: lift_toggle in {0.0, 1.0} (front-rod lift tendency)
    """
    k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
    kp_scale = jax.random.uniform(k1, batch_shape, minval=0.75, maxval=1.25, dtype=jnp.float32)
    power_scale = jax.random.uniform(k2, batch_shape, minval=0.70, maxval=1.15, dtype=jnp.float32)
    aim_bias = jax.random.uniform(k3, batch_shape, minval=-0.08, maxval=0.08, dtype=jnp.float32)
    aggression = jax.random.uniform(k4, batch_shape, minval=-0.20, maxval=0.20, dtype=jnp.float32)
    strike_win_delta = jax.random.uniform(k5, batch_shape, minval=-0.012, maxval=0.012, dtype=jnp.float32)
    lift_toggle = (jax.random.uniform(k6, batch_shape, dtype=jnp.float32) > 0.5).astype(jnp.float32)
    return jnp.stack([kp_scale, power_scale, aim_bias, aggression, strike_win_delta, lift_toggle], axis=-1)


def classical_lite_opponent(
    obs_50d: jax.Array,
    rng: jax.Array,
    *,
    difficulty: str = "medium",
    v_slide_max: float = 1.5,
    w_spin_max: float = 40.0,
    max_active_rods: int = 2,
    opp_style: jax.Array | None = None,
) -> jax.Array:
    """Vectorized pure-JAX Classical AI opponent (easy | medium | hard)."""
    del rng
    diff = str(difficulty).strip().lower()
    if diff == "easy":
        kp_phys, kd_phys, power, max_bounces, use_lift = 5.4, 0.45, 0.40, 0, False
    elif diff in ("med", "medium"):
        kp_phys, kd_phys, power, max_bounces, use_lift = 9.6, 0.50, 0.55, 1, False
    elif diff == "hard":
        kp_phys, kd_phys, power, max_bounces, use_lift = 13.5, 0.55, 0.60, 4, True
    else:
        raise ValueError(f"Unknown classical_lite difficulty {difficulty!r}")

    kp_base = kp_phys / max(v_slide_max, 1e-3)
    kd_base = kd_phys / max(v_slide_max, 1e-3)
    if opp_style is not None:
        kp_scale = opp_style[..., 0]
        kp = kp_base * kp_scale
        kd = kd_base * jnp.sqrt(jnp.maximum(kp_scale, 1e-3))
        power_eff = jnp.clip(power * opp_style[..., 1], 0.25, 0.72)
        aim_bias = opp_style[..., 2]
        aggression = opp_style[..., 3]
        strike_win_hi = 0.045 + opp_style[..., 4]
        if diff == "hard":
            use_lift_eff: Any = opp_style[..., 5] > 0.5
        elif diff in ("med", "medium"):
            use_lift_eff = opp_style[..., 5] > 0.7
        else:
            use_lift_eff = False
    else:
        kp = kp_base
        kd = kd_base
        power_eff = power
        aim_bias = 0.0
        aggression = None
        strike_win_hi = 0.045
        use_lift_eff = use_lift

    m_obs = mirror_obs_for_away(obs_50d)
    bx = m_obs[..., 0]
    by = m_obs[..., 1]
    bz = m_obs[..., 2]
    bvx = m_obs[..., 3]
    bvy = m_obs[..., 4]
    rods_5 = m_obs[..., 6:26].reshape(obs_50d.shape[:-1] + (4, 5))

    slides = rods_5[..., 0]
    spins = jnp.arctan2(rods_5[..., 1], rods_5[..., 2])
    slide_vs = rods_5[..., 3]
    spin_vs = rods_5[..., 4]

    # Open goal corner selection for hard tier (+ optional style aim bias)
    opp_gk_slide = m_obs[..., 26]
    if diff == "hard":
        open_goal_y = jnp.where(opp_gk_slide >= 0.0, -0.075, 0.075)
    else:
        open_goal_y = jnp.zeros_like(by)
    if opp_style is not None:
        open_goal_y = jnp.clip(open_goal_y + aim_bias, -0.095, 0.095)

    actions = []
    for r_idx in range(4):
        rx = _ROD_XS[r_idx]
        s = slides[..., r_idx]
        sp = spins[..., r_idx]
        sv = slide_vs[..., r_idx]
        wv = spin_vs[..., r_idx]

        rel_x = bx - rx
        figs = _FIG_YS[r_idx] + s[..., None]
        fig_dists = jnp.where(_FIG_VALID[r_idx], jnp.abs(figs - by[..., None]), 1e9)
        lat_err = jnp.min(fig_dists, axis=-1)

        will_reach, y_int = _predict_intercept_y_jax(
            bx, by, bvx, bvy, rx, max_bounces=max_bounces, max_time=1.0
        )

        # Threat cone ray to defended goal (-0.60)
        denom = jnp.where(jnp.abs(bx - (-0.60)) > 1e-4, bx - (-0.60), 1.0)
        t_ray = jnp.clip((rx - (-0.60)) / denom, 0.0, 1.0)
        anchor_y = jnp.clip(0.25 * by, -0.05, 0.05)
        ray_y = anchor_y + t_ray * (by - anchor_y)
        defend_y = jnp.where(
            (rel_x > -0.01) & (bvx < -0.05) & will_reach,
            y_int,
            jnp.where(rel_x > 0.0, ray_y, jnp.clip(by, -0.10, 0.10)),
        )

        # Should lift out of way if ball is coming fast from behind?
        should_lift = use_lift_eff & (r_idx >= 1) & (rel_x < -0.06) & (bvx > (0.35 + 0.08 * r_idx)) & (bz <= 0.045)

        ball_speed_xy = jnp.hypot(bvx, bvy)
        is_slow = (ball_speed_xy < 0.12) & (bz <= 0.035)
        slow_dead = (ball_speed_xy < 0.08) & (bz <= 0.035)

        # Strike / approach zone
        strike_win_eff = jnp.where(is_slow, jnp.maximum(strike_win_hi, 0.062), strike_win_hi)
        in_strike_win = (rel_x >= -0.03) & (rel_x <= strike_win_eff)
        approaching_front = (rel_x > strike_win_eff) & (rel_x <= 0.20)
        foot_ahead = sp < -0.06

        # GK/DEF overlap coverage in defensive third for hard tier
        if r_idx == 1 and diff == "hard":
            gk_s = slides[..., 0]
            defend_y = jnp.where(
                bx < -0.15,
                jnp.clip(defend_y - 0.5 * gk_s, -0.322, 0.322),
                defend_y,
            )

        aim_scale = 0.04 if diff == "hard" else 0.025
        aim_cap = 0.014 if diff == "hard" else 0.008
        aim_off = jnp.where(r_idx >= 2, jnp.clip((by - open_goal_y) * aim_scale, -aim_cap, aim_cap), 0.0)
        desired_y = jnp.where(
            in_strike_win | approaching_front,
            jnp.clip(by + aim_off, -0.322, 0.322),
            defend_y,
        )
        # Dodge behind GK if ball behind GK
        if r_idx == 0:
            dodge_y = by + jnp.where(by <= 0.0, 0.05, -0.05)
            desired_y = jnp.where(rel_x < -0.025, dodge_y, desired_y)

        dodge_slow_y = jnp.clip(by + jnp.where(by <= 0.0, 0.048, -0.048), -0.322, 0.322)
        desired_y = jnp.where(is_slow & in_strike_win & foot_ahead, dodge_slow_y, desired_y)

        if r_idx >= 1:
            back_unstick = slow_dead & (rel_x >= -0.060) & (rel_x < -0.025)
            unstick_y = jnp.clip(by + jnp.where(by < 0.0, 0.012, -0.012), -0.322, 0.322)
            desired_y = jnp.where(back_unstick, unstick_y, desired_y)
        else:
            back_unstick = jnp.zeros_like(is_slow)

        target_s = _best_slide_for_y_jax(r_idx, desired_y, s)
        s_cmd = jnp.clip(kp * (target_s - s) - kd * sv, -1.0, 1.0)

        # Spin logic: never back-kick when rel_x < -0.03, follow-through past vertical, or airborne
        rod_power = jnp.minimum(power_eff, 0.54) if (diff == "hard" and r_idx <= 1) else power_eff
        low_bounce = (bz > 0.032) & (bz <= 0.055)
        high_air = bz > 0.055
        lat_cap = 0.042 if diff == "hard" else 0.035
        normal_whip = (rel_x >= -0.03) & (rel_x <= strike_win_hi) & (lat_err <= lat_cap) & (~foot_ahead) & (bz <= 0.032)
        slow_whip = in_strike_win & is_slow & (rel_x <= 0.062) & (lat_err <= 0.036) & (sp >= -0.06) & (bz <= 0.032)
        whip_ready = normal_whip | slow_whip
        whip_power = jnp.where(is_slow & (rel_x > 0.045), jnp.minimum(rod_power, 0.55), rod_power)
        follow_through_arrest = in_strike_win & foot_ahead
        arrest_cmd = _hold_spin_jax(-0.22, sp, wv, max_cmd=0.35)
        follow_cmd = jnp.where(
            is_slow,
            jnp.where(
                lat_err < 0.036,
                _hold_spin_jax(-0.15, sp, wv, max_cmd=0.25),
                _hold_spin_jax(0.72, sp, wv, max_cmd=0.80),
            ),
            arrest_cmd,
        )
        unstick_spin = jnp.where(sp < 0.85, _hold_spin_jax(0.95, sp, wv, max_cmd=0.45), -0.35)
        cock_cmd = _hold_spin_jax(jnp.where(in_strike_win, 0.65, 0.55), sp, wv, max_cmd=0.85)
        defend_spin_cmd = _hold_spin_jax(0.22, sp, wv, max_cmd=0.45)
        lift_target = jnp.where(sp <= 0.1, -0.5 * jnp.pi, 0.5 * jnp.pi)
        lift_cmd = jnp.clip(4.0 * wrap_pi_jax(lift_target - sp) - 0.15 * wv, -0.40, 0.40)

        w_cmd = jnp.where(
            should_lift,
            lift_cmd,
            jnp.where(
                back_unstick,
                unstick_spin,
                jnp.where(
                    rel_x < -0.03,
                    jnp.where((rel_x > -0.10) & (bvx > 0.05), lift_cmd, _hold_spin_jax(0.55, sp, wv, 0.6)),
                    jnp.where(
                        whip_ready,
                        -whip_power,
                        jnp.where(
                            follow_through_arrest,
                            follow_cmd,
                            jnp.where(in_strike_win | approaching_front, cock_cmd, defend_spin_cmd),
                        ),
                    ),
                ),
            ),
        )
        # Airborne ball guards to avoid swatting flying lobs out of bounds.
        w_cmd = jnp.where(low_bounce, _hold_spin_jax(0.10, sp, wv, max_cmd=0.30), w_cmd)
        w_cmd = jnp.where(high_air, jnp.clip(-0.08 * wv, -0.15, 0.15), w_cmd)
        s_cmd = jnp.where(
            high_air & (jnp.abs(rel_x) < 0.12),
            jnp.clip(-0.25 * sv, -0.30, 0.30),
            s_cmd,
        )
        actions.append(jnp.stack([s_cmd, w_cmd], axis=-1))

    vel_8d = jnp.concatenate(actions, axis=-1)
    k_active = int(max_active_rods)
    if 0 < k_active < 4:
        vel_4x2 = vel_8d.reshape(vel_8d.shape[:-1] + (4, 2))
        bx_pred = jnp.clip(bx + 0.12 * bvx, -0.58, 0.58)
        dist_eff = jnp.minimum(jnp.abs(bx[..., None] - _ROD_XS), jnp.abs(bx_pred[..., None] - _ROD_XS))
        incoming_threat = ((bvx < -0.35) & (bx < 0.0))[..., None]
        def_bonus_vec = jnp.array([0.30, 0.15, 0.0, 0.0], dtype=jnp.float32)
        def_bonus = jnp.where(incoming_threat, def_bonus_vec, 0.0)
        cmd_mag = jnp.hypot(vel_4x2[..., 0], vel_4x2[..., 1])
        tie_eps = jnp.array([4e-6, 3e-6, 2e-6, 1e-6], dtype=jnp.float32)
        unstick_bonus = jnp.where(
            slow_dead[..., None] & (jnp.abs(bx[..., None] - _ROD_XS) <= 0.062),
            0.15,
            0.0,
        )
        scores = -dist_eff + def_bonus + unstick_bonus + 0.02 * jnp.minimum(cmd_mag, 1.0) + tie_eps
        if aggression is not None:
            aggr_vec = jnp.array([-0.50, -0.25, 0.50, 0.50], dtype=jnp.float32)
            scores = scores + aggression[..., None] * aggr_vec
        kth = jnp.sort(scores, axis=-1)[..., 4 - k_active : 4 - k_active + 1]
        active_mask = scores >= kth
        vel_8d = jnp.where(active_mask[..., None], vel_4x2, 0.0).reshape(vel_8d.shape)

    return mirror_action_from_away(vel_8d)


def mlp_forward(
    params: dict[str, Any],
    norm_obs: jax.Array,
    activation: str = "tanh",
    *,
    clip_out: bool = True,
) -> jax.Array:
    """Pure-JAX MLP actor forward pass matching NumpyMLPPolicyAdapter."""
    x = norm_obs
    layers = params["actor"]
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            if activation == "tanh":
                x = jnp.tanh(x)
            elif activation == "silu":
                x = jax.nn.silu(x)
            elif activation == "relu":
                x = jax.nn.relu(x)
    return jnp.clip(x, -1.0, 1.0) if clip_out else x


def mlp_opponent(
    obs_50d: jax.Array,
    away_rod_states: jax.Array,
    away_strike_phase: jax.Array,
    away_cock_steps: jax.Array,
    params: dict[str, Any],
    obs_mean: jax.Array,
    obs_var: jax.Array,
    *,
    action_mode: str = "pos_pd",
    activation: str = "tanh",
    clip_obs: float = 10.0,
    v_slide_max: float = 1.5,
    w_spin_max: float = 40.0,
    away_active_pair: jax.Array | None = None,
    away_pair_cooldown: jax.Array | None = None,
    pair_switch_cooldown_steps: int = 10,
    inactive_rod_settle_max_cmd: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run a frozen full-table policy as symmetric away opponent in self-play."""
    m_obs = mirror_obs_for_away(obs_50d)
    batch_shape = obs_50d.shape[:-1]
    ap = jnp.zeros(batch_shape, dtype=jnp.int32) if away_active_pair is None else away_active_pair
    cd = jnp.zeros(batch_shape, dtype=jnp.int32) if away_pair_cooldown is None else away_pair_cooldown

    if str(action_mode).strip().lower() == "vel_pair":
        denom = jnp.float32(max(1, int(pair_switch_cooldown_steps)))
        cd_norm = (cd.astype(jnp.float32) / denom)[..., None]
        m_obs_full = jnp.concatenate(
            [m_obs, PAIR_MASKS_4_JAX[ap], cd_norm],
            axis=-1,
        )
        norm_obs = jnp.clip((m_obs_full - obs_mean) / jnp.sqrt(obs_var + 1e-8), -clip_obs, clip_obs)
        raw_out = mlp_forward(params, norm_obs, activation=activation, clip_out=False)
        vel_home = jnp.clip(raw_out[..., :8], -1.0, 1.0)
        pair_logits = raw_out[..., 8:14]
        req_pair = jnp.argmax(pair_logits, axis=-1).astype(jnp.int32)
        can_switch = cd == 0
        eff_pair = jnp.where(can_switch, req_pair, ap)
        switched = can_switch & (eff_pair != ap)
        next_cd = jnp.where(
            switched,
            jnp.int32(max(0, int(pair_switch_cooldown_steps))),
            jnp.maximum(cd - 1, 0),
        )
        if inactive_rod_settle_max_cmd > 0.0:
            m_rod_states = away_rod_states * jnp.array([1.0, -1.0, 1.0, -1.0], dtype=away_rod_states.dtype)
            m_spin = m_rod_states[..., 1]
            m_spin_v = m_rod_states[..., 3]
            max_cmd = jnp.float32(abs(inactive_rod_settle_max_cmd))
            settle_spin = jnp.clip(
                (8.0 * wrap_pi_jax(-m_spin) - 0.08 * m_spin_v) / jnp.float32(max(float(w_spin_max), 1e-6)),
                -max_cmd,
                max_cmd,
            )
            settle_8d = jnp.stack([jnp.zeros_like(settle_spin), settle_spin], axis=-1).reshape(*batch_shape, 8)
            mask_8 = PAIR_MASKS_8_JAX[eff_pair]
            masked_home = jnp.where(mask_8 > 0.5, vel_home, settle_8d).astype(jnp.float32)
        else:
            masked_home = (vel_home * PAIR_MASKS_8_JAX[eff_pair]).astype(jnp.float32)
        return (
            mirror_action_from_away(masked_home),
            away_strike_phase,
            away_cock_steps,
            eff_pair,
            next_cd,
        )

    if int(obs_mean.shape[-1]) > int(m_obs.shape[-1]):
        pad_dim = int(obs_mean.shape[-1]) - int(m_obs.shape[-1])
        m_obs_in = jnp.concatenate([m_obs, jnp.zeros(batch_shape + (pad_dim,), dtype=jnp.float32)], axis=-1)
    else:
        m_obs_in = m_obs
    norm_obs = jnp.clip((m_obs_in - obs_mean) / jnp.sqrt(obs_var + 1e-8), -clip_obs, clip_obs)
    raw_action = mlp_forward(params, norm_obs, activation=activation, clip_out=True)

    # Mirror away rod states into canonical home frame: negate spin & spin_v
    m_rod_states = away_rod_states * jnp.array([1.0, -1.0, 1.0, -1.0], dtype=away_rod_states.dtype)
    vel_home, new_phase, new_csteps = apply_action_mode_to_vel(
        raw_action,
        m_rod_states,
        _SLIDE_LIMS,
        v_slide_max,
        w_spin_max,
        action_mode,
        away_strike_phase,
        away_cock_steps,
    )
    return mirror_action_from_away(vel_home), new_phase, new_csteps, ap, cd
