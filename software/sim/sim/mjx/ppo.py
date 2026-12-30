"""Pure-JAX/Optax PPO trainer for GPU MuJoCo MJX with curriculum & PFSP self-play."""

from __future__ import annotations

import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import (
    AwayVelAdapter,
    AwayVelPairAdapter,
    CallablePolicyAdapter,
    NumpyMLPPolicyAdapter,
    evaluate_matchup,
)
from sim.mjx.env import MJXEnvConfig, MJXEnvState, MJXFoosballEnv, PAIR_MASKS_8_JAX
from sim.mjx.opponents import (
    classical_lite_opponent,
    mlp_opponent,
    sample_classical_style,
    scripted_opponent,
    zero_opponent,
)

OPPONENT_IDS: dict[str, int] = {
    "zero": 0,
    "scripted": 1,
    "classical_easy": 2,
    "classical_medium": 3,
    "classical_hard": 4,
    "self_play": 5,
    "koth": 5,
}


@dataclass
class MJXPPOConfig:
    """Hyperparameters and curriculum configuration for GPU MJX PPO."""

    seed: int = 0
    n_envs: int = 1024
    unroll_length: int = 32
    total_timesteps: int = 20_000_000
    n_epochs: int = 4
    num_minibatches: int = 16
    learning_rate: float = 3e-4
    lr_end: float = 3e-5
    lr_schedule: str = "linear"  # "linear" or "cosine"
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    pair_ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (256, 256)
    activation: str = "tanh"
    log_std_init: float = -1.0
    clip_obs: float = 10.0

    # Opponent & curriculum
    opponent: str = "classical_medium"
    # Optional list of [end_fraction, opponent_name] e.g. [[0.1, "zero"], [0.25, "scripted"], ...]
    curriculum: list[list[Any]] = field(default_factory=list)

    # PFSP self-play pool & opponent diversity
    pool_update_every_steps: int = 10_000_000
    pool_max_size: int = 8
    self_play_classical_prob: float = 0.40
    opponent_style_rand: bool = False
    seed_pool_paths: list[str] = field(default_factory=list)
    seed_pool_dir: str = ""
    eval_nn_opponent_path: str = ""
    eval_latency_steps: int = 2

    # Sparse on-disk historical PFSP checkpoints (rolling cap of top-K)
    pool_snapshot_every_steps: int = 10_000_000
    pool_snapshot_keep: int = 6

    # Phase 4B Anchored King-of-the-Hill (KotH) escalation
    koth_champion_path: str = ""
    koth_champion_prob: float = 0.70
    koth_pfsp_prob: float = 0.20
    koth_classical_prob: float = 0.10
    koth_eval_every_steps: int = 5_000_000
    koth_eval_episodes: int = 500
    koth_promote_win_rate: float = 0.55
    koth_max_oob_rate: float = 0.05
    koth_eval_workers: int = 16

    # Warm-start / BC-to-RL stabilization
    init_checkpoint: str = ""
    critic_warmup_updates: int = 0
    critic_warmup_steps: int = 0
    reset_critic: bool = False
    anneal_start: float = 0.0
    reset_log_std: bool = False

    # Checkpointing & evaluation
    log_every_updates: int = 5
    checkpoint_every_steps: int = 2_000_000
    eval_every_steps: int = 5_000_000
    eval_episodes: int = 8


def _resolve_ckpt_path(raw: str) -> Path:
    """Resolve a checkpoint path directly or relative to the sim package root."""
    p = Path(raw)
    if p.exists():
        return p
    alt = Path(__file__).resolve().parents[2] / raw
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Checkpoint not found at {raw!r} or {alt!r}")


def _init_mlp(
    rng: jax.Array,
    in_dim: int,
    hidden_sizes: tuple[int, ...],
    out_dim: int,
    last_scale: float,
) -> list[dict[str, jax.Array]]:
    dims = [in_dim, *hidden_sizes, out_dim]
    layers: list[dict[str, jax.Array]] = []
    keys = jax.random.split(rng, len(dims) - 1)
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        scale = last_scale if i == (len(dims) - 2) else float(np.sqrt(2.0))
        w = jax.nn.initializers.orthogonal(scale)(keys[i], (d_in, d_out), jnp.float32)
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        layers.append({"w": w, "b": b})
    return layers


def init_ppo_params(
    rng: jax.Array,
    obs_dim: int,
    act_dim: int,
    hidden_sizes: tuple[int, ...] = (256, 256),
    log_std_init: float = -1.0,
    *,
    actor_out_dim: int | None = None,
    log_std_dim: int | None = None,
) -> dict[str, Any]:
    k_a, k_c = jax.random.split(rng)
    out_dim = act_dim if actor_out_dim is None else int(actor_out_dim)
    std_dim = act_dim if log_std_dim is None else int(log_std_dim)
    return {
        "actor": _init_mlp(k_a, obs_dim, hidden_sizes, out_dim, last_scale=0.01),
        "critic": _init_mlp(k_c, obs_dim, hidden_sizes, 1, last_scale=1.0),
        "log_std": jnp.full((std_dim,), float(log_std_init), dtype=jnp.float32),
    }


def _mlp_apply(layers: list[dict[str, jax.Array]], x: jax.Array, activation: str) -> jax.Array:
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            if activation == "tanh":
                x = jnp.tanh(x)
            elif activation == "silu":
                x = jax.nn.silu(x)
            elif activation == "relu":
                x = jax.nn.relu(x)
    return x


def actor_critic_apply(
    params: dict[str, Any],
    norm_obs: jax.Array,
    activation: str = "tanh",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    mean = _mlp_apply(params["actor"], norm_obs, activation)
    val = _mlp_apply(params["critic"], norm_obs, activation)[..., 0]
    log_std = jnp.clip(params["log_std"], -5.0, 2.0)
    return mean, log_std, val


def gaussian_log_prob(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    var = std * std
    return -0.5 * jnp.sum(((action - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1)


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    return jnp.sum(0.5 + 0.5 * jnp.log(2.0 * jnp.pi) + log_std, axis=-1)


def masked_gaussian_log_prob(
    mean: jax.Array,
    log_std: jax.Array,
    action: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    std = jnp.exp(log_std)
    var = std * std
    per_dim = -0.5 * (((action - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return jnp.sum(per_dim * mask, axis=-1)


def masked_gaussian_entropy(log_std: jax.Array, mask: jax.Array) -> jax.Array:
    per_dim = 0.5 + 0.5 * jnp.log(2.0 * jnp.pi) + log_std
    return jnp.sum(mask * per_dim[None, :], axis=-1)


def categorical_log_prob_and_entropy(logits: jax.Array, idx: jax.Array) -> tuple[jax.Array, jax.Array]:
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    chosen = jnp.take_along_axis(log_probs, idx[..., None], axis=-1)[..., 0]
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    return chosen, entropy


def normalize_obs_jax(
    obs: jax.Array,
    obs_mean: jax.Array,
    obs_var: jax.Array,
    clip_obs: float = 10.0,
) -> jax.Array:
    norm = (obs - obs_mean) / jnp.sqrt(obs_var + 1e-8)
    return jnp.clip(norm, -clip_obs, clip_obs).astype(jnp.float32)


def update_obs_stats(
    obs_mean: jax.Array,
    obs_var: jax.Array,
    obs_count: jax.Array,
    batch_obs: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Parallel Welford/Chan update over a batch of shape (..., obs_dim)."""
    flat = batch_obs.reshape(-1, batch_obs.shape[-1])
    b_count = jnp.asarray(flat.shape[0], dtype=jnp.float32)
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)

    delta = b_mean - obs_mean
    tot_count = obs_count + b_count
    new_mean = obs_mean + delta * (b_count / tot_count)
    m_a = obs_var * obs_count
    m_b = b_var * b_count
    m2 = m_a + m_b + (delta * delta) * (obs_count * b_count / tot_count)
    new_var = jnp.maximum(m2 / tot_count, 1e-6)
    return new_mean, new_var, tot_count


def save_policy_npz(
    path: Path,
    params: dict[str, Any],
    obs_mean: jax.Array,
    obs_var: jax.Array,
    obs_count: jax.Array,
    *,
    action_mode: str,
    activation: str = "tanh",
    clip_obs: float = 10.0,
    pair_switch_cooldown_steps: int = 10,
    pair_switch_penalty: float = 0.002,
    inactive_rod_settle_max_cmd: float = 0.0,
) -> None:
    """Export actor/critic weights + normalization stats to a NumPy .npz checkpoint."""
    actor = jax.device_get(params["actor"])
    critic = jax.device_get(params["critic"])
    payload: dict[str, Any] = {
        "n_layers": np.int32(len(actor)),
        "log_std": np.asarray(jax.device_get(params["log_std"]), dtype=np.float32),
        "obs_mean": np.asarray(jax.device_get(obs_mean), dtype=np.float32),
        "obs_var": np.asarray(jax.device_get(obs_var), dtype=np.float32),
        "obs_count": np.asarray(jax.device_get(obs_count), dtype=np.float32),
        "clip_obs": np.float32(clip_obs),
        "activation": np.array(activation),
        "action_mode": np.array(action_mode),
        "pair_switch_cooldown_steps": np.int32(pair_switch_cooldown_steps),
        "pair_switch_penalty": np.float32(pair_switch_penalty),
        "inactive_rod_settle_max_cmd": np.float32(inactive_rod_settle_max_cmd),
    }
    for i, layer in enumerate(actor):
        payload[f"w_{i}"] = np.asarray(layer["w"], dtype=np.float32)
        payload[f"b_{i}"] = np.asarray(layer["b"], dtype=np.float32)
    payload["n_critic_layers"] = np.int32(len(critic))
    for i, layer in enumerate(critic):
        payload[f"cw_{i}"] = np.asarray(layer["w"], dtype=np.float32)
        payload[f"cb_{i}"] = np.asarray(layer["b"], dtype=np.float32)

    tmp_path = path.with_suffix(".npz.tmp")
    with open(tmp_path, "wb") as f:
        np.savez(f, **payload)
    os.replace(tmp_path, path)


def load_policy_npz(path: Path) -> tuple[dict[str, Any], jax.Array, jax.Array, jax.Array]:
    """Load actor/critic params and obs normalization stats from .npz."""
    data = np.load(str(path), allow_pickle=False)
    n_actor = int(data["n_layers"])
    actor = [
        {"w": jnp.asarray(data[f"w_{i}"], dtype=jnp.float32), "b": jnp.asarray(data[f"b_{i}"], dtype=jnp.float32)}
        for i in range(n_actor)
    ]
    n_critic = int(data["n_critic_layers"]) if "n_critic_layers" in data else 0
    if n_critic > 0:
        critic = [
            {"w": jnp.asarray(data[f"cw_{i}"], dtype=jnp.float32), "b": jnp.asarray(data[f"cb_{i}"], dtype=jnp.float32)}
            for i in range(n_critic)
        ]
    else:
        critic = []
    params = {
        "actor": actor,
        "critic": critic,
        "log_std": jnp.asarray(data["log_std"], dtype=jnp.float32),
    }
    obs_mean = jnp.asarray(data["obs_mean"], dtype=jnp.float32)
    obs_var = jnp.asarray(data["obs_var"], dtype=jnp.float32)
    obs_count = jnp.asarray(data["obs_count"], dtype=jnp.float32)
    return params, obs_mean, obs_var, obs_count


def pad_policy_obs_dim(
    params: dict[str, Any],
    obs_mean: jax.Array,
    obs_var: jax.Array,
    target_obs_dim: int,
) -> tuple[dict[str, Any], jax.Array, jax.Array]:
    """Zero-pad input layer weights (w_0 / cw_0) and obs stats when expanding obs_dim."""
    cur_dim = int(obs_mean.shape[0])
    if cur_dim == int(target_obs_dim):
        return params, obs_mean, obs_var
    if cur_dim > int(target_obs_dim):
        raise ValueError(f"Cannot shrink checkpoint obs_dim {cur_dim} -> {target_obs_dim}")
    pad = int(target_obs_dim) - cur_dim
    new_obs_mean = jnp.concatenate([obs_mean, jnp.zeros((pad,), dtype=jnp.float32)], axis=0)
    new_obs_var = jnp.concatenate([obs_var, jnp.ones((pad,), dtype=jnp.float32)], axis=0)

    new_actor = list(params["actor"])
    w0 = new_actor[0]["w"]
    new_actor[0] = {
        **new_actor[0],
        "w": jnp.concatenate([w0, jnp.zeros((pad, int(w0.shape[1])), dtype=jnp.float32)], axis=0),
    }
    new_critic = list(params["critic"])
    if new_critic:
        cw0 = new_critic[0]["w"]
        new_critic[0] = {
            **new_critic[0],
            "w": jnp.concatenate([cw0, jnp.zeros((pad, int(cw0.shape[1])), dtype=jnp.float32)], axis=0),
        }
    new_params = {**params, "actor": new_actor, "critic": new_critic}
    return new_params, new_obs_mean, new_obs_var


def _select_curriculum_opponent(
    progress: float,
    default_opponent: str,
    curriculum: list[list[Any]],
) -> str:
    if not curriculum:
        return default_opponent
    for end_frac, opp_name in curriculum:
        if progress <= float(end_frac):
            return str(opp_name)
    return str(curriculum[-1][1])


def _run_cpu_eval(
    checkpoint_path: Path,
    env_cfg: MJXEnvConfig,
    n_episodes: int = 8,
    *,
    progress: float = 1.0,
    eval_nn_opponent_path: str = "",
    eval_latency_steps: int = 2,
) -> tuple[dict[str, float], float]:
    """Evaluate exported GPU checkpoint on CPU MuJoCo FoosballEnv for true parity."""
    adapter = NumpyMLPPolicyAdapter(checkpoint_path, clip_obs=10.0)

    if env_cfg.control_rod is not None:
        reset_mode = "goalie_shots" if env_cfg.control_rod == "gk" else "rod_targeted"

        def _make_single() -> Any:
            base = FoosballEnv(
                task=env_cfg.task,
                control_rod=env_cfg.control_rod,
                model_variant=env_cfg.model_variant,
                obs_mode=env_cfg.obs_mode or "reduced",
                reset_mode=reset_mode,
                away_policy="zero",
                domain_rand=False,
                oob_fault_loss=env_cfg.oob_fault_loss,
            )
            return wrap_action_mode(base, mode=env_cfg.action_mode)

        res = evaluate_matchup(adapter, None, _make_single, n_episodes=n_episodes, base_seed=500)
        if env_cfg.control_rod == "gk":
            save_rate = 1.0 - (res["away_goals"] / max(1, res["n_episodes"]))
            metrics = {
                "cpu_eval/gk_save_rate": float(save_rate),
                "cpu_eval/gk_away_goal_rate": float(res["away_goals"] / max(1, res["n_episodes"])),
                "cpu_eval/gk_mean_reward": float(res["mean_reward"]),
            }
            score = save_rate + 0.1 * float(res["mean_reward"])
        else:
            metrics = {
                "cpu_eval/fwd_goal_rate": float(res["home_win_rate"]),
                "cpu_eval/fwd_oob_rate": float(res["oob"] / max(1, res["n_episodes"])),
                "cpu_eval/fwd_mean_reward": float(res["mean_reward"]),
            }
            score = float(res["home_win_rate"]) + 0.1 * float(res["mean_reward"])
        return metrics, score

    probe = FoosballEnv(away_policy="zero")
    c_hard = ClassicalFoosballPolicy(team="away", difficulty="hard", obs_spin_encoding="sincos")
    c_hard.configure_from_model(probe.model)

    tm = str(env_cfg.task_mode).strip().lower()
    if tm in ("drill_dribble", "drill_bank", "drill_pass"):
        probe.close()
        n_drill = max(12, int(n_episodes) * 2)

        def _make_drill() -> Any:
            base = FoosballEnv(
                task=env_cfg.task,
                task_mode=tm,
                obs_mode="full",
                reset_mode=tm,
                away_policy="zero",
                domain_rand=False,
                max_episode_steps=int(env_cfg.max_episode_steps),
                dead_ball_reserve_steps=0,
                oob_fault_loss=True,
                max_active_rods=env_cfg.max_active_rods,
                opp_obs_mask=env_cfg.opp_obs_mask,
                latency_steps=eval_latency_steps,
                move_slide_penalty=env_cfg.move_slide_penalty,
                move_spin_penalty=env_cfg.move_spin_penalty,
            )
            return wrap_action_mode(base, mode=env_cfg.action_mode)

        res = evaluate_matchup(adapter, CallablePolicyAdapter(c_hard), _make_drill, n_episodes=n_drill, base_seed=700)
        goal_rate = float(res["home_goals"] / max(1, res["n_episodes"]))
        oob_h_rate = float(res["oob_home_faults"] / max(1, res["n_episodes"]))
        metrics = {
            "cpu_eval/drill_goal_rate": goal_rate,
            "cpu_eval/drill_oob_h": oob_h_rate,
            "cpu_eval/drill_dribble_adj_rate": float(res["dribble_adj_rate"]),
            "cpu_eval/drill_dribble_skip_rate": float(res["dribble_skip_rate"]),
            "cpu_eval/drill_3bar_12_rate": float(res["dribble_3bar_12_rate"]),
            "cpu_eval/drill_3bar_23_rate": float(res["dribble_3bar_23_rate"]),
            "cpu_eval/drill_3bar_13_rate": float(res["dribble_3bar_13_rate"]),
            "cpu_eval/drill_pass_53_rate": float(res["pass_5_to_3_rate"]),
            "cpu_eval/drill_pass_catch_rate": float(res["pass_5_to_3_catch_rate"]),
            "cpu_eval/drill_bank_rate": float(res["sidewall_bounce_rate"]),
            "cpu_eval/drill_skill_goal_rate": float(res["skill_assisted_goal_rate"]),
        }
        if tm == "drill_dribble":
            score = goal_rate + 0.35 * float(res["dribble_adj_rate"]) + 0.45 * float(res["dribble_skip_rate"]) - 0.50 * oob_h_rate
        elif tm == "drill_bank":
            bank_g = float(res["goal_bank"] / max(1, res["n_episodes"]))
            mbank_g = float(res["goal_multi_bank"] / max(1, res["n_episodes"]))
            metrics["cpu_eval/drill_bank_goal_rate"] = bank_g
            metrics["cpu_eval/drill_multi_bank_goal_rate"] = mbank_g
            score = bank_g + 0.35 * mbank_g + 0.15 * float(res["sidewall_bounce_rate"]) - 0.50 * oob_h_rate
        else:
            p_goal = float(res["goal_pass_53"] / max(1, res["n_episodes"]))
            metrics["cpu_eval/drill_pass_goal_rate"] = p_goal
            score = 0.65 * float(res["pass_5_to_3_catch_rate"]) + 0.40 * float(res["pass_5_to_3_rate"]) + 0.65 * p_goal - 0.50 * oob_h_rate
        return metrics, score

    def _make_full() -> Any:
        is_vp = str(env_cfg.action_mode).strip().lower() == "vel_pair"
        base = FoosballEnv(
            task=env_cfg.task,
            task_mode=env_cfg.task_mode,
            obs_mode="full",
            reset_mode="random",
            away_policy="zero",
            domain_rand=False,
            max_episode_steps=4000,
            dead_ball_reserve_steps=env_cfg.dead_ball_reserve_steps,
            dead_ball_unreachable_steps=env_cfg.dead_ball_unreachable_steps,
            dead_ball_reachable_steps=env_cfg.dead_ball_reachable_steps,
            oob_fault_loss=env_cfg.oob_fault_loss,
            max_active_rods=0 if is_vp else env_cfg.max_active_rods,
            latency_obs=env_cfg.latency_obs,
            opp_obs_mask=env_cfg.opp_obs_mask,
            latency_steps=eval_latency_steps,
            slide_cmd_ema_alpha=env_cfg.slide_cmd_ema_alpha,
            spin_cmd_ema_alpha=env_cfg.spin_cmd_ema_alpha,
            spin_cmd_max_slew=env_cfg.spin_cmd_max_slew,
            move_slide_penalty=env_cfg.move_slide_penalty,
            move_spin_penalty=env_cfg.move_spin_penalty,
        )
        if is_vp:
            return wrap_action_mode(
                base,
                mode="vel_pair",
                pair_switch_cooldown_steps=env_cfg.pair_switch_cooldown_steps,
                pair_switch_penalty=env_cfg.pair_switch_penalty,
                inactive_rod_settle_max_cmd=env_cfg.inactive_rod_settle_max_cmd,
            )
        return wrap_action_mode(base, mode=env_cfg.action_mode)

    c_med = ClassicalFoosballPolicy(team="away", difficulty="medium", obs_spin_encoding="sincos")
    c_med.configure_from_model(probe.model)
    c_hard_val = ClassicalFoosballPolicy(team="away", difficulty="hard_alt", obs_spin_encoding="sincos")
    c_hard_val.configure_from_model(probe.model)
    probe.close()

    n_hard = max(1, int(n_episodes) + int(n_episodes) // 2)
    vs_med = evaluate_matchup(adapter, CallablePolicyAdapter(c_med), _make_full, n_episodes=n_episodes, base_seed=300)
    vs_hard = evaluate_matchup(adapter, CallablePolicyAdapter(c_hard), _make_full, n_episodes=n_hard, base_seed=400)
    vs_hard_val = evaluate_matchup(adapter, CallablePolicyAdapter(c_hard_val), _make_full, n_episodes=n_hard, base_seed=500)

    gd_hard = (vs_hard["home_wins"] - vs_hard["away_wins"]) / max(1, vs_hard["n_episodes"])
    gd_hard_val = (vs_hard_val["home_wins"] - vs_hard_val["away_wins"]) / max(1, vs_hard_val["n_episodes"])
    gd_med = (vs_med["home_wins"] - vs_med["away_wins"]) / max(1, vs_med["n_episodes"])
    metrics = {
        "cpu_eval/vs_classical_med_win_rate": float(vs_med["home_win_rate"]),
        "cpu_eval/vs_classical_med_goal_diff": float(gd_med),
        "cpu_eval/vs_classical_hard_win_rate": float(vs_hard["home_win_rate"]),
        "cpu_eval/vs_classical_hard_goal_diff": float(gd_hard),
        "cpu_eval/vs_classical_hard_oob_h": float(vs_hard["oob_home_faults"] / max(1, vs_hard["n_episodes"])),
        "cpu_eval/vs_classical_hard_skill_goal_rate": float(vs_hard["skill_assisted_goal_rate"]),
        "cpu_eval/vs_classical_hard_reserves": float(vs_hard["mean_dead_ball_reserves"]),
        "cpu_eval/vs_classical_hard_reserves_gap": float(vs_hard["mean_dead_ball_reserves_gap"]),
        "cpu_eval/vs_classical_hard_reserves_home": float(vs_hard["mean_dead_ball_reserves_home"]),
        "cpu_eval/vs_classical_hard_reserves_away": float(vs_hard["mean_dead_ball_reserves_away"]),
        "cpu_eval/vs_classical_hard_val_win_rate": float(vs_hard_val["home_win_rate"]),
        "cpu_eval/vs_classical_hard_val_goal_diff": float(gd_hard_val),
        "cpu_eval/vs_classical_hard_val_oob_h": float(vs_hard_val["oob_home_faults"] / max(1, vs_hard_val["n_episodes"])),
        "cpu_eval/vs_classical_hard_val_reserves": float(vs_hard_val["mean_dead_ball_reserves"]),
    }
    if eval_nn_opponent_path:
        nn_path = _resolve_ckpt_path(eval_nn_opponent_path)
        nn_base = NumpyMLPPolicyAdapter(nn_path, clip_obs=10.0)
        if str(getattr(nn_base, "action_mode", "vel")).strip().lower() == "vel_pair":
            nn_away: Any = AwayVelPairAdapter(
                nn_base,
                cd_steps=env_cfg.pair_switch_cooldown_steps,
                settle_max=env_cfg.inactive_rod_settle_max_cmd,
                w_spin_max=env_cfg.w_spin_max,
            )
        else:
            nn_away = AwayVelAdapter(nn_base, latency_steps=eval_latency_steps)
        vs_nn = evaluate_matchup(adapter, nn_away, _make_full, n_episodes=n_hard, base_seed=600)
        gd_nn = (vs_nn["home_wins"] - vs_nn["away_wins"]) / max(1, vs_nn["n_episodes"])
        metrics["cpu_eval/vs_nn_win_rate"] = float(vs_nn["home_win_rate"])
        metrics["cpu_eval/vs_nn_goal_diff"] = float(gd_nn)
        metrics["cpu_eval/vs_nn_oob_h"] = float(vs_nn["oob_home_faults"] / max(1, vs_nn["n_episodes"]))
        metrics["cpu_eval/vs_nn_reserves"] = float(vs_nn["mean_dead_ball_reserves"])
        score = (
            0.35 * float(vs_hard["home_win_rate"])
            + 0.25 * float(vs_hard_val["home_win_rate"])
            + 0.15 * float(vs_med["home_win_rate"])
            + 0.25 * float(vs_nn["home_win_rate"])
            + 0.05 * gd_hard
            + 0.05 * gd_hard_val
            + 0.05 * gd_nn
        )
    else:
        score = (
            0.45 * float(vs_hard["home_win_rate"])
            + 0.35 * float(vs_hard_val["home_win_rate"])
            + 0.20 * float(vs_med["home_win_rate"])
            + 0.05 * gd_hard
            + 0.05 * gd_hard_val
        )
    scripted_weight = 0.05 * max(0.0, 1.0 - float(progress) / 0.30)
    if scripted_weight > 0.0:
        n_scr = max(1, int(n_episodes) // 2)
        vs_scr = evaluate_matchup(adapter, CallablePolicyAdapter(ScriptedAwayPolicy(seed=0)), _make_full, n_episodes=n_scr, base_seed=200)
        gd_scr = (vs_scr["home_wins"] - vs_scr["away_wins"]) / max(1, vs_scr["n_episodes"])
        metrics["cpu_eval/vs_scripted_win_rate"] = float(vs_scr["home_win_rate"])
        metrics["cpu_eval/vs_scripted_goal_diff"] = float(gd_scr)
        score += scripted_weight * float(vs_scr["home_win_rate"])
    return metrics, score


def train_mjx_ppo(
    env_cfg: MJXEnvConfig,
    ppo_cfg: MJXPPOConfig,
    *,
    output_dir: str | Path,
    resume: bool = False,
    init_from: str | Path | None = None,
) -> Path:
    """Train PPO on GPU MuJoCo MJX with TensorBoard, resume, and CPU parity eval."""
    from torch.utils.tensorboard import SummaryWriter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    env = MJXFoosballEnv(env_cfg)
    has_away = env_cfg.model_variant != "single_rod"
    n_envs = int(ppo_cfg.n_envs)
    unroll_len = int(ppo_cfg.unroll_length)
    steps_per_update = n_envs * unroll_len
    total_updates = max(1, int(np.ceil(ppo_cfg.total_timesteps / steps_per_update)))
    batch_size = n_envs * unroll_len
    minibatch_size = max(1, batch_size // int(ppo_cfg.num_minibatches))
    effective_minibatches = batch_size // minibatch_size

    total_grad_steps = max(1, total_updates * int(ppo_cfg.n_epochs) * effective_minibatches)
    lr_sched_kind = str(ppo_cfg.lr_schedule).strip().lower()
    if lr_sched_kind == "cosine":
        lr_init = float(ppo_cfg.learning_rate)
        lr_alpha = float(ppo_cfg.lr_end) / max(lr_init, 1e-12)
        lr_schedule = optax.cosine_decay_schedule(
            init_value=lr_init,
            decay_steps=total_grad_steps,
            alpha=lr_alpha,
        )
    else:
        lr_schedule = optax.linear_schedule(
            init_value=float(ppo_cfg.learning_rate),
            end_value=float(ppo_cfg.lr_end),
            transition_steps=total_grad_steps,
        )
    optimizer = optax.chain(
        optax.clip_by_global_norm(float(ppo_cfg.max_grad_norm)),
        optax.adam(learning_rate=lr_schedule, eps=1e-5),
    )

    rng = jax.random.PRNGKey(int(ppo_cfg.seed))
    rng, k_init, k_envs = jax.random.split(rng, 3)

    latest_npz = output_dir / "latest_policy.npz"
    latest_pkl = output_dir / "latest_resume.pkl"
    best_npz = output_dir / "best_policy.npz"
    metrics_jsonl = output_dir / "metrics.jsonl"
    state_json = output_dir / "train_state.json"

    start_step = 0
    best_eval_score = -1e9
    pfsp_pool: list[tuple[dict[str, Any], jax.Array, jax.Array]] = []

    is_vel_pair = env.action_mode == "vel_pair"
    actor_out_dim = 14 if is_vel_pair else env.action_dim
    log_std_dim = 8 if is_vel_pair else env.action_dim

    resolved_init_from = init_from if init_from is not None else (ppo_cfg.init_checkpoint or None)
    if resume and latest_npz.exists() and latest_pkl.exists():
        params, obs_mean, obs_var, obs_count = load_policy_npz(latest_npz)
        if not params["critic"]:
            fresh = init_ppo_params(
                k_init, env.obs_dim, env.action_dim, ppo_cfg.hidden_sizes, ppo_cfg.log_std_init,
                actor_out_dim=actor_out_dim, log_std_dim=log_std_dim,
            )
            params["critic"] = fresh["critic"]
        with open(latest_pkl, "rb") as f:
            rstate = pickle.load(f)
        opt_state = jax.tree.map(jnp.asarray, rstate["opt_state"])
        start_step = int(rstate["completed_timesteps"])
        best_eval_score = float(rstate.get("best_eval_score", -1e9))
        rng = jnp.asarray(rstate["rng"], dtype=jnp.uint32)
        for snap_p, snap_m, snap_v in rstate.get("pfsp_pool", []):
            pfsp_pool.append(
                (
                    jax.tree.map(jnp.asarray, snap_p),
                    jnp.asarray(snap_m, dtype=jnp.float32),
                    jnp.asarray(snap_v, dtype=jnp.float32),
                )
            )
    elif resolved_init_from is not None:
        init_path = _resolve_ckpt_path(str(resolved_init_from))
        params, obs_mean, obs_var, obs_count = load_policy_npz(init_path)
        if int(obs_mean.shape[0]) != int(env.obs_dim):
            print(f"[INIT] zero-padding checkpoint obs_dim {int(obs_mean.shape[0])} -> {int(env.obs_dim)}", flush=True)
            params, obs_mean, obs_var = pad_policy_obs_dim(params, obs_mean, obs_var, env.obs_dim)
        if (not params["critic"]) or ppo_cfg.reset_critic:
            fresh = init_ppo_params(
                k_init, env.obs_dim, env.action_dim, ppo_cfg.hidden_sizes, ppo_cfg.log_std_init,
                actor_out_dim=actor_out_dim, log_std_dim=log_std_dim,
            )
            params["critic"] = fresh["critic"]
        if ppo_cfg.reset_log_std:
            params["log_std"] = jnp.full((log_std_dim,), float(ppo_cfg.log_std_init), dtype=jnp.float32)
        opt_state = optimizer.init(params)
    else:
        params = init_ppo_params(
            k_init, env.obs_dim, env.action_dim, ppo_cfg.hidden_sizes, ppo_cfg.log_std_init,
            actor_out_dim=actor_out_dim, log_std_dim=log_std_dim,
        )
        obs_mean = jnp.zeros((env.obs_dim,), dtype=jnp.float32)
        obs_var = jnp.ones((env.obs_dim,), dtype=jnp.float32)
        obs_count = jnp.float32(1e-4)
        opt_state = optimizer.init(params)

    # Initial snapshot in PFSP pool plus fixed cross-style league opponents
    if not pfsp_pool:
        pfsp_pool.append((params, obs_mean, obs_var))
    fixed_pool: list[tuple[dict[str, Any], jax.Array, jax.Array]] = []
    seed_paths: list[str] = list(ppo_cfg.seed_pool_paths)
    if ppo_cfg.seed_pool_dir:
        sp_dir = Path(ppo_cfg.seed_pool_dir)
        if not sp_dir.is_absolute():
            sp_dir = Path(__file__).resolve().parents[2] / sp_dir
        if sp_dir.is_dir():
            seed_paths.extend(str(p) for p in sorted(sp_dir.glob("*.npz")))
    for raw_seed_path in seed_paths:
        sp, sm, sv, _ = load_policy_npz(_resolve_ckpt_path(str(raw_seed_path)))
        if int(sm.shape[0]) < int(env.obs_dim):
            sp, sm, sv = pad_policy_obs_dim(sp, sm, sv, env.obs_dim)
        elif int(sm.shape[0]) != int(env.obs_dim):
            print(f"[POOL] skipping incompatible seed {raw_seed_path} (obs_dim={sm.shape[0]})", flush=True)
            continue
        fixed_pool.append((sp, sm, sv))
    print(f"[POOL] loaded {len(fixed_pool)} fixed historical opponents", flush=True)

    # Phase 4B KotH champion (frozen) — persisted across resume via koth_state.json
    koth_dir = output_dir / "koth"
    koth_state_json = koth_dir / "koth_state.json"
    koth_log_jsonl = output_dir / "koth_log.jsonl"
    pool_snap_dir = output_dir / "pfsp_pool"
    is_koth = bool(ppo_cfg.koth_champion_path) or ppo_cfg.opponent == "koth"
    champion: tuple[dict[str, Any], jax.Array, jax.Array] | None = None
    champion_path_cur = ""
    koth_round = 0
    koth_promotions = 0
    if is_koth:
        koth_dir.mkdir(parents=True, exist_ok=True)
        if koth_state_json.exists():
            kst = json.loads(koth_state_json.read_text(encoding="utf-8"))
            champion_path_cur = str(kst.get("champion_path", ""))
            koth_round = int(kst.get("round", 0))
            koth_promotions = int(kst.get("promotions", 0))
        if not champion_path_cur:
            src = _resolve_ckpt_path(ppo_cfg.koth_champion_path)
            champion_path_cur = str(koth_dir / "champion_000.npz")
            import shutil as _sh

            _sh.copyfile(src, champion_path_cur)
        cp, cm, cv, _ = load_policy_npz(Path(champion_path_cur))
        champion = (cp, cm, cv)
        print(f"[KOTH] frozen Champion A = {champion_path_cur} (round={koth_round}, promotions={koth_promotions})", flush=True)

    env_keys = jax.random.split(k_envs, n_envs)
    v_reset = jax.jit(jax.vmap(env.reset))
    env_state, raw_obs = v_reset(env_keys)
    rng, k_style_init = jax.random.split(rng)
    opp_style = sample_classical_style(k_style_init, (n_envs,))

    v_get_obs_full = jax.vmap(env.get_obs_full)
    v_read_away_rods = jax.vmap(lambda d: env._read_rod_states(d, "away"))
    v_step = jax.vmap(env.step, in_axes=(0, 0, 0, None, 0, 0, 0, 0))

    def _compute_away_action(
        opp_id: jax.Array,
        state: MJXEnvState,
        opp_rng: jax.Array,
        opp_params: dict[str, Any],
        opp_mean: jax.Array,
        opp_var: jax.Array,
        cur_opp_style: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        if not has_away:
            return (
                jnp.zeros((n_envs, 8), dtype=jnp.float32),
                state.away_strike_phase,
                state.away_cock_steps,
                state.away_active_pair,
                state.away_pair_cooldown,
            )

        obs_50 = v_get_obs_full(state.data)
        away_rods = v_read_away_rods(state.data)
        style_arg = cur_opp_style if ppo_cfg.opponent_style_rand else None

        def _br_zero(_):
            return zero_opponent(obs_50, opp_rng), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown

        def _br_scripted(_):
            return scripted_opponent(obs_50, opp_rng), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown

        def _br_easy(_):
            return classical_lite_opponent(obs_50, opp_rng, difficulty="easy", opp_style=style_arg), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown

        def _br_med(_):
            return classical_lite_opponent(obs_50, opp_rng, difficulty="medium", opp_style=style_arg), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown

        def _br_hard(_):
            return classical_lite_opponent(obs_50, opp_rng, difficulty="hard", opp_style=style_arg), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown

        def _br_selfplay(_):
            if env_cfg.control_rod is not None:
                return zero_opponent(obs_50, opp_rng), state.away_strike_phase, state.away_cock_steps, state.away_active_pair, state.away_pair_cooldown
            return mlp_opponent(
                obs_50,
                away_rods,
                state.away_strike_phase,
                state.away_cock_steps,
                opp_params,
                opp_mean,
                opp_var,
                action_mode=env_cfg.action_mode,
                activation=ppo_cfg.activation,
                clip_obs=ppo_cfg.clip_obs,
                v_slide_max=env_cfg.v_slide_max,
                w_spin_max=env_cfg.w_spin_max,
                away_active_pair=state.away_active_pair,
                away_pair_cooldown=state.away_pair_cooldown,
                pair_switch_cooldown_steps=env_cfg.pair_switch_cooldown_steps,
                inactive_rod_settle_max_cmd=env_cfg.inactive_rod_settle_max_cmd,
            )

        return jax.lax.switch(
            opp_id,
            [_br_zero, _br_scripted, _br_easy, _br_med, _br_hard, _br_selfplay],
            None,
        )

    @jax.jit
    def train_one_update(
        params: dict[str, Any],
        opt_state: Any,
        env_state: MJXEnvState,
        raw_obs: jax.Array,
        obs_mean: jax.Array,
        obs_var: jax.Array,
        obs_count: jax.Array,
        rng: jax.Array,
        anneal_progress: jax.Array,
        opp_id: jax.Array,
        opp_params: dict[str, Any],
        opp_mean: jax.Array,
        opp_var: jax.Array,
        freeze_actor: jax.Array,
        opp_style: jax.Array,
    ) -> tuple[dict[str, Any], Any, MJXEnvState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        # 1. Rollout unroll_len steps
        def _rollout_step(carry, _):
            st, r_obs, k_step, cur_style = carry
            k_act, k_pair, k_opp, k_style_step, k_next = jax.random.split(k_step, 5)
            n_obs = normalize_obs_jax(r_obs, obs_mean, obs_var, ppo_cfg.clip_obs)
            out, log_std, val = actor_critic_apply(params, n_obs, ppo_cfg.activation)
            std = jnp.exp(log_std)

            if is_vel_pair:
                vel_mean = out[..., :8]
                pair_logits = out[..., 8:14]
                vel_act = vel_mean + std * jax.random.normal(k_act, vel_mean.shape)
                sampled_pair = jax.random.categorical(k_pair, pair_logits, axis=-1).astype(jnp.int32)
                can_switch = st.pair_cooldown == 0
                exec_pair = jnp.where(can_switch, sampled_pair, st.active_pair)
                logp_pair, _ = categorical_log_prob_and_entropy(pair_logits, exec_pair)
                mask_8 = PAIR_MASKS_8_JAX[exec_pair]
                logp = jnp.where(can_switch, logp_pair, 0.0) + masked_gaussian_log_prob(vel_mean, log_std, vel_act, mask_8)
                act = jnp.concatenate([exec_pair[..., None].astype(jnp.float32), vel_act], axis=-1)
            else:
                act = out + std * jax.random.normal(k_act, out.shape)
                logp = gaussian_log_prob(out, log_std, act)
                can_switch = jnp.zeros((n_envs,), dtype=bool)

            away_vel, new_a_phase, new_a_csteps, new_a_pair, new_a_cd = _compute_away_action(
                opp_id, st, k_opp, opp_params, opp_mean, opp_var, cur_style
            )
            next_st, next_r_obs, reward, done, step_metrics = v_step(
                st, act, away_vel, anneal_progress, new_a_phase, new_a_csteps, new_a_pair, new_a_cd
            )
            fresh_style = sample_classical_style(k_style_step, (n_envs,))
            next_style = jnp.where(done[:, None], fresh_style, cur_style)
            transition = (r_obs, act, logp, val, reward, done, can_switch, step_metrics)
            return (next_st, next_r_obs, k_next, next_style), transition

        rng, k_roll, k_ppo = jax.random.split(rng, 3)
        (env_state, next_raw_obs, _, opp_style), traj = jax.lax.scan(
            _rollout_step, (env_state, raw_obs, k_roll, opp_style), None, length=unroll_len
        )
        traj_raw_obs, traj_act, traj_logp, traj_val, traj_rew, traj_done, traj_can_switch, traj_metrics = traj

        # Update running obs stats from rollout batch
        obs_mean, obs_var, obs_count = update_obs_stats(obs_mean, obs_var, obs_count, traj_raw_obs)
        b_norm_obs = normalize_obs_jax(traj_raw_obs, obs_mean, obs_var, ppo_cfg.clip_obs)

        # Bootstrap last value
        last_norm_obs = normalize_obs_jax(next_raw_obs, obs_mean, obs_var, ppo_cfg.clip_obs)
        _, _, last_val = actor_critic_apply(params, last_norm_obs, ppo_cfg.activation)

        # 2. GAE
        def _gae_step(gae_carry, inp):
            val_t, rew_t, done_t, next_val_t = inp
            not_done = 1.0 - done_t.astype(jnp.float32)
            delta = rew_t + ppo_cfg.gamma * next_val_t * not_done - val_t
            gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * not_done * gae_carry
            return gae, gae

        next_vals = jnp.concatenate([traj_val[1:], last_val[None, :]], axis=0)
        _, adv = jax.lax.scan(
            _gae_step,
            jnp.zeros((n_envs,), dtype=jnp.float32),
            (traj_val, traj_rew, traj_done, next_vals),
            reverse=True,
        )
        ret = adv + traj_val

        # Flatten (T, N, ...) -> (T*N, ...)
        flat_obs = b_norm_obs.reshape(batch_size, env.obs_dim)
        flat_act = traj_act.reshape(batch_size, env.action_dim)
        flat_logp = traj_logp.reshape(batch_size)
        flat_adv = adv.reshape(batch_size)
        flat_ret = ret.reshape(batch_size)
        flat_can_switch = traj_can_switch.reshape(batch_size)
        flat_adv = (flat_adv - jnp.mean(flat_adv)) / (jnp.std(flat_adv) + 1e-8)

        # 3. PPO epochs + minibatches
        def _ppo_loss(p, mb_obs, mb_act, mb_old_logp, mb_adv, mb_ret, mb_can_switch):
            out, log_std, val = actor_critic_apply(p, mb_obs, ppo_cfg.activation)
            if is_vel_pair:
                vel_mean = out[..., :8]
                pair_logits = out[..., 8:14]
                mb_pair = jnp.clip(jnp.rint(mb_act[:, 0]), 0, 5).astype(jnp.int32)
                mb_vel = mb_act[:, 1:9]
                new_logp_pair, raw_ent_pair = categorical_log_prob_and_entropy(pair_logits, mb_pair)
                mask_8 = PAIR_MASKS_8_JAX[mb_pair]
                new_logp = jnp.where(mb_can_switch, new_logp_pair, 0.0) + masked_gaussian_log_prob(
                    vel_mean, log_std, mb_vel, mask_8
                )
                ent_vel = jnp.mean(masked_gaussian_entropy(log_std, mask_8))
                sw_f = mb_can_switch.astype(jnp.float32)
                ent_pair_loss = jnp.mean(raw_ent_pair * sw_f)
                ent_pair = jnp.sum(raw_ent_pair * sw_f) / jnp.maximum(jnp.sum(sw_f), 1.0)
                ent = ent_vel
            else:
                new_logp = gaussian_log_prob(out, log_std, mb_act)
                ent = jnp.mean(gaussian_entropy(log_std))
                ent_pair_loss = jnp.float32(0.0)
                ent_pair = jnp.float32(0.0)

            log_ratio = new_logp - mb_old_logp
            ratio = jnp.exp(log_ratio)
            pg1 = mb_adv * ratio
            pg2 = mb_adv * jnp.clip(ratio, 1.0 - ppo_cfg.clip_range, 1.0 + ppo_cfg.clip_range)
            pg_loss = -jnp.mean(jnp.minimum(pg1, pg2))
            v_loss = 0.5 * jnp.mean((val - mb_ret) ** 2)
            approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
            loss = (
                pg_loss
                + ppo_cfg.vf_coef * v_loss
                - ppo_cfg.ent_coef * ent
                - (ppo_cfg.pair_ent_coef * ent_pair_loss if is_vel_pair else 0.0)
            )
            return loss, (pg_loss, v_loss, ent, ent_pair, approx_kl)

        grad_fn = jax.value_and_grad(_ppo_loss, has_aux=True)

        def _epoch_step(carry, k_ep):
            p, o_st = carry
            perm = jax.random.permutation(k_ep, batch_size)[: effective_minibatches * minibatch_size]
            mb_idx = perm.reshape(effective_minibatches, minibatch_size)

            def _mb_step(c_mb, idxs):
                p_mb, o_mb = c_mb
                (_, aux), grads = grad_fn(
                    p_mb,
                    flat_obs[idxs],
                    flat_act[idxs],
                    flat_logp[idxs],
                    flat_adv[idxs],
                    flat_ret[idxs],
                    flat_can_switch[idxs],
                )
                grads = jax.lax.cond(
                    freeze_actor,
                    lambda g: {
                        "actor": jax.tree.map(jnp.zeros_like, g["actor"]),
                        "critic": g["critic"],
                        "log_std": jnp.zeros_like(g["log_std"]),
                    },
                    lambda g: g,
                    grads,
                )
                updates, o_next = optimizer.update(grads, o_mb, p_mb)
                p_next = optax.apply_updates(p_mb, updates)
                return (p_next, o_next), aux

            (p, o_st), aux_mbs = jax.lax.scan(_mb_step, (p, o_st), mb_idx)
            return (p, o_st), jax.tree.map(jnp.mean, aux_mbs)

        epoch_keys = jax.random.split(k_ppo, int(ppo_cfg.n_epochs))
        (params, opt_state), aux_epochs = jax.lax.scan(_epoch_step, (params, opt_state), epoch_keys)
        pg_loss, v_loss, ent, ent_pair, approx_kl = [jnp.mean(x) for x in aux_epochs]

        # Aggregate episode completion metrics
        done_mask = traj_metrics["done"]
        n_done = jnp.maximum(jnp.sum(done_mask), 1.0)

        def _ep_mean(key: str) -> jax.Array:
            return jnp.sum(traj_metrics[key] * done_mask) / n_done

        summary = {
            "n_done": jnp.sum(done_mask),
            "ep_return": _ep_mean("ep_return"),
            "ep_len": _ep_mean("ep_len"),
            "home_goal_rate": _ep_mean("home_goal"),
            "away_goal_rate": _ep_mean("away_goal"),
            "oob_rate": _ep_mean("oob"),
            "oob_home_fault_rate": _ep_mean("oob_home_fault"),
            "oob_away_fault_rate": _ep_mean("oob_away_fault"),
            "touched_rate": _ep_mean("touched"),
            "save_block_rate": _ep_mean("save_block"),
            "shot_on_target_rate": _ep_mean("shot_on_target"),
            "pass_completed_rate": _ep_mean("pass_completed"),
            "own_goal_rate": _ep_mean("own_goal"),
            "spin_spam_rate": _ep_mean("spin_spam"),
            "ep_slide_m": _ep_mean("ep_slide_m"),
            "ep_spin_rad": _ep_mean("ep_spin_rad"),
            "ep_pair_switches": _ep_mean("ep_pair_switches"),
            "ep_dead_reserves": _ep_mean("ep_dead_reserves"),
            "ep_dead_reserves_gap": _ep_mean("ep_dead_reserves_gap"),
            "ep_dead_reserves_home": _ep_mean("ep_dead_reserves_home"),
            "ep_dead_reserves_away": _ep_mean("ep_dead_reserves_away"),
            "home_dead_ball_resets": _ep_mean("home_dead_ball_resets"),
            "dribble_adj_rate": _ep_mean("dribble_adj"),
            "dribble_skip_rate": _ep_mean("dribble_skip"),
            "dribble_3bar_12_rate": _ep_mean("dribble_3bar_12"),
            "dribble_3bar_23_rate": _ep_mean("dribble_3bar_23"),
            "dribble_3bar_13_rate": _ep_mean("dribble_3bar_13"),
            "dribble_5bar_rate": _ep_mean("dribble_5bar"),
            "ep_dribble_total": _ep_mean("ep_dribble_total"),
            "pass_5_to_3_rate": _ep_mean("pass_5_to_3"),
            "pass_5_to_3_catch_rate": _ep_mean("pass_5_to_3_catch"),
            "sidewall_bounce_rate": _ep_mean("sidewall_bounce"),
            "goal_adj_dribble_rate": _ep_mean("goal_adj_dribble"),
            "goal_skip_dribble_rate": _ep_mean("goal_skip_dribble"),
            "goal_pass_53_rate": _ep_mean("goal_pass_53"),
            "goal_bank_rate": _ep_mean("goal_bank"),
            "goal_multi_bank_rate": _ep_mean("goal_multi_bank"),
            "skill_assisted_goal_rate": _ep_mean("skill_assisted_goal"),
            "tactical_finish_goal_rate": _ep_mean("tactical_finish_goal"),
            "home_possession_s": _ep_mean("home_possession_s"),
            "trap_rate": _ep_mean("trap_rate"),
            "mean_possession_duration": _ep_mean("mean_possession_duration"),
            "p99_delta_a": jnp.percentile(traj_metrics["step_delta_a_l2"], 99.0),
            "policy_loss": pg_loss,
            "value_loss": v_loss,
            "entropy": ent,
            "pair_entropy": ent_pair,
            "approx_kl": approx_kl,
            "step_reward_mean": jnp.mean(traj_rew),
        }
        return params, opt_state, env_state, next_raw_obs, obs_mean, obs_var, obs_count, rng, opp_style, summary

    # Signal handling for safe pause/resume
    stop_event = threading.Event()
    prev_handlers: dict[int, Any] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread:
        def _handle_stop(signum: int, frame: Any) -> None:
            del signum, frame
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)

    def _save_all(completed: int, anneal_p: float, opp_name: str) -> None:
        save_policy_npz(
            latest_npz,
            params,
            obs_mean,
            obs_var,
            obs_count,
            action_mode=env_cfg.action_mode,
            activation=ppo_cfg.activation,
            clip_obs=ppo_cfg.clip_obs,
            pair_switch_cooldown_steps=env_cfg.pair_switch_cooldown_steps,
            pair_switch_penalty=env_cfg.pair_switch_penalty,
            inactive_rod_settle_max_cmd=env_cfg.inactive_rod_settle_max_cmd,
        )
        r_payload = {
            "completed_timesteps": int(completed),
            "best_eval_score": float(best_eval_score),
            "opt_state": jax.device_get(opt_state),
            "rng": np.asarray(jax.device_get(rng)),
            "pfsp_pool": [
                (jax.device_get(sp), np.asarray(jax.device_get(sm)), np.asarray(jax.device_get(sv)))
                for sp, sm, sv in pfsp_pool
            ],
        }
        tmp_pkl = latest_pkl.with_suffix(".pkl.tmp")
        with open(tmp_pkl, "wb") as f:
            pickle.dump(r_payload, f)
        os.replace(tmp_pkl, latest_pkl)

        st_payload = {
            "target_timesteps": int(ppo_cfg.total_timesteps),
            "completed_timesteps": int(completed),
            "anneal_progress": float(anneal_p),
            "action_mode": env_cfg.action_mode,
            "opponent": opp_name,
            "best_eval_score": float(best_eval_score),
        }
        tmp_json = state_json.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(st_payload, indent=2), encoding="utf-8")
        os.replace(tmp_json, state_json)

    completed_steps = start_step
    last_ckpt_step = start_step
    last_eval_step = start_step
    last_pool_step = start_step
    last_snap_step = start_step
    last_koth_step = start_step
    last_eval_score = -1e9
    koth_proc: subprocess.Popen | None = None
    koth_chal_path: Path = koth_dir / "challenger.npz"
    koth_out_path: Path = koth_dir / "eval.json"
    koth_launch_step = start_step
    snap_scores: dict[str, float] = {}
    if (pool_snap_dir / "scores.json").exists():
        try:
            snap_scores = {k: float(v) for k, v in json.loads((pool_snap_dir / "scores.json").read_text()).items()}
        except Exception:  # noqa: BLE001
            snap_scores = {}

    def _save_params_npz(path: Path, p: Any, m: Any, v: Any, c: Any) -> None:
        save_policy_npz(
            path,
            p,
            m,
            v,
            c,
            action_mode=env_cfg.action_mode,
            activation=ppo_cfg.activation,
            clip_obs=ppo_cfg.clip_obs,
            pair_switch_cooldown_steps=env_cfg.pair_switch_cooldown_steps,
            pair_switch_penalty=env_cfg.pair_switch_penalty,
            inactive_rod_settle_max_cmd=env_cfg.inactive_rod_settle_max_cmd,
        )
    py_rng = np.random.default_rng(int(ppo_cfg.seed) + 777)

    # First JIT compile happens on update 0; track SPS after compile
    t_prev = time.monotonic()
    steps_prev = completed_steps
    update_idx = 0
    updates_done_start = start_step // steps_per_update
    current_opp_name = ppo_cfg.opponent

    try:
        while completed_steps < ppo_cfg.total_timesteps and not stop_event.is_set():
            progress = float(np.clip(completed_steps / max(1, ppo_cfg.total_timesteps), 0.0, 1.0))
            eff_anneal = float(np.clip(ppo_cfg.anneal_start + (1.0 - ppo_cfg.anneal_start) * progress, 0.0, 1.0))
            eff_critic_warmup_updates = int(ppo_cfg.critic_warmup_updates)
            if int(ppo_cfg.critic_warmup_steps) > 0:
                eff_critic_warmup_updates = max(
                    eff_critic_warmup_updates,
                    int(np.ceil(float(ppo_cfg.critic_warmup_steps) / float(steps_per_update))),
                )
            freeze_actor = jnp.bool_((updates_done_start + update_idx) < eff_critic_warmup_updates)
            current_opp_name = _select_curriculum_opponent(progress, ppo_cfg.opponent, ppo_cfg.curriculum)

            # Phase 4B Anchored KotH: 70% frozen Champion A / 20% PFSP pool / 10% Zero-OOB Classical Hard
            if current_opp_name == "koth" and champion is not None:
                u = py_rng.random()
                p_ch = float(ppo_cfg.koth_champion_prob)
                p_pf = float(ppo_cfg.koth_pfsp_prob)
                if u < p_ch:
                    opp_name_eff = "koth"
                    opp_p, opp_m, opp_v = champion
                elif u < p_ch + p_pf:
                    opp_name_eff = "self_play"
                    all_pool = fixed_pool + pfsp_pool
                    opp_p, opp_m, opp_v = all_pool[int(py_rng.integers(0, len(all_pool)))]
                else:
                    opp_name_eff = "classical_hard"
                    opp_p, opp_m, opp_v = champion
            # Phase 4A PFSP: (1 - self_play_classical_prob) historical pool + self_play_classical_prob Classical Hard
            elif current_opp_name == "self_play":
                if py_rng.random() < ppo_cfg.self_play_classical_prob:
                    opp_name_eff = "classical_hard"
                    opp_p, opp_m, opp_v = pfsp_pool[-1]
                else:
                    opp_name_eff = "self_play"
                    all_pool = fixed_pool + pfsp_pool
                    if len(all_pool) > 1 and py_rng.random() < 0.40:
                        opp_p, opp_m, opp_v = pfsp_pool[-1]
                    else:
                        idx_pool = int(py_rng.integers(0, len(all_pool)))
                        opp_p, opp_m, opp_v = all_pool[idx_pool]
            else:
                opp_name_eff = current_opp_name
                opp_p, opp_m, opp_v = pfsp_pool[-1]

            opp_id = jnp.int32(OPPONENT_IDS[opp_name_eff])
            anneal_j = jnp.float32(eff_anneal)

            params, opt_state, env_state, raw_obs, obs_mean, obs_var, obs_count, rng, opp_style, summary = train_one_update(
                params,
                opt_state,
                env_state,
                raw_obs,
                obs_mean,
                obs_var,
                obs_count,
                rng,
                anneal_j,
                opp_id,
                opp_p,
                opp_m,
                opp_v,
                freeze_actor,
                opp_style,
            )
            # Block for accurate timing & logging on log steps
            update_idx += 1
            completed_steps += steps_per_update

            if update_idx == 1 or (update_idx % int(ppo_cfg.log_every_updates) == 0) or completed_steps >= ppo_cfg.total_timesteps:
                s = {k: float(jax.device_get(v)) for k, v in summary.items()}
                now = time.monotonic()
                dt = max(now - t_prev, 1e-6)
                sps = (completed_steps - steps_prev) / dt
                t_prev = now
                steps_prev = completed_steps

                if not np.isfinite(s["policy_loss"]) or not np.isfinite(s["value_loss"]):
                    raise RuntimeError(f"Non-finite PPO loss detected at step {completed_steps}: {s}")

                writer.add_scalar("perf/sps", sps, completed_steps)
                writer.add_scalar("train/anneal_progress", eff_anneal, completed_steps)
                writer.add_scalar("train/policy_loss", s["policy_loss"], completed_steps)
                writer.add_scalar("train/value_loss", s["value_loss"], completed_steps)
                writer.add_scalar("train/entropy", s["entropy"], completed_steps)
                if is_vel_pair:
                    writer.add_scalar("train/pair_entropy", s["pair_entropy"], completed_steps)
                writer.add_scalar("train/approx_kl", s["approx_kl"], completed_steps)
                writer.add_scalar("rollout/step_reward_mean", s["step_reward_mean"], completed_steps)
                if s["n_done"] > 0:
                    for key in (
                        "ep_return",
                        "ep_len",
                        "home_goal_rate",
                        "away_goal_rate",
                        "oob_rate",
                        "oob_home_fault_rate",
                        "oob_away_fault_rate",
                        "touched_rate",
                        "save_block_rate",
                        "shot_on_target_rate",
                        "pass_completed_rate",
                        "own_goal_rate",
                        "spin_spam_rate",
                        "ep_slide_m",
                        "ep_spin_rad",
                        "ep_pair_switches",
                        "ep_dead_reserves",
                        "ep_dead_reserves_gap",
                        "ep_dead_reserves_home",
                        "ep_dead_reserves_away",
                        "home_dead_ball_resets",
                        "dribble_adj_rate",
                        "dribble_skip_rate",
                        "dribble_3bar_12_rate",
                        "dribble_3bar_23_rate",
                        "dribble_3bar_13_rate",
                        "pass_5_to_3_rate",
                        "pass_5_to_3_catch_rate",
                        "sidewall_bounce_rate",
                        "skill_assisted_goal_rate",
                        "tactical_finish_goal_rate",
                        "goal_bank_rate",
                        "home_possession_s",
                        "trap_rate",
                        "mean_possession_duration",
                        "p99_delta_a",
                    ):
                        writer.add_scalar(f"rollout/{key}", s[key], completed_steps)

                rec = {
                    "step": completed_steps,
                    "sps": round(sps, 1),
                    "opp": opp_name_eff,
                    "anneal": round(progress, 3),
                    **{k: round(v, 5) for k, v in s.items()},
                }
                with metrics_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

                pair_str = (
                    f" | sw={s.get('ep_pair_switches', 0.0):.1f} p_ent={s.get('pair_entropy', 0.0):.2f}"
                    if is_vel_pair
                    else ""
                )
                print(
                    f"[MJX] step={completed_steps:,}/{ppo_cfg.total_timesteps:,} "
                    f"| sps={sps:,.0f} | opp={opp_name_eff} | anneal={progress:.2f} "
                    f"| ret={s['ep_return']:+.3f} | gH={s['home_goal_rate']:.2f} "
                    f"| gA={s['away_goal_rate']:.2f} | ownG={s.get('own_goal_rate', 0.0):.2f} | oobH={s['oob_home_fault_rate']:.2f} | spam={s['spin_spam_rate']:.2f} "
                    f"| slide={s.get('ep_slide_m', 0.0):.2f}m spin={s.get('ep_spin_rad', 0.0):.1f}rad"
                    f" | trap={s.get('trap_rate', 0.0):.2f} poss={s.get('mean_possession_duration', 0.0):.2f}s da99={s.get('p99_delta_a', 0.0):.2f}"
                    f" | rst={s.get('ep_dead_reserves', 0.0):.2f}({s.get('ep_dead_reserves_gap', 0.0):.2f}g/{s.get('ep_dead_reserves_home', 0.0):.2f}h/{s.get('ep_dead_reserves_away', 0.0):.2f}a)"
                    f"{pair_str} | kl={s['approx_kl']:.4f}",
                    flush=True,
                )

            if (completed_steps - last_pool_step) >= int(ppo_cfg.pool_update_every_steps):
                pfsp_pool.append((params, obs_mean, obs_var))
                if len(pfsp_pool) > int(ppo_cfg.pool_max_size):
                    pfsp_pool = pfsp_pool[-int(ppo_cfg.pool_max_size) :]
                last_pool_step = completed_steps

            # Sparse on-disk PFSP snapshots (every 10M, rolling cap of top-K by latest CPU eval score)
            if (completed_steps - last_snap_step) >= int(ppo_cfg.pool_snapshot_every_steps):
                pool_snap_dir.mkdir(parents=True, exist_ok=True)
                snap_path = pool_snap_dir / f"pool_{completed_steps // 1_000_000:04d}M.npz"
                _save_params_npz(snap_path, params, obs_mean, obs_var, obs_count)
                snap_scores[str(snap_path)] = float(last_eval_score)
                keep_k = max(1, int(ppo_cfg.pool_snapshot_keep))
                if len(snap_scores) > keep_k:
                    ranked = sorted(snap_scores.items(), key=lambda kv: kv[1], reverse=True)
                    for drop_path, _ in ranked[keep_k:]:
                        Path(drop_path).unlink(missing_ok=True)
                        snap_scores.pop(drop_path, None)
                (pool_snap_dir / "scores.json").write_text(json.dumps(snap_scores, indent=2), encoding="utf-8")
                last_snap_step = completed_steps

            # Phase 4B non-blocking KotH evaluation (CPU subprocess; GPU keeps training)
            if is_koth and champion is not None:
                if koth_proc is not None and koth_proc.poll() is not None:
                    res_k: dict[str, Any] = {}
                    try:
                        lines = [ln for ln in koth_out_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")]
                        res_k = json.loads(lines[-1]) if lines else {}
                    except Exception as exc:  # noqa: BLE001
                        print(f"[KOTH] failed to parse eval output: {exc}", flush=True)
                    if res_k:
                        koth_round += 1
                        wr = float(res_k.get("challenger_win_rate", 0.0))
                        oobr = float(res_k.get("challenger_oob_rate", 1.0))
                        promote = (wr >= float(ppo_cfg.koth_promote_win_rate)) and (oobr < float(ppo_cfg.koth_max_oob_rate))
                        event = {
                            "round": koth_round,
                            "eval_launch_step": int(koth_launch_step),
                            "result_step": int(completed_steps),
                            "challenger_path": str(koth_chal_path),
                            "champion_path": champion_path_cur,
                            "promoted": bool(promote),
                            **res_k,
                        }
                        if promote:
                            koth_promotions += 1
                            # Push old Champion A into the historical PFSP pool (persisted on disk too)
                            fixed_pool.append(champion)
                            pool_snap_dir.mkdir(parents=True, exist_ok=True)
                            import shutil as _sh

                            _sh.copyfile(champion_path_cur, pool_snap_dir / f"ex_champion_{koth_promotions - 1:03d}.npz")
                            new_champ_path = koth_dir / f"champion_{koth_promotions:03d}.npz"
                            os.replace(koth_chal_path, new_champ_path)
                            champion_path_cur = str(new_champ_path)
                            cp_n, cm_n, cv_n, _ = load_policy_npz(new_champ_path)
                            champion = (cp_n, cm_n, cv_n)
                            event["new_champion_path"] = champion_path_cur
                            print(f"[KOTH] PROMOTION #{koth_promotions}: B beat A wr={wr:.3f} oob={oobr:.3f} -> new Champion {new_champ_path.name}", flush=True)
                        else:
                            Path(koth_chal_path).unlink(missing_ok=True)
                            print(f"[KOTH] round {koth_round}: B vs A wr={wr:.3f} oob={oobr:.3f} (no promotion)", flush=True)
                        writer.add_scalar("koth/challenger_win_rate", wr, completed_steps)
                        writer.add_scalar("koth/challenger_oob_rate", oobr, completed_steps)
                        writer.add_scalar("koth/promotions", koth_promotions, completed_steps)
                        with koth_log_jsonl.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(event) + "\n")
                        koth_state_json.write_text(
                            json.dumps({"champion_path": champion_path_cur, "round": koth_round, "promotions": koth_promotions}, indent=2),
                            encoding="utf-8",
                        )
                    koth_proc = None

                if koth_proc is None and (completed_steps - last_koth_step) >= int(ppo_cfg.koth_eval_every_steps):
                    koth_chal_path = koth_dir / f"challenger_{completed_steps // 1_000_000:04d}M.npz"
                    _save_params_npz(koth_chal_path, params, obs_mean, obs_var, obs_count)
                    koth_out_path = koth_dir / f"eval_{completed_steps // 1_000_000:04d}M.json"
                    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_koth_h2h.py"
                    sub_env = dict(os.environ)
                    sub_env["CUDA_VISIBLE_DEVICES"] = ""
                    sub_env["JAX_PLATFORMS"] = "cpu"
                    sub_env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
                    with open(koth_out_path, "w", encoding="utf-8") as fout:
                        koth_proc = subprocess.Popen(
                            [
                                sys.executable,
                                str(script),
                                "--challenger", str(koth_chal_path),
                                "--champion", champion_path_cur,
                                "--episodes", str(int(ppo_cfg.koth_eval_episodes)),
                                "--workers", str(int(ppo_cfg.koth_eval_workers)),
                                "--latency-steps", str(int(ppo_cfg.eval_latency_steps)),
                                "--seed", str(10000 + 1000 * koth_round),
                            ],
                            stdout=fout,
                            stderr=subprocess.STDOUT,
                            env=sub_env,
                            cwd=str(Path(__file__).resolve().parents[2]),
                        )
                    koth_launch_step = completed_steps
                    last_koth_step = completed_steps
                    print(f"[KOTH] launched CPU H2H eval ({ppo_cfg.koth_eval_episodes} eps) for {koth_chal_path.name}", flush=True)

            if (completed_steps - last_ckpt_step) >= int(ppo_cfg.checkpoint_every_steps):
                _save_all(completed_steps, progress, current_opp_name)
                last_ckpt_step = completed_steps

            if (completed_steps - last_eval_step) >= int(ppo_cfg.eval_every_steps) or completed_steps >= ppo_cfg.total_timesteps:
                _save_all(completed_steps, progress, current_opp_name)
                eval_metrics, eval_score = _run_cpu_eval(
                    latest_npz,
                    env_cfg,
                    n_episodes=int(ppo_cfg.eval_episodes),
                    progress=progress,
                    eval_nn_opponent_path=ppo_cfg.eval_nn_opponent_path,
                    eval_latency_steps=int(ppo_cfg.eval_latency_steps),
                )
                last_eval_score = float(eval_score)
                for ek, ev in eval_metrics.items():
                    writer.add_scalar(ek, ev, completed_steps)
                writer.flush()
                if (not is_koth) and eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    _save_params_npz(best_npz, params, obs_mean, obs_var, obs_count)
                print(
                    f"[CPU_EVAL] step={completed_steps:,} | score={eval_score:+.3f} (best={best_eval_score:+.3f}) | "
                    + " ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in eval_metrics.items()),
                    flush=True,
                )
                with metrics_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": completed_steps, "cpu_eval": eval_metrics, "score": eval_score}) + "\n")
                last_eval_step = completed_steps
                t_prev = time.monotonic()
                steps_prev = completed_steps

        # Harvest any in-flight KotH evaluation before exiting
        if is_koth and champion is not None and koth_proc is not None:
            koth_proc.wait()
            try:
                lines = [ln for ln in koth_out_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")]
                res_k = json.loads(lines[-1]) if lines else {}
            except Exception:  # noqa: BLE001
                res_k = {}
            if res_k:
                koth_round += 1
                wr = float(res_k.get("challenger_win_rate", 0.0))
                oobr = float(res_k.get("challenger_oob_rate", 1.0))
                promote = (wr >= float(ppo_cfg.koth_promote_win_rate)) and (oobr < float(ppo_cfg.koth_max_oob_rate))
                event = {
                    "round": koth_round,
                    "eval_launch_step": int(koth_launch_step),
                    "result_step": int(completed_steps),
                    "challenger_path": str(koth_chal_path),
                    "champion_path": champion_path_cur,
                    "promoted": bool(promote),
                    **res_k,
                }
                if promote:
                    koth_promotions += 1
                    new_champ_path = koth_dir / f"champion_{koth_promotions:03d}.npz"
                    os.replace(koth_chal_path, new_champ_path)
                    champion_path_cur = str(new_champ_path)
                    event["new_champion_path"] = champion_path_cur
                    print(f"[KOTH] FINAL PROMOTION #{koth_promotions}: wr={wr:.3f} oob={oobr:.3f}", flush=True)
                else:
                    Path(koth_chal_path).unlink(missing_ok=True)
                with koth_log_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
                koth_state_json.write_text(
                    json.dumps({"champion_path": champion_path_cur, "round": koth_round, "promotions": koth_promotions}, indent=2),
                    encoding="utf-8",
                )
            koth_proc = None

        if is_koth and champion_path_cur and Path(champion_path_cur).exists():
            import shutil as _sh

            _sh.copyfile(champion_path_cur, best_npz)

        progress = float(np.clip(completed_steps / max(1, ppo_cfg.total_timesteps), 0.0, 1.0))
        _save_all(completed_steps, progress, current_opp_name)
        if not best_npz.exists():
            _save_params_npz(best_npz, params, obs_mean, obs_var, obs_count)
        if completed_steps >= ppo_cfg.total_timesteps and not stop_event.is_set():
            (output_dir / "DONE.json").write_text(
                json.dumps(
                    {
                        "completed_timesteps": int(completed_steps),
                        "best_policy": str(best_npz.resolve()),
                        "koth_promotions": int(koth_promotions),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    finally:
        if is_main_thread:
            for sig, prev in prev_handlers.items():
                signal.signal(sig, prev)
        writer.close()

    return best_npz if best_npz.exists() else latest_npz
