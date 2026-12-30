#!/usr/bin/env python3
"""Collect ClassicalFoosballPolicy('hard') demos + 2-round DAgger for GPU MJX PPO warm-start."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np

from sim.actions.wrappers import PAIR_MASKS_4, PAIR_MASKS_8, ROD_PAIRS, wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy, ROD_NAMES
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, evaluate_matchup


_PAIR_TO_ID: dict[tuple[int, int], int] = {pair: idx for idx, pair in enumerate(ROD_PAIRS)}


def _active_rods_to_pair(active_rods: list[str] | tuple[str, ...], fallback: int = 0) -> int:
    idxs = sorted(ROD_NAMES.index(r) for r in active_rods if r in ROD_NAMES)
    if len(idxs) == 2:
        return _PAIR_TO_ID.get((idxs[0], idxs[1]), fallback)
    if len(idxs) == 1:
        other = 1 if idxs[0] == 0 else 0
        pair = tuple(sorted((idxs[0], other)))
        return _PAIR_TO_ID.get((pair[0], pair[1]), fallback)
    return fallback


def _mirror_obs_np(obs: np.ndarray) -> np.ndarray:
    m = obs.copy()
    m[..., 0] = -obs[..., 0]
    m[..., 3] = -obs[..., 3]
    home = obs[..., 6:26].reshape(obs.shape[:-1] + (4, 5))
    away = obs[..., 26:46].reshape(obs.shape[:-1] + (4, 5))
    flip = np.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    m[..., 6:26] = (away * flip).reshape(obs.shape[:-1] + (20,))
    m[..., 26:46] = (home * flip).reshape(obs.shape[:-1] + (20,))
    m[..., 46] = -obs[..., 48]
    m[..., 47] = obs[..., 49]
    m[..., 48] = -obs[..., 46]
    m[..., 49] = obs[..., 47]
    return m


def _collect_worker(args: tuple[int, int, str, str | None, int, str, int]) -> tuple[np.ndarray, np.ndarray]:
    worker_id, n_episodes, opp_name, student_ckpt, round_idx, action_mode, cooldown_steps = args
    is_vp = action_mode == "vel_pair"
    base_env = FoosballEnv(task="B", obs_mode="full", reset_mode="random", away_policy="zero")
    env: Any = (
        wrap_action_mode(
            base_env,
            mode="vel_pair",
            pair_switch_cooldown_steps=cooldown_steps,
            pair_switch_penalty=0.0,
        )
        if is_vp
        else base_env
    )
    expert_home = ClassicalFoosballPolicy(team="home", difficulty="hard", obs_spin_encoding="sincos")
    expert_home.configure_from_model(base_env.model)
    student = NumpyMLPPolicyAdapter(student_ckpt) if student_ckpt else None

    if opp_name == "scripted":
        away_pol: Any = ScriptedAwayPolicy(seed=worker_id + 100 + round_idx * 50)
        mirror_away = False
    else:
        diff = opp_name.replace("classical_", "")
        away_pol = ClassicalFoosballPolicy(team="away", difficulty=diff, obs_spin_encoding="sincos")
        away_pol.configure_from_model(base_env.model)
        mirror_away = (diff == "hard")

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rng = np.random.default_rng(worker_id * 997 + 13 + round_idx * 10007)

    try:
        for ep in range(n_episodes):
            seed = round_idx * 100_000 + worker_id * 1000 + ep
            obs, _ = env.reset(seed=seed)
            if hasattr(away_pol, "reset"):
                away_pol.reset(seed)
            away_pair = 0
            away_cd = 0
            for _ in range(base_env.max_episode_steps):
                base_obs = obs[:50]
                expert_act = expert_home(base_obs)
                a_act = away_pol(base_obs)

                if is_vp:
                    h_pair = _active_rods_to_pair(expert_home.last_decision.get("active_rods", ()), env._active_pair)
                    can_sw = env._pair_cooldown == 0
                    eff_h_pair = h_pair if can_sw else env._active_pair
                    target_h_vel = (expert_act * PAIR_MASKS_8[eff_h_pair]).astype(np.float32)
                    obs_list.append(obs.astype(np.float32))
                    act_list.append(
                        np.concatenate(
                            [
                                np.array([float(eff_h_pair)], dtype=np.float32),
                                target_h_vel,
                                np.array([1.0 if can_sw else 0.0], dtype=np.float32),
                            ]
                        )
                    )
                    if mirror_away and student is None:
                        a_req_pair = _active_rods_to_pair(away_pol.last_decision.get("active_rods", ()), away_pair)
                        a_can_sw = away_cd == 0
                        a_eff_pair = a_req_pair if a_can_sw else away_pair
                        a_switched = a_can_sw and (a_eff_pair != away_pair)
                        denom = float(max(1, cooldown_steps))
                        mir_50 = _mirror_obs_np(base_obs).astype(np.float32)
                        mir_obs = np.concatenate(
                            [mir_50, PAIR_MASKS_4[away_pair], np.array([float(away_cd) / denom], dtype=np.float32)]
                        ).astype(np.float32)
                        a_mir = a_act.copy()
                        a_mir[1::2] = -a_mir[1::2]
                        a_mir = (a_mir * PAIR_MASKS_8[a_eff_pair]).astype(np.float32)
                        obs_list.append(mir_obs)
                        act_list.append(
                            np.concatenate(
                                [
                                    np.array([float(a_eff_pair)], dtype=np.float32),
                                    a_mir,
                                    np.array([1.0 if a_can_sw else 0.0], dtype=np.float32),
                                ]
                            )
                        )
                        away_pair = a_eff_pair
                        away_cd = cooldown_steps if a_switched else max(away_cd - 1, 0)

                    if student is not None:
                        step_vp = student.act(obs)
                        if rng.random() < 0.15:
                            step_vp = step_vp.copy()
                            step_vp[1:9] = np.clip(step_vp[1:9] + rng.normal(0.0, 0.05, size=8), -1.0, 1.0)
                        step_h = step_vp.astype(np.float32)
                    else:
                        step_vel = expert_act
                        if rng.random() < 0.10:
                            step_vel = np.clip(expert_act + rng.normal(0.0, 0.06, size=8), -1.0, 1.0).astype(np.float32)
                        step_h = np.concatenate([np.array([float(h_pair)], dtype=np.float32), step_vel]).astype(np.float32)
                else:
                    obs_list.append(obs.astype(np.float32))
                    act_list.append(expert_act.astype(np.float32))
                    if mirror_away and student is None:
                        obs_list.append(_mirror_obs_np(obs).astype(np.float32))
                        a_mir = a_act.copy()
                        a_mir[1::2] = -a_mir[1::2]
                        act_list.append(a_mir.astype(np.float32))

                    if student is not None:
                        # DAgger: roll out student (with slight noise on 15% of steps)
                        step_h = student.act(obs)
                        if rng.random() < 0.15:
                            step_h = np.clip(step_h + rng.normal(0.0, 0.05, size=8), -1.0, 1.0).astype(np.float32)
                    else:
                        step_h = expert_act
                        if rng.random() < 0.10:
                            step_h = np.clip(expert_act + rng.normal(0.0, 0.06, size=8), -1.0, 1.0).astype(np.float32)

                base_env._away_policy = lambda _o, a=a_act: a
                obs, _, term, trunc, _ = env.step(step_h)
                if term or trunc:
                    break
    finally:
        env.close()

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def _train_bc(
    obs_all: np.ndarray,
    act_all: np.ndarray,
    out_path: Path,
    *,
    epochs: int,
    batch_size: int,
    lr_init: float,
    lr_end: float,
    action_mode: str = "vel",
    cooldown_steps: int = 10,
    init_actor: Any = None,
) -> tuple[Any, float]:
    import jax
    import jax.numpy as jnp
    import optax
    from sim.mjx.env import PAIR_MASKS_8_JAX
    from sim.mjx.ppo import init_ppo_params, save_policy_npz

    is_vp = action_mode == "vel_pair"
    obs_mean = np.mean(obs_all, axis=0).astype(np.float32)
    obs_var = np.maximum(np.var(obs_all, axis=0), 1e-6).astype(np.float32)
    norm_obs = np.clip((obs_all - obs_mean) / np.sqrt(obs_var + 1e-8), -10.0, 10.0).astype(np.float32)

    hidden_sizes = (512, 512, 256)
    obs_dim = 55 if is_vp else 50
    act_dim = 9 if is_vp else 8
    actor_out_dim = 14 if is_vp else 8
    log_std_dim = 8
    params = init_ppo_params(
        jax.random.PRNGKey(0),
        obs_dim,
        act_dim,
        hidden_sizes=hidden_sizes,
        log_std_init=-1.6 if is_vp else -1.8,
        actor_out_dim=actor_out_dim,
        log_std_dim=log_std_dim,
    )
    actor_params = init_actor if init_actor is not None else params["actor"]

    n_samples = norm_obs.shape[0]
    steps_per_epoch = max(1, n_samples // batch_size)
    lr_sched = optax.cosine_decay_schedule(
        init_value=lr_init,
        decay_steps=epochs * steps_per_epoch,
        alpha=lr_end / max(lr_init, 1e-8),
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_sched))
    opt_state = optimizer.init(actor_params)

    spin_weights = jnp.array([1.0, 1.5, 1.0, 1.5, 1.0, 1.5, 1.0, 1.5], dtype=jnp.float32)

    def _forward(ap: list[dict[str, jax.Array]], x: jax.Array) -> jax.Array:
        for i, layer in enumerate(ap):
            x = x @ layer["w"] + layer["b"]
            if i < len(ap) - 1:
                x = jax.nn.silu(x)
        return x

    @jax.jit
    def _train_step(ap, ost, bx, by):
        def _loss(p):
            pred = _forward(p, bx)
            if is_vp:
                pair_targets = jnp.clip(jnp.rint(by[:, 0]), 0, 5).astype(jnp.int32)
                vel_targets = by[:, 1:9]
                can_sw = by[:, 9]
                mask_8 = PAIR_MASKS_8_JAX[pair_targets]
                vel_pred = pred[:, :8]
                pair_logits = pred[:, 8:14]
                diff = (vel_pred - vel_targets) * mask_8
                vel_loss = jnp.mean((diff ** 2) * spin_weights) + 0.25 * jnp.mean(jnp.abs(diff) * spin_weights)
                pair_ce = optax.softmax_cross_entropy_with_integer_labels(pair_logits, pair_targets)
                pair_loss = jnp.sum(pair_ce * can_sw) / jnp.maximum(jnp.sum(can_sw), 1.0)
                return vel_loss + 0.25 * pair_loss, jnp.mean(diff ** 2)
            diff = pred - by
            mse = jnp.mean((diff ** 2) * spin_weights)
            l1 = jnp.mean(jnp.abs(diff) * spin_weights)
            return mse + 0.25 * l1, jnp.mean(diff ** 2)

        (_, raw_mse), grads = jax.value_and_grad(_loss, has_aux=True)(ap)
        updates, ost_next = optimizer.update(grads, ost, ap)
        return optax.apply_updates(ap, updates), ost_next, raw_mse

    x_dev = jnp.asarray(norm_obs)
    y_dev = jnp.asarray(act_all)
    rng = np.random.default_rng(42)

    final_mse = 0.0
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_samples)[: steps_per_epoch * batch_size]
        batches = perm.reshape(steps_per_epoch, batch_size)
        mses = []
        for idx in batches:
            actor_params, opt_state, raw_mse = _train_step(actor_params, opt_state, x_dev[idx], y_dev[idx])
            mses.append(float(raw_mse))
        final_mse = float(np.mean(mses))
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"[BC] epoch={epoch:03d}/{epochs} | raw_mse={final_mse:.6f}", flush=True)

    params["actor"] = actor_params
    save_policy_npz(
        out_path,
        params,
        jnp.asarray(obs_mean),
        jnp.asarray(obs_var),
        jnp.float32(float(n_samples)),
        action_mode=action_mode,
        activation="silu",
        clip_obs=10.0,
        pair_switch_cooldown_steps=cooldown_steps,
        pair_switch_penalty=0.002,
    )
    return actor_params, final_mse


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior cloning + 2-round DAgger from ClassicalFoosballPolicy('hard')")
    parser.add_argument("--output", type=str, default="runs/round2_bc/bc_classical_hard_vel.npz")
    parser.add_argument("--action-mode", type=str, choices=["vel", "vel_pair"], default="vel")
    parser.add_argument("--cooldown-steps", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=480, help="Initial expert episodes")
    parser.add_argument("--dagger-episodes", type=int, default=320, help="Student rollout episodes per DAgger round")
    parser.add_argument("--dagger-rounds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dagger-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    opps = ["classical_hard", "classical_medium", "classical_easy", "scripted"]

    # Round 0: Pure expert demos
    eps_per_worker = max(1, args.episodes // args.workers)
    tasks0 = [
        (i, eps_per_worker, opps[i % len(opps)], None, 0, args.action_mode, args.cooldown_steps)
        for i in range(args.workers)
    ]
    print(f"[BC Round 0] Collecting expert demos ({args.workers * eps_per_worker} episodes, mode={args.action_mode})...", flush=True)
    with ctx.Pool(processes=args.workers) as pool:
        results0 = pool.map(_collect_worker, tasks0)

    obs_all = np.concatenate([r[0] for r in results0], axis=0)
    act_all = np.concatenate([r[1] for r in results0], axis=0)
    print(f"[BC Round 0] Dataset: {obs_all.shape[0]:,} transitions.", flush=True)

    actor_params, mse = _train_bc(
        obs_all, act_all, out_path,
        epochs=args.epochs, batch_size=args.batch_size, lr_init=2e-3, lr_end=1e-4,
        action_mode=args.action_mode, cooldown_steps=args.cooldown_steps,
    )

    # DAgger rounds
    for d_round in range(1, args.dagger_rounds + 1):
        d_eps = max(1, args.dagger_episodes // args.workers)
        tasks_d = [
            (i, d_eps, opps[i % len(opps)], str(out_path), d_round, args.action_mode, args.cooldown_steps)
            for i in range(args.workers)
        ]
        print(f"[DAgger Round {d_round}] Rolling out student ({args.workers * d_eps} episodes)...", flush=True)
        with ctx.Pool(processes=args.workers) as pool:
            res_d = pool.map(_collect_worker, tasks_d)
        obs_d = np.concatenate([r[0] for r in res_d], axis=0)
        act_d = np.concatenate([r[1] for r in res_d], axis=0)
        obs_all = np.concatenate([obs_all, obs_d], axis=0)
        act_all = np.concatenate([act_all, act_d], axis=0)
        print(f"[DAgger Round {d_round}] Aggregated dataset: {obs_all.shape[0]:,} transitions.", flush=True)
        actor_params, mse = _train_bc(
            obs_all, act_all, out_path,
            epochs=args.dagger_epochs, batch_size=args.batch_size, lr_init=1e-3, lr_end=5e-5,
            action_mode=args.action_mode, cooldown_steps=args.cooldown_steps,
            init_actor=actor_params,
        )

    print(f"[BC] Final saved policy: {out_path.resolve()} (raw_mse={mse:.6f})", flush=True)

    # 20-episode CPU verification
    adp = NumpyMLPPolicyAdapter(out_path)
    probe = FoosballEnv(away_policy="zero")
    opps_eval: dict[str, Any] = {"scripted": CallablePolicyAdapter(ScriptedAwayPolicy(seed=0))}
    for d in ("easy", "medium", "hard", "hard_alt"):
        c = ClassicalFoosballPolicy(team="away", difficulty=d, obs_spin_encoding="sincos")
        c.configure_from_model(probe.model)
        opps_eval[f"classical_{d}"] = CallablePolicyAdapter(c)
    probe.close()

    def _make_eval_env() -> Any:
        base = FoosballEnv(task="B", obs_mode="full", reset_mode="random", away_policy="zero", oob_fault_loss=True)
        if args.action_mode == "vel_pair":
            return wrap_action_mode(
                base,
                mode="vel_pair",
                pair_switch_cooldown_steps=args.cooldown_steps,
                pair_switch_penalty=0.0,
            )
        return base

    print("[BC] Verifying BC+DAgger policy on CPU MuJoCo (20 episodes each):", flush=True)
    for oname, oadp in opps_eval.items():
        res = evaluate_matchup(
            adp,
            oadp,
            _make_eval_env,
            n_episodes=20,
            base_seed=1000,
        )
        print(
            f"  vs {oname:16s}: {res['home_wins']:2d}-{res['away_wins']:2d}-{res['draws']:2d} "
            f"(win={res['home_win_rate']:.0%}, oobH={res['oob_home_faults']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
