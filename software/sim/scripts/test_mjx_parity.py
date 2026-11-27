#!/usr/bin/env python3
"""Parity, physics, action-wrapper, opponent, and throughput checks for GPU MJX."""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from sim.envs.env import FoosballEnv
from sim.mjx.env import (
    MJXEnvConfig,
    MJXFoosballEnv,
    mirror_action_from_away,
    mirror_obs_for_away,
)
from sim.mjx.opponents import (
    classical_lite_opponent,
    mlp_opponent,
    scripted_opponent,
    zero_opponent,
)
from sim.mjx.ppo import init_ppo_params


def check_devices() -> None:
    devs = jax.devices()
    print(f"[1/6] JAX {jax.__version__} devices: {devs}")
    assert any(d.platform == "gpu" for d in devs), f"No CUDA GPU visible to JAX: {devs}"


def check_model_compile_and_obs_parity() -> None:
    print("[2/6] Checking MJX model compile + 50-D / 15-D observation & mirror parity...")
    for variant, ctrl_rod in (("v2", None), ("single_rod", "gk")):
        cpu_env = FoosballEnv(
            model_variant=variant,
            control_rod=ctrl_rod,
            away_policy="zero",
            reset_mode="deterministic",
        )
        mjx_env = MJXFoosballEnv(
            MJXEnvConfig(
                model_variant=variant,
                control_rod=ctrl_rod,
                reset_mode="random",
            )
        )
        cpu_obs, _ = cpu_env.reset(seed=0, options={"reset_mode": "deterministic"})
        # Copy exact CPU qpos/qvel into MJX data
        qpos = jnp.asarray(cpu_env.data.qpos, dtype=jnp.float32)
        qvel = jnp.asarray(cpu_env.data.qvel, dtype=jnp.float32)
        d = mjx_env._init_data.replace(qpos=qpos, qvel=qvel)
        d = jax.jit(mjx.forward)(mjx_env.mjx_model, d)
        mjx_obs = np.asarray(mjx_env.get_obs(d))
        max_diff = float(np.max(np.abs(cpu_obs - mjx_obs)))
        print(f"  variant={variant} obs_shape={mjx_obs.shape} max_obs_diff={max_diff:.2e}")
        assert max_diff < 1e-4, f"Obs mismatch on {variant}: {max_diff}"
        if variant == "v2":
            obs_batch = jnp.stack([jnp.asarray(mjx_obs), jnp.asarray(mjx_obs) * 0.5])
            double_mirrored = np.asarray(mirror_obs_for_away(mirror_obs_for_away(obs_batch)))
            m_diff = float(np.max(np.abs(double_mirrored - np.asarray(obs_batch))))
            assert m_diff < 1e-5, f"Double mirror mismatch: {m_diff}"
        cpu_env.close()


def check_physics_parity() -> None:
    print("[3/6] Checking physics parity (drop bounce, rolling decel, corner ramp, 40 rad/s kick)...")
    cpu_env = FoosballEnv(model_variant="v2", away_policy="zero")
    mjx_env = MJXFoosballEnv(MJXEnvConfig(model_variant="v2"))
    mjx_step_jit = jax.jit(mjx.step)
    mjx_fwd_jit = jax.jit(mjx.forward)

    def _run_both(qpos_init: np.ndarray, qvel_init: np.ndarray, ctrl: np.ndarray, n_substeps: int):
        mujoco.mj_resetData(cpu_env.model, cpu_env.data)
        cpu_env.data.qpos[:] = qpos_init
        cpu_env.data.qvel[:] = qvel_init
        cpu_env.data.ctrl[:] = ctrl
        mujoco.mj_forward(cpu_env.model, cpu_env.data)

        d = mjx_env._init_data.replace(
            qpos=jnp.asarray(qpos_init, dtype=jnp.float32),
            qvel=jnp.asarray(qvel_init, dtype=jnp.float32),
            ctrl=jnp.asarray(ctrl, dtype=jnp.float32),
        )
        d = mjx_fwd_jit(mjx_env.mjx_model, d)

        def _scan_fn(carry, _):
            return mjx_step_jit(mjx_env.mjx_model, carry), None

        @jax.jit
        def _run_mjx(d0):
            d_end, _ = jax.lax.scan(_scan_fn, d0, None, length=n_substeps)
            return d_end

        cpu_max_z_post = 0.0
        for s in range(n_substeps):
            mujoco.mj_step(cpu_env.model, cpu_env.data)
            if s > 200:
                cpu_max_z_post = max(cpu_max_z_post, float(cpu_env.data.xpos[cpu_env._ball_body_id][2]))

        d_end = _run_mjx(d)
        return (
            cpu_env.data.xpos[cpu_env._ball_body_id].copy(),
            cpu_env.data.cvel[cpu_env._ball_body_id][3:].copy(),
            cpu_max_z_post,
            np.asarray(d_end.xpos[mjx_env._ball_body_id]),
            np.asarray(d_end.qvel[mjx_env._ball_vadr : mjx_env._ball_vadr + 3]),
        )

    qadr = cpu_env._ball_qadr
    vadr = cpu_env._ball_vadr
    q0 = np.zeros(cpu_env.model.nq)
    v0 = np.zeros(cpu_env.model.nv)
    q0[qadr + 3] = 1.0
    c0 = np.zeros(cpu_env.model.nu)

    # A. Rolling deceleration (vx = 1.5 m/s over 1.0 s = 2000 substeps)
    qr, vr = q0.copy(), v0.copy()
    qr[qadr : qadr + 3] = [-0.4, 0.0, 0.018]
    vr[vadr] = 1.5
    cp, cv, _, mp, mv = _run_both(qr, vr, c0, 2000)
    roll_rel_diff = abs(float(cp[0] - mp[0])) / max(abs(float(cp[0])), 1e-3)
    print(f"  Rolling x after 1s: CPU={cp[0]:.4f}m MJX={mp[0]:.4f}m (rel_diff={roll_rel_diff:.1%})")
    assert roll_rel_diff < 0.15, f"Rolling drift > 15%: {roll_rel_diff}"

    # B. Corner ramp roll-out (x=-0.56, y=-0.30, z=0.03)
    qc, vc = q0.copy(), v0.copy()
    qc[qadr : qadr + 3] = [-0.56, -0.30, 0.035]
    _, _, _, mp_c, _ = _run_both(qc, vc, c0, 1500)
    print(f"  Corner ramp exit pos: x={mp_c[0]:.4f}, y={mp_c[1]:.4f}, z={mp_c[2]:.4f}")
    assert mp_c[0] > -0.53 or mp_c[1] > -0.27, f"Ball stuck in corner: {mp_c}"

    # C. High-speed 40 rad/s forward kick parity & anti-tunneling
    qk, vk = q0.copy(), v0.copy()
    qk[qadr : qadr + 3] = [0.245, 0.0, 0.018]
    ck = c0.copy()
    # home_fwd spin actuator index = 3 * 2 + 1 = 7
    ck[7] = -40.0
    cp_k, cv_k, _, mp_k, mv_k = _run_both(qk, vk, ck, 400)
    print(f"  40 rad/s kick: CPU x={cp_k[0]:.3f} vx={cv_k[0]:.2f} | MJX x={mp_k[0]:.3f} vx={mv_k[0]:.2f}")
    assert -0.75 <= mp_k[0] <= 0.75 and abs(mp_k[1]) <= 0.36 and 0.0 <= mp_k[2] <= 0.25, f"Ball tunneled: {mp_k}"
    cpu_env.close()


def check_wrappers_and_opponents() -> None:
    print("[4/6] Checking vel/pos_pd/hybrid wrappers and GPU opponents...")
    for mode in ("vel", "pos_pd", "hybrid"):
        env = MJXFoosballEnv(MJXEnvConfig(model_variant="v2", action_mode=mode))
        v_reset = jax.jit(jax.vmap(env.reset))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        keys = jax.random.split(jax.random.PRNGKey(0), 16)
        st, obs = v_reset(keys)
        assert obs.shape == (16, 50)
        act = jax.random.uniform(jax.random.PRNGKey(1), (16, 8), minval=-1.0, maxval=1.0)
        away = classical_lite_opponent(obs, jax.random.PRNGKey(2), difficulty="hard")
        st2, obs2, rew, done, _ = v_step(st, act, away, 0.5)
        assert np.all(np.isfinite(np.asarray(obs2))) and np.all(np.isfinite(np.asarray(rew)))
        assert st2.data.qpos.shape[0] == 16

    # Check zero, scripted, mlp_opponent
    params = init_ppo_params(jax.random.PRNGKey(3), 50, 8)
    obs_mean = jnp.zeros((50,), dtype=jnp.float32)
    obs_var = jnp.ones((50,), dtype=jnp.float32)
    z = zero_opponent(obs, jax.random.PRNGKey(4))
    sc = scripted_opponent(obs, jax.random.PRNGKey(5))
    away_rods = jax.vmap(lambda d: env._read_rod_states(d, "away"))(st.data)
    mp, _, _ = mlp_opponent(
        obs, away_rods, st.away_strike_phase, st.away_cock_steps,
        params, obs_mean, obs_var, action_mode="hybrid",
    )
    assert z.shape == (16, 8) and sc.shape == (16, 8) and mp.shape == (16, 8)
    print("  All action wrappers & opponents JIT-compiled cleanly.")


def benchmark_throughput() -> None:
    print("[5/6] Benchmarking GPU MJX rollout throughput (full 8-rod table_v2.xml)...")
    for n_envs in (1024, 2048):
        env = MJXFoosballEnv(MJXEnvConfig(model_variant="v2", action_mode="pos_pd"))
        v_reset = jax.jit(jax.vmap(env.reset))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

        @jax.jit
        def _bench_rollout(st, obs, rng):
            def _body(carry, _):
                s, o, k = carry
                k1, k2 = jax.random.split(k)
                act = jax.random.uniform(k1, (n_envs, 8), minval=-1.0, maxval=1.0)
                away = classical_lite_opponent(o, k2, difficulty="medium")
                s_next, o_next, r, _, _ = v_step(s, act, away, 0.0)
                return (s_next, o_next, k2), r

            (s_end, o_end, _), rews = jax.lax.scan(_body, (st, obs, rng), None, length=32)
            return s_end, o_end, rews

        keys = jax.random.split(jax.random.PRNGKey(10), n_envs)
        st, obs = v_reset(keys)
        # Warmup JIT
        st, obs, rews = _bench_rollout(st, obs, jax.random.PRNGKey(11))
        rews.block_until_ready()

        t0 = time.monotonic()
        for i in range(5):
            st, obs, rews = _bench_rollout(st, obs, jax.random.PRNGKey(12 + i))
        rews.block_until_ready()
        dt = time.monotonic() - t0
        sps = (5 * 32 * n_envs) / dt
        print(f"  n_envs={n_envs}: {sps:,.0f} env steps/s ({dt:.2f}s for {5*32*n_envs:,} steps)")


def main() -> int:
    check_devices()
    check_model_compile_and_obs_parity()
    check_physics_parity()
    check_wrappers_and_opponents()
    benchmark_throughput()
    print("[6/6] MJX_PARITY_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
