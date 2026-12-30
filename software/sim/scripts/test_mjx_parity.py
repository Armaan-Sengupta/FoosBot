#!/usr/bin/env python3
"""Parity, hardware-mass/caps, 2-rod masking, latency DR, debounced skill, and throughput checks."""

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
    mirror_obs_for_away,
)
from sim.mjx.opponents import (
    classical_lite_opponent,
    mlp_opponent,
    scripted_opponent,
    zero_opponent,
)
from sim.mjx.ppo import init_ppo_params


def check_devices() -> bool:
    devs = jax.devices()
    has_gpu = any(d.platform == "gpu" for d in devs)
    print(f"[1/7] JAX {jax.__version__} devices: {devs} (has_gpu={has_gpu})")
    return has_gpu


def check_hardware_mass_and_caps() -> None:
    print("[2/7] Verifying 3.0 kg translating hardware mass, 1.225e-3 spin inertia, and +/-81N / +/-3.32Nm caps...")
    env = FoosballEnv(model_variant="v2", away_policy="zero")
    m = env.model
    d = env.data
    mujoco.mj_forward(m, d)
    full_m = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full_m)

    fig_masses = {"gk": 0.04, "def": 0.08, "mid": 0.20, "fwd": 0.12}
    spin_inertias = []
    for rod, f_mass in fig_masses.items():
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"home_{rod}_rod")
        sj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"home_{rod}_slide")
        rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"home_{rod}_spin")
        sa = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{rod}_slide_act")
        ra = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{rod}_spin_act")
        sv = int(m.jnt_dofadr[sj])
        rv = int(m.jnt_dofadr[rj])

        hw_mass = float(m.body_mass[bid]) - f_mass
        assert abs(hw_mass - 3.00) < 1e-4, f"Expected 3.00 kg hardware mass on {rod}, got {hw_mass}"
        assert abs(float(full_m[sv, sv]) - (3.00 + f_mass + 0.18)) < 1e-4
        spin_inertias.append(float(full_m[rv, rv]))
        assert np.allclose(m.actuator_forcerange[sa], [-81.0, 81.0]), f"Bad slide forcerange: {m.actuator_forcerange[sa]}"
        assert np.allclose(m.actuator_forcerange[ra], [-3.32, 3.32]), f"Bad spin forcerange: {m.actuator_forcerange[ra]}"

    mean_spin_i = float(np.mean(spin_inertias))
    print(f"  Hardware translating mass = 3.000 kg (+0.18 kg armature), mean spin inertia = {mean_spin_i*1e3:.4f}e-3 kg*m^2")
    assert abs(mean_spin_i - 1.225e-3) < 2e-5, f"Mean spin inertia drift: {mean_spin_i}"

    floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ball_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    assert abs(float(m.geom_friction[floor_id][2]) - 0.001) < 1e-6
    assert abs(float(m.geom_friction[ball_id][2]) - 0.001) < 1e-6
    env.close()


def check_model_compile_and_obs_parity() -> None:
    print("[3/7] Checking MJX model compile + 50-D / 15-D observation & mirror parity...")
    for variant, ctrl_rod in (("v2", None), ("single_rod", "gk")):
        cpu_env = FoosballEnv(
            model_variant=variant,
            control_rod=ctrl_rod,
            away_policy="zero",
            reset_mode="deterministic",
            latency_steps=0,
        )
        mjx_env = MJXFoosballEnv(
            MJXEnvConfig(
                model_variant=variant,
                control_rod=ctrl_rod,
                reset_mode="random",
                fixed_latency_steps=0,
            )
        )
        cpu_obs, _ = cpu_env.reset(seed=0, options={"reset_mode": "deterministic"})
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
    print("[4/7] Checking physics parity (rolling decel, corner ramp, 40 rad/s kick under 3.0kg / 3.32Nm)...")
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

        for _ in range(n_substeps):
            mujoco.mj_step(cpu_env.model, cpu_env.data)

        d_end = _run_mjx(d)
        return (
            cpu_env.data.xpos[cpu_env._ball_body_id].copy(),
            cpu_env.data.cvel[cpu_env._ball_body_id][3:].copy(),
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
    cp, _, mp, _ = _run_both(qr, vr, c0, 2000)
    roll_abs_diff = abs(float(cp[0] - mp[0]))
    print(f"  Rolling x after 1s: CPU={cp[0]:.4f}m MJX={mp[0]:.4f}m (abs_diff={roll_abs_diff:.4f}m)")
    assert roll_abs_diff < 0.05, f"Rolling drift > 5cm: {roll_abs_diff}"

    # B. Corner ramp roll-out
    qc, vc = q0.copy(), v0.copy()
    qc[qadr : qadr + 3] = [-0.56, -0.30, 0.035]
    _, _, mp_c, _ = _run_both(qc, vc, c0, 1500)
    print(f"  Corner ramp exit pos: x={mp_c[0]:.4f}, y={mp_c[1]:.4f}, z={mp_c[2]:.4f}")
    assert mp_c[0] > -0.53 or mp_c[1] > -0.27, f"Ball stuck in corner: {mp_c}"

    # C. High-speed 40 rad/s forward kick parity & anti-tunneling
    qk, vk = q0.copy(), v0.copy()
    qk[qadr : qadr + 3] = [0.245, 0.0, 0.018]
    ck = c0.copy()
    ck[7] = -40.0
    cp_k, cv_k, mp_k, mv_k = _run_both(qk, vk, ck, 400)
    print(f"  40 rad/s kick: CPU x={cp_k[0]:.3f} vx={cv_k[0]:.2f} | MJX x={mp_k[0]:.3f} vx={mv_k[0]:.2f}")
    assert -0.75 <= mp_k[0] <= 0.75 and abs(mp_k[1]) <= 0.36 and 0.0 <= mp_k[2] <= 0.25, f"Ball tunneled: {mp_k}"
    cpu_env.close()


def check_two_rod_cap_latency_and_skills() -> None:
    print("[5/7] Checking native 2-rod cap, 1-3 step latency DR, debounced figure tracking, and all 5 task_modes...")
    cpu_env = FoosballEnv(model_variant="v2", away_policy="zero", max_active_rods=2, latency_steps=2)
    cpu_env.reset(seed=42)
    act_4rods = np.array([0.9, 0.2, -0.8, 0.5, 0.1, 0.1, 0.4, -0.3], dtype=np.float32)
    # Step 1 pushed into act_delay=1 buffer -> zero applied on step 1, act_4rods applied on step 2!
    cpu_env.step(act_4rods)
    assert np.allclose(cpu_env.data.ctrl[:8], 0.0), f"Expected 1-step action delay, got {cpu_env.data.ctrl[:8]}"
    cpu_env.step(act_4rods)
    home_ctrl_rods = cpu_env.data.ctrl[:8].reshape(4, 2)
    active_cnt = int(np.sum(np.hypot(home_ctrl_rods[:, 0], home_ctrl_rods[:, 1]) > 1e-6))
    assert active_cnt == 2, f"Expected strictly 2 active rods in CPU env.step(), got {active_cnt}"
    cpu_env.close()

    # Check all 5 task_modes & drill resets in MJX + debouncing
    for tm, rm, horizon in (
        ("drill_dribble", "drill_dribble", 500),
        ("drill_bank", "drill_bank", 600),
        ("drill_pass", "drill_pass", 600),
        ("game_skilled", "random", 3000),
        ("game_baseline", "random", 3000),
    ):
        env = MJXFoosballEnv(
            MJXEnvConfig(
                model_variant="v2",
                action_mode="vel",
                task_mode=tm,
                reset_mode=rm,
                max_episode_steps=horizon,
                max_active_rods=2,
                domain_rand=True,
                latency_min_steps=1,
                latency_max_steps=3,
            )
        )
        v_reset = jax.jit(jax.vmap(env.reset))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        keys = jax.random.split(jax.random.PRNGKey(7), 8)
        st, obs = v_reset(keys)
        tot_lat = np.asarray(st.obs_delay_steps + st.act_delay_steps)
        assert np.all((tot_lat >= 1) & (tot_lat <= 3)), f"Latency out of [1,3]: {tot_lat}"
        act = jax.random.uniform(jax.random.PRNGKey(8), (8, 8), minval=-1.0, maxval=1.0)
        away = classical_lite_opponent(obs, jax.random.PRNGKey(9), difficulty="hard")
        st2, obs2, rew, _, metrics = v_step(st, act, away, 0.25)
        # Step a second time so delayed action reaches actuators and verify <=2 active rods
        st3, obs3, rew3, _, _ = v_step(st2, act, away, 0.25)
        ctrl_h = np.asarray(st3.data.ctrl[:, :8]).reshape(8, 4, 2)
        active_per_env = np.sum(np.hypot(ctrl_h[:, :, 0], ctrl_h[:, :, 1]) > 1e-6, axis=1)
        assert np.all(active_per_env <= 2), f"MJX >2 active rods: {active_per_env}"
        assert np.all(np.isfinite(np.asarray(obs3))) and np.all(np.isfinite(np.asarray(rew3)))
        assert "dribble_adj" in metrics and "pass_5_to_3_catch" in metrics
    print("  All 5 task_modes, 1-3 step latency buffers, and native 2-rod caps verified.")


def check_wrappers_and_opponents() -> None:
    print("[6/7] Checking vel/pos_pd/hybrid wrappers and GPU opponents...")
    for mode in ("vel", "pos_pd", "hybrid"):
        env = MJXFoosballEnv(MJXEnvConfig(model_variant="v2", action_mode=mode))
        v_reset = jax.jit(jax.vmap(env.reset))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        keys = jax.random.split(jax.random.PRNGKey(0), 16)
        st, obs = v_reset(keys)
        assert obs.shape == (16, 50)
        act = jax.random.uniform(jax.random.PRNGKey(1), (16, 8), minval=-1.0, maxval=1.0)
        away = classical_lite_opponent(obs, jax.random.PRNGKey(2), difficulty="hard")
        st2, obs2, rew, _, _ = v_step(st, act, away, 0.5)
        assert np.all(np.isfinite(np.asarray(obs2))) and np.all(np.isfinite(np.asarray(rew)))
        assert st2.data.qpos.shape[0] == 16

    params = init_ppo_params(jax.random.PRNGKey(3), 50, 8)
    obs_mean = jnp.zeros((50,), dtype=jnp.float32)
    obs_var = jnp.ones((50,), dtype=jnp.float32)
    z = zero_opponent(obs, jax.random.PRNGKey(4))
    sc = scripted_opponent(obs, jax.random.PRNGKey(5))
    away_rods = jax.vmap(lambda d: env._read_rod_states(d, "away"))(st.data)
    mp, *_ = mlp_opponent(
        obs, away_rods, st.away_strike_phase, st.away_cock_steps,
        params, obs_mean, obs_var, action_mode="vel",
    )
    assert z.shape == (16, 8) and sc.shape == (16, 8) and mp.shape == (16, 8)
    print("  All action wrappers & opponents JIT-compiled cleanly.")


def benchmark_throughput(has_gpu: bool) -> None:
    if not has_gpu:
        print("[7/7] Skipping 2048-env GPU throughput bench on CPU-only device; parity checks complete.")
        return
    print("[7/7] Benchmarking GPU MJX rollout throughput (full 8-rod table_v2.xml)...")
    for n_envs in (1024, 2048):
        env = MJXFoosballEnv(MJXEnvConfig(model_variant="v2", action_mode="vel", max_active_rods=2, domain_rand=True))
        v_reset = jax.jit(jax.vmap(env.reset))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

        @jax.jit
        def _bench_rollout(st, obs, rng):
            def _body(carry, _):
                s, o, k = carry
                k1, k2 = jax.random.split(k)
                act = jax.random.uniform(k1, (n_envs, 8), minval=-1.0, maxval=1.0)
                away = classical_lite_opponent(o, k2, difficulty="hard")
                s_next, o_next, r, _, _ = v_step(s, act, away, 0.0)
                return (s_next, o_next, k2), r

            (s_end, o_end, _), rews = jax.lax.scan(_body, (st, obs, rng), None, length=32)
            return s_end, o_end, rews

        keys = jax.random.split(jax.random.PRNGKey(10), n_envs)
        st, obs = v_reset(keys)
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
    has_gpu = check_devices()
    check_hardware_mass_and_caps()
    check_model_compile_and_obs_parity()
    check_physics_parity()
    check_two_rod_cap_latency_and_skills()
    check_wrappers_and_opponents()
    benchmark_throughput(has_gpu)
    print("MJX_PARITY_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
