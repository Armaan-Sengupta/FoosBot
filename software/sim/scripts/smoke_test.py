#!/usr/bin/env python3
"""Smoke test: load model, reset/step, scripted rollout, constraints, real_interface."""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    from sim import (
        ACTION_MODES,
        ENV_VERSION,
        ClassicalFoosballPolicy,
        FoosballEnv,
        wrap_action_mode,
    )
    from sim.envs.debug import StateLogger, replay_rollout
    from sim.envs.scripted import ScriptedAttackerPolicy
    from sim.real_interface import (
        DEFAULT_CALIBRATION_CHECKLIST,
        DelayedActionBuffer,
        DomainRandomizationRanges,
        LatencyBudget,
        SimActuatorAdapter,
        SimStateEstimator,
    )

    print(f"ENV_VERSION={ENV_VERSION}")
    assert ENV_VERSION == "2.0.0", ENV_VERSION

    # 1. Default v2 full table (table_v2.xml, 50-D sincos obs, 1.5 m/s, 40 rad/s, v2 events/rewards)
    env = FoosballEnv(task="B", constraint="none", away_policy="classical_hard")
    assert env.v_slide_max == 1.5 and env.w_spin_max == 40.0
    assert isinstance(env._away_policy, ClassicalFoosballPolicy)
    obs, info = env.reset(seed=0, options={"reset_mode": "deterministic"})
    assert obs.shape == (50,), obs.shape
    assert env.action_space.shape == (8,)
    print("v2 reset ok", obs[:6], info.get("constraint_id"), info.get("model_variant"))

    scale_mid = env.set_anneal_progress(0.5)
    assert np.isclose(scale_mid, 0.525)
    expected_info_keys = {
        "save_block",
        "shot_on_target",
        "pass_completed",
        "own_goal",
        "ball_stalled",
        "spin_spam",
        "wall_bank",
        "anneal_scale",
        "home_goal",
        "away_goal",
        "oob",
        "touched",
        "touch_count",
    }
    for i in range(50):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
        assert expected_info_keys.issubset(info.keys()), expected_info_keys - set(info.keys())
        if term or trunc:
            obs, info = env.reset(seed=i + 1)
    print("v2 steps + events/rewards ok", "anneal_scale=", info["anneal_scale"])

    # 2. Legacy v1 fallback (table_v1.xml, 42-D angle obs, v1 rewards)
    env_v1 = FoosballEnv(
        task="B",
        constraint="none",
        away_policy="zero",
        model_variant="v1",
        obs_spin_encoding="angle",
        reward_mode="v1",
        v_slide_max=0.8,
        w_spin_max=25.0,
    )
    obs_v1, _ = env_v1.reset(seed=0, options={"reset_mode": "deterministic"})
    assert obs_v1.shape == (42,), obs_v1.shape
    logger = StateLogger()
    summary = replay_rollout(env_v1, ScriptedAttackerPolicy(seed=2), seed=100, logger=logger)
    print("v1 replay ok", summary["steps"], summary["total_reward"], summary["home_goal"])
    env_v1.close()

    for c in ("no_direct", "require_pass", "no_same_rod_spam"):
        env_c = FoosballEnv(task="B", constraint=c, away_policy="zero")
        obs, _ = env_c.reset(seed=42)
        for _ in range(100):
            obs, r, term, trunc, info = env_c.step(ScriptedAttackerPolicy(seed=3)(obs))
            if term or trunc:
                break
        print(
            f"constraint {c}: home_goal={info.get('home_goal')} "
            f"valid={info.get('goal_valid')} touches={info.get('home_touch_count')}"
        )
        env_c.close()

    # 3. Single-rod GK Task C + goalie_shots + single_rod XML
    env_gk = FoosballEnv(
        task="C",
        control_rod="gk",
        model_variant="single_rod",
        reset_mode="goalie_shots",
        away_policy="zero",
    )
    assert env_gk.agent_team == "home"
    assert env_gk.observation_space.shape == (15,), env_gk.observation_space.shape
    assert env_gk.action_space.shape == (2,), env_gk.action_space.shape
    obs_gk, info_gk = env_gk.reset(seed=7)
    assert obs_gk.shape == (15,), obs_gk.shape
    assert obs_gk[3] < 0.0, f"Expected incoming shot toward -x, got vx={obs_gk[3]}"
    saw_touch = False
    for i in range(80):
        slide = float(np.clip((obs_gk[1] - obs_gk[6]) * 4.0, -1.0, 1.0))
        obs_gk, reward, term, trunc, info_gk = env_gk.step(np.array([slide, 0.2], dtype=np.float32))
        saw_touch = saw_touch or bool(info_gk.get("step_touched", info_gk.get("touched")))
        if term or trunc:
            obs_gk, info_gk = env_gk.reset(seed=8 + i)
    print("goalie_shots + task=C control_rod=gk smoke ok", "touched" if saw_touch else "no_touch_this_seed")
    env_gk.close()

    # 4. All 4 action wrappers (vel, pos_pd, hybrid, macro)
    for mode in ACTION_MODES:
        base = FoosballEnv(task="B", away_policy="zero", reset_mode="standard")
        wrapped = wrap_action_mode(base, mode=mode)
        w_obs, _ = wrapped.reset(seed=1)
        assert w_obs.shape == (50,), (mode, w_obs.shape)
        act = wrapped.action_space.sample()
        w_obs, w_rew, _, _, _ = wrapped.step(act)
        assert np.all(np.isfinite(w_obs)) and np.isfinite(w_rew)
        wrapped.close()
    print("action wrappers ok:", ACTION_MODES)

    # 5. Real interface smoke (with v2 50-D sincos obs)
    env2 = FoosballEnv()
    env2.reset(seed=1)
    act = SimActuatorAdapter(env2)
    est = SimStateEstimator(env2, noise=DomainRandomizationRanges())
    act.connect()
    est.connect()
    tobs = est.get_observation()
    assert tobs.ball_pos.shape == (3,)
    assert tobs.home_rod_pos.shape == (8,)
    buf = DelayedActionBuffer(2)
    a = buf.push(np.ones(8, dtype=np.float32))
    assert a.shape == (8,)
    print("latency budget Hz", LatencyBudget().control_hz)
    print("calibration items", len(DEFAULT_CALIBRATION_CHECKLIST))
    env.close()
    env2.close()

    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
