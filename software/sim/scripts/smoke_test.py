#!/usr/bin/env python3
"""Smoke test: load model, reset/step, scripted rollout, constraints, real_interface."""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    from sim import ENV_VERSION, FoosballEnv
    from sim.envs.debug import StateLogger, replay_rollout
    from sim.envs.scripted import RandomPolicy, ScriptedAttackerPolicy
    from sim.real_interface import (
        DEFAULT_CALIBRATION_CHECKLIST,
        DelayedActionBuffer,
        DomainRandomizationRanges,
        LatencyBudget,
        SimActuatorAdapter,
        SimStateEstimator,
    )

    print(f"ENV_VERSION={ENV_VERSION}")
    env = FoosballEnv(task="B", constraint="none", away_policy="zero")
    obs, info = env.reset(seed=0, options={"reset_mode": "deterministic"})
    assert obs.shape == (42,), obs.shape
    assert env.action_space.shape == (8,)
    print("reset ok", obs[:6], info.get("constraint_id"))

    for i in range(50):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset(seed=i + 1)
    print("random steps ok")

    logger = StateLogger()
    summary = replay_rollout(env, ScriptedAttackerPolicy(seed=2), seed=100, logger=logger)
    print("replay", summary["steps"], summary["total_reward"], summary["home_goal"])

    for c in ("no_direct", "require_pass", "no_same_rod_spam"):
        env_c = FoosballEnv(task="B", constraint=c, away_policy="zero")
        obs, _ = env_c.reset(seed=42)
        for _ in range(100):
            obs, r, term, trunc, info = env_c.step(ScriptedAttackerPolicy(seed=3)(obs))
            if term or trunc:
                break
        print(f"constraint {c}: home_goal={info.get('home_goal')} valid={info.get('goal_valid')} touches={info.get('home_touch_count')}")
        env_c.close()

    # real interface smoke
    env2 = FoosballEnv()
    env2.reset(seed=1)
    act = SimActuatorAdapter(env2)
    est = SimStateEstimator(env2, noise=DomainRandomizationRanges())
    act.connect()
    est.connect()
    tobs = est.get_observation()
    assert tobs.ball_pos.shape == (3,)
    buf = DelayedActionBuffer(2)
    a = buf.push(np.ones(8, dtype=np.float32))
    assert a.shape == (8,)
    print("latency budget Hz", LatencyBudget().control_hz)
    print("calibration items", len(DEFAULT_CALIBRATION_CHECKLIST))
    env.close()
    env2.close()

    # One-rod curriculum: 2-D action, reduced obs, track/touch shaping.
    env3 = FoosballEnv(
        task="B",
        control_rod="fwd",
        away_policy="zero",
        away_park="open_goal",
        reset_mode="curriculum_interception",
        require_slide=True,
        slide_offset_range=(0.05, 0.11),
        ball_track=0.08,
        touch=0.03,
        touch_forward=0.15,
        oob_penalty=0.5,
    )
    assert env3.action_space.shape == (2,), env3.action_space.shape
    assert env3.observation_space.shape == (14,), env3.observation_space.shape
    obs, info = env3.reset(seed=7)
    assert obs.shape == (14,), obs.shape
    assert info.get("control_rod") == "fwd"
    assert info.get("away_park") == "open_goal"
    assert info.get("require_slide") is True
    # Planned rod-line crossing should be off every figure at slide=0.
    assert float(info["spawn_cross_gap"]) >= 0.04, info["spawn_cross_gap"]
    # Away GK parked off centerline.
    away_gk = float(env3.data.qpos[env3._qpos_adr("away_gk_slide")])
    assert away_gk > 0.05, away_gk
    saw_touch = False
    for i in range(80):
        # Bias slide toward closing signed track error.
        err = float(env3._signed_track_error("home", "fwd"))
        slide = float(np.clip(err * 8.0, -1.0, 1.0))
        action = np.array([slide, 0.6], dtype=np.float32)
        obs, reward, term, trunc, info = env3.step(action)
        saw_touch = saw_touch or bool(info.get("step_touched", info.get("touched")))
        if term or trunc:
            obs, info = env3.reset(seed=8 + i)
    print("one-rod smoke ok", "touched" if saw_touch else "no_touch_this_seed", info.get("track_error"))
    env3.close()

    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
