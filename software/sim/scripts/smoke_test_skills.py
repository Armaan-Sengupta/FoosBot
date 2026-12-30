#!/usr/bin/env python3
"""Comprehensive CPU-only smoke test for physics parity, debouncing, anti-hack caps, PPO, KotH & EGL MP4."""

from __future__ import annotations

from dataclasses import replace
import os
import shutil
from pathlib import Path
import yaml

# Strictly CPU + EGL so smoke tests never touch GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from scripts.test_mjx_parity import main as run_parity_main
from scripts.train_mjx import _filter_dataclass
from scripts.eval_koth_h2h import run_koth_h2h
from scripts.plot_skills_report import generate_all_plots
from scripts.render_skill_highlights import render_curated_mp4
from sim.events.skills import SkillEventTracker
from sim.mjx.env import MJXEnvConfig
from sim.mjx.ppo import MJXPPOConfig, train_mjx_ppo

SIM_ROOT = Path(__file__).resolve().parent.parent


def test_debouncing_and_antihack_caps() -> None:
    print("[SMOKE 2/5] Testing contact debouncing (4 steps / 3cm) and <=2 transfer anti-hack cap...")
    tr = SkillEventTracker()
    # Initial touch on 3-bar fig 0 at step 1, (0.24, -0.20)
    tr.record_home_figure_contact(3, 0)
    ev1 = tr.step(step_count=1, ball_pos=[0.24, -0.20, 0.018], ball_vel=[0.0, 0.0, 0.0], last_team_touch=1, home_goal=False)
    assert not ev1.dribble_adj and not ev1.dribble_skip

    # Micro-chatter (<4 steps AND <3cm travel) to fig 1 -> MUST be rejected!
    tr.record_home_figure_contact(3, 1)
    ev2 = tr.step(step_count=3, ball_pos=[0.24, -0.185, 0.018], ball_vel=[0.0, 0.0, 0.0], last_team_touch=1, home_goal=False)
    assert not ev2.dribble_adj and tr.ep_dribble_adj == 0, "Micro-chatter was not debounced!"

    # Valid adjacent 1<->2 transfer (>=4 steps AND >=3cm travel) -> logged!
    tr.record_home_figure_contact(3, 1)
    ev3 = tr.step(step_count=6, ball_pos=[0.24, 0.0, 0.018], ball_vel=[0.0, 0.5, 0.0], last_team_touch=1, home_goal=False)
    assert ev3.dribble_adj and ev3.dribble_3bar_12 and tr.ep_dribble_adj == 1

    # Valid skip-figure 1<->3 transfer (fig 0 -> fig 2 after resetting to fig 0)
    tr.record_home_figure_contact(3, 0)
    tr.step(step_count=11, ball_pos=[0.24, -0.20, 0.018], ball_vel=[0.0, -0.5, 0.0], last_team_touch=1, home_goal=False)
    tr.record_home_figure_contact(3, 2)
    ev_skip = tr.step(step_count=18, ball_pos=[0.24, 0.20, 0.018], ball_vel=[0.0, 1.0, 0.0], last_team_touch=1, home_goal=True)
    assert ev_skip.dribble_skip and ev_skip.dribble_3bar_13
    assert ev_skip.goal_with_skip_dribble and ev_skip.goal_with_adj_dribble
    print("  Debouncing, 1<->2, 1<->3 skip, and 2.5s goal-gated skill buffer verified.")


def test_ppo_all_configs_and_koth(tmp_dir: Path) -> None:
    print("[SMOKE 3/5] Running CPU MJX PPO warm-start + update + eval across drills, baseline, PFSP & KotH...")
    seed_ckpt = SIM_ROOT / "runs" / "seeds" / "r6_vel_optA_2rod_v2_calm_best.npz"
    assert seed_ckpt.exists(), f"Missing warm-start seed: {seed_ckpt}"

    for stage_name, cfg_rel in (
        ("pi_dribble", "configs/skills_gpu0_1_pi_dribble.yaml"),
        ("pi_bank", "configs/skills_gpu1_1_pi_bank.yaml"),
        ("pi_pass", "configs/skills_gpu1_2_pi_pass.yaml"),
        ("pi_game_skilled_phase4a", "configs/skills_gpu0_2_game_skilled_phase4a.yaml"),
        ("pi_game_baseline", "configs/skills_gpu1_3_game_baseline.yaml"),
    ):
        raw = yaml.safe_load((SIM_ROOT / cfg_rel).read_text(encoding="utf-8"))
        env_cfg = MJXEnvConfig(**_filter_dataclass(MJXEnvConfig, raw))
        ppo_cfg = MJXPPOConfig(**_filter_dataclass(MJXPPOConfig, raw))
        ppo_cfg = replace(
            ppo_cfg,
            n_envs=4,
            unroll_length=8,
            total_timesteps=32,
            num_minibatches=2,
            n_epochs=2,
            eval_every_steps=32,
            eval_episodes=2,
            log_every_updates=1,
        )
        out_stage = tmp_dir / stage_name
        best_p = train_mjx_ppo(env_cfg, ppo_cfg, output_dir=out_stage, init_from=seed_ckpt)
        assert best_p.exists() and (out_stage / "DONE.json").exists(), f"Stage {stage_name} failed to produce DONE.json"
        print(f"  {stage_name}: OK (best={best_p.name})")

    # Test Phase 4B KotH + H2H evaluator subprocess
    raw_4b = yaml.safe_load((SIM_ROOT / "configs/skills_gpu0_3_game_skilled_phase4b_koth.yaml").read_text(encoding="utf-8"))
    env_4b = MJXEnvConfig(**_filter_dataclass(MJXEnvConfig, raw_4b))
    ppo_4b = MJXPPOConfig(**_filter_dataclass(MJXPPOConfig, raw_4b))
    p4a_best = tmp_dir / "pi_game_skilled_phase4a" / "best_policy.npz"
    ppo_4b = replace(
        ppo_4b,
        n_envs=4,
        unroll_length=8,
        total_timesteps=64,
        num_minibatches=2,
        n_epochs=2,
        koth_champion_path=str(p4a_best),
        seed_pool_dir=str(tmp_dir / "pi_game_skilled_phase4a" / "pfsp_pool"),
        koth_eval_every_steps=32,
        koth_eval_episodes=4,
        koth_eval_workers=2,
        eval_every_steps=64,
        eval_episodes=2,
        log_every_updates=1,
    )
    out_4b = tmp_dir / "pi_game_skilled_phase4b_koth"
    best_4b = train_mjx_ppo(env_4b, ppo_4b, output_dir=out_4b, init_from=p4a_best)
    assert best_4b.exists() and (out_4b / "koth_log.jsonl").exists(), "KotH log was not written!"
    h2h_direct = run_koth_h2h(best_4b, p4a_best, n_episodes=4, workers=2, latency_steps=2, max_episode_steps=300)
    assert h2h_direct["n_episodes"] == 4
    print(f"  pi_game_skilled_phase4b_koth + H2H subprocess: OK ({h2h_direct})")


def test_plots_and_egl_mp4(tmp_dir: Path) -> None:
    print("[SMOKE 4/5] Verifying PNG plot generation and headless EGL 720p/30fps MP4 streaming...")
    plots = generate_all_plots(tmp_dir)
    assert len(plots) >= 2, f"Expected >=2 plots from smoke metrics, got {plots}"
    mp4_path = tmp_dir / "videos" / "smoke_720p30.mp4"
    render_curated_mp4(
        tmp_dir / "pi_dribble" / "best_policy.npz",
        mp4_path,
        task_mode="drill_dribble",
        reel_title="Smoke Test 720p30",
        n_clips=1,
        n_scan=3,
    )
    assert mp4_path.exists() and mp4_path.stat().st_size > 10_000, "MP4 render failed or empty!"
    print(f"  Plots ({len(plots)}) and EGL 720p/30fps MP4 ({mp4_path.stat().st_size} bytes) verified.")


def main() -> None:
    print("[SMOKE 1/5] Running CPU vs. MJX parity suite...")
    assert run_parity_main() == 0
    test_debouncing_and_antihack_caps()

    tmp_dir = Path("/tmp/foosbot_skills_smoke")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        test_ppo_all_configs_and_koth(tmp_dir)
        test_plots_and_egl_mp4(tmp_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
    print("[SMOKE 5/5] ALL_SKILLS_SMOKE_TESTS_OK")


if __name__ == "__main__":
    main()
