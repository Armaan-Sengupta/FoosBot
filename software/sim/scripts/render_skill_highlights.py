#!/usr/bin/env python3
"""Curated 720p / 30fps H.264 MP4 highlight renderer (CPU-only EGL, zero raw frame buffers)."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
from typing import Any

# Strictly CPU + headless EGL so rendering never touches GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, _attach_away_adapter
from sim.physics.visual_actuators import VisualActuatorScene, apply_camera_preset

SIM_ROOT = Path(__file__).resolve().parent.parent
TABLE_V2_XML = SIM_ROOT / "sim" / "mujoco_models" / "table_v2.xml"
SKILLS_DIR = SIM_ROOT / "runs" / "skills"

WIDTH = 1280
HEIGHT = 720
FPS = 30


def _make_env(task_mode: str, action_mode: str, latency_steps: int = 2) -> Any:
    is_drill = task_mode in ("drill_dribble", "drill_bank", "drill_pass")
    reset_mode = task_mode if is_drill else "random"
    max_steps = 500 if task_mode == "drill_dribble" else (600 if is_drill else 4000)
    base = FoosballEnv(
        task="B",
        task_mode=task_mode,
        obs_mode="full",
        reset_mode=reset_mode,
        away_policy="zero",
        domain_rand=False,
        max_episode_steps=max_steps,
        dead_ball_reserve_steps=0 if is_drill else 150,
        dead_ball_unreachable_steps=50,
        dead_ball_reachable_steps=200,
        oob_fault_loss=True,
        max_active_rods=2,
        latency_steps=latency_steps,
    )
    return wrap_action_mode(base, mode=action_mode)


def _score_seed_for_reel(info: dict[str, Any], task_mode: str, steps: int) -> tuple[int, float]:
    """Rank candidate episodes so curated reels showcase genuine skill->goal finishes."""
    h_goal = bool(info.get("home_goal", False))
    drib_12 = float(info.get("skill_dribble_3bar_12", 0.0)) > 0
    drib_23 = float(info.get("skill_dribble_3bar_23", 0.0)) > 0
    drib_13 = float(info.get("skill_dribble_3bar_13", 0.0)) > 0
    drib_any = float(info.get("skill_dribble_total", 0.0)) > 0
    pass_53 = float(info.get("skill_pass_5_to_3", 0.0)) > 0
    catch_53 = float(info.get("skill_pass_5_to_3_catch", 0.0)) > 0
    wb = int(round(float(info.get("skill_max_shot_wall_bounces", 0.0))))
    skill_goal = float(info.get("skill_assisted_goal", 0.0)) > 0

    tier = 0
    if task_mode == "drill_dribble":
        if h_goal and drib_13:
            tier = 5
        elif h_goal and (drib_12 or drib_23):
            tier = 4
        elif h_goal and drib_any:
            tier = 3
        elif h_goal:
            tier = 2
        elif drib_any:
            tier = 1
    elif task_mode == "drill_bank":
        if h_goal and wb >= 2:
            tier = 5
        elif h_goal and wb >= 1:
            tier = 4
        elif wb >= 1:
            tier = 2
        elif h_goal:
            tier = 1
    elif task_mode == "drill_pass":
        if h_goal and catch_53:
            tier = 5
        elif h_goal and pass_53:
            tier = 4
        elif catch_53:
            tier = 3
        elif pass_53:
            tier = 2
        elif h_goal:
            tier = 1
    else:
        if h_goal and skill_goal:
            tier = 5
        elif h_goal and (drib_any or pass_53 or wb >= 1):
            tier = 4
        elif h_goal:
            tier = 3
        elif drib_any or pass_53:
            tier = 1
    return tier, -abs(steps - 220)


def select_curated_seeds(
    adp: NumpyMLPPolicyAdapter,
    task_mode: str,
    *,
    n_scan: int = 80,
    n_clips: int = 5,
    base_seed: int = 4000,
) -> list[dict[str, Any]]:
    env = _make_env(task_mode, adp.action_mode)
    base_env = env.unwrapped
    c_hard = ClassicalFoosballPolicy(team="away", difficulty="hard", obs_spin_encoding="sincos")
    c_hard.configure_from_model(base_env.model)
    away_adp = CallablePolicyAdapter(c_hard)
    _attach_away_adapter(env, away_adp)

    candidates: list[dict[str, Any]] = []
    try:
        for i in range(n_scan):
            seed = base_seed + i
            adp.reset(seed)
            away_adp.reset(seed)
            obs, info = env.reset(seed=seed)
            steps = 0
            last_info = info
            while True:
                act = adp.act(obs)
                obs, _, term, trunc, last_info = env.step(act)
                steps += 1
                if term or trunc:
                    break
            tier, bonus = _score_seed_for_reel(last_info, task_mode, steps)
            candidates.append({
                "seed": seed,
                "tier": tier,
                "bonus": bonus,
                "steps": steps,
                "info": last_info,
            })
    finally:
        env.close()

    # For pi_dribble, try to include diverse 1<->2, 2<->3, and 1<->3 clips first!
    if task_mode == "drill_dribble":
        picked: list[dict[str, Any]] = []
        used: set[int] = set()
        for tag in ("skill_dribble_3bar_13", "skill_dribble_3bar_12", "skill_dribble_3bar_23"):
            matches = [
                c for c in sorted(candidates, key=lambda x: (x["tier"], x["bonus"]), reverse=True)
                if c["seed"] not in used and bool(c["info"].get("home_goal", False)) and float(c["info"].get(tag, 0.0)) > 0
            ]
            if matches:
                picked.append(matches[0])
                used.add(matches[0]["seed"])
        rest = [
            c for c in sorted(candidates, key=lambda x: (x["tier"], x["bonus"]), reverse=True)
            if c["seed"] not in used
        ]
        return (picked + rest)[:n_clips]

    ranked = sorted(candidates, key=lambda x: (x["tier"], x["bonus"]), reverse=True)
    return ranked[:n_clips]


def _annotate_hud(frame: np.ndarray, title: str, subtitle: str, badge: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (WIDTH, 42)], fill=(16, 20, 28))
    draw.text((18, 12), title, fill=(240, 246, 252))
    draw.text((620, 12), subtitle, fill=(170, 200, 230))
    if badge:
        draw.rectangle([(WIDTH - 290, 6), (WIDTH - 16, 36)], fill=(27, 158, 119))
        draw.text((WIDTH - 278, 12), badge, fill=(255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


def render_curated_mp4(
    ckpt_path: Path,
    out_mp4: Path,
    *,
    task_mode: str,
    reel_title: str,
    n_clips: int = 5,
    n_scan: int = 80,
    camera_preset: str = "broadcast",
) -> Path:
    """Stream curated 720p/30fps clips directly into H.264 MP4 without raw frame buffers."""
    adp = NumpyMLPPolicyAdapter(ckpt_path, clip_obs=10.0)
    chosen = select_curated_seeds(adp, task_mode, n_scan=n_scan, n_clips=n_clips)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    env = _make_env(task_mode, adp.action_mode)
    base_env = env.unwrapped
    c_hard = ClassicalFoosballPolicy(team="away", difficulty="hard", obs_spin_encoding="sincos")
    c_hard.configure_from_model(base_env.model)
    away_adp = CallablePolicyAdapter(c_hard)
    _attach_away_adapter(env, away_adp)

    vis_scene = VisualActuatorScene(TABLE_V2_XML, teams=("home", "away"))
    renderer = mujoco.Renderer(vis_scene.model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    apply_camera_preset(cam, vis_scene.model, preset=camera_preset)

    writer = imageio_ffmpeg.write_frames(
        str(tmp_mp4),
        size=(WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-preset", "fast", "-movflags", "+faststart"],
    )
    writer.send(None)

    # 100 Hz control -> sample every 3rd or 4th step (Bresenham 30/100) for exact 1.0x real-time 30 fps!
    try:
        for clip_idx, item in enumerate(chosen, start=1):
            seed = int(item["seed"])
            adp.reset(seed)
            away_adp.reset(seed)
            obs, info = env.reset(seed=seed)

            badge_hold = 0
            badge_text = ""
            prev_12 = prev_23 = prev_13 = prev_p53 = prev_c53 = prev_wb = 0
            accum = 0
            step_i = 0
            last_frame: np.ndarray | None = None

            while step_i < 1800:
                act = adp.act(obs)
                obs, _, term, trunc, info = env.step(act)
                step_i += 1

                c12 = int(info.get("skill_dribble_3bar_12", 0))
                c23 = int(info.get("skill_dribble_3bar_23", 0))
                c13 = int(info.get("skill_dribble_3bar_13", 0))
                cp53 = int(info.get("skill_pass_5_to_3", 0))
                cc53 = int(info.get("skill_pass_5_to_3_catch", 0))
                cwb = int(info.get("skill_sidewall_bounces", 0))

                if c13 > prev_13:
                    badge_text, badge_hold = "SKIP DRIBBLE 1<->3!", 24
                elif c12 > prev_12:
                    badge_text, badge_hold = "DRIBBLE 1<->2!", 20
                elif c23 > prev_23:
                    badge_text, badge_hold = "DRIBBLE 2<->3!", 20
                elif cc53 > prev_c53:
                    badge_text, badge_hold = "5->3 CUSHIONED CATCH!", 24
                elif cp53 > prev_p53:
                    badge_text, badge_hold = "PASS 5-BAR -> 3-BAR!", 20
                elif cwb > prev_wb:
                    badge_text, badge_hold = "SIDEWALL BANK!", 20
                prev_12, prev_23, prev_13, prev_p53, prev_c53, prev_wb = c12, c23, c13, cp53, cc53, cwb

                if term and info.get("home_goal", False):
                    badge_text, badge_hold = "HOME GOAL!", 24

                accum += FPS
                if accum >= 100 or term or trunc:
                    accum %= 100
                    vis_scene.sync(base_env.data)
                    renderer.update_scene(vis_scene.data, camera=cam)
                    raw_rgb = renderer.render()
                    sub = f"Clip {clip_idx}/{len(chosen)} (seed={seed}) | t={step_i*0.01:.2f}s | 3.0kg / 81N / 2-Rod"
                    frame = _annotate_hud(raw_rgb, reel_title, sub, badge_text if badge_hold > 0 else "")
                    writer.send(np.ascontiguousarray(frame))
                    last_frame = frame
                    if badge_hold > 0:
                        badge_hold -= 1

                if term or trunc:
                    # Brief 0.4s hold on terminal outcome
                    if last_frame is not None:
                        for _ in range(12):
                            writer.send(np.ascontiguousarray(last_frame))
                    break
            del last_frame
    finally:
        writer.close()
        renderer.close()
        env.close()
        gc.collect()

    os.replace(tmp_mp4, out_mp4)
    print(f"[VIDEO] Rendered {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {len(chosen)} clips @ 720p/30fps)", flush=True)
    return out_mp4


def render_all_available(skills_dir: Path = SKILLS_DIR, only_stage: str | None = None) -> list[Path]:
    vid_dir = skills_dir / "videos"
    specs = [
        ("pi_dribble", "drill_dribble", "FoosBot pi_dribble: 3-Bar & 5-Bar Dribble Into Goal", "pi_dribble_highlights_720p30.mp4"),
        ("pi_bank", "drill_bank", "FoosBot pi_bank: Multi-Wall Sidewall Bank Shots", "pi_bank_highlights_720p30.mp4"),
        ("pi_pass", "drill_pass", "FoosBot pi_pass: 5-Bar -> 3-Bar Pass & Cushioned Catch", "pi_pass_highlights_720p30.mp4"),
        ("pi_game_skilled_phase4b_koth", "game_skilled", "FoosBot pi_game_skilled (KotH Champion) vs Zero-OOB Classical Hard", "pi_game_skilled_koth_vs_hard_720p30.mp4"),
    ]
    rendered: list[Path] = []
    for stage_name, tm, title, fname in specs:
        if only_stage is not None and stage_name != only_stage:
            continue
        ckpt = skills_dir / stage_name / "best_policy.npz"
        if not ckpt.exists():
            continue
        out_p = vid_dir / fname
        render_curated_mp4(ckpt, out_p, task_mode=tm, reel_title=title, n_clips=5, n_scan=80)
        rendered.append(out_p)
    return rendered


def main() -> None:
    p = argparse.ArgumentParser(description="Render curated 720p/30fps MP4 skill highlight reels on CPU EGL")
    p.add_argument("--skills-dir", type=Path, default=SKILLS_DIR)
    p.add_argument("--stage", type=str, default=None)
    args = p.parse_args()
    render_all_available(args.skills_dir, only_stage=args.stage)


if __name__ == "__main__":
    main()
