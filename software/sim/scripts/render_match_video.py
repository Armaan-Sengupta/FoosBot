#!/usr/bin/env python3
"""Render 3D MuJoCo match highlights (.mp4, .webp, and .gif) for trained FoosBot policies.

Usage (headless EGL)::

    CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl .venv/bin/python scripts/render_match_video.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Default to headless EGL before importing mujoco when no GL backend is chosen.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, _attach_away_adapter
from sim.physics.visual_actuators import CAMERA_PRESETS, VisualActuatorScene, apply_camera_preset

SIM_ROOT = Path(__file__).resolve().parent.parent
TABLE_V2_XML = SIM_ROOT / "sim" / "mujoco_models" / "table_v2.xml"
DEFAULT_CKPT = SIM_ROOT / "runs" / "round5_gpu1" / "r5_vel_dr_robust" / "best_policy.npz"
DEFAULT_OUT_DIR = SIM_ROOT / "runs" / "videos"
WIDTH = 640
HEIGHT = 480
HUD_HEIGHT = 38


@dataclass
class EpisodeSummary:
    """Metadata collected during the fast headless seed scan."""

    seed: int
    outcome: str
    home_win: bool
    away_win: bool
    steps: int
    duration_s: float
    max_z_m: float
    max_speed_mps: float


def _make_env(max_active_rods: int = 0, home_adapter: NumpyMLPPolicyAdapter | None = None) -> Any:
    is_vp = home_adapter is not None and str(getattr(home_adapter, "action_mode", "vel")).strip().lower() == "vel_pair"
    use_latency_obs = home_adapter is not None and int(getattr(home_adapter, "obs_mean", np.zeros(50)).shape[0]) == 96
    base = FoosballEnv(
        task="B",
        obs_mode="full",
        latency_obs=use_latency_obs,
        reset_mode="random",
        away_policy="scripted",
        max_episode_steps=4000,
        dead_ball_unreachable_steps=50,
        dead_ball_reachable_steps=200,
        oob_fault_loss=True,
        max_active_rods=0 if is_vp else max_active_rods,
        slide_cmd_ema_alpha=0.65 if use_latency_obs else 1.0,
    )
    if is_vp:
        assert home_adapter is not None
        return wrap_action_mode(
            base,
            mode="vel_pair",
            pair_switch_cooldown_steps=int(getattr(home_adapter, "pair_switch_cooldown_steps", 10)),
            pair_switch_penalty=float(getattr(home_adapter, "pair_switch_penalty", 0.002)),
            inactive_rod_settle_max_cmd=float(getattr(home_adapter, "inactive_rod_settle_max_cmd", 0.0)),
        )
    return base


def _make_camera(
    model: mujoco.MjModel | None = None,
    preset: str = "top_angled",
    distance: float | None = None,
    elevation: float | None = None,
    azimuth: float | None = None,
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    apply_camera_preset(
        cam,
        model,
        preset=preset,
        distance=distance,
        elevation=elevation,
        azimuth=azimuth,
    )
    return cam


def _build_away_adapter(env: FoosballEnv, opponent: str) -> CallablePolicyAdapter:
    opp = opponent.strip().lower()
    if opp == "scripted":
        return CallablePolicyAdapter(ScriptedAwayPolicy(seed=0))
    if opp in ("easy", "medium", "hard", "classical_easy", "classical_medium", "classical_hard"):
        diff = opp.replace("classical_", "")
        pol = ClassicalFoosballPolicy(team="away", difficulty=diff, obs_spin_encoding="sincos")
        pol.configure_from_model(env.model)
        return CallablePolicyAdapter(pol)
    raise ValueError(f"Unsupported opponent {opponent!r}")


def _classify_outcome(info: dict[str, Any]) -> tuple[str, bool, bool]:
    if info.get("home_goal", False):
        return "home_goal", True, False
    if info.get("away_goal", False):
        return "away_goal", False, True
    if info.get("oob_away_fault", False):
        return "oob_away_fault", True, False
    if info.get("oob_home_fault", False):
        return "oob_home_fault", False, True
    return "draw", False, False


def scan_seeds(
    home_adapter: NumpyMLPPolicyAdapter,
    opponent: str,
    base_seed: int,
    n_episodes: int,
    max_active_rods: int = 0,
) -> list[EpisodeSummary]:
    """Run deterministic headless episodes across seeds and summarize outcomes."""
    env = _make_env(max_active_rods=max_active_rods, home_adapter=home_adapter)
    base_env = env.unwrapped
    away_adapter = _build_away_adapter(base_env, opponent)
    _attach_away_adapter(env, away_adapter)

    ball_jnt = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qadr = int(base_env.model.jnt_qposadr[ball_jnt])
    ball_vadr = int(base_env.model.jnt_dofadr[ball_jnt])

    summaries: list[EpisodeSummary] = []
    try:
        for i in range(n_episodes):
            ep_seed = base_seed + i
            home_adapter.reset(ep_seed)
            away_adapter.reset(ep_seed)
            obs, info = env.reset(seed=ep_seed)
            steps = 0
            max_z = float(base_env.data.qpos[ball_qadr + 2])
            max_spd = 0.0
            last_info = info
            while True:
                action = home_adapter.act(obs)
                obs, _rew, terminated, truncated, last_info = env.step(action)
                steps += 1
                bz = float(base_env.data.qpos[ball_qadr + 2])
                bspd = float(np.linalg.norm(base_env.data.qvel[ball_vadr : ball_vadr + 3]))
                if bz > max_z:
                    max_z = bz
                if bspd > max_spd:
                    max_spd = bspd
                if terminated or truncated:
                    break
            outcome, h_win, a_win = _classify_outcome(last_info)
            summaries.append(
                EpisodeSummary(
                    seed=ep_seed,
                    outcome=outcome,
                    home_win=h_win,
                    away_win=a_win,
                    steps=steps,
                    duration_s=steps * 0.01,
                    max_z_m=max_z,
                    max_speed_mps=max_spd,
                )
            )
    finally:
        env.close()
    return summaries


def select_reel_episodes(
    summaries: list[EpisodeSummary],
    *,
    max_games: int = 3,
    prefer_max_s: float = 15.0,
) -> tuple[list[EpisodeSummary], EpisodeSummary]:
    """Choose ``max_games`` diverse games (varied goal wins + 1 loss if any) and 1 highlight win."""
    k = max(1, int(max_games))
    goal_wins = sorted([s for s in summaries if s.outcome == "home_goal"], key=lambda s: s.steps)
    other_wins = sorted([s for s in summaries if s.home_win and s.outcome != "home_goal"], key=lambda s: s.steps)
    losses = sorted([s for s in summaries if s.away_win], key=lambda s: s.steps)
    draws = sorted([s for s in summaries if not s.home_win and not s.away_win], key=lambda s: s.steps)

    want_loss = 1 if (losses and k >= 3) else 0
    n_wins_target = k - want_loss

    moderate = [s for s in goal_wins if s.duration_s <= prefer_max_s]
    pool = moderate if len(moderate) >= n_wins_target else goal_wins
    chosen: list[EpisodeSummary] = []
    if len(pool) >= n_wins_target and n_wins_target > 0:
        if n_wins_target == 1:
            idxs = [len(pool) // 2]
        else:
            idxs = sorted({round(i * (len(pool) - 1) / (n_wins_target - 1)) for i in range(n_wins_target)})
        chosen = [pool[i] for i in idxs]
        for cand in pool:
            if cand not in chosen and len(chosen) < n_wins_target:
                chosen.append(cand)
    else:
        chosen = (goal_wins + other_wins)[:n_wins_target]

    if want_loss:
        chosen.append(losses[0])

    # Fill any remaining slots if total wins+loss < k
    for cand in goal_wins + other_wins + losses + draws:
        if cand not in chosen and len(chosen) < k:
            chosen.append(cand)
    chosen = chosen[:k]

    # Put loss (if any) cleanly in the middle or before the final win
    if len(chosen) >= 3 and any(s.away_win for s in chosen):
        wins_part = [s for s in chosen if not s.away_win]
        loss_part = [s for s in chosen if s.away_win]
        chosen = wins_part[:-1] + loss_part + wins_part[-1:]

    # Best standalone highlight: crisp 3.0-9.0s clean home goal win with lively ball speed.
    crisp = [s for s in goal_wins if 3.0 <= s.duration_s <= 9.0]
    if crisp:
        highlight = max(crisp, key=lambda s: s.max_speed_mps)
    elif goal_wins:
        highlight = goal_wins[0]
    elif other_wins:
        highlight = other_wins[0]
    else:
        highlight = chosen[0]

    return chosen, highlight


def _load_fonts() -> tuple[Any, Any]:
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in font_candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, 14), ImageFont.truetype(fp, 22)
    default = ImageFont.load_default()
    return default, default


def _draw_hud(
    rgb: np.ndarray,
    *,
    home_label: str,
    away_label: str,
    game_idx: int,
    n_games: int,
    seed: int,
    score_home: int,
    score_away: int,
    sim_time_s: float,
    ball_speed_mps: float,
    ball_z_mm: float,
    speed_label: str,
    small_font: Any,
    big_font: Any,
    center_banner: tuple[str, tuple[int, int, int]] | None = None,
) -> Image.Image:
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top dark translucent HUD bar
    draw.rectangle([(0, 0), (WIDTH, HUD_HEIGHT)], fill=(12, 16, 26, 215))
    draw.line([(0, HUD_HEIGHT), (WIDTH, HUD_HEIGHT)], fill=(70, 130, 220, 220), width=2)

    left_text = f"HOME: {home_label} [{score_home}-{score_away}] AWAY: {away_label}"
    right_text = (
        f"G{game_idx}/{n_games} s{seed} | t={sim_time_s:4.1f}s | "
        f"v={ball_speed_mps:4.1f}m/s | z={ball_z_mm:3.0f}mm | {speed_label}"
    )
    draw.text((10, 4), left_text, font=small_font, fill=(240, 245, 255, 255))
    draw.text((10, 20), right_text, font=small_font, fill=(168, 198, 255, 255))

    if center_banner is not None:
        banner_text, accent = center_banner
        bbox = draw.textbbox((0, 0), banner_text, font=big_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 22, 12
        cx, cy = WIDTH // 2, HEIGHT // 2 + 12
        box = (cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y)
        draw.rounded_rectangle(box, radius=10, fill=(10, 14, 22, 220), outline=accent + (255,), width=3)
        draw.text((cx - tw // 2, cy - th // 2), banner_text, font=big_font, fill=(255, 255, 255, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


def _outcome_banner(outcome: str) -> tuple[str, tuple[int, int, int]]:
    mapping = {
        "home_goal": ("HOME GOAL!", (38, 205, 118)),
        "away_goal": ("AWAY GOAL", (235, 82, 82)),
        "oob_away_fault": ("AWAY OOB FAULT -> HOME WIN", (48, 185, 235)),
        "oob_home_fault": ("HOME OOB FAULT -> AWAY WIN", (235, 145, 55)),
        "draw": ("TIME LIMIT DRAW", (180, 180, 190)),
    }
    return mapping.get(outcome, (outcome.upper(), (200, 200, 200)))


def render_episodes(
    episodes: list[EpisodeSummary],
    home_adapter: NumpyMLPPolicyAdapter,
    opponent: str,
    *,
    home_label: str,
    away_label: str,
    capture_every: int = 1,
    speed_label: str = "0.4x | 40fps",
    max_active_rods: int = 0,
    intro_frames: int = 24,
    outro_frames: int = 48,
    save_check_frame_path: Path | None = None,
    show_actuators: bool = True,
    camera_preset: str = "top_angled",
    cam_distance: float | None = None,
    cam_elevation: float | None = None,
    cam_azimuth: float | None = None,
) -> list[Image.Image]:
    """Render selected episodes into RGB PIL frames with HUD overlay."""
    env = _make_env(max_active_rods=max_active_rods, home_adapter=home_adapter)
    base_env = env.unwrapped
    away_adapter = _build_away_adapter(base_env, opponent)
    _attach_away_adapter(env, away_adapter)

    ball_jnt = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qadr = int(base_env.model.jnt_qposadr[ball_jnt])
    ball_vadr = int(base_env.model.jnt_dofadr[ball_jnt])

    vis_scene = VisualActuatorScene(TABLE_V2_XML) if show_actuators else None
    render_model = vis_scene.model if vis_scene is not None else base_env.model
    renderer = mujoco.Renderer(render_model, height=HEIGHT, width=WIDTH)
    cam = _make_camera(
        render_model,
        preset=camera_preset,
        distance=cam_distance,
        elevation=cam_elevation,
        azimuth=cam_azimuth,
    )
    small_font, big_font = _load_fonts()

    frames: list[Image.Image] = []
    score_h = 0
    score_a = 0
    saved_check = False

    def _render_frame() -> np.ndarray:
        render_data = vis_scene.sync(base_env.data) if vis_scene is not None else base_env.data
        renderer.update_scene(render_data, camera=cam)
        return renderer.render()

    try:
        for idx, ep in enumerate(episodes, start=1):
            home_adapter.reset(ep.seed)
            away_adapter.reset(ep.seed)
            obs, info = env.reset(seed=ep.seed)
            first_rgb = _render_frame()
            bz0 = float(base_env.data.qpos[ball_qadr + 2]) * 1000.0
            intro_frame = _draw_hud(
                first_rgb,
                home_label=home_label,
                away_label=away_label,
                game_idx=idx,
                n_games=len(episodes),
                seed=ep.seed,
                score_home=score_h,
                score_away=score_a,
                sim_time_s=0.0,
                ball_speed_mps=0.0,
                ball_z_mm=bz0,
                speed_label=speed_label,
                small_font=small_font,
                big_font=big_font,
                center_banner=(f"GAME {idx}/{len(episodes)}  (Seed {ep.seed})", (85, 165, 255)),
            )
            frames.extend([intro_frame] * intro_frames)

            steps = 0
            last_info = info
            last_rendered_frame = intro_frame
            while True:
                action = home_adapter.act(obs)
                obs, _rew, terminated, truncated, last_info = env.step(action)
                steps += 1
                done = bool(terminated or truncated)
                if steps % capture_every == 0 or done:
                    rgb = _render_frame()
                    bz_mm = float(base_env.data.qpos[ball_qadr + 2]) * 1000.0
                    bspd = float(np.linalg.norm(base_env.data.qvel[ball_vadr : ball_vadr + 3]))
                    last_rendered_frame = _draw_hud(
                        rgb,
                        home_label=home_label,
                        away_label=away_label,
                        game_idx=idx,
                        n_games=len(episodes),
                        seed=ep.seed,
                        score_home=score_h,
                        score_away=score_a,
                        sim_time_s=steps * 0.01,
                        ball_speed_mps=bspd,
                        ball_z_mm=bz_mm,
                        speed_label=speed_label,
                        small_font=small_font,
                        big_font=big_font,
                    )
                    frames.append(last_rendered_frame)
                    if not saved_check and save_check_frame_path is not None and steps >= 100:
                        save_check_frame_path.parent.mkdir(parents=True, exist_ok=True)
                        last_rendered_frame.save(save_check_frame_path)
                        saved_check = True
                if done:
                    break

            outcome, h_win, a_win = _classify_outcome(last_info)
            score_h += int(h_win)
            score_a += int(a_win)
            banner_text, accent = _outcome_banner(outcome)
            end_rgb = _render_frame()
            bz_end = float(base_env.data.qpos[ball_qadr + 2]) * 1000.0
            spd_end = float(np.linalg.norm(base_env.data.qvel[ball_vadr : ball_vadr + 3]))
            end_frame = _draw_hud(
                end_rgb,
                home_label=home_label,
                away_label=away_label,
                game_idx=idx,
                n_games=len(episodes),
                seed=ep.seed,
                score_home=score_h,
                score_away=score_a,
                sim_time_s=steps * 0.01,
                ball_speed_mps=spd_end,
                ball_z_mm=bz_end,
                speed_label=speed_label,
                small_font=small_font,
                big_font=big_font,
                center_banner=(f"{banner_text}  ({steps * 0.01:.2f}s)", accent),
            )
            frames.extend([end_frame] * outro_frames)
            if not saved_check and save_check_frame_path is not None:
                save_check_frame_path.parent.mkdir(parents=True, exist_ok=True)
                end_frame.save(save_check_frame_path)
                saved_check = True
    finally:
        renderer.close()
        env.close()

    return frames


def save_webp(frames: list[Image.Image], path: Path, duration_ms: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        quality=80,
        method=4,
    )


def save_gif(frames: list[Image.Image], path: Path, duration_ms: int = 40, colors: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    q_frames = [f.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    q_frames[0].save(
        path,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def save_mp4(frames: list[Image.Image], path: Path, fps: float = 25.0) -> None:
    """Encode RGB frames into an H.264 MP4 (yuv420p, +faststart) via imageio-ffmpeg."""
    import imageio_ffmpeg

    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr is not None else ""
        ret = proc.wait()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if ret != 0:
        raise RuntimeError(f"ffmpeg MP4 encoding failed (exit {ret}):\n{stderr}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render 3D MuJoCo match videos for a FoosBot NPZ policy.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT, help="Path to best_policy.npz checkpoint.")
    parser.add_argument("--opponent", type=str, default="hard", help="Opponent: hard|medium|easy|scripted.")
    parser.add_argument("--base-seed", type=int, default=1000, help="Starting evaluation seed (default: 1000).")
    parser.add_argument("--n-episodes", type=int, default=20, help="Number of seeds to scan (default: 20).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output video directory.")
    parser.add_argument("--prefix", type=str, default="r5_gpu1_vs_hard", help="Filename prefix for outputs.")
    parser.add_argument("--home-label", type=str, default="R5_GPU1_vel_dr (19-1-0)", help="HUD Home label.")
    parser.add_argument("--away-label", type=str, default="Classical Hard (Zero-OOB)", help="HUD Away label.")
    parser.add_argument("--capture-every", type=int, default=1, help="Capture every N 100Hz steps (1 -> 100Hz capture).")
    parser.add_argument("--slowmo", type=float, default=0.4, help="Playback speed multiplier (e.g. 0.4 -> 40fps at 100Hz).")
    parser.add_argument("--max-games", type=int, default=3, help="Number of diverse games to include in reel.")
    parser.add_argument("--max-active-rods", type=int, default=0, help="Max home rods allowed to move per step (0=unlimited).")
    parser.add_argument("--mp4-only", action="store_true", help="Skip WebP/GIF encoding and export MP4 files only.")
    parser.add_argument("--copy-highlight", type=Path, default=None, help="Optional destination to copy highlight GIF.")
    parser.add_argument("--check-frame", type=Path, default=None, help="Optional path to save a QA PNG frame.")
    parser.add_argument(
        "--actuators",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render visual-only CAD actuators and timing belts on home rods (default: enabled).",
    )
    parser.add_argument(
        "--camera-preset",
        choices=tuple(CAMERA_PRESETS.keys()),
        default="top_angled",
        help="Camera framing preset (default: top_angled; use showcase to frame the actuators).",
    )
    parser.add_argument("--cam-distance", type=float, default=None, help="Override camera distance (meters).")
    parser.add_argument("--cam-elevation", type=float, default=None, help="Override camera elevation (degrees).")
    parser.add_argument("--cam-azimuth", type=float, default=None, help="Override camera azimuth (degrees).")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    home_adapter = NumpyMLPPolicyAdapter(args.checkpoint)

    summaries = scan_seeds(
        home_adapter,
        args.opponent,
        args.base_seed,
        args.n_episodes,
        max_active_rods=args.max_active_rods,
    )
    h_wins = sum(int(s.home_win) for s in summaries)
    a_wins = sum(int(s.away_win) for s in summaries)
    draws = len(summaries) - h_wins - a_wins
    oob_h = sum(int(s.outcome == "oob_home_fault") for s in summaries)
    oob_a = sum(int(s.outcome == "oob_away_fault") for s in summaries)
    print(
        f"Scan complete ({args.n_episodes} seeds {args.base_seed}..{args.base_seed + args.n_episodes - 1}): "
        f"W-L-D={h_wins}-{a_wins}-{draws} | oobH={oob_h} oobA={oob_a}",
        flush=True,
    )
    for s in summaries:
        print(
            f"  seed={s.seed}: {s.outcome:14s} | t={s.duration_s:5.2f}s ({s.steps:4d}st) "
            f"| max_v={s.max_speed_mps:4.2f}m/s | max_z={s.max_z_m*100:5.1f}cm",
            flush=True,
        )

    reel_eps, highlight_ep = select_reel_episodes(summaries, max_games=args.max_games)
    n_reel = len(reel_eps)
    print(f"Selected {n_reel}-game reel seeds: {[e.seed for e in reel_eps]}", flush=True)
    print(f"Selected highlight win seed: {highlight_ep.seed} ({highlight_ep.outcome}, {highlight_ep.duration_s:.2f}s)", flush=True)

    capture_fps = 100.0 / max(args.capture_every, 1)
    fps = max(10.0, capture_fps * float(args.slowmo))
    duration_ms = max(16, int(round(1000.0 / fps)))
    speed_label = f"{args.slowmo:g}x | {fps:g}fps"
    intro_frames = max(4, int(round(0.6 * fps)))
    outro_frames = max(8, int(round(1.2 * fps)))

    reel_frames = render_episodes(
        reel_eps,
        home_adapter,
        args.opponent,
        home_label=args.home_label,
        away_label=args.away_label,
        capture_every=args.capture_every,
        speed_label=speed_label,
        max_active_rods=args.max_active_rods,
        intro_frames=intro_frames,
        outro_frames=outro_frames,
        save_check_frame_path=args.check_frame,
        show_actuators=bool(args.actuators),
        camera_preset=args.camera_preset,
        cam_distance=args.cam_distance,
        cam_elevation=args.cam_elevation,
        cam_azimuth=args.cam_azimuth,
    )
    mp4_reel_path = args.out_dir / f"{args.prefix}_{n_reel}games_3d.mp4"
    save_mp4(reel_frames, mp4_reel_path, fps=fps)
    print(f"Saved {n_reel}-game MP4  ({len(reel_frames)} frames @ {fps:g}fps, {mp4_reel_path.stat().st_size / 1024:.1f} KiB): {mp4_reel_path}", flush=True)

    if not args.mp4_only:
        webp_path = args.out_dir / f"{args.prefix}_{n_reel}games_3d.webp"
        gif_path = args.out_dir / f"{args.prefix}_{n_reel}games_3d.gif"
        save_webp(reel_frames, webp_path, duration_ms=duration_ms)
        save_gif(reel_frames, gif_path, duration_ms=duration_ms)
        print(f"Saved {n_reel}-game WebP ({len(reel_frames)} frames, {webp_path.stat().st_size / 1024:.1f} KiB): {webp_path}", flush=True)
        print(f"Saved {n_reel}-game GIF  ({len(reel_frames)} frames, {gif_path.stat().st_size / 1024:.1f} KiB): {gif_path}", flush=True)

    hl_frames = render_episodes(
        [highlight_ep],
        home_adapter,
        args.opponent,
        home_label=args.home_label,
        away_label=args.away_label,
        capture_every=args.capture_every,
        speed_label=speed_label,
        max_active_rods=args.max_active_rods,
        intro_frames=max(4, int(round(0.4 * fps))),
        outro_frames=outro_frames,
        show_actuators=bool(args.actuators),
        camera_preset=args.camera_preset,
        cam_distance=args.cam_distance,
        cam_elevation=args.cam_elevation,
        cam_azimuth=args.cam_azimuth,
    )
    mp4_hl_path = args.out_dir / f"{args.prefix}_win_highlight.mp4"
    save_mp4(hl_frames, mp4_hl_path, fps=fps)
    print(f"Saved highlight MP4 ({len(hl_frames)} frames @ {fps:g}fps, {mp4_hl_path.stat().st_size / 1024:.1f} KiB): {mp4_hl_path}", flush=True)

    if not args.mp4_only:
        hl_path = args.out_dir / f"{args.prefix}_win_highlight.gif"
        save_gif(hl_frames, hl_path, duration_ms=duration_ms)
        print(f"Saved highlight GIF ({len(hl_frames)} frames, {hl_path.stat().st_size / 1024:.1f} KiB): {hl_path}", flush=True)
        if args.copy_highlight is not None:
            args.copy_highlight.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hl_path, args.copy_highlight)
            print(f"Copied highlight GIF -> {args.copy_highlight}", flush=True)


if __name__ == "__main__":
    main()
