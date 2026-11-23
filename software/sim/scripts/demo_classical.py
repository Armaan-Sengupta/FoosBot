#!/usr/bin/env python3
"""Run and visualize classical AI foosball matches (live viewer or headless export)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAttackerPolicy, ScriptedAwayPolicy

HOME_CHOICES = ("classical_hard", "classical_medium", "classical_med", "classical_easy", "scripted")
AWAY_CHOICES = ("classical_hard", "classical_medium", "classical_med", "classical_easy", "scripted", "zero")
ROD_NAMES = ("gk", "def", "mid", "fwd")

KEY_SPACE = ord(" ")
KEY_RIGHT = 262  # GLFW_KEY_RIGHT
KEY_BACKSPACE = 259  # GLFW_KEY_BACKSPACE
KEY_MINUS_SET = (ord("-"), 333)
KEY_PLUS_SET = (ord("="), ord("+"), 334)


class PassivePlaybackController:
    """Interactive pause, frame-step, speed, and episode-reset controller for launch_passive."""

    def __init__(
        self,
        step_dt: float = 0.01,
        min_speed: float = 0.0625,
        max_speed: float = 8.0,
    ) -> None:
        self.step_dt = max(float(step_dt), 1e-4)
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.paused = False
        self.step_once = False
        self.stepped_frame = False
        self.reset_requested = False
        self.speed = 1.0

    def on_key(self, keycode: int) -> None:
        if keycode == KEY_SPACE:
            self.paused = not self.paused
            state_lbl = "paused" if self.paused else f"resumed ({self.speed:g}x)"
            print(f"[playback] {state_lbl}", flush=True)
        elif keycode == KEY_RIGHT:
            self.paused = True
            self.step_once = True
        elif keycode in KEY_MINUS_SET:
            self.speed = max(self.min_speed, self.speed / 2.0)
            print(f"[playback] speed={self.speed:g}x", flush=True)
        elif keycode in KEY_PLUS_SET:
            self.speed = min(self.max_speed, self.speed * 2.0)
            print(f"[playback] speed={self.speed:g}x", flush=True)
        elif keycode == KEY_BACKSPACE:
            self.reset_requested = True
            print("[playback] reset episode", flush=True)

    def wait_until_step(self, viewer: Any) -> bool:
        """Block while paused unless a single-step, reset, or viewer close happens."""
        self.stepped_frame = False
        while viewer.is_running() and self.paused and not self.step_once and not self.reset_requested:
            viewer.sync()
            time.sleep(0.016)
        if not viewer.is_running():
            return False
        if self.step_once:
            self.step_once = False
            self.stepped_frame = True
        return True

    def consume_reset(self) -> bool:
        if not self.reset_requested:
            return False
        self.reset_requested = False
        return True

    def pace(self, viewer: Any, step_start: float) -> None:
        """Sync viewer and sleep in responsive UI chunks to match target playback speed."""
        viewer.sync()
        if self.paused:
            return
        target = self.step_dt / self.speed
        while viewer.is_running() and not self.paused and not self.reset_requested:
            remaining = target - (time.perf_counter() - step_start)
            if remaining <= 0.0:
                break
            time.sleep(min(0.016, remaining))
            viewer.sync()


def format_decision_lines(
    label: str,
    decision: dict[str, Any] | None,
    action: np.ndarray | None = None,
) -> tuple[list[str], list[str]]:
    """Format per-rod decision modes & commands as aligned HUD columns."""
    if decision and isinstance(decision.get("rods"), dict):
        aim_y = float(decision.get("open_goal_y", 0.0))
        left = [f"{label} (aim y={aim_y:+.2f})"]
        right = [""]
        rods = decision["rods"]
        for rod in ROD_NAMES:
            r = rods.get(rod, {})
            mode = str(r.get("mode", "-"))
            sc = float(r.get("slide_cmd", 0.0))
            wc = float(r.get("spin_cmd", 0.0))
            left.append(f"  {rod}: {mode}")
            right.append(f"s={sc:+.2f} w={wc:+.2f}")
        return left, right

    if action is not None:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        left = [f"{label}"]
        right = [np.array2string(arr, precision=2, suppress_small=True)]
        return left, right

    return [], []


def update_viewer_hud(
    viewer: Any,
    *,
    playback: PassivePlaybackController,
    ep: int,
    total_eps: int,
    steps: int,
    obs: np.ndarray,
    info: dict[str, Any],
    home_label: str,
    away_label: str,
    home_decision: dict[str, Any] | None = None,
    away_decision: dict[str, Any] | None = None,
    home_action: np.ndarray | None = None,
    extra_header: str | None = None,
) -> str:
    """Render live playback, ball, event, and per-rod decision HUD onto the MuJoCo viewer."""
    arr = np.asarray(obs, dtype=np.float64).reshape(-1)
    bx = float(arr[0]) if arr.size > 0 else 0.0
    by = float(arr[1]) if arr.size > 1 else 0.0
    bvx = float(arr[3]) if arr.size > 3 else 0.0
    bvy = float(arr[4]) if arr.size > 4 else 0.0

    flags: list[str] = []
    if info.get("touched"):
        flags.append("TOUCH")
    if info.get("step_save_block"):
        flags.append("SAVE")
    if info.get("step_shot_on_target"):
        flags.append("SHOT")
    if info.get("step_pass_completed"):
        flags.append("PASS")
    if info.get("home_goal"):
        flags.append("HOME_GOAL")
    if info.get("away_goal"):
        flags.append("AWAY_GOAL")
    if info.get("oob"):
        flags.append("OOB")
    ev_str = ",".join(flags) if flags else "-"

    status = "PAUSED" if playback.paused else "PLAY"
    top_l = [f"{status} ({playback.speed:g}x)", "Ball", "Events"]
    top_r = [
        f"Ep {ep}/{total_eps} step {steps}",
        f"({bx:+.2f},{by:+.2f}) v=({bvx:+.2f},{bvy:+.2f})",
        ev_str,
    ]
    if extra_header:
        top_l.append("Policy")
        top_r.append(extra_header)

    bot_l: list[str] = []
    bot_r: list[str] = []
    hl, hr = format_decision_lines(f"Home[{home_label}]", home_decision, home_action)
    bot_l.extend(hl)
    bot_r.extend(hr)
    al, ar = format_decision_lines(f"Away[{away_label}]", away_decision, None)
    bot_l.extend(al)
    bot_r.extend(ar)

    texts: list[tuple[int, int, str, str]] = [
        (
            mujoco.mjtFontScale.mjFONTSCALE_100,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            "\n".join(top_l),
            "\n".join(top_r),
        )
    ]
    if bot_l:
        texts.append(
            (
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                "\n".join(bot_l),
                "\n".join(bot_r),
            )
        )
    viewer.set_texts(texts)

    def _compact(dec: dict[str, Any] | None) -> str:
        if not dec or not isinstance(dec.get("rods"), dict):
            return ""
        rods = dec["rods"]
        return " ".join(
            f"{r}:{rods[r]['mode']}({rods[r]['slide_cmd']:+.2f},{rods[r]['spin_cmd']:+.2f})"
            for r in ROD_NAMES
            if r in rods
        )

    parts = [f"[step {steps:04d} speed={playback.speed:g}x] ball=({bx:+.2f},{by:+.2f}) v=({bvx:+.2f},{bvy:+.2f}) ev={ev_str}"]
    hs = _compact(home_decision)
    if hs:
        parts.append(f"HOME[{hs}]")
    elif home_action is not None:
        parts.append(f"ACT={np.array2string(np.asarray(home_action), precision=2)}")
    aw = _compact(away_decision)
    if aw:
        parts.append(f"AWAY[{aw}]")
    return " | ".join(parts)


def _difficulty_from_choice(choice: str) -> str:
    return {
        "classical_easy": "easy",
        "classical_med": "medium",
        "classical_medium": "medium",
        "classical_hard": "hard",
    }[choice]


def _build_policy(
    choice: str,
    team: str,
    env: FoosballEnv,
    seed: int,
) -> Callable[[np.ndarray], np.ndarray] | None:
    if choice == "zero":
        return None
    if choice == "scripted":
        return ScriptedAttackerPolicy(seed=seed) if team == "home" else ScriptedAwayPolicy(seed=seed)
    policy = ClassicalFoosballPolicy(
        team=team,
        difficulty=_difficulty_from_choice(choice),
        v_slide_max=env.v_slide_max,
        w_spin_max=env.w_spin_max,
    )
    policy.configure_from_model(env.model)
    return policy


def _make_render_camera(model: mujoco.MjModel) -> str | mujoco.MjvCamera:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top_angled")
    if cam_id >= 0:
        return "top_angled"
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0.0, 0.0, 0.03]
    cam.distance = 1.65
    cam.elevation = -55.0
    cam.azimuth = 90.0
    return cam


def _save_keyframes(
    frames: list[np.ndarray],
    labels: list[str],
    out_path: Path,
    title: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_show = min(8, len(frames))
    idxs = np.linspace(0, len(frames) - 1, num=n_show, dtype=int) if n_show > 1 else np.array([0])
    cols = min(4, n_show)
    rows = int(np.ceil(n_show / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax_i, ax in enumerate(axes_flat):
        if ax_i < len(idxs):
            fi = int(idxs[ax_i])
            ax.imshow(frames[fi])
            ax.set_title(labels[fi], fontsize=9)
        ax.axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _save_gif(frames: list[np.ndarray], gif_path: Path, fps: int, max_gif_frames: int = 180) -> Path:
    from PIL import Image

    if len(frames) > max_gif_frames:
        idxs = np.linspace(0, len(frames) - 1, num=max_gif_frames, dtype=int)
        selected = [frames[int(i)] for i in idxs]
        eff_fps = max(5.0, fps * (max_gif_frames / len(frames)))
    else:
        selected = frames
        eff_fps = float(max(fps, 1))

    # Fast octree quantization avoids slow per-frame median-cut encoding on long rollouts.
    pil_frames = [
        Image.fromarray(f).resize((480, 360), Image.Resampling.BILINEAR).quantize(
            colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
        )
        for f in selected
    ]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(20, int(round(1000.0 / eff_fps))),
        loop=0,
    )
    return gif_path


def _export_visuals(
    frames: list[np.ndarray],
    labels: list[str],
    save_path: Path,
    fps: int,
    title: str,
) -> list[Path]:
    if not frames:
        return []
    save_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    suffix = save_path.suffix.lower()

    if suffix in (".mp4", ".mov", ".avi", ".webm", ".gif"):
        saved_video = False
        try:
            import imageio.v2 as imageio  # type: ignore[import-not-found]

            imageio.mimsave(str(save_path), frames, fps=fps)
            written.append(save_path)
            saved_video = True
        except Exception as exc:
            if suffix == ".gif":
                try:
                    written.append(_save_gif(frames, save_path, fps=fps))
                    saved_video = True
                except Exception as gif_exc:
                    print(f"[warn] GIF export failed ({gif_exc})", flush=True)
            else:
                print(f"[info] Video encoder unavailable for {save_path.name} ({exc}); exporting GIF/keyframes.", flush=True)
                try:
                    written.append(_save_gif(frames, save_path.with_suffix(".gif"), fps=fps))
                    saved_video = True
                except Exception:
                    pass
        keyframe_path = save_path.with_name(f"{save_path.stem}_keyframes.png")
        written.append(_save_keyframes(frames, labels, keyframe_path, title))
        if not saved_video:
            print(f"[info] Keyframe contact sheet written to {keyframe_path}", flush=True)
    else:
        target = save_path if suffix == ".png" else save_path.with_suffix(".png")
        written.append(_save_keyframes(frames, labels, target, title))

    return written


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    env = FoosballEnv(
        task="B",
        constraint="none",
        reset_mode="random",
        max_episode_steps=args.max_steps,
        v_slide_max=args.v_slide_max,
        w_spin_max=args.w_spin_max,
        away_policy=args.away,
        model_variant=args.model_variant,
        model_path=args.model_path,
    )
    home_policy = _build_policy(args.home, "home", env, seed=args.seed)
    assert home_policy is not None
    if args.away == "scripted":
        env.set_away_policy(ScriptedAwayPolicy(seed=args.seed + 1000))

    renderer: mujoco.Renderer | None = None
    camera: str | mujoco.MjvCamera | None = None
    if args.headless and args.save_video:
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        camera = _make_render_camera(env.model)

    viewer = None
    playback: PassivePlaybackController | None = None
    if not args.headless:
        from mujoco import viewer as mj_viewer

        playback = PassivePlaybackController(step_dt=float(env.frame_skip * env.model.opt.timestep))
        viewer = mj_viewer.launch_passive(env.model, env.data, key_callback=playback.on_key)
        print(
            "Keys: [Space] pause/resume, [Right] step frame, [-]/[=] slow/fast (0.0625x..8x), "
            "[Backspace] reset episode, [Esc]/[[]/[]] camera.",
            flush=True,
        )
        if isinstance(_make_render_camera(env.model), mujoco.MjvCamera):
            viewer.cam.lookat[:] = [0.0, 0.0, 0.03]
            viewer.cam.distance = 1.65
            viewer.cam.elevation = -55.0
            viewer.cam.azimuth = 90.0

    frame_stride = max(1, round(100.0 / max(1, args.fps)))
    frames: list[np.ndarray] = []
    frame_labels: list[str] = []
    episode_stats: list[dict[str, Any]] = []

    try:
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            if viewer is not None:
                with viewer.lock():
                    obs, info = env.reset(seed=ep_seed)
            else:
                obs, info = env.reset(seed=ep_seed)
            if hasattr(home_policy, "reset"):
                home_policy.reset(ep_seed)

            steps = 0
            home_goals = 0
            away_goals = 0
            home_touches = 0
            away_touches = 0
            last_touch_count = 0
            last_action: np.ndarray | None = None

            if renderer is not None and camera is not None:
                renderer.update_scene(env.data, camera=camera)
                frames.append(renderer.render().copy())
                frame_labels.append(f"Ep {ep + 1} step 0")

            if viewer is not None and playback is not None:
                update_viewer_hud(
                    viewer,
                    playback=playback,
                    ep=ep + 1,
                    total_eps=args.episodes,
                    steps=steps,
                    obs=obs,
                    info=info,
                    home_label=args.home,
                    away_label=args.away,
                    home_decision=getattr(home_policy, "last_decision", None),
                    away_decision=getattr(env._away_policy, "last_decision", None),
                    home_action=last_action,
                )
                viewer.sync()

            while True:
                if viewer is not None and playback is not None:
                    if not playback.wait_until_step(viewer):
                        break
                    if playback.consume_reset():
                        with viewer.lock():
                            obs, info = env.reset(seed=ep_seed)
                        if hasattr(home_policy, "reset"):
                            home_policy.reset(ep_seed)
                        steps = 0
                        home_goals = 0
                        away_goals = 0
                        home_touches = 0
                        away_touches = 0
                        last_touch_count = 0
                        last_action = None
                        update_viewer_hud(
                            viewer,
                            playback=playback,
                            ep=ep + 1,
                            total_eps=args.episodes,
                            steps=steps,
                            obs=obs,
                            info=info,
                            home_label=args.home,
                            away_label=args.away,
                            home_decision=getattr(home_policy, "last_decision", None),
                            away_decision=getattr(env._away_policy, "last_decision", None),
                            home_action=last_action,
                        )
                        viewer.sync()
                        continue

                t0 = time.perf_counter()
                action = home_policy(obs)
                last_action = action
                if viewer is not None:
                    with viewer.lock():
                        obs, _, terminated, truncated, info = env.step(action)
                else:
                    obs, _, terminated, truncated, info = env.step(action)
                steps += 1

                cur_touches = len(env.constraint_tracker.touches)
                if cur_touches > last_touch_count:
                    for tev in env.constraint_tracker.touches[last_touch_count:]:
                        if tev.team == "home":
                            home_touches += 1
                        elif tev.team == "away":
                            away_touches += 1
                    last_touch_count = cur_touches

                if info.get("home_goal"):
                    home_goals += 1
                if info.get("away_goal"):
                    away_goals += 1

                if renderer is not None and camera is not None:
                    if steps % frame_stride == 0 or terminated or truncated:
                        renderer.update_scene(env.data, camera=camera)
                        frames.append(renderer.render().copy())
                        tag = "GOAL!" if (home_goals or away_goals) else f"x={obs[0]:+.2f}"
                        frame_labels.append(f"Ep {ep + 1} step {steps} ({tag})")

                if viewer is not None and playback is not None:
                    trace_line = update_viewer_hud(
                        viewer,
                        playback=playback,
                        ep=ep + 1,
                        total_eps=args.episodes,
                        steps=steps,
                        obs=obs,
                        info=info,
                        home_label=args.home,
                        away_label=args.away,
                        home_decision=getattr(home_policy, "last_decision", None),
                        away_decision=getattr(env._away_policy, "last_decision", None),
                        home_action=last_action,
                    )
                    if playback.stepped_frame:
                        print(trace_line, flush=True)
                    playback.pace(viewer, t0)

                if terminated or truncated:
                    break

            outcome = "HOME_GOAL" if home_goals else ("AWAY_GOAL" if away_goals else ("OOB" if info.get("oob") else "TIMEOUT"))
            stat = {
                "episode": ep + 1,
                "seed": ep_seed,
                "steps": steps,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_touches": home_touches,
                "away_touches": away_touches,
                "wall_hits": int(info.get("wall_hits", 0)),
                "outcome": outcome,
            }
            episode_stats.append(stat)
            print(
                f"Episode {ep + 1}/{args.episodes} (seed={ep_seed}): {outcome} in {steps} steps | "
                f"score {home_goals}-{away_goals} | touches home={home_touches} away={away_touches} "
                f"walls={stat['wall_hits']}",
                flush=True,
            )
            if viewer is not None and not viewer.is_running():
                break
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    total_home = sum(s["home_goals"] for s in episode_stats)
    total_away = sum(s["away_goals"] for s in episode_stats)
    total_ht = sum(s["home_touches"] for s in episode_stats)
    total_at = sum(s["away_touches"] for s in episode_stats)
    summary_line = (
        f"Match Summary ({args.home} vs {args.away}): "
        f"Goals {total_home}-{total_away} over {len(episode_stats)} episodes | "
        f"Touches home={total_ht} away={total_at}"
    )
    print(summary_line)

    written: list[Path] = []
    if args.headless and args.save_video and frames:
        written = _export_visuals(
            frames,
            frame_labels,
            Path(args.save_video),
            fps=args.fps,
            title=summary_line,
        )
        for p in written:
            print(f"Saved visual artifact: {p}")

    return {
        "home": args.home,
        "away": args.away,
        "episodes": episode_stats,
        "total_home_goals": total_home,
        "total_away_goals": total_away,
        "total_home_touches": total_ht,
        "total_away_touches": total_at,
        "saved_files": [str(p) for p in written],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run classical AI foosball demo matches.")
    parser.add_argument("--home", choices=HOME_CHOICES, default="classical_hard", help="Home policy")
    parser.add_argument("--away", choices=AWAY_CHOICES, default="scripted", help="Away policy")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max steps per episode")
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer")
    parser.add_argument("--save-video", type=str, default=None, help="Output video/GIF/PNG path (headless)")
    parser.add_argument("--model-variant", choices=("v2", "v1"), default="v2", help="Table model variant (default: v2)")
    parser.add_argument("--model-path", type=str, default=None, help="Optional MuJoCo XML path (overrides --model-variant)")
    parser.add_argument("--v-slide-max", type=float, default=1.5, help="Max rod slide velocity (m/s)")
    parser.add_argument("--w-spin-max", type=float, default=40.0, help="Max rod spin velocity (rad/s)")
    parser.add_argument("--fps", type=int, default=30, help="Video capture FPS")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
