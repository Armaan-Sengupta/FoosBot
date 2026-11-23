#!/usr/bin/env python3
"""Play or export video/keyframes for any trained SB3 v2 foosball policy."""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from sim.actions.wrappers import wrap_action_mode
from sim.envs.env import FoosballEnv
from sim.eval.adapter import SB3PolicyAdapter, resolve_vecnormalize_path
from sim.training.trainer import env_kwargs_from_config_v2


def _load_demo_helpers() -> tuple[Any, Any, Any, Any]:
    demo_path = Path(__file__).resolve().with_name("demo_classical.py")
    spec = importlib.util.spec_from_file_location("_demo_classical_helpers", demo_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load visual helpers from {demo_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return (
        mod._make_render_camera,
        mod._export_visuals,
        mod.PassivePlaybackController,
        mod.update_viewer_hud,
    )


def play(args: argparse.Namespace) -> dict[str, Any]:
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    env_kwargs = env_kwargs_from_config_v2(config)
    if args.away is not None:
        env_kwargs["away_policy"] = args.away
    if args.max_steps is not None:
        env_kwargs["max_episode_steps"] = int(args.max_steps)

    base_env = FoosballEnv(
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        **env_kwargs,
    )
    action_mode = str(config.get("action_mode", "vel")).strip().lower()
    action_kwargs = dict(config.get("action_kwargs") or {})
    env = wrap_action_mode(base_env, mode=action_mode, **action_kwargs)

    vecnorm_path = resolve_vecnormalize_path(args.model, args.vecnorm)
    adapter = SB3PolicyAdapter(
        args.model,
        vecnormalize_path=vecnorm_path,
        deterministic=not args.stochastic,
        algo=config.get("algo"),
    )

    make_camera, export_visuals, PassivePlaybackController, update_viewer_hud = _load_demo_helpers()
    renderer: mujoco.Renderer | None = None
    camera: Any = None
    if args.headless and args.save_video:
        renderer = mujoco.Renderer(base_env.model, height=480, width=640)
        camera = make_camera(base_env.model)

    viewer = None
    playback: Any = None
    if not args.headless:
        from mujoco import viewer as mj_viewer

        playback = PassivePlaybackController(step_dt=float(base_env.frame_skip * base_env.model.opt.timestep))
        viewer = mj_viewer.launch_passive(base_env.model, base_env.data, key_callback=playback.on_key)
        print(
            "Keys: [Space] pause/resume, [Right] step frame, [-]/[=] slow/fast (0.0625x..8x), "
            "[Backspace] reset episode, [Esc]/[[]/[]] camera.",
            flush=True,
        )
        cam_id = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_angled")
        if cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id

    frame_stride = max(1, round(100.0 / max(1, args.fps)))
    frames: list[np.ndarray] = []
    frame_labels: list[str] = []
    stats: list[dict[str, Any]] = []
    home_label = Path(args.model).parent.name
    away_label = str(env_kwargs.get("away_policy", "scripted"))

    def _sync_hud(home_action: np.ndarray | None = None) -> str:
        return update_viewer_hud(
            viewer,
            playback=playback,
            ep=ep + 1,
            total_eps=args.episodes,
            steps=steps,
            obs=obs,
            info=last_info,
            home_label=home_label,
            away_label=away_label,
            home_action=home_action,
            away_decision=getattr(base_env._away_policy, "last_decision", None),
            extra_header=f"{action_mode} R={ep_reward:+.2f}",
        )

    try:
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            adapter.reset(ep_seed)
            if viewer is not None:
                with viewer.lock():
                    obs, _ = env.reset(seed=ep_seed)
            else:
                obs, _ = env.reset(seed=ep_seed)
            steps = 0
            ep_reward = 0.0
            last_info: dict[str, Any] = {}

            if renderer is not None and camera is not None:
                renderer.update_scene(base_env.data, camera=camera)
                frames.append(renderer.render().copy())
                frame_labels.append(f"Ep {ep + 1} step 0")

            if viewer is not None and playback is not None:
                _sync_hud()
                viewer.sync()

            while True:
                if viewer is not None and playback is not None:
                    if not playback.wait_until_step(viewer):
                        break
                    if playback.consume_reset():
                        adapter.reset(ep_seed)
                        with viewer.lock():
                            obs, _ = env.reset(seed=ep_seed)
                        steps = 0
                        ep_reward = 0.0
                        last_info = {}
                        _sync_hud()
                        viewer.sync()
                        continue

                t0 = time.perf_counter()
                action = adapter.act(obs)
                if viewer is not None:
                    with viewer.lock():
                        obs, reward, terminated, truncated, last_info = env.step(action)
                else:
                    obs, reward, terminated, truncated, last_info = env.step(action)
                ep_reward += float(reward)
                steps += 1

                if renderer is not None and camera is not None:
                    if steps % frame_stride == 0 or terminated or truncated:
                        renderer.update_scene(base_env.data, camera=camera)
                        frames.append(renderer.render().copy())
                        tag = (
                            "GOAL!"
                            if (last_info.get("home_goal") or last_info.get("away_goal"))
                            else f"x={obs[0]:+.2f}"
                        )
                        frame_labels.append(f"Ep {ep + 1} step {steps} ({tag})")

                if viewer is not None and playback is not None:
                    trace_line = _sync_hud(home_action=action)
                    if playback.stepped_frame:
                        print(trace_line, flush=True)
                    playback.pace(viewer, t0)

                if terminated or truncated:
                    break

            home_g = int(bool(last_info.get("home_goal", False)))
            away_g = int(bool(last_info.get("away_goal", False)))
            outcome = (
                "HOME_GOAL"
                if home_g
                else ("AWAY_GOAL" if away_g else ("OOB" if last_info.get("oob") else "TIMEOUT"))
            )
            row = {
                "episode": ep + 1,
                "seed": ep_seed,
                "steps": steps,
                "reward": ep_reward,
                "home_goal": home_g,
                "away_goal": away_g,
                "touches": int(last_info.get("touch_count", 0)),
                "saves": int(last_info.get("save_block", 0)),
                "shots_on_target": int(last_info.get("shot_on_target", 0)),
                "outcome": outcome,
            }
            stats.append(row)
            print(
                f"Episode {ep + 1}/{args.episodes} (seed={ep_seed}): {outcome} in {steps} steps | "
                f"R={ep_reward:+.3f} | touches={row['touches']} saves={row['saves']} shots={row['shots_on_target']}",
                flush=True,
            )
            if viewer is not None and not viewer.is_running():
                break
    finally:
        if renderer is not None:
            renderer.close()
        if viewer is not None:
            viewer.close()
        env.close()

    total_h = sum(r["home_goal"] for r in stats)
    total_a = sum(r["away_goal"] for r in stats)
    summary_line = (
        f"Policy {Path(args.model).parent.name}/{Path(args.model).name} ({action_mode}): "
        f"Goals {total_h}-{total_a} over {len(stats)} episodes"
    )
    print(summary_line, flush=True)

    written: list[Path] = []
    if args.headless and args.save_video and frames:
        written = export_visuals(frames, frame_labels, Path(args.save_video), fps=args.fps, title=summary_line)
        for p in written:
            print(f"Saved visual artifact: {p}", flush=True)

    return {
        "summary": summary_line,
        "episodes": stats,
        "saved_files": [str(p) for p in written],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play or export rollouts for a trained SB3 v2 policy.")
    parser.add_argument("--model", type=str, required=True, help="Path to SB3 model .zip")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config")
    parser.add_argument("--vecnorm", type=str, default=None, help="Optional VecNormalize .pkl override")
    parser.add_argument("--away", type=str, default=None, help="Optional away_policy override")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_episode_steps override")
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer")
    parser.add_argument("--save-video", type=str, default=None, help="Export GIF/keyframes in headless mode")
    parser.add_argument("--fps", type=int, default=30, help="Video capture FPS")
    parser.add_argument("--seed", type=int, default=100, help="Base RNG seed")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy sampling")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    play(args)


if __name__ == "__main__":
    main()
