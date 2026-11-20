#!/usr/bin/env python3
"""Plot the PPO critic value V(s) over ball (x, y) with rods frozen.

Example:
  python scripts/value_heatmap.py --model runs/one_rod_2m/model.zip \\
      --config configs/ppo_one_rod.yaml --formation open_goal
  python scripts/value_heatmap.py --model runs/one_rod_2m/model.zip \\
      --ball-vx 1.5 --formation defensive -o runs/one_rod_2m/value_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sim.envs.env import FoosballEnv
from sim.eval.value_heatmap import (
    compute_value_grid,
    plot_value_heatmap,
    save_value_grid,
)
from stable_baselines3 import PPO

from sim.training import env_kwargs_from_config


def _load_vecnormalize(model_path: Path, env: FoosballEnv) -> VecNormalize | None:
    vec_path = model_path.with_name("vecnormalize.pkl")
    if not vec_path.exists():
        return None

    def _thunk() -> Monitor:
        return Monitor(
            FoosballEnv(
                task=env.task,
                constraint=env.constraint_tracker.config.constraint_id.value,
                away_policy=env.away_policy_name,
                away_park=env.away_park,
                control_rod=env.control_rod,
                obs_mode=env.obs_mode,
                reset_mode=env.reset_mode,
                require_slide=env.spawn.require_slide,
                slide_offset_range=env.spawn.slide_offset_range,
                ball_track=env.reward_computer.config.ball_track,
                touch=env.reward_computer.config.touch,
                touch_forward=env.reward_computer.config.touch_forward,
                oob_penalty=env.reward_computer.config.oob_penalty,
                ball_progress=env.reward_computer.config.ball_progress,
            )
        )

    vn = VecNormalize.load(str(vec_path), DummyVecEnv([_thunk]))
    vn.training = False
    vn.norm_reward = False
    return vn


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial critic value heatmap V(s)")
    parser.add_argument("--model", type=str, required=True, help="SB3 model.zip")
    parser.add_argument("--config", type=str, default="configs/ppo_one_rod.yaml")
    parser.add_argument(
        "--formation",
        choices=["zero", "open_goal", "defensive"],
        default="open_goal",
        help="Frozen rod pose while sweeping the ball",
    )
    parser.add_argument("--nx", type=int, default=61, help="Grid cells along x")
    parser.add_argument("--ny", type=int, default=41, help="Grid cells along y")
    parser.add_argument("--ball-vx", type=float, default=0.0, help="Ball vx used in the obs")
    parser.add_argument("--ball-vy", type=float, default=0.0, help="Ball vy used in the obs")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="PNG path (default: <model_dir>/value_heatmap.png)",
    )
    parser.add_argument(
        "--grid-npz",
        type=str,
        default=None,
        help="Optional .npz of xs/ys/values (default: beside PNG)",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    with open(args.config) as f:
        config = yaml.safe_load(f)
    env_kwargs = env_kwargs_from_config(config)
    env = FoosballEnv(
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        **env_kwargs,
    )
    # One reset so MuJoCo state / RNG are initialized; formation overwrites rods.
    env.reset(seed=int(config.get("seed", 0)))

    # MLP critic: CPU is typically faster than GPU for these batch sizes.
    model = PPO.load(str(model_path), device="cpu")
    vn = _load_vecnormalize(model_path, env)

    if env.obs_mode == "reduced":
        print(
            "Note: reduced obs omits away rods — formation open_goal vs defensive "
            "only changes V(s) once obs_mode=full."
        )

    result = compute_value_grid(
        env,
        model,
        formation=args.formation,
        nx=args.nx,
        ny=args.ny,
        ball_vx=args.ball_vx,
        ball_vy=args.ball_vy,
        vec_normalize=vn,
    )
    env.close()

    out_png = Path(args.output) if args.output else model_path.with_name("value_heatmap.png")
    plot_value_heatmap(
        result,
        out_png,
        title=(
            f"Critic V(s) — {model_path.parent.name} | "
            f"{args.formation} | v=({args.ball_vx:.2f},{args.ball_vy:.2f})"
        ),
    )
    out_npz = Path(args.grid_npz) if args.grid_npz else out_png.with_suffix(".npz")
    save_value_grid(result, out_npz)

    print(
        f"V(s) range [{result['vmin']:.4f}, {result['vmax']:.4f}]  "
        f"formation={args.formation}  grid={args.nx}x{args.ny}"
    )
    print(f"Wrote {out_png.resolve()}")
    print(f"Wrote {out_npz.resolve()}")


if __name__ == "__main__":
    main()
