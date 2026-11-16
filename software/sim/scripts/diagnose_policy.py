#!/usr/bin/env python3
"""Roll out a trained (or random) policy and plot foosball-specific diagnostics.

Critical for sparse-goal envs where shaped reward can rise without scoring.

Examples:
  python scripts/diagnose_policy.py --model runs/one_rod_ece_3m/model.zip --config configs/ppo_one_rod.yaml
  python scripts/diagnose_policy.py --random --config configs/ppo_one_rod.yaml --episodes 40
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from sim.envs.env import FoosballEnv
from sim.envs.scripted import RandomPolicy
from sim.training import env_kwargs_from_config, load_ppo, sb3_policy_fn


def _rollout(
    env: FoosballEnv,
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total = 0.0
    touches = 0
    goals = 0
    away_goals = 0
    track_r = 0.0
    touch_r = 0.0
    progress_r = 0.0
    steps = 0
    track_errors: list[float] = []
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        comps = info.get("reward_components") or {}
        track_r += float(comps.get("ball_track", 0.0))
        touch_r += float(comps.get("touch", 0.0))
        progress_r += float(comps.get("ball_progress", 0.0))
        # Prefer per-step flag; "touched" may be sticky for Monitor episode logging.
        if info.get("step_touched", info.get("touched")):
            touches += 1
        if info.get("home_goal"):
            goals += 1
        if info.get("away_goal"):
            away_goals += 1
        if info.get("track_error") is not None:
            track_errors.append(float(info["track_error"]))
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "reward": total,
        "steps": steps,
        "touches": touches,
        "home_goals": goals,
        "away_goals": away_goals,
        "track_reward": track_r,
        "touch_reward": touch_r,
        "progress_reward": progress_r,
        "mean_track_error": float(np.mean(track_errors)) if track_errors else float("nan"),
        "final_track_error": float(track_errors[-1]) if track_errors else float("nan"),
        "timed_out": steps >= env.max_episode_steps and not goals and not away_goals,
    }


def _plot_diagnostics(rows: list[dict[str, Any]], output: Path, title: str) -> Path:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    rewards = np.array([r["reward"] for r in rows], dtype=np.float64)
    lengths = np.array([r["steps"] for r in rows], dtype=np.float64)
    touches = np.array([r["touches"] for r in rows], dtype=np.float64)
    goals = np.array([r["home_goals"] for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    fig.suptitle(title, fontsize=12)

    ax = axes[0, 0]
    ax.hist(rewards, bins=min(20, max(5, len(rows) // 2)), color="C0", alpha=0.85)
    ax.axvline(rewards.mean(), color="C3", ls="--", label=f"mean={rewards.mean():.3f}")
    ax.set_title("Episode return")
    ax.set_xlabel("reward")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.hist(lengths, bins=min(20, max(5, len(rows) // 2)), color="C1", alpha=0.85)
    ax.axvline(lengths.mean(), color="C3", ls="--", label=f"mean={lengths.mean():.0f}")
    ax.set_title("Episode length")
    ax.set_xlabel("steps")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.bar(["touches/ep", "goals/ep", "timeout rate"], [
        touches.mean(),
        goals.mean(),
        np.mean([r["timed_out"] for r in rows]),
    ], color=["C2", "C3", "C7"])
    ax.set_title("Success / contact rates")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 1]
    labels = ["touch_r", "track_r", "progress_r"]
    means = [
        np.mean([r["touch_reward"] for r in rows]),
        np.mean([r["track_reward"] for r in rows]),
        np.mean([r["progress_reward"] for r in rows]),
    ]
    ax.bar(labels, means, color=["C0", "C1", "C2"])
    ax.set_title("Mean shaped reward components / ep")
    ax.grid(True, axis="y", alpha=0.3)

    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose foosball policy rollouts")
    parser.add_argument("--model", type=str, default=None, help="SB3 model.zip")
    parser.add_argument("--random", action="store_true", help="Evaluate random actions instead")
    parser.add_argument("--config", type=str, default="configs/ppo_one_rod.yaml")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=str, default=None, help="Directory for PNG + JSON")
    args = parser.parse_args()

    if not args.model and not args.random:
        raise SystemExit("Provide --model path or --random")

    with open(args.config) as f:
        config = yaml.safe_load(f)
    env_kwargs = env_kwargs_from_config(config)
    env = FoosballEnv(
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        **env_kwargs,
    )

    if args.random:
        policy: Callable[[np.ndarray], np.ndarray] = RandomPolicy(
            action_dim=int(np.prod(env.action_space.shape)), seed=args.seed
        )
        label = "random"
    else:
        policy = sb3_policy_fn(load_ppo(args.model))
        label = Path(args.model).parent.name

    rows = [_rollout(env, policy, seed=args.seed + i) for i in range(args.episodes)]
    env.close()

    out_dir = Path(args.output) if args.output else (
        Path(args.model).parent if args.model else Path("runs/diagnose_random")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    png = _plot_diagnostics(rows, out_dir / f"diagnose_{label}.png", title=f"Policy diagnose — {label}")

    summary = {
        "label": label,
        "episodes": args.episodes,
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
        "reward_std": float(np.std([r["reward"] for r in rows])),
        "length_mean": float(np.mean([r["steps"] for r in rows])),
        "touches_per_ep": float(np.mean([r["touches"] for r in rows])),
        "goals_per_ep": float(np.mean([r["home_goals"] for r in rows])),
        "timeout_rate": float(np.mean([r["timed_out"] for r in rows])),
        "touch_reward_mean": float(np.mean([r["touch_reward"] for r in rows])),
        "track_reward_mean": float(np.mean([r["track_reward"] for r in rows])),
        "progress_reward_mean": float(np.mean([r["progress_reward"] for r in rows])),
        "mean_track_error": float(np.nanmean([r["mean_track_error"] for r in rows])),
    }
    json_path = out_dir / f"diagnose_{label}.json"
    json_path.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {png.resolve()}")
    print(f"Wrote {json_path.resolve()}")


if __name__ == "__main__":
    main()
