#!/usr/bin/env python3
"""Watch a random/scripted/trained policy in the MuJoCo viewer.

On macOS, MuJoCo's interactive viewer must run under ``mjpython`` (not
``python``). This script re-execs itself under ``mjpython`` when needed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from sim.envs.env import FoosballEnv
from sim.envs.scripted import RandomPolicy, ScriptedAttackerPolicy
from sim.training import load_ppo, sb3_policy_fn


def _ensure_mjpython() -> None:
    """MuJoCo ``launch_passive`` requires mjpython on macOS."""
    if sys.platform != "darwin":
        return
    if Path(sys.executable).name == "mjpython":
        return
    mjpython = shutil.which("mjpython")
    if mjpython is None:
        raise SystemExit(
            "On macOS, run this with mjpython (comes with the mujoco pip package):\n"
            "  mjpython scripts/watch.py --model ... --realtime"
        )
    os.execv(mjpython, [mjpython, *sys.argv])


def main() -> None:
    _ensure_mjpython()
    parser = argparse.ArgumentParser(description="Visualize a foosball policy")
    parser.add_argument("--model", type=str, default=None, help="Path to SB3 .zip (omit for scripted)")
    parser.add_argument("--policy", choices=["model", "scripted", "random"], default="model")
    parser.add_argument("--task", type=str, default="B")
    parser.add_argument("--constraint", type=str, default="none")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Sleep to roughly match control rate (100 Hz); default runs as fast as possible",
    )
    parser.add_argument("--delay", type=float, default=0.0, help="Extra seconds to sleep each step")
    args = parser.parse_args()

    if args.policy == "model" or (args.model and args.policy == "model"):
        if not args.model:
            raise SystemExit("--model is required when --policy model")
        policy = sb3_policy_fn(load_ppo(args.model))
        label = args.model
    elif args.policy == "random":
        policy = RandomPolicy(seed=args.seed)
        label = "random"
    else:
        policy = ScriptedAttackerPolicy(seed=args.seed)
        label = "scripted"

    env = FoosballEnv(
        task=args.task,
        constraint=args.constraint,
        render_mode="human",
        away_policy="scripted",
    )
    dt = 1.0 / env.metadata["render_fps"] if args.realtime else 0.0
    print(f"Watching {label}  (close the MuJoCo window or Ctrl+C to stop)")

    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            total = 0.0
            steps = 0
            while True:
                t0 = time.perf_counter()
                action = policy(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
                sleep_s = dt + args.delay
                if sleep_s > 0:
                    elapsed = time.perf_counter() - t0
                    if sleep_s > elapsed:
                        time.sleep(sleep_s - elapsed)
                if terminated or truncated:
                    print(
                        f"ep {ep}: steps={steps} reward={total:.3f} "
                        f"home_goal={info.get('home_goal')} valid={info.get('goal_valid')}"
                    )
                    break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
