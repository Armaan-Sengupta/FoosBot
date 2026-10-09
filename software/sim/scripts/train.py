#!/usr/bin/env python3
"""Train a foosball policy with SB3."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sim.training import train_ppo, train_sac


def main() -> None:
    parser = argparse.ArgumentParser(description="Train foosball RL policy")
    parser.add_argument("--config", type=str, default="configs/ppo_baseline.yaml")
    parser.add_argument("--output", type=str, default="runs/ppo_baseline")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.timesteps is not None:
        config["total_timesteps"] = args.timesteps
    if args.seed is not None:
        config["seed"] = args.seed

    algo = config.get("algo", "ppo").lower()
    out = Path(args.output)
    if algo == "sac":
        train_sac(config, output_dir=out)
    else:
        train_ppo(config, output_dir=out)
    print(f"Training complete. Artifacts in {out.resolve()}")


if __name__ == "__main__":
    main()
