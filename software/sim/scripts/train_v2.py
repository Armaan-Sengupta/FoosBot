#!/usr/bin/env python3
"""Train or resume a v2 foosball PPO policy with SB3."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sim.training.trainer import VALID_ACTION_MODES, train_sb3_ppo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or resume v2 foosball RL policy")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cpu_single_rod_fwd.yaml",
        help="Path to YAML training config",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/ppo_v2",
        help="Output directory for checkpoints, VecNormalize stats, and TensorBoard logs",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total target timesteps",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=None,
        help="Override number of parallel environments",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest_model.zip and latest_vecnormalize.pkl if present",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Warm-start policy and VecNormalize stats from an existing SB3 .zip checkpoint",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable domain randomization in the environment",
    )
    parser.add_argument(
        "--action-mode",
        type=str,
        choices=list(VALID_ACTION_MODES),
        default=None,
        help="Override action wrapper mode (vel | pos_pd | hybrid | macro)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if args.timesteps is not None:
        config["total_timesteps"] = int(args.timesteps)
    if args.n_envs is not None:
        config["n_envs"] = int(args.n_envs)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.action_mode is not None:
        config["action_mode"] = args.action_mode
    if args.domain_rand:
        config["domain_rand"] = True

    out = Path(args.output)
    model = train_sb3_ppo(config, output_dir=out, resume=args.resume, init_from=args.init_from)
    print(
        f"Training complete at {model.num_timesteps} timesteps. "
        f"Artifacts in {out.resolve()}"
    )


if __name__ == "__main__":
    main()
