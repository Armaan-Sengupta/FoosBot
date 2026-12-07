#!/usr/bin/env python3
"""Train or resume a GPU MuJoCo MJX PPO policy."""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
from typing import Any

import yaml

from sim.mjx.env import MJXEnvConfig
from sim.mjx.ppo import MJXPPOConfig, train_mjx_ppo


def _filter_dataclass(cls: type[Any], raw: dict[str, Any]) -> dict[str, Any]:
    valid = {f.name for f in fields(cls)}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in valid and v is not None:
            if k == "hidden_sizes":
                out[k] = tuple(int(x) for x in v)
            else:
                out[k] = v
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train foosball RL policy on GPU MuJoCo MJX")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--n-envs", type=int, default=None, help="Override n_envs")
    parser.add_argument("--action-mode", type=str, choices=["vel", "vel_pair", "pos_pd", "hybrid"], default=None)
    parser.add_argument("--opponent", type=str, default=None, help="Override opponent")
    parser.add_argument("--curriculum", type=str, default=None, help="JSON list of [frac, opp] pairs")
    parser.add_argument("--domain-rand", action="store_true", help="Enable domain randomization")
    parser.add_argument("--init-from", "--init-checkpoint", dest="init_from", type=str, default=None, help="Warm-start weights/obs stats from .npz")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_policy.npz + latest_resume.pkl")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--eval-every", type=int, default=None, help="Override eval_every_steps")
    parser.add_argument("--critic-warmup-updates", type=int, default=None)
    parser.add_argument("--critic-warmup-steps", type=int, default=None)
    parser.add_argument("--reset-critic", action="store_true")
    parser.add_argument("--anneal-start", type=float, default=None)
    parser.add_argument("--reset-log-std", action="store_true")
    parser.add_argument("--log-std-init", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--self-play-classical-prob", type=float, default=None)
    parser.add_argument(
        "--opp-obs-mask",
        type=str,
        choices=["none", "pos", "all"],
        default=None,
        help="Hide opponent rods from the policy obs: pos = slide + rotation to 0, all = also their velocities",
    )
    parser.add_argument("--koth-champion", type=str, default=None, help="Path to frozen Champion A .npz for KotH")
    parser.add_argument("--seed-pool-dir", type=str, default=None, help="Directory of historical PFSP .npz checkpoints")
    parser.add_argument("--koth-eval-every", type=int, default=None)
    parser.add_argument("--koth-eval-episodes", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with open(args.config, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if args.timesteps is not None:
        raw["total_timesteps"] = int(args.timesteps)
    if args.n_envs is not None:
        raw["n_envs"] = int(args.n_envs)
    if args.action_mode is not None:
        raw["action_mode"] = str(args.action_mode)
    if args.opponent is not None:
        raw["opponent"] = str(args.opponent)
        raw["curriculum"] = []
    if args.curriculum is not None:
        raw["curriculum"] = json.loads(args.curriculum)
    if args.domain_rand:
        raw["domain_rand"] = True
    if args.seed is not None:
        raw["seed"] = int(args.seed)
    if raw.get("home_goal_reward") is not None:
        raw["goal_home"] = float(raw["home_goal_reward"])
    if raw.get("latency_steps") is not None:
        lat = int(raw["latency_steps"])
        raw.setdefault("fixed_latency_steps", lat)
        raw.setdefault("eval_latency_steps", lat)
    if args.eval_every is not None:
        raw["eval_every_steps"] = int(args.eval_every)
    if args.critic_warmup_updates is not None:
        raw["critic_warmup_updates"] = int(args.critic_warmup_updates)
    if args.critic_warmup_steps is not None:
        raw["critic_warmup_steps"] = int(args.critic_warmup_steps)
    if args.reset_critic:
        raw["reset_critic"] = True
    if args.anneal_start is not None:
        raw["anneal_start"] = float(args.anneal_start)
    if args.reset_log_std:
        raw["reset_log_std"] = True
    if args.log_std_init is not None:
        raw["log_std_init"] = float(args.log_std_init)
    if args.lr is not None:
        raw["learning_rate"] = float(args.lr)
    if args.self_play_classical_prob is not None:
        raw["self_play_classical_prob"] = float(args.self_play_classical_prob)
    if args.opp_obs_mask is not None:
        raw["opp_obs_mask"] = args.opp_obs_mask
    if args.koth_champion is not None:
        raw["koth_champion_path"] = str(args.koth_champion)
    if args.seed_pool_dir is not None:
        raw["seed_pool_dir"] = str(args.seed_pool_dir)
    if args.koth_eval_every is not None:
        raw["koth_eval_every_steps"] = int(args.koth_eval_every)
    if args.koth_eval_episodes is not None:
        raw["koth_eval_episodes"] = int(args.koth_eval_episodes)

    env_cfg = MJXEnvConfig(**_filter_dataclass(MJXEnvConfig, raw))
    ppo_cfg = MJXPPOConfig(**_filter_dataclass(MJXPPOConfig, raw))

    best_path = train_mjx_ppo(
        env_cfg,
        ppo_cfg,
        output_dir=Path(args.output),
        resume=args.resume,
        init_from=args.init_from or raw.get("init_checkpoint") or None,
    )
    print(f"MJX training finished. Best checkpoint: {best_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
