#!/usr/bin/env python3
"""Evaluate one checkpoint with the opponent rods visible vs hidden in its observation.

Runs the same seeds and episode count for every ``--opp-obs-mask`` mode (none | pos | all)
against each classical opponent on CPU MuJoCo, then prints a table and writes a JSON report.

  python scripts/eval_opp_obs_ablation.py --checkpoint runs/<run>/best_policy.npz --episodes 40
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import OPP_OBS_MASK_MODES, FoosballEnv
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, evaluate_matchup

SUM_KEYS = (
    "n_episodes",
    "home_goals",
    "away_goals",
    "home_wins",
    "away_wins",
    "draws",
    "oob_home_faults",
    "oob_away_faults",
    "dead_ball_reserves",
)


def _make_env_factory(adapter: NumpyMLPPolicyAdapter, mask: str, latency_steps: int, max_steps: int):
    is_vp = str(adapter.action_mode).strip().lower() == "vel_pair"
    obs_dim = int(adapter.obs_mean.shape[0]) if adapter.obs_mean is not None else 50
    latency_obs = obs_dim == 96

    def factory() -> Any:
        base = FoosballEnv(
            task="B",
            task_mode="game_skilled",
            obs_mode="full",
            reset_mode="random",
            away_policy="zero",
            domain_rand=False,
            max_episode_steps=max_steps,
            dead_ball_reserve_steps=150,
            dead_ball_unreachable_steps=50,
            dead_ball_reachable_steps=200,
            oob_fault_loss=True,
            max_active_rods=0 if is_vp else 2,
            latency_obs=latency_obs,
            latency_steps=latency_steps,
            slide_cmd_ema_alpha=0.65 if latency_obs else 1.0,
            opp_obs_mask=mask,
        )
        if is_vp:
            return wrap_action_mode(
                base,
                mode="vel_pair",
                pair_switch_cooldown_steps=int(adapter.pair_switch_cooldown_steps),
                pair_switch_penalty=float(adapter.pair_switch_penalty),
                inactive_rod_settle_max_cmd=float(adapter.inactive_rod_settle_max_cmd),
            )
        return wrap_action_mode(base, mode=adapter.action_mode)

    return factory


def _chunk_worker(args: tuple[str, str, str, int, int, int, int]) -> dict[str, Any]:
    ckpt, mask, opponent, base_seed, n_eps, latency_steps, max_steps = args
    adapter = NumpyMLPPolicyAdapter(Path(ckpt))
    factory = _make_env_factory(adapter, mask, latency_steps, max_steps)
    probe = factory()
    opp = ClassicalFoosballPolicy(team="away", difficulty=opponent, obs_spin_encoding="sincos")
    opp.configure_from_model(probe.unwrapped.model)
    probe.close()
    res = evaluate_matchup(adapter, CallablePolicyAdapter(opp), factory, n_episodes=n_eps, base_seed=base_seed)
    return {"mask": mask, "opponent": opponent, **{k: res[k] for k in SUM_KEYS}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="MJX .npz policy checkpoint")
    p.add_argument("--episodes", type=int, default=40, help="episodes per (mask, opponent)")
    p.add_argument("--seed", type=int, default=1000, help="first episode seed (same for every mask)")
    p.add_argument("--opponents", nargs="+", default=["hard"], help="ClassicalFoosballPolicy difficulties")
    p.add_argument("--opp-obs-mask", nargs="+", default=list(OPP_OBS_MASK_MODES), choices=OPP_OBS_MASK_MODES)
    p.add_argument("--latency-steps", type=int, default=2)
    p.add_argument("--max-episode-steps", type=int, default=3000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--output", type=str, default=None, help="JSON report path")
    args = p.parse_args()

    n_chunks = max(1, min(args.workers, args.episodes))
    sizes = [len(c) for c in np.array_split(np.arange(args.episodes), n_chunks)]
    jobs = []
    for opp in args.opponents:
        for mask in args.opp_obs_mask:
            start = args.seed
            for size in sizes:
                jobs.append((args.checkpoint, mask, opp, start, size, args.latency_steps, args.max_episode_steps))
                start += size
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_chunk_worker, jobs))

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "episodes": args.episodes,
        "seed": args.seed,
        "latency_steps": args.latency_steps,
        "results": {},
    }
    print(f"checkpoint={args.checkpoint} episodes={args.episodes} seeds={args.seed}..{args.seed + args.episodes - 1}")
    print(f"{'opponent':10s} {'opp_obs_mask':12s} {'W-L-D':>10s} {'win%':>6s} {'goals F-A':>10s} {'oobH':>5s} {'oobA':>5s} {'reserves/g':>9s}")
    for opp in args.opponents:
        for mask in args.opp_obs_mask:
            sel = [x for x in parts if x["opponent"] == opp and x["mask"] == mask]
            tot = {k: int(sum(x[k] for x in sel)) for k in SUM_KEYS}
            tot["win_rate"] = tot["home_wins"] / max(1, tot["n_episodes"])
            report["results"].setdefault(opp, {})[mask] = tot
            print(
                f"{opp:10s} {mask:12s} {tot['home_wins']:>3d}-{tot['away_wins']:<3d}-{tot['draws']:<3d} "
                f"{tot['win_rate'] * 100:>5.1f}% {tot['home_goals']:>4d}-{tot['away_goals']:<4d} "
                f"{tot['oob_home_faults']:>5d} {tot['oob_away_faults']:>5d} {tot['dead_ball_reserves'] / max(1, tot['n_episodes']):>9.2f}"
            )
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
