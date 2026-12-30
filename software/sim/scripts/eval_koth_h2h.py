#!/usr/bin/env python3
"""Parallel CPU-only head-to-head evaluator for Phase 4B King-of-the-Hill (500 eps)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

# Force strictly CPU execution so KotH evals never touch GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from sim.actions.wrappers import wrap_action_mode
from sim.envs.env import FoosballEnv
from sim.eval.adapter import (
    AwayVelAdapter,
    AwayVelPairAdapter,
    NumpyMLPPolicyAdapter,
    PolicyAdapter,
    evaluate_matchup,
)


def _make_away(base: NumpyMLPPolicyAdapter, latency_steps: int) -> PolicyAdapter:
    mode = str(getattr(base, "action_mode", "vel")).strip().lower()
    if mode == "vel_pair":
        return AwayVelPairAdapter(base)
    return AwayVelAdapter(base, latency_steps=latency_steps)


def _eval_chunk(args: tuple[str, str, int, int, int, int, bool]) -> dict[str, Any]:
    chal_path, champ_path, n_eps, base_seed, latency_steps, max_steps, swapped = args
    chal_base = NumpyMLPPolicyAdapter(Path(chal_path), clip_obs=10.0)
    champ_base = NumpyMLPPolicyAdapter(Path(champ_path), clip_obs=10.0)
    mode = str(getattr(chal_base, "action_mode", "vel")).strip().lower()

    if not swapped:
        home_adp: PolicyAdapter = chal_base
        away_adp = _make_away(champ_base, latency_steps=latency_steps)
    else:
        home_adp = champ_base
        away_adp = _make_away(chal_base, latency_steps=latency_steps)

    def _factory() -> Any:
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
            max_active_rods=0 if mode == "vel_pair" else 2,
            latency_steps=latency_steps,
        )
        if mode == "vel_pair":
            return wrap_action_mode(
                base,
                mode="vel_pair",
                pair_switch_cooldown_steps=chal_base.pair_switch_cooldown_steps,
                pair_switch_penalty=chal_base.pair_switch_penalty,
                inactive_rod_settle_max_cmd=chal_base.inactive_rod_settle_max_cmd,
            )
        return wrap_action_mode(base, mode=mode)

    res = evaluate_matchup(home_adp, away_adp, _factory, n_episodes=n_eps, base_seed=base_seed)
    res["swapped"] = swapped
    return res


def run_koth_h2h(
    challenger_path: str | Path,
    champion_path: str | Path,
    *,
    n_episodes: int = 500,
    workers: int = 16,
    latency_steps: int = 2,
    max_episode_steps: int = 3000,
    base_seed: int = 10000,
) -> dict[str, Any]:
    total = max(2, int(n_episodes))
    n_home = total // 2
    n_away = total - n_home
    n_workers = max(1, min(int(workers), total))

    tasks: list[tuple[str, str, int, int, int, int, bool]] = []
    for side_eps, side_seed, swapped in ((n_home, base_seed, False), (n_away, base_seed + 50000, True)):
        if side_eps <= 0:
            continue
        k = max(1, n_workers // 2)
        q, rem = divmod(side_eps, k)
        cur = side_seed
        for idx in range(k):
            cnt = q + (1 if idx < rem else 0)
            if cnt > 0:
                tasks.append(
                    (
                        str(challenger_path),
                        str(champion_path),
                        cnt,
                        cur,
                        int(latency_steps),
                        int(max_episode_steps),
                        swapped,
                    )
                )
                cur += cnt

    if n_workers == 1 or len(tasks) == 1:
        results = [_eval_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_eval_chunk, tasks))

    chal_wins = 0
    champ_wins = 0
    draws = 0
    chal_goals = 0
    champ_goals = 0
    chal_oobs = 0
    champ_oobs = 0
    chal_skill_goals = 0

    for r in results:
        if not r["swapped"]:
            chal_wins += int(r["home_wins"])
            champ_wins += int(r["away_wins"])
            draws += int(r["draws"])
            chal_goals += int(r["home_goals"])
            champ_goals += int(r["away_goals"])
            chal_oobs += int(r["oob_home_faults"])
            champ_oobs += int(r["oob_away_faults"])
            chal_skill_goals += int(r.get("skill_assisted_goals", 0))
        else:
            chal_wins += int(r["away_wins"])
            champ_wins += int(r["home_wins"])
            draws += int(r["draws"])
            chal_goals += int(r["away_goals"])
            champ_goals += int(r["home_goals"])
            chal_oobs += int(r["oob_away_faults"])
            champ_oobs += int(r["oob_home_faults"])

    eps_actual = chal_wins + champ_wins + draws
    return {
        "n_episodes": eps_actual,
        "challenger_wins": chal_wins,
        "champion_wins": champ_wins,
        "draws": draws,
        "challenger_goals": chal_goals,
        "champion_goals": champ_goals,
        "challenger_oobs": chal_oobs,
        "champion_oobs": champ_oobs,
        "challenger_skill_goals_home": chal_skill_goals,
        "challenger_win_rate": float(chal_wins / max(1, eps_actual)),
        "challenger_oob_rate": float(chal_oobs / max(1, eps_actual)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="CPU-only parallel H2H evaluator for Phase 4B KotH")
    p.add_argument("--challenger", type=str, required=True)
    p.add_argument("--champion", type=str, required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--latency-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=10000)
    args = p.parse_args()

    out = run_koth_h2h(
        args.challenger,
        args.champion,
        n_episodes=args.episodes,
        workers=args.workers,
        latency_steps=args.latency_steps,
        max_episode_steps=args.max_steps,
        base_seed=args.seed,
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
