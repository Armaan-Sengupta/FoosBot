#!/usr/bin/env python3
"""Unified CPU MuJoCo head-to-head tournament evaluator across all policy tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import (
    CallablePolicyAdapter,
    NumpyMLPPolicyAdapter,
    PolicyAdapter,
    SB3PolicyAdapter,
    evaluate_matchup,
    resolve_vecnormalize_path,
)

SIM_ROOT = Path(__file__).resolve().parent.parent


def _load_candidate(spec: tuple[str, str, str, dict[str, Any]]) -> tuple[str, PolicyAdapter, str, dict[str, Any]] | None:
    name, kind, path_rel, akw = spec
    if kind == "classical":
        probe = FoosballEnv(away_policy="zero")
        pol = ClassicalFoosballPolicy(team="home", difficulty=path_rel, obs_spin_encoding="sincos")
        pol.configure_from_model(probe.model)
        probe.close()
        return name, CallablePolicyAdapter(pol), "vel", akw
    p = SIM_ROOT / path_rel
    if not p.exists():
        return None
    if kind == "npz":
        return name, NumpyMLPPolicyAdapter(p), akw.get("_mode", "vel"), {k: v for k, v in akw.items() if k != "_mode"}
    if kind == "sb3":
        vec = resolve_vecnormalize_path(p)
        return name, SB3PolicyAdapter(p, vecnormalize_path=vec, deterministic=True), akw.get("_mode", "vel"), {k: v for k, v in akw.items() if k != "_mode"}
    raise ValueError(f"Unknown kind {kind!r}")


def run_tournament(n_episodes: int = 20, out_prefix: Path = SIM_ROOT / "runs" / "round_robin_v1") -> dict[str, Any]:
    probe = FoosballEnv(away_policy="zero")
    opps: dict[str, PolicyAdapter] = {"scripted": CallablePolicyAdapter(ScriptedAwayPolicy(seed=0))}
    for d in ("easy", "medium", "hard"):
        c = ClassicalFoosballPolicy(team="away", difficulty=d, obs_spin_encoding="sincos")
        c.configure_from_model(probe.model)
        opps[f"classical_{d}"] = CallablePolicyAdapter(c)
    probe.close()

    candidate_specs: list[tuple[str, str, str, dict[str, Any]]] = [
        ("Track0_Classical_Hard", "classical", "hard", {}),
        ("TrackA_pos_curr", "npz", "runs/gpu0_suite/mjx_03_full_pos_curriculum/best_policy.npz", {"_mode": "pos_pd"}),
        ("TrackA_pos_selfplay", "npz", "runs/gpu0_suite/mjx_04_full_pos_selfplay/best_policy.npz", {"_mode": "pos_pd"}),
        ("TrackB_vel_curr", "npz", "runs/gpu1_suite/mjx_03_full_vel_curriculum/best_policy.npz", {"_mode": "vel"}),
        ("TrackB_vel_selfplay", "npz", "runs/gpu1_suite/mjx_04_full_vel_selfplay/best_policy.npz", {"_mode": "vel"}),
        ("TrackC_hybrid_curr", "npz", "runs/gpu1_suite/mjx_01_full_hybrid_curriculum/best_policy.npz", {"_mode": "hybrid"}),
        ("TrackC_hybrid_selfplay", "npz", "runs/gpu1_suite/mjx_02_full_hybrid_selfplay/best_policy.npz", {"_mode": "hybrid"}),
        ("TrackD_macro_cpu", "sb3", "runs/cpu_v2_suite/05_full_table_macro/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R2_BC_vel", "npz", "runs/round2_bc/bc_classical_hard_vel.npz", {"_mode": "vel"}),
        ("R2_BC_PPO_hard", "npz", "runs/round2_gpu0/r2_vel_bc_ppo_vs_hard/best_policy.npz", {"_mode": "vel"}),
        ("R2_BC_PPO_selfplay_dr", "npz", "runs/round2_gpu0/r2_vel_bc_ppo_selfplay_dr/best_policy.npz", {"_mode": "vel"}),
        ("R2_BC_selfplay_direct", "npz", "runs/round2_gpu1/r2_vel_bc_selfplay_direct/best_policy.npz", {"_mode": "vel"}),
        ("R2_Hybrid_v2", "npz", "runs/round2_gpu1/r2_hybrid_pure_rl_v2/best_policy.npz", {"_mode": "hybrid"}),
        ("R2_Macro_med", "sb3", "runs/round2_cpu_macro/r2_macro_vs_med/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R2_Macro_hard", "sb3", "runs/round2_cpu_macro/r2_macro_vs_hard/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R2_Macro_hard_dr", "sb3", "runs/round2_cpu_macro/r2_macro_hard_dr/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R3_BC_v21_vel", "npz", "runs/round3_bc/bc_classical_hard_v21.npz", {"_mode": "vel"}),
        ("R3_GPU0_bc_ppo", "npz", "runs/round3_gpu0/r3_vel_bc_ppo_vs_hard/best_policy.npz", {"_mode": "vel"}),
        ("R3_GPU0_sp_dr", "npz", "runs/round3_gpu0/r3_vel_bc_selfplay_dr/best_policy.npz", {"_mode": "vel"}),
        ("R3_GPU1_sp_direct", "npz", "runs/round3_gpu1/r3_vel_bc_selfplay_direct/best_policy.npz", {"_mode": "vel"}),
        ("R3_GPU1_sp_dr2", "npz", "runs/round3_gpu1/r3_vel_bc_selfplay_dr2/best_policy.npz", {"_mode": "vel"}),
        ("R3_Macro_med", "sb3", "runs/round3_cpu_macro/r3_macro_vs_med/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R3_Macro_hard", "sb3", "runs/round3_cpu_macro/r3_macro_vs_hard/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R3_Macro_hard_dr", "sb3", "runs/round3_cpu_macro/r3_macro_hard_dr/best_model.zip", {"_mode": "macro", "decision_skip": 10}),
        ("R4_GPU0_vel_peak", "npz", "runs/round4_gpu0/r4_vel_sp_peak/best_policy.npz", {"_mode": "vel"}),
        ("R4_GPU1_vel_dr", "npz", "runs/round4_gpu1/r4_vel_sp_gentle_dr/best_policy.npz", {"_mode": "vel"}),
        ("R5_GPU0_vel_low_oob", "npz", "runs/round5_gpu0/r5_vel_polish_low_oob/best_policy.npz", {"_mode": "vel"}),
        ("R5_GPU1_vel_dr_robust", "npz", "runs/round5_gpu1/r5_vel_dr_robust/best_policy.npz", {"_mode": "vel"}),
        ("R6_GPU0_optA_2rod_calm", "npz", "runs/round6_gpu0/r6_vel_optA_2rod_calm/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2}),
        ("R6_GPU1_optA_2rod_light", "npz", "runs/round6_gpu1/r6_vel_optA_2rod_light/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2}),
        ("R4_Macro_20hz", "sb3", "runs/round4_cpu_macro/r4_macro_20hz_mixed/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skills": ["defend", "block_lane", "clear", "pass_to", "shoot", "shoot_soft", "catch", "lift"]}),
        ("R4_Macro_20hz_dr", "sb3", "runs/round4_cpu_macro/r4_macro_20hz_mixed_dr/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skills": ["defend", "block_lane", "clear", "pass_to", "shoot", "shoot_soft", "catch", "lift"]}),
        ("R5_Macro_20hz", "sb3", "runs/round5_cpu_macro/r5_macro_20hz_mixed/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skills": ["defend", "block_lane", "clear", "clear_soft", "pass_to", "shoot", "shoot_soft", "catch", "lift"]}),
        ("R5_Macro_20hz_dr", "sb3", "runs/round5_cpu_macro/r5_macro_20hz_mixed_dr/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skills": ["defend", "block_lane", "clear", "clear_soft", "pass_to", "shoot", "shoot_soft", "catch", "lift"]}),
        ("R6_Macro_20hz", "sb3", "runs/round6_cpu_macro/r6_macro_20hz_sharp/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skill_power": 0.66, "skills": ["defend", "block_lane", "clear_soft", "pass_to", "shoot", "lift"]}),
        ("R6_Macro_20hz_dr", "sb3", "runs/round6_cpu_macro/r6_macro_20hz_sharp_dr/best_model.zip", {"_mode": "macro", "decision_skip": 5, "skill_power": 0.66, "skills": ["defend", "block_lane", "clear_soft", "pass_to", "shoot", "lift"]}),
        ("Seed_R6_2rod_WarmStart", "npz", "runs/seeds/r6_vel_optA_2rod_v2_calm_best.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_dribble", "npz", "runs/skills/pi_dribble/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_bank", "npz", "runs/skills/pi_bank/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_pass", "npz", "runs/skills/pi_pass/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_game_baseline", "npz", "runs/skills/pi_game_baseline/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_game_skilled_phase4a", "npz", "runs/skills/pi_game_skilled_phase4a/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
        ("pi_game_skilled_phase4b_koth", "npz", "runs/skills/pi_game_skilled_phase4b_koth/best_policy.npz", {"_mode": "vel", "_max_active_rods": 2, "_latency_steps": 2}),
    ]

    full_results: list[dict[str, Any]] = []
    for spec in candidate_specs:
        loaded = _load_candidate(spec)
        if loaded is None:
            continue
        name, adp, mode, akw = loaded
        max_active_rods = int(akw.pop("_max_active_rods", 2))
        latency_steps = int(akw.pop("_latency_steps", 2))
        entry: dict[str, Any] = {"name": name, "mode": mode, "matchups": {}}
        for oname, oadp in opps.items():
            res = evaluate_matchup(
                adp,
                oadp,
                lambda m=mode, kw=akw, mar=max_active_rods, lat=latency_steps: wrap_action_mode(
                    FoosballEnv(
                        task="B",
                        task_mode="game_skilled",
                        obs_mode="full",
                        reset_mode="random",
                        away_policy="zero",
                        max_episode_steps=4000,
                        dead_ball_reserve_steps=150,
                        dead_ball_unreachable_steps=50,
                        dead_ball_reachable_steps=200,
                        oob_fault_loss=True,
                        max_active_rods=mar,
                        latency_steps=lat,
                    ),
                    mode=m,
                    **kw,
                ),
                n_episodes=n_episodes,
                base_seed=1000,
            )
            entry["matchups"][oname] = res
        full_results.append(entry)
        print(f"Evaluated {name}", flush=True)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps({"n_episodes": n_episodes, "full_table": full_results}, indent=2), encoding="utf-8")

    lines = [
        f"# FoosBot Tournament Benchmark ({n_episodes} episodes per matchup)",
        "",
        "| Policy | Mode | vs Scripted | vs Classical Easy | vs Classical Med | vs Classical Hard |",
        "|---|---|---|---|---|---|",
    ]
    for e in full_results:
        cols = [f"`{e['name']}`", f"`{e['mode']}`"]
        for k in ("scripted", "classical_easy", "classical_medium", "classical_hard"):
            m = e["matchups"][k]
            w = m.get("home_wins", m["home_goals"])
            l = m.get("away_wins", m["away_goals"])
            cols.append(f"{w}-{l} ({m['draws']}D, oobH={m.get('oob_home_faults',0)}, oobA={m.get('oob_away_faults',0)}, {m['home_win_rate']:.0%})")
        lines.append("| " + " | ".join(cols) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"full_table": full_results}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate all trained policies head-to-head on CPU MuJoCo")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--output-prefix", type=str, default="runs/round_robin")
    args = p.parse_args()
    out = Path(args.output_prefix)
    if not out.is_absolute():
        out = SIM_ROOT / out
    run_tournament(n_episodes=args.episodes, out_prefix=out)


if __name__ == "__main__":
    main()
