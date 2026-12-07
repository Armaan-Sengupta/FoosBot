#!/usr/bin/env python3
"""CPU-only ground-truth evaluation suite for drills, full-game tiers, and A/B H2H."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# Strictly CPU execution so eval never contends with GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import (
    CallablePolicyAdapter,
    NumpyMLPPolicyAdapter,
    evaluate_matchup,
)
from scripts.analyze_hardware_and_skills import run_diagnostics_suite
from scripts.eval_koth_h2h import run_koth_h2h

SIM_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = SIM_ROOT / "runs" / "skills"


def eval_drill_policy(
    ckpt_path: Path,
    task_mode: str,
    *,
    n_episodes: int = 100,
    latency_steps: int = 2,
    base_seed: int = 3000,
) -> dict[str, Any]:
    adp = NumpyMLPPolicyAdapter(ckpt_path, clip_obs=10.0)
    probe = FoosballEnv(away_policy="zero")
    c_hard = ClassicalFoosballPolicy(team="away", difficulty="hard", obs_spin_encoding="sincos")
    c_hard.configure_from_model(probe.model)
    probe.close()

    horizon = 500 if task_mode == "drill_dribble" else 600
    res = evaluate_matchup(
        adp,
        CallablePolicyAdapter(c_hard),
        lambda: wrap_action_mode(
            FoosballEnv(
                task="B",
                task_mode=task_mode,
                obs_mode="full",
                reset_mode=task_mode,
                away_policy="zero",
                domain_rand=False,
                max_episode_steps=horizon,
                dead_ball_reserve_steps=0,
                oob_fault_loss=True,
                max_active_rods=2,
                latency_steps=latency_steps,
            ),
            mode=adp.action_mode,
        ),
        n_episodes=n_episodes,
        base_seed=base_seed,
    )
    return res


def eval_full_game_policy(
    ckpt_path: Path,
    *,
    n_episodes: int = 30,
    latency_steps: int = 2,
    base_seed: int = 1000,
) -> dict[str, Any]:
    adp = NumpyMLPPolicyAdapter(ckpt_path, clip_obs=10.0)
    probe = FoosballEnv(away_policy="zero")
    opps = {"scripted": CallablePolicyAdapter(ScriptedAwayPolicy(seed=0))}
    for diff in ("easy", "medium", "hard"):
        c = ClassicalFoosballPolicy(team="away", difficulty=diff, obs_spin_encoding="sincos")
        c.configure_from_model(probe.model)
        opps[f"classical_{diff}"] = CallablePolicyAdapter(c)
    probe.close()

    out: dict[str, Any] = {}
    for oname, oadp in opps.items():
        out[oname] = evaluate_matchup(
            adp,
            oadp,
            lambda: wrap_action_mode(
                FoosballEnv(
                    task="B",
                    task_mode="game_skilled",
                    obs_mode="full",
                    reset_mode="random",
                    away_policy="zero",
                    domain_rand=False,
                    max_episode_steps=4000,
                    dead_ball_reserve_steps=150,
                    dead_ball_unreachable_steps=50,
                    dead_ball_reachable_steps=200,
                    oob_fault_loss=True,
                    max_active_rods=2,
                    latency_steps=latency_steps,
                ),
                mode=adp.action_mode,
            ),
            n_episodes=n_episodes,
            base_seed=base_seed,
        )
    return out


def run_suite(
    skills_dir: Path = SKILLS_DIR,
    *,
    drill_episodes: int = 80,
    game_episodes: int = 30,
    h2h_episodes: int = 60,
    workers: int = 8,
    latency_steps: int = 2,
) -> dict[str, Any]:
    eval_dir = skills_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "hardware": {
            "translating_mass_kg": 3.0,
            "spin_inertia_kg_m2": 1.225e-3,
            "slide_force_cap_N": 81.0,
            "spin_torque_cap_Nm": 3.32,
            "rolling_friction_m": 0.001,
            "max_active_rods": 2,
            "eval_latency_steps": latency_steps,
        },
        "drills": {},
        "full_game": {},
        "head_to_head": {},
    }

    for run_name, tm in (
        ("pi_dribble", "drill_dribble"),
        ("pi_bank", "drill_bank"),
        ("pi_pass", "drill_pass"),
    ):
        ckpt = skills_dir / run_name / "best_policy.npz"
        if ckpt.exists():
            summary["drills"][run_name] = eval_drill_policy(
                ckpt, tm, n_episodes=drill_episodes, latency_steps=latency_steps
            )

    for run_name in (
        "pi_game_baseline",
        "pi_game_skilled_phase4a",
        "pi_game_skilled_phase4b_koth",
    ):
        ckpt = skills_dir / run_name / "best_policy.npz"
        if ckpt.exists():
            summary["full_game"][run_name] = eval_full_game_policy(
                ckpt, n_episodes=game_episodes, latency_steps=latency_steps
            )

    p4a = skills_dir / "pi_game_skilled_phase4a" / "best_policy.npz"
    p4b = skills_dir / "pi_game_skilled_phase4b_koth" / "best_policy.npz"
    base = skills_dir / "pi_game_baseline" / "best_policy.npz"

    if p4b.exists() and base.exists():
        summary["head_to_head"]["phase4b_vs_baseline"] = run_koth_h2h(
            p4b, base, n_episodes=h2h_episodes, workers=workers, latency_steps=latency_steps, max_episode_steps=4000, base_seed=20000
        )
    if p4a.exists() and base.exists():
        summary["head_to_head"]["phase4a_vs_baseline"] = run_koth_h2h(
            p4a, base, n_episodes=h2h_episodes, workers=workers, latency_steps=latency_steps, max_episode_steps=4000, base_seed=22000
        )
    if p4b.exists() and p4a.exists():
        summary["head_to_head"]["phase4b_vs_phase4a"] = run_koth_h2h(
            p4b, p4a, n_episodes=h2h_episodes, workers=workers, latency_steps=latency_steps, max_episode_steps=4000, base_seed=24000
        )

    json_path = eval_dir / "skills_suite_summary.json"
    md_path = eval_dir / "skills_suite_summary.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Constrained Hardware Skills & Two-Phase KotH Benchmark (CPU Ground Truth)",
        "",
        f"- **Hardware:** `3.0 kg` translating mass, `1.225e-3 kg·m²` spin inertia, `±81 N` slide / `±3.32 N·m` spin, `1.0 mm` rolling friction, `2-rod` simultaneous cap, `{latency_steps * 10} ms` latency",
        "",
        "## 1. Full-Game Tournament (`Scripted / Easy / Medium / Zero-OOB Hard`)",
        "",
        "| Policy | vs Scripted | vs Classical Easy | vs Classical Med | vs Zero-OOB Hard | Skill Goal Share (vs Hard) | Possession (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rname, tiers in summary["full_game"].items():
        cols = [f"`{rname}`"]
        for k in ("scripted", "classical_easy", "classical_medium", "classical_hard"):
            m = tiers[k]
            cols.append(f"{m['home_wins']}-{m['away_wins']}-{m['draws']} ({m['home_win_rate']:.0%}, oobH={m['oob_home_faults']})")
        mh = tiers["classical_hard"]
        cols.append(f"{mh['skill_share_of_goals']:.0%} ({mh['skill_assisted_goals']}/{mh['home_goals']})")
        cols.append(f"{mh['mean_possession_s']:.2f}s")
        md_lines.append("| " + " | ".join(cols) + " |")

    if summary["head_to_head"]:
        md_lines.extend([
            "",
            "## 2. Direct Neural Head-to-Head (Swapped Home/Away)",
            "",
            "| Matchup | Challenger W-L-D | Goals | Challenger Win Rate | Challenger OOB Rate |",
            "|---|---|---|---|---|",
        ])
        for hname, hres in summary["head_to_head"].items():
            md_lines.append(
                f"| `{hname}` | {hres['challenger_wins']}-{hres['champion_wins']}-{hres['draws']} "
                f"| {hres['challenger_goals']}-{hres['champion_goals']} "
                f"| {hres['challenger_win_rate']:.1%} | {hres['challenger_oob_rate']:.1%} |"
            )

    if summary["drills"]:
        md_lines.extend([
            "",
            "## 3. Per-Skill Drill Evaluations (vs. Active Zero-OOB Classical Hard)",
            "",
        ])
        for dname, dres in summary["drills"].items():
            goal_r = dres["home_goals"] / max(1, dres["n_episodes"])
            oob_r = dres["oob_home_faults"] / max(1, dres["n_episodes"])
            md_lines.append(
                f"- **`{dname}`** (`{dres['n_episodes']}` eps): finish_goal_rate=`{goal_r:.1%}`, oob_rate=`{oob_r:.1%}`, "
                f"adj_dribble=`{dres['dribble_adj_rate']:.1%}` (`1<->2`: `{dres['dribble_3bar_12_rate']:.1%}`, `2<->3`: `{dres['dribble_3bar_23_rate']:.1%}`), "
                f"skip_1<->3=`{dres['dribble_3bar_13_rate']:.1%}`, pass_5->3=`{dres['pass_5_to_3_rate']:.1%}`, "
                f"catch_<0.35m/s=`{dres['pass_5_to_3_catch_rate']:.1%}`, sidewall_bank=`{dres['sidewall_bounce_rate']:.1%}`"
            )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[EVAL_SUITE] Wrote {json_path} and {md_path}", flush=True)

    # Run 120-rollout FFT spectral, control-effort p99, and state/OOB-zone/skill diagnostics on CPU
    diag = run_diagnostics_suite(
        skills_dir,
        n_episodes=max(100, int(drill_episodes) + 40),
        workers=workers,
        latency_steps=latency_steps,
    )
    summary["hardware_and_skill_diagnostics"] = {
        "n_episodes_per_policy": diag.get("n_episodes_per_policy", 120),
        "report_path": str(eval_dir / "hardware_and_skill_diagnostics.md"),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run CPU ground-truth skills & A/B tournament evaluation")
    p.add_argument("--skills-dir", type=Path, default=SKILLS_DIR)
    p.add_argument("--drill-episodes", type=int, default=80)
    p.add_argument("--game-episodes", type=int, default=30)
    p.add_argument("--h2h-episodes", type=int, default=60)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--latency-steps", type=int, default=2)
    args = p.parse_args()
    run_suite(
        args.skills_dir,
        drill_episodes=args.drill_episodes,
        game_episodes=args.game_episodes,
        h2h_episodes=args.h2h_episodes,
        workers=args.workers,
        latency_steps=args.latency_steps,
    )


if __name__ == "__main__":
    main()
