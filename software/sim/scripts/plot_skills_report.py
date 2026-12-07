#!/usr/bin/env python3
"""Generate PNG training, KotH escalation, and A/B comparison plots (CPU-only)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIM_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = SIM_ROOT / "runs" / "skills"


def _read_rollout_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "ep_return" in rec and "step" in rec:
                rows.append(rec)
        except Exception:  # noqa: BLE001
            continue
    return rows


def _ema(vals: list[float], alpha: float = 0.18) -> np.ndarray:
    if not vals:
        return np.array([], dtype=np.float64)
    out = np.empty(len(vals), dtype=np.float64)
    acc = float(vals[0])
    for i, v in enumerate(vals):
        acc = alpha * float(v) + (1.0 - alpha) * acc
        out[i] = acc
    return out


def plot_skill_drills(skills_dir: Path, out_dir: Path) -> Path | None:
    drib = _read_rollout_jsonl(skills_dir / "pi_dribble" / "metrics.jsonl")
    bank = _read_rollout_jsonl(skills_dir / "pi_bank" / "metrics.jsonl")
    pas = _read_rollout_jsonl(skills_dir / "pi_pass" / "metrics.jsonl")
    if not (drib or bank or pas):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    fig.suptitle("FoosBot Constrained Hardware (3.0 kg, ±81 N / ±3.32 N·m, 2-Rod, 10–30 ms Latency): Skill Drills", fontsize=12, fontweight="bold")

    # 1. pi_dribble
    ax = axes[0]
    if drib:
        xs = np.array([r["step"] / 1e6 for r in drib])
        ax.plot(xs, _ema([r.get("home_goal_rate", 0.0) * 100 for r in drib]), label="Goal Finish %", lw=2.2, color="#1b9e77")
        ax.plot(xs, _ema([r.get("dribble_adj_rate", 0.0) * 100 for r in drib]), label="Adj Dribble (1↔2 / 2↔3) %", lw=1.9, color="#2b5c8f")
        ax.plot(xs, _ema([r.get("dribble_skip_rate", 0.0) * 100 for r in drib]), label="Skip Dribble (1↔3) %", lw=1.9, color="#d95f02")
        ax.plot(xs, _ema([r.get("oob_home_fault_rate", 0.0) * 100 for r in drib]), label="Self-OOB %", lw=1.4, ls="--", color="#c0392b")
        ax.legend(fontsize=8, loc="best")
    ax.set_title("pi_dribble (3-Bar & 5-Bar Dribble + Finish)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Episode Rate (%)")
    ax.grid(alpha=0.25)

    # 2. pi_bank
    ax = axes[1]
    if bank:
        xs = np.array([r["step"] / 1e6 for r in bank])
        ax.plot(xs, _ema([r.get("goal_bank_rate", 0.0) * 100 for r in bank]), label="Bank Goal (≥1 Wall) %", lw=2.2, color="#1b9e77")
        ax.plot(xs, _ema([r.get("goal_multi_bank_rate", 0.0) * 100 for r in bank]), label="Multi-Wall Goal (≥2) %", lw=1.9, color="#7570b3")
        ax.plot(xs, _ema([r.get("sidewall_bounce_rate", 0.0) * 100 for r in bank]), label="Sidewall Bounce %", lw=1.7, color="#2b5c8f")
        ax.plot(xs, _ema([r.get("oob_home_fault_rate", 0.0) * 100 for r in bank]), label="Self-OOB %", lw=1.4, ls="--", color="#c0392b")
        ax.legend(fontsize=8, loc="best")
    ax.set_title("pi_bank (Multi-Wall Bank Shots)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.grid(alpha=0.25)

    # 3. pi_pass
    ax = axes[2]
    if pas:
        xs = np.array([r["step"] / 1e6 for r in pas])
        ax.plot(xs, _ema([r.get("pass_5_to_3_rate", 0.0) * 100 for r in pas]), label="Clean 5→3 Pass %", lw=2.0, color="#2b5c8f")
        ax.plot(xs, _ema([r.get("pass_5_to_3_catch_rate", 0.0) * 100 for r in pas]), label="Cushioned Catch (<0.35 m/s) %", lw=2.2, color="#d95f02")
        ax.plot(xs, _ema([r.get("home_goal_rate", 0.0) * 100 for r in pas]), label="Goal Finish %", lw=2.0, color="#1b9e77")
        ax.plot(xs, _ema([r.get("oob_home_fault_rate", 0.0) * 100 for r in pas]), label="Self-OOB %", lw=1.4, ls="--", color="#c0392b")
        ax.legend(fontsize=8, loc="best")
    ax.set_title("pi_pass (5-Bar → 3-Bar Pass & Catch)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_p = out_dir / "skill_drills_curves.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_koth_escalation(skills_dir: Path, out_dir: Path) -> Path | None:
    klog = skills_dir / "pi_game_skilled_phase4b_koth" / "koth_log.jsonl"
    p4a = _read_rollout_jsonl(skills_dir / "pi_game_skilled_phase4a" / "metrics.jsonl")
    p4b = _read_rollout_jsonl(skills_dir / "pi_game_skilled_phase4b_koth" / "metrics.jsonl")
    if not klog.exists() and not p4a and not p4b:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    fig.suptitle("Two-Phase pi_game_skilled: Phase 4A PFSP Foundation → Phase 4B Anchored King-of-the-Hill", fontsize=12, fontweight="bold")

    ax = axes[0]
    if p4a:
        xs_a = np.array([r["step"] / 1e6 for r in p4a])
        ax.plot(xs_a, _ema([r.get("home_goal_rate", 0.0) * 100 for r in p4a]), color="#2b5c8f", lw=2.0, label="Phase 4A Goal Rate %")
        ax.plot(xs_a, _ema([r.get("skill_assisted_goal_rate", 0.0) * 100 for r in p4a]), color="#d95f02", lw=1.8, label="Phase 4A Skill-Assisted Goal %")
    if p4b:
        offset = 120.0
        xs_b = offset + np.array([r["step"] / 1e6 for r in p4b])
        ax.axvline(120.0, color="#444444", ls="--", lw=1.2, label="Phase 4A→4B Handoff")
        ax.plot(xs_b, _ema([r.get("home_goal_rate", 0.0) * 100 for r in p4b]), color="#1b9e77", lw=2.1, label="Phase 4B (KotH) Goal Rate %")
        ax.plot(xs_b, _ema([r.get("skill_assisted_goal_rate", 0.0) * 100 for r in p4b]), color="#e7298a", lw=1.8, label="Phase 4B Skill-Assisted Goal %")
    ax.set_title("200M Gameplay Curriculum Progression")
    ax.set_xlabel("Cumulative Gameplay Steps (Millions)")
    ax.set_ylabel("Episode Rate (%)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    if klog.exists():
        events = [json.loads(ln) for ln in klog.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if events:
            steps_m = [120.0 + float(e.get("result_step", e.get("eval_launch_step", 0))) / 1e6 for e in events]
            wrs = [float(e.get("challenger_win_rate", 0.0)) * 100 for e in events]
            oobs = [float(e.get("challenger_oob_rate", 0.0)) * 100 for e in events]
            promos = [bool(e.get("promoted", False)) for e in events]
            ax2.plot(steps_m, wrs, marker="o", lw=2.2, color="#1b9e77", label="Challenger B vs Champion A Win %")
            ax2.plot(steps_m, oobs, marker="s", lw=1.6, color="#c0392b", ls="--", label="Challenger Self-OOB %")
            ax2.axhline(55.0, color="#2b5c8f", ls=":", lw=1.5, label="55% Promotion Threshold")
            ax2.axhline(5.0, color="#c0392b", ls=":", lw=1.2, label="5% Max Self-OOB Cap")
            for sx, wy, pr in zip(steps_m, wrs, promos):
                if pr:
                    ax2.scatter([sx], [wy], s=130, facecolors="none", edgecolors="#d95f02", linewidths=2.4, zorder=5)
                    ax2.annotate("PROMOTED", (sx, wy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold", color="#d95f02")
            ax2.legend(fontsize=8, loc="best")
    ax2.set_title("Phase 4B KotH Escalation (500-Ep H2H Every 5M Steps)")
    ax2.set_xlabel("Cumulative Gameplay Steps (Millions)")
    ax2.set_ylabel("Rate (%)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_p = out_dir / "koth_escalation_curve.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_ab_comparison(skills_dir: Path, out_dir: Path) -> Path | None:
    suite_json = skills_dir / "eval" / "skills_suite_summary.json"
    if not suite_json.exists():
        return None
    data = json.loads(suite_json.read_text(encoding="utf-8"))
    fg = data.get("full_game", {})
    if not fg:
        return None

    models = [m for m in ("pi_game_baseline", "pi_game_skilled_phase4a", "pi_game_skilled_phase4b_koth") if m in fg]
    if not models:
        return None

    labels_map = {
        "pi_game_baseline": "pi_game_baseline\n(200M Pure Game)",
        "pi_game_skilled_phase4a": "pi_game_skilled\n(Phase 4A PFSP)",
        "pi_game_skilled_phase4b_koth": "pi_game_skilled\n(Phase 4B KotH)",
    }
    colors = ["#5c6b73", "#2b5c8f", "#1b9e77"][: len(models)]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.suptitle("A/B Control Comparison Under Full 3.0 kg + Latency + 2-Rod Limits (CPU Ground Truth)", fontsize=12, fontweight="bold")

    x = np.arange(len(models))
    xlabels = [labels_map.get(m, m) for m in models]

    # Panel 1: Win rate vs Zero-OOB Classical Hard & Med
    w_hard = [fg[m]["classical_hard"]["home_win_rate"] * 100 for m in models]
    w_med = [fg[m]["classical_medium"]["home_win_rate"] * 100 for m in models]
    width = 0.35
    axes[0].bar(x - width / 2, w_hard, width, label="vs Zero-OOB Hard", color="#1b9e77")
    axes[0].bar(x + width / 2, w_med, width, label="vs Classical Med", color="#2b5c8f")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=8.5)
    axes[0].set_ylabel("Win Rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Win Rate vs Classical Tiers")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Goals/game, Self-OOB/game, Skill-Assisted Goal Share (%)
    g_per_ep = [fg[m]["classical_hard"]["home_goals"] / max(1, fg[m]["classical_hard"]["n_episodes"]) * 100 for m in models]
    oob_rate = [fg[m]["classical_hard"]["oob_home_faults"] / max(1, fg[m]["classical_hard"]["n_episodes"]) * 100 for m in models]
    skill_share = [fg[m]["classical_hard"].get("skill_share_of_goals", 0.0) * 100 for m in models]
    w3 = 0.25
    axes[1].bar(x - w3, g_per_ep, w3, label="Goal Rate (%)", color="#2b5c8f")
    axes[1].bar(x, skill_share, w3, label="Skill-Assisted Share of Goals (%)", color="#d95f02")
    axes[1].bar(x + w3, oob_rate, w3, label="Self-OOB Fault Rate (%)", color="#c0392b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=8.5)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Scoring Quality & Safety (vs Hard)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Possession Duration (s) + H2H Win Rate annotation
    poss = [fg[m]["classical_hard"].get("mean_possession_s", 0.0) for m in models]
    axes[2].bar(x, poss, 0.45, color=colors)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(xlabels, fontsize=8.5)
    axes[2].set_ylabel("Mean Home Possession (s / game)")
    axes[2].set_title("Ball Control & Possession Duration")
    axes[2].grid(axis="y", alpha=0.25)
    h2h = data.get("head_to_head", {}).get("phase4b_vs_baseline")
    if h2h:
        axes[2].text(
            0.5,
            0.92,
            f"Direct H2H (4B vs Baseline): {h2h['challenger_win_rate']:.1%} WR "
            f"({h2h['challenger_wins']}-{h2h['champion_wins']}-{h2h['draws']})",
            transform=axes[2].transAxes,
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f4f6f8", "edgecolor": "#1b9e77"},
        )

    fig.tight_layout()
    out_p = out_dir / "ab_skilled_vs_baseline.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def generate_all_plots(skills_dir: Path = SKILLS_DIR) -> list[Path]:
    out_dir = skills_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fn in (plot_skill_drills, plot_koth_escalation, plot_ab_comparison):
        p = fn(skills_dir, out_dir)
        if p is not None:
            written.append(p)
            print(f"[PLOTS] Wrote {p}", flush=True)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Generate PNG plots for FoosBot constrained skills")
    p.add_argument("--skills-dir", type=Path, default=SKILLS_DIR)
    args = p.parse_args()
    generate_all_plots(args.skills_dir)


if __name__ == "__main__":
    main()
