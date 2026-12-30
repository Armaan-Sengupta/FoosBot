#!/usr/bin/env python3
"""Non-blocking CPU watcher: polls completed stages and runs CPU evals, plots & 720p MP4 renders."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Strictly CPU + EGL so background watcher never touches GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "egl")

SIM_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = SIM_ROOT / "runs" / "skills"
ALL_STAGES = (
    "pi_dribble",
    "pi_bank",
    "pi_pass",
    "pi_game_skilled_phase4a",
    "pi_game_baseline",
    "pi_game_skilled_phase4b_koth",
)
VIDEO_STAGES = frozenset({
    "pi_dribble",
    "pi_bank",
    "pi_pass",
    "pi_game_skilled_phase4b_koth",
})


def _run_cpu_cmd(args: list[str]) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["MUJOCO_GL"] = "egl"
    env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    print(f"[WATCHER] Running: {' '.join(args)}", flush=True)
    subprocess.run(args, cwd=str(SIM_ROOT), env=env, check=True)


def process_completed_stage(stage: str, skills_dir: Path) -> None:
    print(f"[WATCHER] Stage completed: {stage} -> running CPU tournament/skill evals & plots...", flush=True)
    _run_cpu_cmd([sys.executable, "scripts/eval_skills_suite.py", "--skills-dir", str(skills_dir)])
    if stage in ("pi_game_skilled_phase4a", "pi_game_baseline", "pi_game_skilled_phase4b_koth"):
        _run_cpu_cmd([
            sys.executable,
            "scripts/eval_tournament.py",
            "--episodes",
            "20",
            "--output-prefix",
            str(skills_dir / "eval" / "tournament_round_robin"),
        ])
    _run_cpu_cmd([sys.executable, "scripts/plot_skills_report.py", "--skills-dir", str(skills_dir)])
    if stage in VIDEO_STAGES:
        _run_cpu_cmd([
            sys.executable,
            "scripts/render_skill_highlights.py",
            "--skills-dir",
            str(skills_dir),
            "--stage",
            stage,
        ])


def watch_loop(skills_dir: Path = SKILLS_DIR, poll_seconds: int = 30, once: bool = False) -> None:
    skills_dir.mkdir(parents=True, exist_ok=True)
    state_file = skills_dir / "watcher_processed.json"
    processed: dict[str, float] = {}
    if state_file.exists():
        try:
            processed = {k: float(v) for k, v in json.loads(state_file.read_text()).items()}
        except Exception:  # noqa: BLE001
            processed = {}

    print(f"[WATCHER] Monitoring {skills_dir} on CPU (poll={poll_seconds}s)...", flush=True)
    while True:
        any_new = False
        for stage in ALL_STAGES:
            done_json = skills_dir / stage / "DONE.json"
            best_npz = skills_dir / stage / "best_policy.npz"
            if not (done_json.exists() and best_npz.exists()):
                continue
            mtime = done_json.stat().st_mtime
            if processed.get(stage, 0.0) >= mtime:
                continue
            try:
                process_completed_stage(stage, skills_dir)
                processed[stage] = mtime
                state_file.write_text(json.dumps(processed, indent=2), encoding="utf-8")
                any_new = True
            except Exception as exc:  # noqa: BLE001
                print(f"[WATCHER] Error processing {stage}: {exc}", flush=True)

        # Refresh live plots periodically even between stage completions
        if not any_new:
            try:
                _run_cpu_cmd([sys.executable, "scripts/plot_skills_report.py", "--skills-dir", str(skills_dir)])
            except Exception:  # noqa: BLE001
                pass

        if all((skills_dir / s / "DONE.json").exists() and s in processed for s in ALL_STAGES):
            sentinel = skills_dir / "ALL_DELIVERABLES_DONE.json"
            sentinel.write_text(
                json.dumps({"completed_stages": list(ALL_STAGES), "timestamp": time.time()}, indent=2),
                encoding="utf-8",
            )
            print(f"[WATCHER] All 6 stages evaluated, plotted, and rendered! Sentinel: {sentinel}", flush=True)
            break

        if once:
            break
        time.sleep(max(5, int(poll_seconds)))


def main() -> None:
    p = argparse.ArgumentParser(description="Background CPU watcher for FoosBot skill stages")
    p.add_argument("--skills-dir", type=Path, default=SKILLS_DIR)
    p.add_argument("--poll-seconds", type=int, default=30)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    watch_loop(args.skills_dir, poll_seconds=args.poll_seconds, once=args.once)


if __name__ == "__main__":
    main()
