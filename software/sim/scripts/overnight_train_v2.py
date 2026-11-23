#!/usr/bin/env python3
"""Resumable multi-stage overnight CPU RL training and evaluation runner."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import CallablePolicyAdapter, SB3PolicyAdapter, evaluate_matchup, resolve_vecnormalize_path
from sim.training.trainer import env_kwargs_from_config_v2

SIM_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class OvernightStage:
    """One sequential training + evaluation stage."""

    name: str
    config_rel: str
    timesteps: int
    full_table_matchup: bool = False


DEFAULT_STAGES: tuple[OvernightStage, ...] = (
    OvernightStage("01_single_rod_gk", "configs/cpu_single_rod_gk.yaml", 500_000, full_table_matchup=False),
    OvernightStage("02_single_rod_fwd", "configs/cpu_single_rod_fwd.yaml", 500_000, full_table_matchup=False),
    OvernightStage("03_full_table_vel", "configs/cpu_full_table_vel.yaml", 1_500_000, full_table_matchup=True),
    OvernightStage("04_full_table_pos", "configs/cpu_full_table_pos.yaml", 1_500_000, full_table_matchup=True),
    OvernightStage("05_full_table_macro", "configs/cpu_full_table_macro.yaml", 300_000, full_table_matchup=True),
)


def _log(msg: str, schedule_log: Path | None = None) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if schedule_log is not None:
        schedule_log.parent.mkdir(parents=True, exist_ok=True)
        with schedule_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _select_model(stage_dir: Path) -> Path | None:
    for name in ("best_model.zip", "latest_model.zip"):
        cand = stage_dir / name
        if cand.exists():
            return cand
    return None


def _is_stage_done(stage_dir: Path, target_steps: int) -> bool:
    done_flag = stage_dir / "done.flag"
    state_path = stage_dir / "train_state.json"
    if not done_flag.exists() or not state_path.exists():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        return int(state.get("completed_timesteps", 0)) >= target_steps
    except Exception:
        return False


def _stream_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path | None = None,
    timeout_s: float | None = None,
) -> int:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONPATH", str(cwd))

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    start = time.monotonic()
    log_file = log_path.open("a", encoding="utf-8") if log_path is not None else None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_file is not None:
                log_file.write(line)
                log_file.flush()
            if timeout_s is not None and (time.monotonic() - start) > timeout_s:
                proc.terminate()
                raise subprocess.TimeoutExpired(cmd, timeout_s)
        return proc.wait(timeout=30)
    finally:
        if log_file is not None:
            log_file.close()


def _run_tool_checked(cmd: list[str], *, cwd: Path, label: str, schedule_log: Path, timeout_s: int = 300) -> bool:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(cwd))
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        if res.returncode != 0:
            _log(f"WARN {label} exited {res.returncode}: {res.stderr.strip()[:400]}", schedule_log)
            return False
        return True
    except Exception as exc:
        _log(f"WARN {label} failed: {exc}", schedule_log)
        return False


def _run_full_table_matchups(model_path: Path, config_path: Path, n_episodes: int = 10) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    env_kwargs = env_kwargs_from_config_v2(config)
    env_kwargs["away_policy"] = "zero"
    action_mode = str(config.get("action_mode", "vel")).strip().lower()
    action_kwargs = dict(config.get("action_kwargs") or {})
    vecnorm = resolve_vecnormalize_path(model_path)

    home_adapter = SB3PolicyAdapter(model_path, vecnormalize_path=vecnorm, deterministic=True, algo=config.get("algo"))

    def _make_env() -> Any:
        base = FoosballEnv(
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            **env_kwargs,
        )
        return wrap_action_mode(base, mode=action_mode, **action_kwargs)

    spin_enc = str(env_kwargs.get("obs_spin_encoding", "sincos"))
    probe_env = FoosballEnv(**env_kwargs)
    classical_easy = ClassicalFoosballPolicy(
        team="away",
        difficulty="easy",
        v_slide_max=probe_env.v_slide_max,
        w_spin_max=probe_env.w_spin_max,
        obs_spin_encoding=spin_enc,
    )
    classical_easy.configure_from_model(probe_env.model)
    probe_env.close()

    vs_scripted = evaluate_matchup(
        home_adapter,
        CallablePolicyAdapter(ScriptedAwayPolicy(seed=0)),
        _make_env,
        n_episodes=n_episodes,
        base_seed=200,
    )
    vs_classical_easy = evaluate_matchup(
        home_adapter,
        CallablePolicyAdapter(classical_easy),
        _make_env,
        n_episodes=n_episodes,
        base_seed=300,
    )
    return {
        "vs_scripted": vs_scripted,
        "vs_classical_easy": vs_classical_easy,
    }


def _write_summary(output_dir: Path, records: list[dict[str, Any]]) -> None:
    json_tmp = output_dir / "summary.json.tmp"
    json_path = output_dir / "summary.json"
    json_tmp.write_text(json.dumps({"stages": records}, indent=2), encoding="utf-8")
    os.replace(json_tmp, json_path)

    lines = [
        "# Overnight v2 Training Summary",
        "",
        "| Stage | Status | Steps | Duration (min) | Diagnose Reward | Goals/Ep | OOB Rate | vs Scripted | vs Classical Easy |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        diag = r.get("diagnose") or {}
        m_scr = (r.get("matchups") or {}).get("vs_scripted")
        m_cls = (r.get("matchups") or {}).get("vs_classical_easy")
        scr_str = f"{m_scr['home_goals']}-{m_scr['away_goals']} ({m_scr['home_win_rate']:.0%})" if m_scr else "-"
        cls_str = f"{m_cls['home_goals']}-{m_cls['away_goals']} ({m_cls['home_win_rate']:.0%})" if m_cls else "-"
        rew_str = f"{diag['reward_mean']:+.3f}" if "reward_mean" in diag else "-"
        g_str = f"{diag['goals_per_ep']:.2f}" if "goals_per_ep" in diag else "-"
        oob_str = f"{diag['oob_rate']:.1%}" if "oob_rate" in diag else "-"
        dur_str = f"{r.get('duration_s', 0.0) / 60.0:.1f}"
        lines.append(
            f"| `{r['stage']}` | {r['status']} | {r.get('completed_timesteps', 0):,} / {r['target_timesteps']:,} "
            f"| {dur_str} | {rew_str} | {g_str} | {oob_str} | {scr_str} | {cls_str} |"
        )
    md_tmp = output_dir / "summary.md.tmp"
    md_path = output_dir / "summary.md"
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(md_tmp, md_path)


def parse_stages(stages_arg: str) -> list[OvernightStage]:
    if stages_arg.strip().lower() == "all":
        return list(DEFAULT_STAGES)
    by_name = {s.name: s for s in DEFAULT_STAGES}
    chosen: list[OvernightStage] = []
    for raw in stages_arg.split(","):
        key = raw.strip()
        if not key:
            continue
        if key not in by_name:
            raise ValueError(f"Unknown stage {key!r}; valid stages: {list(by_name)}")
        chosen.append(by_name[key])
    if not chosen:
        raise ValueError("No stages selected.")
    return chosen


def run_overnight(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = SIM_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule_log = output_dir / "schedule.log"
    stages = parse_stages(args.stages)

    _log(
        f"Overnight v2 plan: {[s.name for s in stages]} | n_envs={args.n_envs} | seed={args.seed} | resume={args.resume}",
        schedule_log,
    )
    if args.dry_run:
        for s in stages:
            _log(f"DRY-RUN stage={s.name} config={s.config_rel} timesteps={s.timesteps}", schedule_log)
        return []

    records: list[dict[str, Any]] = []
    for stage in stages:
        stage_dir = output_dir / stage.name
        stage_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = SIM_ROOT / stage.config_rel
        t0 = time.monotonic()

        if args.resume and _is_stage_done(stage_dir, stage.timesteps):
            _log(f"SKIP {stage.name} (already completed >= {stage.timesteps} steps)", schedule_log)
            status = "skipped_done"
        else:
            _log(f"START {stage.name} ({stage.config_rel}, target={stage.timesteps})", schedule_log)
            cmd = [
                sys.executable,
                "-u",
                str(SIM_ROOT / "scripts" / "train_v2.py"),
                "--config",
                str(cfg_path),
                "--output",
                str(stage_dir),
                "--timesteps",
                str(stage.timesteps),
                "--n-envs",
                str(args.n_envs),
                "--seed",
                str(args.seed),
            ]
            if args.resume and (stage_dir / "latest_model.zip").exists():
                cmd.append("--resume")
            rc = _stream_subprocess(cmd, cwd=SIM_ROOT, log_path=stage_dir / "train.log")
            status = "ok" if rc == 0 else f"failed_rc_{rc}"
            _log(f"END TRAIN {stage.name} status={status}", schedule_log)

        state_file = stage_dir / "train_state.json"
        completed = 0
        if state_file.exists():
            try:
                completed = int(json.loads(state_file.read_text(encoding="utf-8")).get("completed_timesteps", 0))
            except Exception:
                completed = 0

        model_path = _select_model(stage_dir)
        diag_summary: dict[str, Any] | None = None
        matchups: dict[str, Any] | None = None

        if model_path is not None:
            if (stage_dir / "train.log").exists() or (stage_dir / "evaluations.npz").exists():
                _run_tool_checked(
                    [sys.executable, str(SIM_ROOT / "scripts" / "plot_training.py"), "--run", str(stage_dir)],
                    cwd=SIM_ROOT,
                    label=f"plot_training:{stage.name}",
                    schedule_log=schedule_log,
                )
            if _run_tool_checked(
                [
                    sys.executable,
                    str(SIM_ROOT / "scripts" / "diagnose_policy.py"),
                    "--model",
                    str(model_path),
                    "--config",
                    str(cfg_path),
                    "--episodes",
                    "20",
                    "--output",
                    str(stage_dir),
                ],
                cwd=SIM_ROOT,
                label=f"diagnose_policy:{stage.name}",
                schedule_log=schedule_log,
            ):
                diag_file = stage_dir / f"diagnose_{model_path.parent.name}.json"
                if diag_file.exists():
                    try:
                        diag_summary = json.loads(diag_file.read_text(encoding="utf-8")).get("summary")
                    except Exception:
                        pass

            _run_tool_checked(
                [
                    sys.executable,
                    str(SIM_ROOT / "scripts" / "play_policy.py"),
                    "--model",
                    str(model_path),
                    "--config",
                    str(cfg_path),
                    "--headless",
                    "--episodes",
                    "2",
                    "--save-video",
                    str(stage_dir / "rollout.mp4"),
                ],
                cwd=SIM_ROOT,
                label=f"play_policy:{stage.name}",
                schedule_log=schedule_log,
            )

            if stage.full_table_matchup:
                try:
                    matchups = _run_full_table_matchups(model_path, cfg_path, n_episodes=10)
                except Exception as exc:
                    _log(f"WARN matchups:{stage.name} failed: {exc}", schedule_log)

        if status == "ok" and completed >= stage.timesteps:
            (stage_dir / "done.flag").write_text(f"completed={completed}\n", encoding="utf-8")

        records.append(
            {
                "stage": stage.name,
                "config": stage.config_rel,
                "status": status,
                "target_timesteps": stage.timesteps,
                "completed_timesteps": completed,
                "duration_s": round(time.monotonic() - t0, 1),
                "model": str(model_path) if model_path else None,
                "diagnose": diag_summary,
                "matchups": matchups,
            }
        )
        _write_summary(output_dir, records)

    _log("Overnight v2 schedule complete.", schedule_log)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run staged overnight CPU RL training and evaluation.")
    parser.add_argument("--output", type=str, default="runs/overnight_v2", help="Root directory for run stages")
    parser.add_argument("--n-envs", type=int, default=6, help="Parallel SubprocVecEnv workers per stage")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stage names or 'all'",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Start fresh instead of resuming/skipping completed stages",
    )
    parser.set_defaults(resume=True)
    parser.add_argument("--dry-run", action="store_true", help="Print selected stages and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_overnight(args)


if __name__ == "__main__":
    main()
