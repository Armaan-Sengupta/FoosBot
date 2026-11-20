#!/usr/bin/env python3
"""Diagnose track / touch intent for a foosball policy.

Infers whether the rod is following the ball (not just getting lucky contacts)
via track-error reduction, slide-action correlation, and a frozen-rod baseline.

Examples:
  python scripts/diagnose_policy.py --model runs/one_rod_2m/model.zip --config configs/ppo_one_rod.yaml
  python scripts/diagnose_policy.py --random --config configs/ppo_one_rod.yaml --episodes 40
  python scripts/diagnose_policy.py --model runs/one_rod_2m/model.zip --dump-traj
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sim.envs.env import FoosballEnv
from sim.envs.scripted import RandomPolicy
<<<<<<< Updated upstream
from sim.training import env_kwargs_from_config, load_ppo
=======
from sim.training import env_kwargs_from_config, load_run
>>>>>>> Stashed changes


def _rollout(
    env: FoosballEnv,
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int,
    dump_traj: bool = False,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total = 0.0
    touches = 0
    goals = 0
    away_goals = 0
    track_r = 0.0
    touch_r = 0.0
    progress_r = 0.0
    steps = 0
    track_errors: list[float] = []
    signed_errs: list[float] = []
    slide_actions: list[float] = []
    traj: list[dict[str, float]] | None = [] if dump_traj else None
    initial_track = float(info.get("track_err0", info.get("track_error", float("nan"))))
    track_at_touch = float("nan")
    time_to_touch = float("nan")
    track_rod = env.control_rod or "fwd"

    while True:
        action = np.asarray(policy(obs), dtype=np.float32).reshape(-1)
        slide_cmd = float(action[0]) if action.size else 0.0
        signed_err = float(env._signed_track_error("home", track_rod))

        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        comps = info.get("reward_components") or {}
        track_r += float(comps.get("ball_track", 0.0))
        touch_r += float(comps.get("touch", 0.0))
        progress_r += float(comps.get("ball_progress", 0.0))
        if info.get("step_touched", False):
            touches += 1
            if not np.isfinite(time_to_touch):
                time_to_touch = float(steps)
                track_at_touch = float(info.get("track_error", float("nan")))
        if info.get("home_goal"):
            goals += 1
        if info.get("away_goal"):
            away_goals += 1
        te = info.get("track_error")
        if te is not None:
            track_errors.append(float(te))
        signed_errs.append(signed_err)
        slide_actions.append(slide_cmd)
        if traj is not None:
            rod = env._rod_state("home", track_rod)
            traj.append(
                {
                    "t": float(steps),
                    "ball_x": float(info.get("ball_x", np.nan)),
                    "ball_y": float(info.get("ball_y", np.nan)),
                    "ball_vx": float(info.get("ball_vx", np.nan)),
                    "ball_vy": float(info.get("ball_vy", np.nan)),
                    "rod_slide": float(rod[0]),
                    "rod_spin": float(rod[1]),
                    "action_slide": slide_cmd,
                    "action_spin": float(action[1]) if action.size > 1 else 0.0,
                    "signed_track_error": signed_err,
                    "track_error": float(info.get("track_error", np.nan)),
                    "step_touched": float(bool(info.get("step_touched"))),
                }
            )
        if terminated or truncated:
            break

    slide_corr = float("nan")
    if len(signed_errs) >= 5:
        a = np.asarray(signed_errs, dtype=np.float64)
        b = np.asarray(slide_actions, dtype=np.float64)
        if float(np.std(a)) > 1e-8 and float(np.std(b)) > 1e-8:
            slide_corr = float(np.corrcoef(a, b)[0, 1])

    mean_te = float(np.mean(track_errors)) if track_errors else float("nan")
    return {
        "seed": seed,
        "reward": total,
        "steps": steps,
        "touches": touches,
        "touched": float(touches > 0),
        "home_goals": goals,
        "away_goals": away_goals,
        **{k: info[k] for k in ("gate_shot", "received", "pass_attempted") if k in info},
        "track_reward": track_r,
        "touch_reward": touch_r,
        "progress_reward": progress_r,
        "initial_track_error": initial_track,
        "mean_track_error": mean_te,
        "track_error_at_touch": track_at_touch,
        "track_error_reduction": (
            float(initial_track - track_at_touch)
            if np.isfinite(initial_track) and np.isfinite(track_at_touch)
            else float("nan")
        ),
        "time_to_touch": time_to_touch,
        "slide_ball_corr": slide_corr,
        "timed_out": steps >= env.max_episode_steps and not goals and not away_goals,
        "trajectory": traj,
    }


def _frozen_slide_policy(_obs: np.ndarray) -> np.ndarray:
    """No lateral move; small constant spin so contact can still occur if ball hits a man."""
    return np.array([0.0, 0.3], dtype=np.float32)


def _make_policy(
    *,
    model_path: str | None,
    random: bool,
    env: FoosballEnv,
    seed: int,
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    if random:
        return (
            RandomPolicy(action_dim=int(np.prod(env.action_space.shape)), seed=seed),
            "random",
        )

    assert model_path is not None
    model = load_ppo(model_path)
    label = Path(model_path).parent.name
    vec_path = Path(model_path).with_name("vecnormalize.pkl")
    if not vec_path.exists():
        def _raw(obs: np.ndarray, _model=model) -> np.ndarray:
            action, _ = _model.predict(obs, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return _raw, label

    def _thunk() -> Monitor:
        # Fresh env only used to satisfy VecNormalize.load's vec_env requirement.
        return Monitor(
            FoosballEnv(
                task=env.task,
                constraint=env.constraint_tracker.config.constraint_id.value,
                away_policy=env.away_policy_name,
                away_park=env.away_park,
                control_rod=env.control_rod,
                obs_mode=env.obs_mode,
                reset_mode=env.reset_mode,
                require_slide=env.spawn.require_slide,
                slide_offset_range=env.spawn.slide_offset_range,
                ball_track=env.reward_computer.config.ball_track,
                touch=env.reward_computer.config.touch,
                touch_forward=env.reward_computer.config.touch_forward,
                oob_penalty=env.reward_computer.config.oob_penalty,
                ball_progress=env.reward_computer.config.ball_progress,
            )
        )

    vn = VecNormalize.load(str(vec_path), DummyVecEnv([_thunk]))
    vn.training = False
    vn.norm_reward = False

    def _normed(obs: np.ndarray, _vn: VecNormalize = vn, _model=model) -> np.ndarray:
        obs_n = _vn.normalize_obs(np.asarray(obs, dtype=np.float32).reshape(1, -1))
        action, _ = _model.predict(obs_n, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    return _normed, label


def _plot_diagnostics(rows: list[dict[str, Any]], output: Path, title: str) -> Path:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    fig.suptitle(title, fontsize=12)

    init_te = np.array([r["initial_track_error"] for r in rows], dtype=np.float64)
    touch_te = np.array([r["track_error_at_touch"] for r in rows], dtype=np.float64)
    reduction = np.array([r["track_error_reduction"] for r in rows], dtype=np.float64)
    corr = np.array([r["slide_ball_corr"] for r in rows], dtype=np.float64)
    touched = np.array([r["touched"] for r in rows], dtype=np.float64)
    t_touch = np.array([r["time_to_touch"] for r in rows], dtype=np.float64)

    ax = axes[0, 0]
    ax.hist(init_te[np.isfinite(init_te)], bins=12, color="C6", alpha=0.7, label="initial")
    finite_touch = touch_te[np.isfinite(touch_te)]
    if finite_touch.size:
        ax.hist(finite_touch, bins=12, color="C2", alpha=0.7, label="at touch")
    ax.set_title("Track error (m)")
    ax.set_xlabel("track_error")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    finite_red = reduction[np.isfinite(reduction)]
    if finite_red.size:
        ax.hist(finite_red, bins=12, color="C0", alpha=0.85)
        ax.axvline(finite_red.mean(), color="C3", ls="--", label=f"mean={finite_red.mean():.3f}")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "no touches", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Error closed before touch")
    ax.set_xlabel("track_err0 − track_err@touch")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    finite_corr = corr[np.isfinite(corr)]
    if finite_corr.size:
        ax.hist(finite_corr, bins=12, color="C1", alpha=0.85)
        ax.axvline(finite_corr.mean(), color="C3", ls="--", label=f"mean={finite_corr.mean():.2f}")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Slide vs signed track-error corr")
    ax.set_xlabel("corr (chase ⇒ +)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.bar(
        ["touch rate", "goals/ep", "timeout"],
        [touched.mean(), np.mean([r["home_goals"] for r in rows]), np.mean([r["timed_out"] for r in rows])],
        color=["C2", "C3", "C7"],
    )
    ax.set_ylim(0, 1.05)
    ax.set_title("Contact / score rates")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 1]
    finite_tt = t_touch[np.isfinite(t_touch)]
    if finite_tt.size:
        ax.hist(finite_tt, bins=12, color="C4", alpha=0.85)
    else:
        ax.text(0.5, 0.5, "no touches", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Time to first touch")
    ax.set_xlabel("steps")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.bar(
        ["track_r", "touch_r", "progress_r"],
        [
            np.mean([r["track_reward"] for r in rows]),
            np.mean([r["touch_reward"] for r in rows]),
            np.mean([r["progress_reward"] for r in rows]),
        ],
        color=["C0", "C1", "C2"],
    )
    ax.set_title("Shaped reward / ep")
    ax.grid(True, axis="y", alpha=0.3)

    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def _summarize(rows: list[dict[str, Any]], label: str, episodes: int) -> dict[str, Any]:
    def mean(key: str) -> float:
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        return float(np.mean(finite)) if finite.size else float("nan")

    return {
        "label": label,
        "episodes": episodes,
        "touch_rate": mean("touched"),
        "touches_per_ep": mean("touches"),
        "goals_per_ep": mean("home_goals"),
        "timeout_rate": mean("timed_out"),
        "initial_track_error": mean("initial_track_error"),
        "mean_track_error": mean("mean_track_error"),
        "track_error_at_touch": mean("track_error_at_touch"),
        "track_error_reduction": mean("track_error_reduction"),
        "time_to_touch": mean("time_to_touch"),
        "slide_ball_corr": mean("slide_ball_corr"),
        "track_reward_mean": mean("track_reward"),
        "touch_reward_mean": mean("touch_reward"),
        "reward_mean": mean("reward"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose foosball track/touch policy intent")
    parser.add_argument("--model", type=str, default=None, help="SB3 model.zip")
    parser.add_argument("--random", action="store_true", help="Evaluate random actions instead")
    parser.add_argument("--config", type=str, default="configs/ppo_one_rod.yaml")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--dump-traj", action="store_true", help="Save per-step ball/action traces")
    parser.add_argument("--output", type=str, default=None, help="Directory for PNG + JSON")
    args = parser.parse_args()

    if not args.model and not args.random:
        raise SystemExit("Provide --model path or --random")

<<<<<<< Updated upstream
    with open(args.config) as f:
        config = yaml.safe_load(f)
    env_kwargs = env_kwargs_from_config(config)
    env = FoosballEnv(
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        **env_kwargs,
    )

    policy, label = _make_policy(
        model_path=args.model, random=args.random, env=env, seed=args.seed
    )
    rows = [
        _rollout(env, policy, seed=args.seed + i, dump_traj=args.dump_traj)
        for i in range(args.episodes)
    ]
    summaries = {"policy": _summarize(rows, label, args.episodes)}

    frozen_rows = [
        _rollout(env, _frozen_slide_policy, seed=args.seed + i, dump_traj=False)
        for i in range(args.episodes)
    ]
    summaries["frozen_slide"] = _summarize(frozen_rows, "frozen_slide", args.episodes)
=======
    if args.random:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        env_kwargs = env_kwargs_from_config(config)
        env = FoosballEnv(
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            **env_kwargs,
        )

        policy: Callable[[np.ndarray], np.ndarray] = RandomPolicy(
            action_dim=int(np.prod(env.action_space.shape)), seed=args.seed
        )
        label = "random"
    else:
        env, policy = load_run(args.model, args.config)
        label = Path(args.model).parent.name
>>>>>>> Stashed changes

    env.close()

    out_dir = (
        Path(args.output)
        if args.output
        else (Path(args.model).parent if args.model else Path("runs/diagnose_random"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    png = _plot_diagnostics(
        rows, out_dir / f"diagnose_{label}.png", title=f"Track/touch diagnose — {label}"
    )

<<<<<<< Updated upstream
    payload: dict[str, Any] = {"summary": summaries, "episodes": rows}
    if not args.dump_traj:
        for ep in payload["episodes"]:
            ep.pop("trajectory", None)
=======
    summary = {
        "label": label,
        "episodes": args.episodes,
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
        "reward_std": float(np.std([r["reward"] for r in rows])),
        "length_mean": float(np.mean([r["steps"] for r in rows])),
        "touches_per_ep": float(np.mean([r["touches"] for r in rows])),
        "goals_per_ep": float(np.mean([r["home_goals"] for r in rows])),
        "timeout_rate": float(np.mean([r["timed_out"] for r in rows])),
        "touch_reward_mean": float(np.mean([r["touch_reward"] for r in rows])),
        "track_reward_mean": float(np.mean([r["track_reward"] for r in rows])),
        "progress_reward_mean": float(np.mean([r["progress_reward"] for r in rows])),
        "mean_track_error": float(np.nanmean([r["mean_track_error"] for r in rows])),
    }
    for key in ("gate_shot", "received", "pass_attempted"):
        if key in rows[0]:
            summary[key + "_rate"] = float(np.mean([row[key] for row in rows]))
>>>>>>> Stashed changes
    json_path = out_dir / f"diagnose_{label}.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(summaries, indent=2))
    print(f"Wrote {png.resolve()}")
    print(f"Wrote {json_path.resolve()}")
    print(
        "Intent read: if policy touch_rate >> frozen and "
        "track_error_reduction > 0 with slide_ball_corr > 0, the rod is chasing."
    )


if __name__ == "__main__":
    main()
