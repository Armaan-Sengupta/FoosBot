#!/usr/bin/env python3
"""Plot critical PPO training curves from a run directory and/or tee'd log.

Examples:
  python scripts/plot_training.py --run runs/one_rod_ece_3m
  python scripts/plot_training.py --log runs/one_rod_ece_3m_train.log --eval runs/one_rod_ece_3m/evaluations.npz
  python scripts/plot_training.py --run runs/seed0 --run runs/seed1 --run runs/seed2 --multi-seed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.eval.training_curves import (
    TrainSeries,
    discover_run_artifacts,
    load_evaluations_npz,
    parse_train_log,
    plot_multi_seed,
    plot_training_run,
    summarize_series,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PPO training diagnostics")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Training output dir (looks for train.log / evaluations.npz). Repeatable.",
    )
    parser.add_argument("--log", type=str, default=None, help="Explicit SB3 stdout log path")
    parser.add_argument("--eval", type=str, default=None, help="Explicit evaluations.npz path")
    parser.add_argument("--output", type=str, default=None, help="Output PNG path")
    parser.add_argument("--smooth", type=int, default=25, help="Moving-average window")
    parser.add_argument("--target-kl", type=float, default=0.02, help="Reference KL line")
    parser.add_argument(
        "--multi-seed",
        action="store_true",
        help="Also write mean±std plot across multiple --run logs for ep_rew_mean",
    )
    args = parser.parse_args()

    series_list: list[TrainSeries] = []
    evaluations = None

    if args.log:
        series_list.append(parse_train_log(args.log))
    if args.eval:
        evaluations = load_evaluations_npz(args.eval)

    for run in args.run:
        arts = discover_run_artifacts(run)
        if arts["log"] is None and arts["evaluations"] is None:
            raise SystemExit(f"No train log or evaluations.npz found for run {run}")
        if arts["log"] is not None:
            series_list.append(parse_train_log(arts["log"], name=Path(run).name))
        if evaluations is None and arts["evaluations"] is not None:
            evaluations = load_evaluations_npz(arts["evaluations"])

    if not series_list and evaluations is None:
        raise SystemExit("Provide --run and/or --log/--eval")

    if not series_list:
        series_list = [TrainSeries(name=Path(args.run[0] if args.run else "eval").name)]

    if args.output:
        out = Path(args.output)
    elif args.run:
        out = Path(args.run[0]) / "training_curves.png"
    elif args.log:
        out = Path(args.log).with_name(Path(args.log).stem + "_curves.png")
    else:
        out = Path("runs/training_curves.png")

    path = plot_training_run(
        series_list[0],
        evaluations=evaluations,
        output=out,
        smooth=args.smooth,
        target_kl=args.target_kl,
    )
    print(json.dumps(summarize_series(series_list[0]), indent=2))
    print(f"Wrote {path.resolve()}")

    if args.multi_seed:
        if len(series_list) < 2:
            raise SystemExit("--multi-seed needs at least two parsed runs with logs")
        multi_out = path.with_name("multi_seed_ep_rew_mean.png")
        multi_path = plot_multi_seed(
            series_list, key="ep_rew_mean", output=multi_out, smooth=args.smooth
        )
        print(f"Wrote {multi_path.resolve()}")


if __name__ == "__main__":
    main()
