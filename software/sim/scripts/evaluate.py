#!/usr/bin/env python3
"""Evaluate random/scripted/trained policies and constraint benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.envs.scripted import RandomPolicy, ScriptedAttackerPolicy
from sim.eval.runner import (
    baseline_compare,
    constraint_benchmark,
    evaluate_policy,
    save_report,
)
from sim.training import load_ppo, sb3_policy_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "policy", "constraints"], default="baseline")
    parser.add_argument("--model", type=str, default=None, help="Path to SB3 .zip")
    parser.add_argument("--constraint", type=str, default="none")
    parser.add_argument("--task", type=str, default="B")
    parser.add_argument("--output", type=str, default="runs/eval_report.json")
    args = parser.parse_args()

    if args.mode == "baseline":
        report = baseline_compare()
    elif args.mode == "policy":
        if args.model:
            policy = sb3_policy_fn(load_ppo(args.model))
        else:
            policy = ScriptedAttackerPolicy(seed=0)
        report = evaluate_policy(policy, task=args.task, constraint=args.constraint)
    else:
        if args.model:
            policy = sb3_policy_fn(load_ppo(args.model))
        else:
            policy = ScriptedAttackerPolicy(seed=0)
        report = constraint_benchmark(policy)

    save_report(report, args.output)
    print(json.dumps(report if args.mode != "baseline" else {"keys": list(report.keys())}, indent=2)[:2000])
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
