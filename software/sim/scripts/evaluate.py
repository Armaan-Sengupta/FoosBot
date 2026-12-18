#!/usr/bin/env python3
"""Evaluate random, scripted, classical, or trained SB3 policies and constraint benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import yaml

from sim.actions import wrap_action_mode
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAttackerPolicy
from sim.eval.adapter import SB3PolicyAdapter, resolve_vecnormalize_path
from sim.eval.runner import (
    baseline_compare,
    constraint_benchmark,
    evaluate_policy,
    save_report,
)
from sim.training import env_kwargs_from_config


def _make_env_factory(config: dict[str, Any], *, task: str, constraint_override: str | None = None) -> Callable[[], Any]:
    env_kwargs = env_kwargs_from_config(config)
    action_mode = str(config.get("action_mode", "vel")).strip().lower()
    action_kwargs = dict(config.get("action_kwargs") or {})
    selected_task = str(config.get("task", task))

    def _factory() -> Any:
        c = constraint_override if constraint_override is not None else str(config.get("constraint", "none"))
        base = FoosballEnv(task=selected_task, constraint=c, **env_kwargs)
        return wrap_action_mode(base, mode=action_mode, **action_kwargs)

    return _factory


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate foosball policies and constraint benchmarks")
    parser.add_argument("--mode", choices=["baseline", "policy", "constraints"], default="baseline")
    parser.add_argument("--model", type=str, default=None, help="Path to SB3 .zip checkpoint")
    parser.add_argument("--vecnorm", type=str, default=None, help="Optional VecNormalize .pkl override")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config matching the model")
    parser.add_argument("--constraint", type=str, default="none")
    parser.add_argument("--task", type=str, default="B")
    parser.add_argument("--output", type=str, default="runs/eval_report.json")
    args = parser.parse_args()

    config: dict[str, Any] = {}
    if args.config:
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    if args.mode == "baseline":
        report = baseline_compare()
    else:
        if args.model:
            vecnorm = resolve_vecnormalize_path(args.model, args.vecnorm)
            policy: Any = SB3PolicyAdapter(
                args.model,
                vecnormalize_path=vecnorm,
                deterministic=True,
                algo=config.get("algo"),
            ).act
        else:
            policy = ScriptedAttackerPolicy(seed=0)

        if args.mode == "policy":
            factory = _make_env_factory(config, task=args.task, constraint_override=args.constraint) if config else None
            report = evaluate_policy(
                policy,
                task=config.get("task", args.task),
                constraint=args.constraint,
                env_factory=factory,
            )
        else:
            c_factory = (
                (lambda c: _make_env_factory(config, task="B", constraint_override=c)())
                if config
                else None
            )
            report = constraint_benchmark(policy, env_factory=c_factory)

    save_report(report, args.output)
    print(json.dumps(report if args.mode != "baseline" else {"keys": list(report.keys())}, indent=2)[:2000])
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
