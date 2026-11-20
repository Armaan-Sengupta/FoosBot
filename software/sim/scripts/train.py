#!/usr/bin/env python3
"""Train a foosball policy with SB3.

Examples:
  python scripts/train.py one_rod -o one_rod_micro
  python scripts/train.py one_rod --stage 1a -o one_rod_micro
  python scripts/train.py one_rod --resume-stage-1b -o one_rod_micro
  python scripts/train.py one_rod -t 500k -o one_rod_sanity_500k --no-micro-curriculum
  python scripts/train.py configs/ppo_one_rod.yaml
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

from sim.training import train_ppo, train_sac

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RUNS = ROOT / "runs"


class _Tee:
    """Write to the console and a log file at once."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.streams[0], "isatty", lambda: False)())


def resolve_config(value: str) -> Path:
    """Accept a path, stem, or short name like ``one_rod`` / ``ppo_one_rod``."""
    raw = Path(value)
    candidates: list[Path] = []
    if raw.is_file():
        return raw.resolve()
    candidates.append(raw)
    candidates.append(CONFIGS / value)
    if not value.endswith((".yaml", ".yml")):
        candidates.append(CONFIGS / f"{value}.yaml")
        candidates.append(CONFIGS / f"ppo_{value}.yaml")
    for path in candidates:
        if path.is_file():
            return path.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise SystemExit(f"Config not found: {value!r} (tried: {searched})")


def default_run_name(config: Path) -> str:
    stem = config.stem
    return stem.removeprefix("ppo_") if stem.startswith("ppo_") else stem


def resolve_output(value: str | None, config: Path) -> Path:
    if value is None:
        return (RUNS / default_run_name(config)).resolve()
    path = Path(value)
    if path.is_absolute() or path.parts[0] == "runs":
        return path.resolve()
    return (RUNS / path).resolve()


def parse_timesteps(value: str) -> int:
    """Parse ``500000``, ``500k``, ``2m``, ``1.5m``."""
    text = value.strip().lower().replace("_", "")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([km])?", text)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid timesteps {value!r}; use an int or suffix k/m (e.g. 500k, 2m)"
        )
    amount = float(match.group(1))
    suffix = match.group(2)
    scale = {"k": 1_000, "m": 1_000_000}.get(suffix or "", 1)
    steps = int(amount * scale)
    if steps <= 0:
        raise argparse.ArgumentTypeError("timesteps must be positive")
    return steps


def parse_bool(value: str) -> bool:
    text = value.strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected bool, got {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train foosball RL policy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python scripts/train.py one_rod -o one_rod_micro\n"
            "  python scripts/train.py one_rod --stage 1a -o one_rod_micro\n"
            "  python scripts/train.py one_rod --resume-stage-1b -o one_rod_micro\n"
            "  python scripts/train.py one_rod -t 500k --no-micro-curriculum\n"
        ),
    )
    parser.add_argument(
        "config_pos",
        nargs="?",
        default=None,
        help="Config path or short name (one_rod, ppo_one_rod, …)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Same as positional config (kept for older scripts)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Run dir under runs/ (default: runs/<config-stem>)",
    )
    parser.add_argument(
        "-t",
        "--timesteps",
        type=parse_timesteps,
        default=None,
        help="Override total timesteps for single-stage training (int, 500k, 2m, …)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--ent-coef",
        "--entropy",
        type=float,
        default=None,
        dest="entropy",
        help="PPO entropy coefficient (config key: entropy)",
    )
    parser.add_argument(
        "--log-std-init",
        type=float,
        default=None,
        help="Initial policy log std (policy_kwargs.log_std_init)",
    )
    parser.add_argument(
        "--require-slide",
        type=parse_bool,
        default=None,
        help="Override require_slide for single-stage / stage defaults (true/false)",
    )
    parser.add_argument(
        "--micro-curriculum",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Stage 1A→1B micro-curriculum (default: from config)",
    )
    parser.add_argument(
        "--stage",
        choices=("1a", "1b", "both"),
        default=None,
        help="Curriculum stage to run (implies micro-curriculum)",
    )
    parser.add_argument(
        "--resume-stage-1b",
        action="store_true",
        help="Skip Stage 1A; load stage_1a_model.zip + stage_1a_vecnorm.pkl and train 1B",
    )
    parser.add_argument(
        "--stage-1a-timesteps",
        type=parse_timesteps,
        default=None,
        help="Override Stage 1A timesteps (default 200k)",
    )
    parser.add_argument(
        "--stage-1b-timesteps",
        type=parse_timesteps,
        default=None,
        help="Override Stage 1B timesteps (default 400k)",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Do not tee stdout/stderr into <output>/train.log",
    )
    parser.add_argument("--from-contact", help="Start finishing from a saved 5 cm contact stage")
    args = parser.parse_args()

    if args.resume_stage_1b and args.stage not in (None, "1b"):
        raise SystemExit("--resume-stage-1b conflicts with --stage other than 1b")

    config_arg = args.config_pos or args.config or "configs/ppo_config.yaml"
    config_path = resolve_config(config_arg)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if args.from_contact:
        if not config.get("contact_curriculum"):
            parser.error("--from-contact requires a contact curriculum config")
        config["from_contact"] = str(Path(args.from_contact).resolve())
    if args.timesteps is not None:
        config["total_timesteps"] = args.timesteps
    if args.seed is not None:
        config["seed"] = args.seed
    if args.entropy is not None:
        config["entropy"] = args.entropy
    if args.log_std_init is not None:
        config["log_std_init"] = args.log_std_init
    if args.require_slide is not None:
        config["require_slide"] = args.require_slide
        # Per-stage override only when that stage is selected explicitly; a full
        # 1A→1B run keeps yaml stage_1a_require_slide / stage_1b_require_slide.
        if args.stage == "1a":
            config["stage_1a_require_slide"] = args.require_slide
        elif args.stage == "1b" or args.resume_stage_1b:
            config["stage_1b_require_slide"] = args.require_slide
    if args.micro_curriculum is not None:
        config["micro_curriculum"] = args.micro_curriculum
    if args.stage_1a_timesteps is not None:
        config["stage_1a_timesteps"] = args.stage_1a_timesteps
    if args.stage_1b_timesteps is not None:
        config["stage_1b_timesteps"] = args.stage_1b_timesteps

    stages: str | None = None
    if args.resume_stage_1b:
        config["micro_curriculum"] = True
        stages = "1b"
    elif args.stage is not None:
        config["micro_curriculum"] = True
        stages = args.stage
    elif config.get("micro_curriculum"):
        stages = "both"

    out = resolve_output(args.output, config_path)
    out.mkdir(parents=True, exist_ok=True)

    log_file = None
    if not args.no_log:
        log_path = out / "train.log"
        log_file = open(log_path, "w", buffering=1)
        sys.stdout = _Tee(sys.__stdout__, log_file)
        sys.stderr = _Tee(sys.__stderr__, log_file)
        print(f"Logging to {log_path}")

    print(f"Config: {config_path}")
    print(f"Output: {out}")
    if config.get("micro_curriculum"):
        print(f"Micro-curriculum stages: {stages or 'both'}")
        print(f"Stage 1A timesteps: {config.get('stage_1a_timesteps', 200_000)}")
        print(f"Stage 1B timesteps: {config.get('stage_1b_timesteps', 400_000)}")
        print(f"entropy (ent_coef): {config.get('entropy')}")
        print(f"log_std_init: {config.get('log_std_init')}")
    else:
        print(f"Timesteps: {config.get('total_timesteps')}")
        print(f"require_slide: {config.get('require_slide')}")
    print(f"Seed: {config.get('seed')}")

    try:
        algo = config.get("algo", "ppo").lower()
        if algo == "sac":
            train_sac(config, output_dir=out)
        else:
            train_ppo(config, output_dir=out, stages=stages)
        print(f"Training complete. Artifacts in {out.resolve()}")
    finally:
        if log_file is not None:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
            log_file.close()


if __name__ == "__main__":
    main()
