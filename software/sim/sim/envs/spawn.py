"""Ball placement sampled at environment reset."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

ROD_SHORT_NAMES = ("gk", "def", "mid", "fwd")

SPAWN_MODES = (
    "standard",
    "deterministic",
    "random",
    "rod_targeted",
    "curriculum_interception",
    "goalie_shots",
    "drill_dribble",
    "drill_bank",
    "drill_pass",
)

_ROD_ALIASES = {
    "gk": "gk",
    "goalkeeper": "gk",
    "goalie": "gk",
    "def": "def",
    "defense": "def",
    "defence": "def",
    "mid": "mid",
    "midfield": "mid",
    "fwd": "fwd",
    "forward": "fwd",
}


@dataclass(frozen=True)
class BallSpawnConfig:
    """How `FoosballEnv.reset` places the ball.

    `mode` selects the sampler. `target_rod` is used by `rod_targeted` and
    `curriculum_interception`. Names like ``home_forward`` and ``home_fwd``
    both work, as does a home-rod index ``0..3`` (goalkeeper, defense,
    midfield, forward).

    Pass this as ``FoosballEnv(spawn=...)`` or as ``reset(options={"spawn": ...})``.
    ``options["reset_mode"]`` and ``options["spawn_mode"]`` override ``mode``
    for that reset. ``options["target_rod"]`` overrides the rod.
    """

    mode: str = "standard"
    target_rod: str | int = "home_fwd"
    # Meters in front of the rod for rod_targeted. Kept past the foot so the
    # ball does not spawn inside a figure.
    x_offset_range: tuple[float, float] = (0.055, 0.10)
    y_limit: float = 0.28
    aim_y_jitter: float = 0.04
    speed_range: tuple[float, float] = (0.5, 2.0)
    # Meters before the rod line, and angle (radians) off a straight crossing.
    cross_offset_range: tuple[float, float] = (0.10, 0.22)
    angle_range: tuple[float, float] = (-0.6, 0.6)
    intercept_speed_range: tuple[float, float] = (0.8, 3.5)
    # Keep the crossing near a figure. Wider than the man and the ball sails through the gap.
    cross_y_jitter: float = 0.02
    # Goalie shot drill: ball spawned in front of home_gk firing toward home goal (-x).
    goalie_shot_x_range: tuple[float, float] = (-0.35, 0.15)
    goalie_shot_y_limit: float = 0.28
    goalie_shot_speed_range: tuple[float, float] = (1.5, 4.0)
    goalie_shot_bank_prob: float = 0.35

    def __post_init__(self) -> None:
        if self.mode not in SPAWN_MODES:
            raise ValueError(f"Unknown spawn mode {self.mode!r}. Expected one of {SPAWN_MODES}.")


def resolve_target_rod(target: str | int) -> tuple[str, str]:
    """Return ``(team, rod)`` with rod in ``gk|def|mid|fwd``."""
    if isinstance(target, int):
        if target < 0 or target >= len(ROD_SHORT_NAMES):
            raise ValueError(
                f"target_rod index {target} is outside 0..{len(ROD_SHORT_NAMES) - 1} "
                "(home goalkeeper, defense, midfield, forward)."
            )
        return "home", ROD_SHORT_NAMES[target]
    name = str(target).strip().lower().replace("-", "_")
    team = "home"
    if name.startswith("away_"):
        team = "away"
        name = name[len("away_") :]
    elif name.startswith("home_"):
        name = name[len("home_") :]
    rod = _ROD_ALIASES.get(name)
    if rod is None:
        raise ValueError(
            f"Unknown target rod {target!r}. Use home_forward, home_mid, "
            "away_gk, or a home-rod index 0..3."
        )
    return team, rod


def resolve_spawn_call(options: dict[str, Any] | None, base: BallSpawnConfig) -> BallSpawnConfig:
    """Merge constructor defaults with one ``reset(options=...)`` call."""
    options = options or {}
    spawn = options.get("spawn")
    if isinstance(spawn, BallSpawnConfig):
        cfg = spawn
    elif isinstance(spawn, dict):
        known = {item.name for item in fields(BallSpawnConfig)}
        unknown = sorted(set(spawn) - known)
        if unknown:
            raise ValueError(f"Unknown spawn options: {unknown}")
        cfg = replace(base, **spawn)
    else:
        cfg = base
    if "spawn_mode" in options:
        cfg = replace(cfg, mode=str(options["spawn_mode"]))
    elif "reset_mode" in options:
        cfg = replace(cfg, mode=str(options["reset_mode"]))
    if "target_rod" in options:
        cfg = replace(cfg, target_rod=options["target_rod"])
    return cfg
