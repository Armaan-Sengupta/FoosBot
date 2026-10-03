"""Rule-layer constraints for creativity benchmarks (physics unchanged)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConstraintId(str, Enum):
    NONE = "none"
    NO_DIRECT = "no_direct"
    REQUIRE_PASS = "require_pass"
    NO_SAME_ROD_SPAM = "no_same_rod_spam"


@dataclass
class ConstraintConfig:
    constraint_id: ConstraintId = ConstraintId.NONE
    max_same_rod_touches: int = 3


@dataclass
class TouchEvent:
    rod: str
    team: str  # "home" | "away" | "wall"
    step: int


@dataclass
class ConstraintTracker:
    """Tracks touches and evaluates whether a home goal is legal under constraints."""

    config: ConstraintConfig = field(default_factory=ConstraintConfig)
    touches: list[TouchEvent] = field(default_factory=list)
    wall_hits: int = 0
    home_touch_count: int = 0
    consecutive_same_rod: int = 0
    last_home_rod: str | None = None
    pass_count: int = 0  # transitions between distinct home rods

    def reset(self) -> None:
        self.touches.clear()
        self.wall_hits = 0
        self.home_touch_count = 0
        self.consecutive_same_rod = 0
        self.last_home_rod = None
        self.pass_count = 0

    def record_touch(self, rod: str, team: str, step: int) -> None:
        if self.touches and self.touches[-1].rod == rod and self.touches[-1].team == team:
            return  # debounce sustained contact
        self.touches.append(TouchEvent(rod=rod, team=team, step=step))
        if team == "wall":
            self.wall_hits += 1
            return
        if team != "home":
            self.last_home_rod = None
            self.consecutive_same_rod = 0
            return

        self.home_touch_count += 1
        if self.last_home_rod is not None and self.last_home_rod != rod:
            self.pass_count += 1
            self.consecutive_same_rod = 1
        elif self.last_home_rod == rod:
            self.consecutive_same_rod += 1
        else:
            self.consecutive_same_rod = 1
        self.last_home_rod = rod

    def evaluate_home_goal(self) -> dict[str, Any]:
        cid = self.config.constraint_id
        valid = True
        reasons: list[str] = []

        if cid == ConstraintId.NONE:
            valid = True
        elif cid == ConstraintId.NO_DIRECT:
            # Valid if more than one home touch OR a wall rebound after first home touch.
            if self.home_touch_count <= 1 and self.wall_hits == 0:
                valid = False
                reasons.append("direct_first_touch_goal")
            elif self.home_touch_count == 1 and self.wall_hits > 0:
                valid = True  # bank shot after first touch
            elif self.home_touch_count <= 1:
                valid = False
                reasons.append("insufficient_touches")
        elif cid == ConstraintId.REQUIRE_PASS:
            if self.pass_count < 1:
                valid = False
                reasons.append("no_pass_before_goal")
        elif cid == ConstraintId.NO_SAME_ROD_SPAM:
            if self.consecutive_same_rod > self.config.max_same_rod_touches:
                valid = False
                reasons.append("same_rod_spam")

        return {
            "goal_valid": valid,
            "constraint_id": cid.value,
            "violation_reasons": reasons,
            "home_touch_count": self.home_touch_count,
            "pass_count": self.pass_count,
            "wall_hits": self.wall_hits,
            "consecutive_same_rod": self.consecutive_same_rod,
            "touch_sequence": [f"{t.team}:{t.rod}" for t in self.touches[-20:]],
        }

    def info_snapshot(self) -> dict[str, Any]:
        return {
            "constraint_id": self.config.constraint_id.value,
            "home_touch_count": self.home_touch_count,
            "pass_count": self.pass_count,
            "wall_hits": self.wall_hits,
            "consecutive_same_rod": self.consecutive_same_rod,
            "touch_sequence": [f"{t.team}:{t.rod}" for t in self.touches[-20:]],
        }
