"""Physics-derived event detection kept separate from agent observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

HOME_ROD_XS: tuple[float, ...] = (-0.525, -0.375, -0.075, 0.225)
DEFENSIVE_RODS: frozenset[str] = frozenset({"gk", "def"})


@dataclass
class SimEvents:
    """Single-step event flags emitted for reward computation and logging."""

    home_touched: bool = False
    away_touched: bool = False
    home_touch_rod: str | None = None
    away_touch_rod: str | None = None
    wall_bank: bool = False
    pass_completed: bool = False
    shot_on_target: bool = False
    save_block: bool = False
    own_goal: bool = False
    goal_home: bool = False
    goal_away: bool = False
    oob: bool = False
    oob_fault_team: str | None = None
    timeout: bool = False
    ball_stalled: bool = False
    spin_spam: bool = False
    touch_cooldown_active: bool = False

    def to_info_dict(self) -> dict[str, float]:
        """Return step-level float flags compatible with SB3 Monitor."""
        return {
            "save_block": float(self.save_block),
            "shot_on_target": float(self.shot_on_target),
            "pass_completed": float(self.pass_completed),
            "own_goal": float(self.own_goal),
            "ball_stalled": float(self.ball_stalled),
            "spin_spam": float(self.spin_spam),
            "wall_bank": float(self.wall_bank),
        }


class EventDetector:
    """Stateful detector converting low-level contacts and kinematics into SimEvents."""

    def __init__(
        self,
        *,
        stall_speed_threshold: float = 0.03,
        stall_threshold_steps: int = 50,
        spin_spam_threshold: float = 0.75,
        spin_spam_steps: int = 15,
        spin_spam_ball_dist: float = 0.15,
        cooldown_steps: int = 5,
        away_goal_x: float = 0.60,
        home_goal_x: float = -0.60,
        shot_target_y: float = 0.12,
        shot_min_vx: float = 0.6,
        save_target_y: float = 0.14,
        save_max_prev_vx: float = -0.4,
        save_min_post_vx: float = -0.1,
        default_rod_xs: Sequence[float] = HOME_ROD_XS,
    ) -> None:
        self.stall_speed_threshold = float(stall_speed_threshold)
        self.stall_threshold_steps = int(stall_threshold_steps)
        self.spin_spam_threshold = float(spin_spam_threshold)
        self.spin_spam_steps = int(spin_spam_steps)
        self.spin_spam_ball_dist = float(spin_spam_ball_dist)
        self.cooldown_steps = int(cooldown_steps)
        self.away_goal_x = float(away_goal_x)
        self.home_goal_x = float(home_goal_x)
        self.shot_target_y = float(shot_target_y)
        self.shot_min_vx = float(shot_min_vx)
        self.save_target_y = float(save_target_y)
        self.save_max_prev_vx = float(save_max_prev_vx)
        self.save_min_post_vx = float(save_min_post_vx)
        self.default_rod_xs = tuple(float(x) for x in default_rod_xs)
        self.reset()

    def reset(self) -> None:
        """Reset all per-episode tracking state."""
        self._pending_contacts: list[tuple[str, str, int]] = []
        self._last_team_touch: str | None = None
        self._last_home_rod: str | None = None
        self._last_uncooled_rod_step: dict[str, int] = {}
        self._prev_pos: np.ndarray | None = None
        self._prev_vel: np.ndarray | None = None
        self._stall_steps = 0
        self._spin_spam_steps = 0
        self._prev_stalled = False
        self._prev_spin_spam = False
        self._last_events = SimEvents()
        self._ep_counts: dict[str, int] = {
            "save_block": 0,
            "shot_on_target": 0,
            "pass_completed": 0,
            "own_goal": 0,
            "ball_stalled": 0,
            "spin_spam": 0,
            "wall_bank": 0,
        }

    def record_contact(self, team: str, rod_or_wall: str, step: int) -> None:
        """Buffer a ball contact observed during physics substeps."""
        norm_team = str(team).strip().lower()
        norm_part = str(rod_or_wall).strip()
        self._pending_contacts.append((norm_team, norm_part, int(step)))

    def _is_shot_on_target(self, pos: np.ndarray, vel: np.ndarray) -> bool:
        vx = float(vel[0])
        x = float(pos[0])
        if vx < self.shot_min_vx or x > self.away_goal_x:
            return False
        dt = (self.away_goal_x - x) / vx
        y_proj = float(pos[1]) + float(vel[1]) * dt
        return abs(y_proj) <= self.shot_target_y

    def _is_save_block(self, post_vel: np.ndarray) -> bool:
        if self._prev_pos is None or self._prev_vel is None:
            return False
        prev_vx = float(self._prev_vel[0])
        prev_x = float(self._prev_pos[0])
        if prev_vx > self.save_max_prev_vx or prev_x < self.home_goal_x:
            return False
        dt = (self.home_goal_x - prev_x) / prev_vx
        if dt < 0.0:
            return False
        y_proj = float(self._prev_pos[1]) + float(self._prev_vel[1]) * dt
        if abs(y_proj) > self.save_target_y:
            return False
        return float(post_vel[0]) > self.save_min_post_vx

    def _resolve_rod_xs(
        self,
        controlled_rod_x: float | Sequence[float] | np.ndarray | None,
    ) -> tuple[float, ...]:
        if controlled_rod_x is None:
            return self.default_rod_xs
        if isinstance(controlled_rod_x, (int, float, np.floating, np.integer)):
            return (float(controlled_rod_x),)
        return tuple(float(x) for x in controlled_rod_x)

    def _nearest_rod_distance_x(
        self,
        ball_x: float,
        controlled_rod_x: float | Sequence[float] | np.ndarray | None,
    ) -> float:
        rod_xs = self._resolve_rod_xs(controlled_rod_x)
        if not rod_xs:
            return 0.0
        return min(abs(ball_x - rx) for rx in rod_xs)

    def _mean_abs_spin_cmd(self, action: Any) -> float:
        if action is None:
            return 0.0
        arr = np.asarray(action, dtype=np.float64).ravel()
        if arr.size < 2:
            return 0.0
        spin_cmds = arr[1::2]
        return float(np.mean(np.abs(spin_cmds))) if spin_cmds.size > 0 else 0.0

    def step(
        self,
        ball_pos: Sequence[float] | np.ndarray,
        ball_vel: Sequence[float] | np.ndarray,
        action: Sequence[float] | np.ndarray | None,
        step: int,
        home_goal: bool = False,
        away_goal: bool = False,
        oob: bool = False,
        timeout: bool = False,
        controlled_rod_x: float | Sequence[float] | np.ndarray | None = None,
    ) -> SimEvents:
        """Process buffered contacts and kinematics for one control step."""
        pos = np.asarray(ball_pos, dtype=np.float64).ravel()
        vel = np.asarray(ball_vel, dtype=np.float64).ravel()
        step_idx = int(step)

        home_touched = False
        away_touched = False
        home_touch_rod: str | None = None
        away_touch_rod: str | None = None
        home_rods_step: list[str] = []
        wall_bank = False
        pass_completed = False
        touch_cooldown_active = False

        contacts = self._pending_contacts
        self._pending_contacts = []
        uncooled_hit_this_step = False

        for team, part, contact_step in contacts:
            if team == "wall":
                part_low = part.lower()
                if "floor" not in part_low and not part_low.startswith("goal_"):
                    wall_bank = True
                continue
            if team == "away":
                away_touched = True
                away_touch_rod = part
                self._last_team_touch = "away"
                self._last_home_rod = None
                continue
            if team == "home":
                home_touched = True
                home_touch_rod = part
                home_rods_step.append(part)
                self._last_team_touch = "home"
                if self._last_home_rod is not None and self._last_home_rod != part:
                    pass_completed = True
                self._last_home_rod = part

                prev_uncooled = self._last_uncooled_rod_step.get(part)
                if prev_uncooled is not None and (contact_step - prev_uncooled) < self.cooldown_steps:
                    touch_cooldown_active = True
                else:
                    self._last_uncooled_rod_step[part] = contact_step
                    uncooled_hit_this_step = True

        if home_touched and uncooled_hit_this_step:
            touch_cooldown_active = False

        shot_on_target = home_touched and self._is_shot_on_target(pos, vel)
        save_block = (
            home_touched
            and any(rod in DEFENSIVE_RODS for rod in home_rods_step)
            and self._is_save_block(vel)
        )
        own_goal = bool(away_goal and self._last_team_touch == "home")
        oob_fault_team = self._last_team_touch if oob else None

        speed = float(np.linalg.norm(vel))
        if speed < self.stall_speed_threshold:
            self._stall_steps += 1
        else:
            self._stall_steps = 0
        ball_stalled = self._stall_steps >= self.stall_threshold_steps

        rod_xs = self._resolve_rod_xs(controlled_rod_x)
        if action is not None:
            action_arr = np.asarray(action, dtype=np.float64).ravel()
            spin_cmds = np.abs(action_arr[1::2]) if action_arr.size >= 2 else np.empty(0, dtype=np.float64)
        else:
            spin_cmds = np.empty(0, dtype=np.float64)

        ball_x = float(pos[0])
        if spin_cmds.size == len(rod_xs) and len(rod_xs) > 0:
            is_spinning_far = any(
                (float(sc) > self.spin_spam_threshold) and (abs(ball_x - rx) > self.spin_spam_ball_dist)
                for sc, rx in zip(spin_cmds, rod_xs)
            )
        else:
            is_spinning_far = (
                self._mean_abs_spin_cmd(action) > self.spin_spam_threshold
                and self._nearest_rod_distance_x(ball_x, controlled_rod_x) > self.spin_spam_ball_dist
            )

        if is_spinning_far:
            self._spin_spam_steps += 1
        else:
            self._spin_spam_steps = 0
        spin_spam = self._spin_spam_steps >= self.spin_spam_steps

        events = SimEvents(
            home_touched=home_touched,
            away_touched=away_touched,
            home_touch_rod=home_touch_rod,
            away_touch_rod=away_touch_rod,
            wall_bank=wall_bank,
            pass_completed=pass_completed,
            shot_on_target=shot_on_target,
            save_block=save_block,
            own_goal=own_goal,
            goal_home=bool(home_goal),
            goal_away=bool(away_goal),
            oob=bool(oob),
            oob_fault_team=oob_fault_team,
            timeout=bool(timeout),
            ball_stalled=ball_stalled,
            spin_spam=spin_spam,
            touch_cooldown_active=touch_cooldown_active,
        )

        self._prev_pos = pos.copy()
        self._prev_vel = vel.copy()
        self._last_events = events

        for key in ("save_block", "shot_on_target", "pass_completed", "own_goal", "wall_bank"):
            if getattr(events, key):
                self._ep_counts[key] += 1
        if ball_stalled and not self._prev_stalled:
            self._ep_counts["ball_stalled"] += 1
        if spin_spam and not self._prev_spin_spam:
            self._ep_counts["spin_spam"] += 1
        self._prev_stalled = ball_stalled
        self._prev_spin_spam = spin_spam

        return events

    def to_info_dict(self, *, cumulative: bool = True) -> dict[str, float]:
        """Return Monitor-compatible float metrics for the episode or last step."""
        if not cumulative:
            return self._last_events.to_info_dict()
        return {k: float(v) for k, v in self._ep_counts.items()}
