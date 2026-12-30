"""Debounced per-figure contact, intra-rod dribble, 5->3 pass, and bank-shot tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

ROD_ORDER: tuple[str, ...] = ("gk", "def", "mid", "fwd")
DEBOUNCE_MIN_STEPS: int = 4  # 40 ms at 100 Hz
DEBOUNCE_MIN_DIST_M: float = 0.03  # 3 cm ball travel
SIDEWALL_DEBOUNCE_STEPS: int = 6  # 60 ms same-wall debounce
PASS_CATCH_WINDOW_STEPS: int = 30  # 0.30 s reception damping window
PASS_CATCH_MAX_SPEED: float = 0.35  # m/s kinetic energy damping target
SKILL_ROLLING_WINDOW_STEPS: int = 250  # 2.5 s rolling skill window before goal

TASK_MODES: tuple[str, ...] = (
    "game_baseline",
    "game_skilled",
    "drill_dribble",
    "drill_bank",
    "drill_pass",
)


@dataclass
class SkillEvents:
    """Per-step debounced skill events for drills, goal-gated gameplay, and telemetry."""

    dribble_adj: bool = False
    dribble_skip: bool = False
    dribble_3bar_12: bool = False
    dribble_3bar_23: bool = False
    dribble_3bar_13: bool = False
    dribble_5bar: bool = False
    pass_5_to_3: bool = False
    pass_5_to_3_catch: bool = False
    catch_speed_mps: float = 0.0
    sidewall_bounce: bool = False
    wall_contacts_after_home_touch: int = 0
    goal_with_adj_dribble: bool = False
    goal_with_skip_dribble: bool = False
    goal_with_pass_53: bool = False
    goal_with_bank: bool = False
    goal_with_multi_bank: bool = False


class SkillEventTracker:
    """CPU MuJoCo debounced per-figure skill tracker matching MJXFoosballEnv parity."""

    def __init__(
        self,
        *,
        debounce_steps: int = DEBOUNCE_MIN_STEPS,
        debounce_dist_m: float = DEBOUNCE_MIN_DIST_M,
        rolling_window_steps: int = SKILL_ROLLING_WINDOW_STEPS,
    ) -> None:
        self.debounce_steps = int(debounce_steps)
        self.debounce_dist_m = float(debounce_dist_m)
        self.rolling_window_steps = int(rolling_window_steps)
        self.reset()

    def reset(self) -> None:
        self._pending_home_figs: list[tuple[int, int]] = []
        self._pending_away_touch: bool = False
        self._pending_sidewalls: list[int] = []

        self.last_fig_rod: int = -1
        self.last_fig_idx: int = -1
        self.last_fig_step: int = -1000
        self.last_fig_ball_xy: np.ndarray = np.zeros(2, dtype=np.float64)

        self.last_sidewall_id: int = 0
        self.last_sidewall_step: int = -1000
        self.wall_contacts_after_home_touch: int = 0

        self.pending_pass_catch: bool = False
        self.pass_53_step: int = -10000

        # Rolling 2.5s skill timestamps (cleared on opponent touch or dead-ball reserve)
        self.last_adj_dribble_step: int = -10000
        self.last_skip_dribble_step: int = -10000
        self.last_pass_53_step: int = -10000
        self.last_bank_step: int = -10000

        # Cumulative episode counters
        self.ep_dribble_adj: int = 0
        self.ep_dribble_skip: int = 0
        self.ep_dribble_3bar_12: int = 0
        self.ep_dribble_3bar_23: int = 0
        self.ep_dribble_3bar_13: int = 0
        self.ep_dribble_5bar: int = 0
        self.ep_pass_5_to_3: int = 0
        self.ep_pass_5_to_3_catch: int = 0
        self.ep_sidewall_bounces: int = 0
        self.ep_max_shot_wall_bounces: int = 0
        self.ep_first_forward_bank_shaping: int = 0

        self.ep_goal_adj_dribble: int = 0
        self.ep_goal_skip_dribble: int = 0
        self.ep_goal_pass_53: int = 0
        self.ep_goal_bank: int = 0
        self.ep_goal_multi_bank: int = 0
        self.ep_skill_assisted_goal: int = 0
        self.home_possession_steps: int = 0

    def record_home_figure_contact(self, rod_id: int, fig_idx: int) -> None:
        self._pending_home_figs.append((int(rod_id), int(fig_idx)))

    def record_away_contact(self) -> None:
        self._pending_away_touch = True

    def record_sidewall_contact(self, sidewall_id: int) -> None:
        """Record sidewall contact (1 = wall_pos_y, 2 = wall_neg_y)."""
        if sidewall_id in (1, 2):
            self._pending_sidewalls.append(int(sidewall_id))

    def clear_possession_on_reserve(self) -> None:
        self.last_fig_rod = -1
        self.last_fig_idx = -1
        self.wall_contacts_after_home_touch = 0
        self.last_sidewall_id = 0
        self.pending_pass_catch = False
        self.last_adj_dribble_step = -10000
        self.last_skip_dribble_step = -10000
        self.last_pass_53_step = -10000
        self.last_bank_step = -10000

    def step(
        self,
        *,
        step_count: int,
        ball_pos: Sequence[float] | np.ndarray,
        ball_vel: Sequence[float] | np.ndarray,
        last_team_touch: int,
        home_goal: bool,
    ) -> SkillEvents:
        pos = np.asarray(ball_pos, dtype=np.float64).ravel()
        vel = np.asarray(ball_vel, dtype=np.float64).ravel()
        ball_xy = pos[:2].copy()
        speed_3d = float(np.linalg.norm(vel[:3]))
        ev = SkillEvents()

        home_figs = self._pending_home_figs
        away_hit = self._pending_away_touch
        sidewalls = self._pending_sidewalls
        self._pending_home_figs = []
        self._pending_away_touch = False
        self._pending_sidewalls = []

        h_touch = len(home_figs) > 0
        if h_touch:
            # Match MJX deterministic lowest-(rod, fig) selection on multi-substep hits
            hit_rod, hit_fig = min(home_figs)
            # New home contact starts a fresh shot wall-bounce counter
            self.wall_contacts_after_home_touch = 0
            self.last_sidewall_id = 0

            if self.last_fig_rod < 0:
                self.last_fig_rod = hit_rod
                self.last_fig_idx = hit_fig
                self.last_fig_step = step_count
                self.last_fig_ball_xy = ball_xy
            elif hit_rod == self.last_fig_rod and hit_fig == self.last_fig_idx:
                # Same figure cradling/pushing: refresh release step & position
                self.last_fig_step = step_count
                self.last_fig_ball_xy = ball_xy
            else:
                dt_steps = step_count - self.last_fig_step
                dist = float(np.linalg.norm(ball_xy - self.last_fig_ball_xy))
                debounced = (dt_steps >= self.debounce_steps) or (dist >= self.debounce_dist_m)
                if debounced:
                    if hit_rod == self.last_fig_rod:
                        diff = abs(hit_fig - self.last_fig_idx)
                        if diff == 1:
                            ev.dribble_adj = True
                            self.ep_dribble_adj += 1
                            self.last_adj_dribble_step = step_count
                        elif diff >= 2:
                            ev.dribble_skip = True
                            self.ep_dribble_skip += 1
                            self.last_skip_dribble_step = step_count
                        if hit_rod == 3:
                            pair = tuple(sorted((self.last_fig_idx, hit_fig)))
                            if pair == (0, 1):
                                ev.dribble_3bar_12 = True
                                self.ep_dribble_3bar_12 += 1
                            elif pair == (1, 2):
                                ev.dribble_3bar_23 = True
                                self.ep_dribble_3bar_23 += 1
                            elif pair == (0, 2):
                                ev.dribble_3bar_13 = True
                                self.ep_dribble_3bar_13 += 1
                        elif hit_rod == 2:
                            ev.dribble_5bar = True
                            self.ep_dribble_5bar += 1
                    else:
                        if self.last_fig_rod == 2 and hit_rod == 3:
                            ev.pass_5_to_3 = True
                            self.ep_pass_5_to_3 += 1
                            self.last_pass_53_step = step_count
                            self.pending_pass_catch = True
                            self.pass_53_step = step_count
                    self.last_fig_rod = hit_rod
                    self.last_fig_idx = hit_fig
                    self.last_fig_step = step_count
                    self.last_fig_ball_xy = ball_xy

        if away_hit and not h_touch:
            self.last_fig_rod = -1
            self.last_fig_idx = -1
            self.wall_contacts_after_home_touch = 0
            self.last_sidewall_id = 0
            self.pending_pass_catch = False
            self.last_adj_dribble_step = -10000
            self.last_skip_dribble_step = -10000
            self.last_pass_53_step = -10000
            self.last_bank_step = -10000

        # Sidewall bounce tracking after home touch
        eff_team = 1 if h_touch else (2 if away_hit else last_team_touch)
        if eff_team == 1 and len(sidewalls) > 0:
            # Prefer wall_pos_y (1) then wall_neg_y (2) deterministically if single step
            sw_id = 1 if (1 in sidewalls) else 2
            is_new_wall = (sw_id != self.last_sidewall_id) or (
                (step_count - self.last_sidewall_step) >= SIDEWALL_DEBOUNCE_STEPS
            )
            if is_new_wall:
                ev.sidewall_bounce = True
                self.wall_contacts_after_home_touch += 1
                self.ep_sidewall_bounces += 1
                self.ep_max_shot_wall_bounces = max(
                    self.ep_max_shot_wall_bounces, self.wall_contacts_after_home_touch
                )
                self.last_sidewall_id = sw_id
                self.last_sidewall_step = step_count
                self.last_bank_step = step_count

        # Cushioned 3-bar reception after 5->3 pass
        if self.pending_pass_catch:
            within_win = (step_count - self.pass_53_step) <= PASS_CATCH_WINDOW_STEPS
            near_3bar = (abs(float(pos[0]) - 0.225) <= 0.065) and (float(pos[2]) <= 0.035)
            if eff_team == 1 and within_win and near_3bar and speed_3d < PASS_CATCH_MAX_SPEED:
                ev.pass_5_to_3_catch = True
                ev.catch_speed_mps = speed_3d
                self.ep_pass_5_to_3_catch += 1
                self.pending_pass_catch = False
            elif (not within_win) or (eff_team != 1) or (abs(float(pos[0]) - 0.225) > 0.10):
                self.pending_pass_catch = False

        if eff_team == 1:
            self.home_possession_steps += 1

        ev.wall_contacts_after_home_touch = self.wall_contacts_after_home_touch

        if home_goal:
            win = self.rolling_window_steps
            ev.goal_with_adj_dribble = (step_count - self.last_adj_dribble_step) <= win
            ev.goal_with_skip_dribble = (step_count - self.last_skip_dribble_step) <= win
            ev.goal_with_pass_53 = (step_count - self.last_pass_53_step) <= win
            ev.goal_with_bank = (self.wall_contacts_after_home_touch >= 1) or (
                (step_count - self.last_bank_step) <= win
            )
            ev.goal_with_multi_bank = self.wall_contacts_after_home_touch >= 2

            self.ep_goal_adj_dribble += int(ev.goal_with_adj_dribble)
            self.ep_goal_skip_dribble += int(ev.goal_with_skip_dribble)
            self.ep_goal_pass_53 += int(ev.goal_with_pass_53)
            self.ep_goal_bank += int(ev.goal_with_bank)
            self.ep_goal_multi_bank += int(ev.goal_with_multi_bank)
            if (
                ev.goal_with_adj_dribble
                or ev.goal_with_skip_dribble
                or ev.goal_with_pass_53
                or ev.goal_with_bank
            ):
                self.ep_skill_assisted_goal += 1

        return ev

    def to_info_dict(self) -> dict[str, float]:
        total_drib = self.ep_dribble_adj + self.ep_dribble_skip
        return {
            "skill_dribble_adj": float(self.ep_dribble_adj),
            "skill_dribble_skip": float(self.ep_dribble_skip),
            "skill_dribble_total": float(total_drib),
            "skill_dribble_3bar_12": float(self.ep_dribble_3bar_12),
            "skill_dribble_3bar_23": float(self.ep_dribble_3bar_23),
            "skill_dribble_3bar_13": float(self.ep_dribble_3bar_13),
            "skill_dribble_5bar": float(self.ep_dribble_5bar),
            "skill_pass_5_to_3": float(self.ep_pass_5_to_3),
            "skill_pass_5_to_3_catch": float(self.ep_pass_5_to_3_catch),
            "skill_sidewall_bounces": float(self.ep_sidewall_bounces),
            "skill_max_shot_wall_bounces": float(self.ep_max_shot_wall_bounces),
            "skill_goal_adj_dribble": float(self.ep_goal_adj_dribble),
            "skill_goal_skip_dribble": float(self.ep_goal_skip_dribble),
            "skill_goal_pass_53": float(self.ep_goal_pass_53),
            "skill_goal_bank": float(self.ep_goal_bank),
            "skill_goal_multi_bank": float(self.ep_goal_multi_bank),
            "skill_assisted_goal": float(self.ep_skill_assisted_goal),
            "home_possession_steps": float(self.home_possession_steps),
            "home_possession_s": float(self.home_possession_steps * 0.01),
        }
