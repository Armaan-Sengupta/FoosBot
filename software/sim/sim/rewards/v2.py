"""Annealed event-driven reward computation (v2) for foosball RL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.events.detector import SimEvents


@dataclass
class AnnealedRewardConfig:
    """Weights and annealing schedule for event-driven CPU RL rewards."""

    task: str = "B"  # A=progress, B=score, C=defend

    # Unannealed terminal outcome rewards
    goal_home: float = 1.0
    goal_away: float = -1.0
    invalid_goal_penalty: float = 0.0

    # Annealed dense shaping weights (multiplied by current shaping_scale)
    ball_progress: float = 0.02
    ball_track: float = 0.08
    touch: float = 0.02
    touch_forward: float = 0.05
    shot_on_target: float = 0.08
    save_block: float = 0.15
    pass_completed: float = 0.05
    soft_trap_reward: float = 0.0
    trap_max_speed: float = 0.35
    trap_max_rel_speed: float = 0.50
    carry_reward: float = 0.0
    tactical_finish_bonus: float = 0.0

    # Unannealed regularization and anti-hack penalties
    alive: float = -0.0001
    oob_fault_loss: bool = True
    oob_penalty: float = 0.25
    timeout_penalty: float = 0.50
    stall_penalty: float = 0.005
    dead_ball_stall_penalty: float = 0.0
    spin_spam_penalty: float = 0.002
    own_goal_penalty: float = 0.30
    move_slide_penalty: float = 0.0
    move_spin_penalty: float = 0.0
    action_rate_penalty: float = 0.0
    spin_zero_cross_penalty: float = 0.0
    idle_rod_penalty: float = 0.0

    # Linear shaping annealing from 1.0 down to min_shaping_scale
    min_shaping_scale: float = 0.05
    anneal_progress: float = 0.0
    progress_sign: float | None = None


class AnnealedRewardEngine:
    """Computes annealed shaping, terminal outcomes, and anti-hack penalties."""

    def __init__(self, config: AnnealedRewardConfig | None = None) -> None:
        self.config = config or AnnealedRewardConfig()
        self._anneal_progress = float(np.clip(self.config.anneal_progress, 0.0, 1.0))
        self._prev_ball_x: float | None = None
        self._prev_track_error: float | None = None

    @property
    def anneal_progress(self) -> float:
        return self._anneal_progress

    @property
    def shaping_scale(self) -> float:
        min_scale = float(np.clip(self.config.min_shaping_scale, 0.0, 1.0))
        return 1.0 - self._anneal_progress * (1.0 - min_scale)

    def set_anneal_progress(self, frac: float) -> float:
        """Set annealing progress in [0.0, 1.0] and return resulting shaping_scale."""
        self._anneal_progress = float(np.clip(frac, 0.0, 1.0))
        return self.shaping_scale

    def reset(self, ball_x: float, track_error: float | None = None) -> None:
        """Reset kinematic baselines at episode start."""
        self._prev_ball_x = float(ball_x)
        self._prev_track_error = None if track_error is None else float(track_error)

    def compute(
        self,
        events: SimEvents,
        ball_x: float,
        track_error: float | None = None,
        ball_vx: float | None = None,
        goal_valid: bool = True,
        rod_slide_delta: float = 0.0,
        rod_spin_delta: float = 0.0,
        soft_trap_score: float = 0.0,
        carry_disp: float = 0.0,
        delta_a_sq: float = 0.0,
        spin_zero_crossings: float = 0.0,
        idle_rod_cmd_sq: float = 0.0,
    ) -> tuple[float, dict[str, float]]:
        """Compute scalar reward and component breakdown from SimEvents and kinematics."""
        cfg = self.config
        scale = self.shaping_scale
        components: dict[str, float] = {"shaping_scale": scale}
        reward = 0.0

        # 1. Annealed dense shaping
        curr_x = float(ball_x)
        if self._prev_ball_x is not None and cfg.ball_progress != 0.0:
            sign = (
                float(cfg.progress_sign)
                if cfg.progress_sign is not None
                else (-1.0 if cfg.task == "C" else 1.0)
            )
            progress = scale * sign * cfg.ball_progress * (curr_x - self._prev_ball_x)
            reward += progress
            components["ball_progress"] = progress
        self._prev_ball_x = curr_x

        if track_error is not None:
            curr_err = float(track_error)
            if self._prev_track_error is not None and cfg.ball_track != 0.0:
                track = scale * cfg.ball_track * (self._prev_track_error - curr_err)
                reward += track
                components["ball_track"] = track
            self._prev_track_error = curr_err

        if events.home_touched:
            if cfg.touch != 0.0 and not events.touch_cooldown_active:
                touch_r = scale * cfg.touch
                reward += touch_r
                components["touch"] = touch_r
            elif events.touch_cooldown_active:
                components["touch"] = 0.0

            if cfg.touch_forward != 0.0 and ball_vx is not None:
                fwd_r = scale * cfg.touch_forward * max(0.0, float(ball_vx))
                reward += fwd_r
                components["touch_forward"] = fwd_r

        if events.shot_on_target and cfg.shot_on_target != 0.0:
            shot_r = scale * cfg.shot_on_target
            reward += shot_r
            components["shot_on_target"] = shot_r

        if events.save_block and cfg.save_block != 0.0:
            save_r = scale * cfg.save_block
            reward += save_r
            components["save_block"] = save_r

        if events.pass_completed and cfg.pass_completed != 0.0:
            pass_r = scale * cfg.pass_completed
            reward += pass_r
            components["pass_completed"] = pass_r

        if soft_trap_score > 0.0 and cfg.soft_trap_reward != 0.0:
            trap_r = scale * cfg.soft_trap_reward * float(soft_trap_score)
            reward += trap_r
            components["soft_trap"] = trap_r

        if carry_disp > 0.0 and cfg.carry_reward != 0.0:
            carry_r = scale * cfg.carry_reward * float(carry_disp)
            reward += carry_r
            components["ball_carry"] = carry_r

        # 2. Unannealed outcome rewards
        if events.goal_home:
            if goal_valid:
                reward += cfg.goal_home
                components["goal_home"] = cfg.goal_home
            else:
                inv_pen = -abs(cfg.invalid_goal_penalty)
                reward += inv_pen
                components["invalid_goal_penalty"] = inv_pen

        if events.goal_away:
            if events.own_goal and cfg.own_goal_penalty != 0.0:
                own_r = -abs(cfg.own_goal_penalty)
                reward += own_r
                components["own_goal_penalty"] = own_r
            else:
                reward += cfg.goal_away
                components["goal_away"] = cfg.goal_away
        elif events.own_goal and cfg.own_goal_penalty != 0.0:
            own_r = -abs(cfg.own_goal_penalty)
            reward += own_r
            components["own_goal_penalty"] = own_r

        # 3. Unannealed regularization and anti-hack penalties
        if cfg.alive != 0.0:
            reward += cfg.alive
            components["alive"] = cfg.alive

        if events.oob:
            if cfg.oob_fault_loss and events.oob_fault_team == "home":
                oob_r = float(cfg.goal_away)
                reward += oob_r
                components["oob_loss"] = oob_r
            elif cfg.oob_fault_loss and events.oob_fault_team == "away":
                oob_r = float(cfg.goal_home)
                reward += oob_r
                components["oob_win"] = oob_r
            elif cfg.oob_penalty != 0.0:
                oob_r = -abs(cfg.oob_penalty)
                reward += oob_r
                components["oob_penalty"] = oob_r

        if events.timeout and not events.goal_home and not events.goal_away and not events.oob and cfg.timeout_penalty != 0.0:
            to_r = -abs(cfg.timeout_penalty)
            reward += to_r
            components["timeout_penalty"] = to_r

        if events.ball_stalled and cfg.stall_penalty != 0.0:
            stall_r = -abs(cfg.stall_penalty)
            reward += stall_r
            components["stall_penalty"] = stall_r

        if events.spin_spam and cfg.spin_spam_penalty != 0.0:
            spam_r = -abs(cfg.spin_spam_penalty)
            reward += spam_r
            components["spin_spam_penalty"] = spam_r

        if cfg.move_slide_penalty != 0.0 or cfg.move_spin_penalty != 0.0:
            move_pen = -(
                abs(cfg.move_slide_penalty) * max(0.0, float(rod_slide_delta))
                + abs(cfg.move_spin_penalty) * max(0.0, float(rod_spin_delta))
            )
            reward += move_pen
            components["move_penalty"] = move_pen

        if cfg.action_rate_penalty != 0.0 and delta_a_sq > 0.0:
            ar_pen = -abs(cfg.action_rate_penalty) * float(delta_a_sq)
            reward += ar_pen
            components["action_rate_penalty"] = ar_pen

        if cfg.spin_zero_cross_penalty != 0.0 and spin_zero_crossings > 0.0:
            zc_pen = -abs(cfg.spin_zero_cross_penalty) * float(spin_zero_crossings)
            reward += zc_pen
            components["spin_zero_cross_penalty"] = zc_pen

        if cfg.idle_rod_penalty != 0.0 and idle_rod_cmd_sq > 0.0:
            idle_pen = -abs(cfg.idle_rod_penalty) * float(idle_rod_cmd_sq)
            reward += idle_pen
            components["idle_rod_penalty"] = idle_pen

        total = float(reward)
        components["total"] = total
        return total, components
