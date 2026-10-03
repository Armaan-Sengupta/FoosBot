"""Scripted opponent and simple sanity-check policies."""

from __future__ import annotations

import numpy as np


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class ScriptedAwayPolicy:
    """Tracks ball laterally and occasionally spins when ball is nearby."""

    def __init__(self, aggressiveness: float = 0.6, seed: int | None = None) -> None:
        self.aggressiveness = aggressiveness
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        # Away rods start after the four home rods: slide positions at 22, 26, 30, 34.
        ball_x = float(obs[0])
        spin = 0.0
        if ball_x > 0.0:
            spin = self.aggressiveness * float(self.rng.choice([-1.0, 1.0]))
        return _track_rods(obs, (22, 26, 30, 34), gain=4.0, spin=spin)


class ScriptedAttackerPolicy:
    """Home-side scripted attacker for Task C (defend) evaluation."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self._phase = 0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._phase = 0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        # Home rods: slide positions at 6, 10, 14, 18 (gk, def, mid, fwd).
        self._phase += 1
        spin = float(np.clip(np.sin(self._phase * 0.15) + 0.2 * self.rng.normal(), -1, 1))
        return _track_rods(obs, (6, 10, 14, 18), gain=3.0, spin=spin)


def _track_rods(obs: np.ndarray, slide_idxs: tuple[int, ...], gain: float, spin: float) -> np.ndarray:
    """Build [slide, spin] actions so each rod slides toward the ball."""
    ball_y = float(obs[1])
    action = np.zeros(2 * len(slide_idxs), dtype=np.float32)
    for i, idx in enumerate(slide_idxs):
        action[2 * i] = np.clip((ball_y - float(obs[idx])) * gain, -1.0, 1.0)
        action[2 * i + 1] = spin
    return action


class RandomPolicy:
    def __init__(self, action_dim: int = 8, seed: int | None = None) -> None:
        self.action_dim = action_dim
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return self.rng.uniform(-1, 1, size=self.action_dim).astype(np.float32)
