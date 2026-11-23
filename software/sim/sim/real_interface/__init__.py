"""Sim-to-real actuator / sensor abstractions and domain randomization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LatencyBudget:
    """Timing contracts for real-table control loops."""

    control_hz: float = 100.0
    max_obs_age_ms: float = 20.0
    action_deadline_ms: float = 8.0
    dropped_frame_policy: str = "hold_last"  # hold_last | zero_action | estop

    def period_s(self) -> float:
        return 1.0 / self.control_hz


@dataclass
class DomainRandomizationRanges:
    ball_mass: tuple[float, float] = (0.022, 0.028)
    friction_scale: tuple[float, float] = (0.85, 1.15)
    restitution_scale: tuple[float, float] = (0.9, 1.1)
    rod_damping_scale: tuple[float, float] = (0.8, 1.2)
    motor_delay_steps: tuple[int, int] = (0, 3)
    ball_pos_noise_std: float = 0.002
    ball_vel_noise_std: float = 0.05
    rod_pos_noise_std: float = 0.001
    rod_vel_noise_std: float = 0.02


@dataclass
class TableObservation:
    timestamp_s: float
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    home_rod_pos: np.ndarray  # per rod: slide, spin. Order gk, def, mid, fwd.
    home_rod_vel: np.ndarray
    away_rod_pos: np.ndarray
    away_rod_vel: np.ndarray
    valid: bool = True
    source: str = "sim"


@dataclass
class RodCommand:
    """Desired rod motions in normalized [-1, 1] or physical units."""

    slide_vel: np.ndarray  # shape (n_rods,)
    spin_vel: np.ndarray
    timestamp_s: float
    normalized: bool = True


class RobotActuatorAPI(ABC):
    """Applies desired rod motions to simulated or physical actuators."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def apply(self, command: RodCommand) -> None: ...

    @abstractmethod
    def emergency_stop(self) -> None: ...

    @abstractmethod
    def get_status(self) -> dict[str, Any]: ...


class TableStateEstimatorAPI(ABC):
    """Estimates ball + rod state from sensors or simulation."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def get_observation(self, now_s: float | None = None) -> TableObservation: ...

    @abstractmethod
    def get_latency_ms(self) -> float: ...


class SimActuatorAdapter(RobotActuatorAPI):
    """Writes velocity commands into FoosballEnv ctrl (home rods by default)."""

    def __init__(self, env: Any, team: str = "home") -> None:
        self.env = env
        self.team = team
        self._last: RodCommand | None = None
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def apply(self, command: RodCommand) -> None:
        if not self._connected:
            raise RuntimeError("actuator not connected")
        self._last = command
        slide = np.asarray(command.slide_vel, dtype=np.float64)
        spin = np.asarray(command.spin_vel, dtype=np.float64)
        action = np.empty(slide.shape[0] * 2, dtype=np.float32)
        if command.normalized:
            action[0::2] = slide
            action[1::2] = spin
        else:
            action[0::2] = slide / self.env.v_slide_max
            action[1::2] = spin / self.env.w_spin_max
        # Store pending action for HIL-style external stepping
        self.env._pending_external_action = np.clip(action, -1, 1)

    def emergency_stop(self) -> None:
        n_rods = self.env.action_space.shape[0] // 2
        zeros = RodCommand(
            slide_vel=np.zeros(n_rods),
            spin_vel=np.zeros(n_rods),
            timestamp_s=0.0,
            normalized=True,
        )
        self.apply(zeros)

    def get_status(self) -> dict[str, Any]:
        return {"connected": self._connected, "team": self.team, "last": self._last}


def _split_rods(obs: np.ndarray, start: int, n_rods: int, stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Unpack slide/spin position and velocity for n_rods (stride 4 angle or stride 5 sincos)."""
    pos = np.empty(n_rods * 2, dtype=np.float64)
    vel = np.empty(n_rods * 2, dtype=np.float64)
    for i in range(n_rods):
        base = start + stride * i
        if stride == 5:
            pos[2 * i] = obs[base]
            pos[2 * i + 1] = float(np.arctan2(obs[base + 1], obs[base + 2]))
            vel[2 * i : 2 * i + 2] = obs[base + 3 : base + 5]
        else:
            pos[2 * i : 2 * i + 2] = obs[base : base + 2]
            vel[2 * i : 2 * i + 2] = obs[base + 2 : base + 4]
    return pos, vel


class SimStateEstimator(TableStateEstimatorAPI):
    def __init__(self, env: Any, noise: DomainRandomizationRanges | None = None) -> None:
        self.env = env
        self.noise = noise
        self._connected = False
        self._last_latency_ms = 0.0

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_observation(self, now_s: float | None = None) -> TableObservation:
        if not self._connected:
            raise RuntimeError("estimator not connected")
        obs = self.env._get_obs()
        ball_pos = obs[0:3].copy()
        ball_vel = obs[3:6].copy()
        n_rods = self.env.action_space.shape[0] // 2
        stride = 5 if getattr(self.env, "obs_spin_encoding", "angle") == "sincos" or obs.shape[0] in (15, 50) else 4
        home_pos, home_vel = _split_rods(obs, start=6, n_rods=n_rods, stride=stride)
        if obs.shape[0] >= 6 + 2 * stride * n_rods + 4:
            away_pos, away_vel = _split_rods(obs, start=6 + stride * n_rods, n_rods=n_rods, stride=stride)
        else:
            away_pos = np.zeros(n_rods * 2, dtype=np.float64)
            away_vel = np.zeros(n_rods * 2, dtype=np.float64)
        if self.noise is not None:
            rng = self.env.np_random
            ball_pos = ball_pos + rng.normal(0, self.noise.ball_pos_noise_std, size=3)
            ball_vel = ball_vel + rng.normal(0, self.noise.ball_vel_noise_std, size=3)
            home_pos = home_pos + rng.normal(0, self.noise.rod_pos_noise_std, size=home_pos.shape)
            home_vel = home_vel + rng.normal(0, self.noise.rod_vel_noise_std, size=home_vel.shape)
        import time

        ts = time.time() if now_s is None else now_s
        self._last_latency_ms = 0.0
        return TableObservation(
            timestamp_s=float(ts),
            ball_pos=ball_pos,
            ball_vel=ball_vel,
            home_rod_pos=home_pos,
            home_rod_vel=home_vel,
            away_rod_pos=away_pos,
            away_rod_vel=away_vel,
            valid=True,
            source="sim",
        )

    def get_latency_ms(self) -> float:
        return self._last_latency_ms


class DelayedActionBuffer:
    """Simulates motor delay for domain randomization / HIL."""

    def __init__(self, delay_steps: int = 0, action_dim: int = 8) -> None:
        self.delay_steps = delay_steps
        self._buf: list[np.ndarray] = [np.zeros(action_dim, dtype=np.float32) for _ in range(max(delay_steps, 0))]

    def push(self, action: np.ndarray) -> np.ndarray:
        if self.delay_steps <= 0:
            return np.asarray(action, dtype=np.float32)
        self._buf.append(np.asarray(action, dtype=np.float32).copy())
        return self._buf.pop(0)


@dataclass
class CalibrationMapping:
    """Maps real measured parameters back to MuJoCo model fields."""

    real_param: str
    sim_field: str
    unit: str
    notes: str = ""


DEFAULT_CALIBRATION_CHECKLIST: list[CalibrationMapping] = [
    CalibrationMapping("ball_mass_kg", "body_mass[ball]", "kg"),
    CalibrationMapping("ball_diameter_m", "geom_size[ball_geom]", "m"),
    CalibrationMapping("table_friction", "geom_friction[floor]", "mu"),
    CalibrationMapping("ball_restitution", "geom_solref[ball_geom]", "solref"),
    CalibrationMapping("rod_slide_damping", "jnt_damping[slide]", "N·s/m"),
    CalibrationMapping("rod_spin_damping", "jnt_damping[spin]", "N·m·s/rad"),
    CalibrationMapping("motor_kv_slide", "actuator.velocity.kv[slide]", "gain"),
    CalibrationMapping("motor_kv_spin", "actuator.velocity.kv[spin]", "gain"),
    CalibrationMapping("control_latency_ms", "DelayedActionBuffer.delay_steps", "ms"),
    CalibrationMapping("camera_ball_noise_std", "DomainRandomizationRanges.ball_pos_noise_std", "m"),
]
