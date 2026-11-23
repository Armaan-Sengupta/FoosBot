#!/usr/bin/env python3
"""Collect random-exploration transitions from the MuJoCo foosball table.

Both teams' rods follow a mix of piecewise-constant jerks and randomized
sine waves. A random horizontal force is applied to the ball on every
control step so it keeps circulating. When the ball scores, leaves the
table, or stalls, it is placed back in open field and that teleport is
not recorded.

Each saved row is one control step (frame_skip physics steps):

    state_t, action_t, state_t+1

`state` is the 42-D FoosballEnv observation. `action` is 16-D in [-1, 1]:
home rods, then away rods, each rod slide then spin. `ball_force` is the
world-frame force (N) applied to the ball during that step. It is not part
of the action; it is logged so the disturbance is not invisible.

Chunks are compressed ``.npz`` files of about ``--chunk-size`` rows.
Default length is 100_000 control steps (the low end of the 100k–500k target).

Run from ``software/sim``:

    python scripts/collect_exploration.py
    python scripts/collect_exploration.py --steps 500000 --output runs/exploration
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from sim.envs.env import ACTION_DIM, ENV_VERSION, OBS_DIM, FoosballEnv

# Home actuators, then away. Each team is gk, def, mid, fwd as slide then spin.
N_TEAMS = 2
ACTION_FULL = ACTION_DIM * N_TEAMS
CONTROL_DT = 0.01  # frame_skip 20 * model timestep 0.0005 s
# Mid-gap x positions between rod lines, clear of feet.
SPAWN_X = np.array([-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45], dtype=np.float64)


class RodExplorationPolicy:
    """Jerky holds mixed with per-channel randomized sine waves.

    Even channels are slides, odd channels are spins. Each channel is
    resampled on its own clock so the rods do not move as one signal.
    """

    def __init__(self, rng: np.random.Generator, kind: str = "mixed") -> None:
        if kind not in ("mixed", "sine", "jerky"):
            raise ValueError(f"Unknown policy {kind!r}")
        self.rng = rng
        self.kind = kind
        self.n = ACTION_FULL
        self.t = 0.0
        self.mode = np.zeros(self.n, dtype=np.int8)  # 0 jerk, 1 sine
        self.hold = np.zeros(self.n, dtype=np.int32)
        self.value = np.zeros(self.n, dtype=np.float64)
        self.amp = np.ones(self.n, dtype=np.float64)
        self.freq = np.ones(self.n, dtype=np.float64)
        self.phase = np.zeros(self.n, dtype=np.float64)
        for i in range(self.n):
            self._resample(i)

    def _is_spin(self, index: int) -> bool:
        return index % 2 == 1

    def _resample(self, index: int) -> None:
        spin = self._is_spin(index)
        if self.kind == "sine":
            self.mode[index] = 1
        elif self.kind == "jerky":
            self.mode[index] = 0
        else:
            self.mode[index] = int(self.rng.integers(0, 2))

        if self.mode[index] == 0:
            if spin and self.rng.random() < 0.5:
                self.value[index] = float(self.rng.choice([-1.0, 1.0])) * float(
                    self.rng.uniform(0.7, 1.0)
                )
            else:
                self.value[index] = float(self.rng.uniform(-1.0, 1.0))
            self.hold[index] = int(self.rng.integers(1, 8) if spin else self.rng.integers(4, 21))
        else:
            self.amp[index] = float(self.rng.uniform(0.55, 1.0))
            self.freq[index] = float(
                self.rng.uniform(0.8, 6.0) if spin else self.rng.uniform(0.4, 2.5)
            )
            self.phase[index] = float(self.rng.uniform(0.0, 2.0 * np.pi))
            self.hold[index] = int(self.rng.integers(5, 31) if spin else self.rng.integers(20, 81))

    def __call__(self) -> np.ndarray:
        action = np.empty(self.n, dtype=np.float64)
        for i in range(self.n):
            if self.hold[i] <= 0:
                self._resample(i)
            self.hold[i] -= 1
            if self.mode[i] == 0:
                action[i] = self.value[i]
            else:
                action[i] = self.amp[i] * np.sin(
                    2.0 * np.pi * self.freq[i] * self.t + self.phase[i]
                )
        self.t += CONTROL_DT
        return np.clip(action, -1.0, 1.0).astype(np.float32)


class BallForce:
    """Random planar pushes, refreshed often, always non-zero while the ball is on the table."""

    def __init__(self, rng: np.random.Generator, scale: float = 1.0) -> None:
        self.rng = rng
        self.scale = scale
        self.planar = np.zeros(2, dtype=np.float64)
        self.hold = 0

    def update(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        wrench = np.zeros(6, dtype=np.float64)
        # Leave an airborne ball alone so the push does not launch it.
        if pos[2] > 0.05:
            return wrench

        speed = float(np.hypot(vel[0], vel[1]))
        if self.hold <= 0 or speed < 0.25:
            if speed < 0.25:
                mag = float(self.rng.uniform(0.12, 0.30)) * self.scale
                self.hold = int(self.rng.integers(5, 16))
            else:
                mag = float(self.rng.uniform(0.04, 0.16)) * self.scale
                self.hold = int(self.rng.integers(10, 41))
            theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
            self.planar[0] = mag * np.cos(theta)
            self.planar[1] = mag * np.sin(theta)
        self.hold -= 1

        wrench[0] = self.planar[0]
        wrench[1] = self.planar[1]
        # Nudge back toward open field when the ball is against a boundary.
        # Applied on a copy so it does not accumulate into the stored push.
        if abs(pos[0]) > 0.45:
            wrench[0] -= 0.06 * float(np.sign(pos[0]))
        if abs(pos[1]) > 0.24:
            wrench[1] -= 0.06 * float(np.sign(pos[1]))
        return wrench


def _respawn_ball(env: FoosballEnv, rng: np.random.Generator) -> None:
    """Drop the ball in a gap between rods. Rod state is left as-is."""
    ball_r = float(env.model.geom_size[env._ball_geom_id][0])
    adr, dadr = env._ball_qadr, env._ball_vadr
    xy_x = float(rng.choice(SPAWN_X))
    xy_y = float(rng.uniform(-0.22, 0.22))
    env.data.qpos[adr : adr + 3] = [xy_x, xy_y, ball_r]
    env.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[dadr : dadr + 6] = 0.0
    env.data.qvel[dadr] = float(rng.uniform(-0.4, 0.4))
    env.data.qvel[dadr + 1] = float(rng.uniform(-0.4, 0.4))
    mujoco.mj_forward(env.model, env.data)


def _needs_respawn(env: FoosballEnv, stall_steps: int) -> bool:
    pos = env._ball_pos()
    if env._oob(pos):
        return True
    if env._in_goal(pos, env._goal_home_pos, env._goal_home_size):
        return True
    if env._in_goal(pos, env._goal_away_pos, env._goal_away_size):
        return True
    return stall_steps >= 50


def _save_chunk(
    path: Path,
    state: np.ndarray,
    action: np.ndarray,
    next_state: np.ndarray,
    ball_force: np.ndarray,
    n: int,
) -> None:
    np.savez_compressed(
        path,
        state=np.ascontiguousarray(state[:n]),
        action=np.ascontiguousarray(action[:n]),
        next_state=np.ascontiguousarray(next_state[:n]),
        ball_force=np.ascontiguousarray(ball_force[:n]),
    )


def collect(args: argparse.Namespace) -> Path:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("chunk_*.npz"):
        stale.unlink()

    rng = np.random.default_rng(args.seed)
    env = FoosballEnv(
        away_policy="none",
        reset_mode="random",
        max_episode_steps=10**9,
    )
    if abs(env.frame_skip * float(env.model.opt.timestep) - CONTROL_DT) > 1e-9:
        raise RuntimeError("Control period does not match the model timestep and frame skip.")

    env.reset(seed=args.seed)
    policy = RodExplorationPolicy(rng, kind=args.policy)
    kicker = BallForce(rng, scale=args.force_scale)

    chunk = args.chunk_size
    state_buf = np.empty((chunk, OBS_DIM), dtype=np.float32)
    action_buf = np.empty((chunk, ACTION_FULL), dtype=np.float32)
    next_buf = np.empty((chunk, OBS_DIM), dtype=np.float32)
    force_buf = np.empty((chunk, 3), dtype=np.float32)

    filled = 0
    collected = 0
    chunk_id = 0
    respawns = 0
    nan_resets = 0
    stall = 0
    speed_sum = 0.0
    files: list[str] = []
    t0 = time.perf_counter()

    state = env._get_obs()
    try:
        while collected < args.steps:
            action = policy()
            pos = env._ball_pos()
            vel = env._ball_vel()
            wrench = kicker.update(pos, vel)
            env.data.xfrc_applied[env._ball_body_id] = wrench
            env._set_ctrl(action[:ACTION_DIM], action[ACTION_DIM:])

            for _ in range(env.frame_skip):
                mujoco.mj_step(env.model, env.data)

            next_state = env._get_obs()
            if not np.isfinite(next_state).all():
                nan_resets += 1
                env.reset(seed=args.seed + nan_resets)
                state = env._get_obs()
                stall = 0
                continue

            state_buf[filled] = state
            action_buf[filled] = action
            next_buf[filled] = next_state
            force_buf[filled] = wrench[:3]
            filled += 1
            collected += 1

            speed = float(np.hypot(next_state[3], next_state[4]))
            speed_sum += speed
            stall = stall + 1 if speed < 0.05 else 0

            if _needs_respawn(env, stall):
                _respawn_ball(env, rng)
                respawns += 1
                stall = 0
                state = env._get_obs()
            else:
                state = next_state

            if filled == chunk or collected == args.steps:
                path = out / f"chunk_{chunk_id:05d}.npz"
                _save_chunk(path, state_buf, action_buf, next_buf, force_buf, filled)
                files.append(path.name)
                chunk_id += 1
                filled = 0

            if collected % args.log_every == 0 or collected == args.steps:
                elapsed = time.perf_counter() - t0
                rate = collected / max(elapsed, 1e-6)
                print(
                    f"collected {collected}/{args.steps}  "
                    f"respawns={respawns}  "
                    f"mean_ball_speed={speed_sum / collected:.2f} m/s  "
                    f"{rate:.0f} steps/s"
                )
    finally:
        env.close()

    meta = {
        "env_version": ENV_VERSION,
        "steps": collected,
        "seed": args.seed,
        "policy": args.policy,
        "force_scale": args.force_scale,
        "control_dt": CONTROL_DT,
        "frame_skip": env.frame_skip,
        "state_dim": OBS_DIM,
        "action_dim": ACTION_FULL,
        "state_layout": (
            "ball xyz (m), ball linear vel (m/s), "
            "8 rods x (slide m, sin(spin), cos(spin), slide vel m/s, spin vel rad/s) "
            "home gk/def/mid/fwd then away, "
            "ball-to-home-goal xy (m), ball-to-away-goal xy (m)"
        ),
        "action_layout": (
            "home then away; each team gk, def, mid, fwd as slide, spin; "
            "values in [-1, 1] scaled by v_slide_max and w_spin_max"
        ),
        "v_slide_max": env.v_slide_max,
        "w_spin_max": env.w_spin_max,
        "ball_force_layout": "world-frame force on the ball (N), xyz, held for the control step",
        "ball_respawns": respawns,
        "nan_resets": nan_resets,
        "files": files,
        "arrays": ["state", "action", "next_state", "ball_force"],
    }
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {collected} transitions to {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Log random foosball exploration transitions")
    parser.add_argument("--steps", type=int, default=100_000, help="Control steps to record")
    parser.add_argument("--output", type=str, default="runs/exploration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=["mixed", "sine", "jerky"], default="mixed")
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument(
        "--force-scale",
        type=float,
        default=1.0,
        help="Multiplier on the random ball force",
    )
    parser.add_argument("--log-every", type=int, default=10_000)
    args = parser.parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be positive")
    collect(args)


if __name__ == "__main__":
    main()
