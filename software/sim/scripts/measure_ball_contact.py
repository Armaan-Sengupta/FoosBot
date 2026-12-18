#!/usr/bin/env python3
"""Headless ball contact check for the foosball MuJoCo models.

Drop, wall, and rollout numbers for the contact parameters in
``sim/physics/table_spec.py``. Run from anywhere:

    python software/sim/scripts/measure_ball_contact.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "sim" / "mujoco_models"
DROP_HEIGHT = 0.20
RADIUS_FALLBACK = 0.018


def _ids(model: mujoco.MjModel) -> tuple[int, int, int, float]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    radius = float(model.geom_size[geom][0]) if geom >= 0 else RADIUS_FALLBACK
    return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]), body, radius


def _reset(model, qp, qv, pos, vel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[qp : qp + 3] = pos
    data.qpos[qp + 3 : qp + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qvel[qv : qv + 6] = vel
    mujoco.mj_forward(model, data)
    return data


def _vel(model, data, body) -> tuple[np.ndarray, np.ndarray]:
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
    return vel[3:], vel[:3]


def _warn_count(data: mujoco.MjData) -> int:
    total = 0
    for name in ("mjWARN_BADQACC", "mjWARN_BADQVEL", "mjWARN_BADQPOS"):
        total += int(data.warning[getattr(mujoco.mjtWarning, name)].number)
    return total


def drop(model, qp, qv, body, radius) -> dict:
    data = _reset(model, qp, qv, (0.0, 0.06, radius + DROP_HEIGHT), (0, 0, 0, 0, 0, 0))
    phase = "down"
    apexes: list[float] = []
    min_z = 1e9
    nan = False
    for _ in range(int(1.6 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        z = float(data.qpos[qp + 2])
        lin, _ = _vel(model, data, body)
        vz = float(lin[2])
        if not np.isfinite(z) or not np.isfinite(vz):
            nan = True
            break
        min_z = min(min_z, z)
        if phase == "down" and vz > 0.0 and z < radius + 0.02:
            phase = "up"
        elif phase == "up" and vz <= 0.0:
            apexes.append(z - radius)
            phase = "down"
        if len(apexes) >= 3:
            break
    height = apexes[0] if apexes else None
    return {
        "cor": None if height is None else round(math.sqrt(max(height, 0.0) / DROP_HEIGHT), 3),
        "height_ratio": None if height is None else round(height / DROP_HEIGHT, 3),
        "apex_cm": [round(a * 100.0, 2) for a in apexes],
        "pen_mm": round((radius - min_z) * 1000.0, 2),
        "nan": nan,
        "warn": _warn_count(data),
    }


def coast(model, qp, qv, body, radius, speed: float) -> dict:
    """Roll +x from the left sideline, between the figures, until nearly stopped."""
    x0, y0 = -0.50, 0.06
    data = _reset(model, qp, qv, (x0, y0, radius + 0.001), (speed, 0, 0, 0, 0, 0))
    slips: dict[float, float] = {}
    min_z = 1e9
    stopped = None
    hit = None
    nan = False
    for _ in range(int(5.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        pos = data.qpos[qp : qp + 3]
        lin, ang = _vel(model, data, body)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(lin)):
            nan = True
            break
        min_z = min(min_z, float(pos[2]))
        v = float(np.linalg.norm(lin[:2]))
        slip = np.array([lin[0] - ang[1] * radius, lin[1] + ang[0] * radius])
        ratio = float(np.linalg.norm(slip) / max(v, 1e-6))
        t = float(data.time)
        for mark in (0.05, 0.15):
            if mark not in slips and t >= mark:
                slips[mark] = round(ratio, 3)
        if abs(float(pos[1])) > 0.30 or float(pos[0]) > 0.55 or float(pos[0]) < -0.55:
            hit = "boundary"
            break
        if v < 0.05 and t > 0.08:
            stopped = float(np.hypot(pos[0] - x0, pos[1] - y0))
            break
    lin, _ = _vel(model, data, body)
    return {
        "rollout_m": None if stopped is None else round(stopped, 3),
        "hit": hit,
        "final_v": round(float(np.linalg.norm(lin[:2])), 3),
        "slip_50ms": slips.get(0.05),
        "slip_150ms": slips.get(0.15),
        "pen_mm": round((radius - min_z) * 1000.0, 2),
        "nan": nan,
        "warn": _warn_count(data),
    }


def wall(model, qp, qv, body, radius, speed: float = 2.0) -> dict:
    """Roll +y into the side rail and report the horizontal rebound ratio."""
    data = _reset(model, qp, qv, (0.0, -0.05, radius + 0.001), (0.0, speed, 0, 0, 0, 0))
    gate = 0.34 - radius - 0.012
    phase = "in"
    impact = rebound = None
    y_hit = None
    stopped = None
    min_z = 1e9
    max_z = 0.0
    nan = False
    for _ in range(int(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        y = float(data.qpos[qp + 1])
        lin, _ = _vel(model, data, body)
        if not np.isfinite(y) or not np.all(np.isfinite(lin)):
            nan = True
            break
        z = float(data.qpos[qp + 2])
        min_z = min(min_z, z)
        max_z = max(max_z, z)
        vy = float(lin[1])
        v = float(np.linalg.norm(lin[:2]))
        if phase == "in" and y >= gate and vy > 0.0:
            impact = vy
            y_hit = y
            phase = "out"
        elif phase == "out" and vy < 0.0 and y < gate:
            rebound = abs(vy)
            phase = "done"
        elif phase == "done" and v < 0.05:
            stopped = abs(y_hit - y)
            break
    return {
        "rebound_ratio": None if not impact or rebound is None else round(rebound / impact, 3),
        "impact": None if impact is None else round(impact, 3),
        "rebound": None if rebound is None else round(rebound, 3),
        "pop_mm": round((max_z - radius) * 1000.0, 1),
        "rollout_m": None if stopped is None else round(stopped, 3),
        "pen_mm": round((radius - min_z) * 1000.0, 2),
        "nan": nan,
        "warn": _warn_count(data),
    }


def player(model, qp, qv, body, radius, speed: float = 2.0) -> dict:
    """Drive the ball into the stationary home goalkeeper from the open field."""
    data = _reset(model, qp, qv, (-0.35, 0.0, radius + 0.001), (-speed, 0, 0, 0, 0, 0))
    impact = rebound = None
    min_z = 1e9
    nan = False
    for _ in range(int(0.8 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        x = float(data.qpos[qp])
        lin, _ = _vel(model, data, body)
        if not np.isfinite(x) or not np.all(np.isfinite(lin)):
            nan = True
            break
        min_z = min(min_z, float(data.qpos[qp + 2]))
        vx = float(lin[0])
        if impact is None and x < -0.48 and vx < 0.0:
            impact = abs(vx)
        elif impact is not None and rebound is None and vx > 0.05:
            rebound = vx
            break
    return {
        "rebound_ratio": None if not impact or rebound is None else round(rebound / impact, 3),
        "impact": None if impact is None else round(impact, 3),
        "rebound": None if rebound is None else round(rebound, 3),
        "pen_mm": round((radius - min_z) * 1000.0, 2),
        "nan": nan,
        "warn": _warn_count(data),
    }


def stress(model, qp, qv, body, radius, seed: int = 0) -> dict:
    """Three seconds of a bouncing ball plus random rod commands."""
    rng = np.random.default_rng(seed)
    data = _reset(model, qp, qv, (0.1, 0.08, radius + 0.12), (1.2, -0.8, 0.0, 0, 0, 0))
    min_z = 1e9
    max_abs = 0.0
    nan = False
    n = int(3.0 / model.opt.timestep)
    for i in range(n):
        if model.nu:
            data.ctrl[:] = rng.uniform(-0.4, 0.4, size=model.nu)
        mujoco.mj_step(model, data)
        pos = data.qpos[qp : qp + 3]
        lin, _ = _vel(model, data, body)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(lin)) or not np.all(np.isfinite(data.qpos)):
            nan = True
            break
        min_z = min(min_z, float(pos[2]))
        max_abs = max(max_abs, float(np.max(np.abs(lin))))
        if i % int(0.5 / model.opt.timestep) == 0:
            data.ctrl[:] = rng.uniform(-1.0, 1.0, size=model.nu)
    return {
        "nan": nan,
        "pen_mm": round((radius - min_z) * 1000.0, 2),
        "max_speed": round(max_abs, 2),
        "warn": _warn_count(data),
        "steps": n if not nan else i,
    }


def report(path: Path) -> int:
    model = mujoco.MjModel.from_xml_path(str(path))
    qp, qv, body, radius = _ids(model)
    print(f"\n===== {path.name}  dt={model.opt.timestep} viscosity={model.opt.viscosity:g}")
    results = {
        "drop_20cm": drop(model, qp, qv, body, radius),
        "coast_1.5mps": coast(model, qp, qv, body, radius, 1.5),
        "coast_3.0mps": coast(model, qp, qv, body, radius, 3.0),
        "wall_2mps": wall(model, qp, qv, body, radius),
        "player_2mps": player(model, qp, qv, body, radius),
        "stress_3s": stress(model, qp, qv, body, radius),
    }
    failed = False
    for name, row in results.items():
        print(f"  {name}: {row}")
        if row.get("nan") or row.get("warn", 0) > 0 or row.get("pen_mm", 0) > 5.0:
            failed = True
    return 1 if failed else 0


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]] or [
        MODELS / "table_v2.xml",
        MODELS / "table_single_rod.xml",
        MODELS / "table_v1.xml",
    ]
    status = 0
    for path in paths:
        status |= report(path)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
