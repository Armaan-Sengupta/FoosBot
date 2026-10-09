#!/usr/bin/env python3
"""Open the table in the MuJoCo viewer.

On launch, Reload, and Reset the ball drops from above the table and is given a
push toward the left or right side at random.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "sim" / "mujoco_models" / "table_v1.xml"
DROP_Z = 0.35

_rng = np.random.default_rng()
_prev_time: float | None = None
_orig_step = mujoco.mj_step


def drop_ball(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Place the ball above the field and shove it toward one side wall."""
    mujoco.mj_resetData(model, data)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    qadr = int(model.jnt_qposadr[joint])
    vadr = int(model.jnt_dofadr[joint])
    side = float(_rng.choice((-1.0, 1.0)))
    data.qpos[qadr : qadr + 7] = (
        float(_rng.uniform(-0.06, 0.06)),
        float(_rng.uniform(-0.04, 0.04)),
        DROP_Z,
        1.0,
        0.0,
        0.0,
        0.0,
    )
    data.qvel[vadr] = float(_rng.uniform(-0.25, 0.25))
    data.qvel[vadr + 1] = side * float(_rng.uniform(0.7, 1.1))


def _step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    global _prev_time
    # Reset (Backspace) restores the keyframe and rewinds data.time.
    if _prev_time is not None and float(data.time) < _prev_time:
        drop_ball(model, data)
    _orig_step(model, data)
    _prev_time = float(data.time)


def _load() -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    global _prev_time
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    drop_ball(model, data)
    mujoco.mj_forward(model, data)
    _prev_time = float(data.time)
    return model, data, str(MODEL_PATH)


def main() -> None:
    mujoco.mj_step = _step
    print("Dropping the ball from above the table. Reload or Reset for a new side.")
    mujoco.viewer.launch(loader=_load)


if __name__ == "__main__":
    main()
