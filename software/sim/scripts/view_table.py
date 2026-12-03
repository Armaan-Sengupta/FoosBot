#!/usr/bin/env python3
"""Open a foosball table model in the interactive MuJoCo viewer.

Supports ``--model v2|v1|single_rod`` (default ``v2``), named camera selection
(``top_angled`` by default with clean fallback to the free camera), and
interactive ball drops (press ``Enter`` to drop a new ball, ``Esc`` or ``[``/``]``
to switch cameras, ``Space`` to pause/resume, or ``Backspace`` to reset and drop).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from sim.physics.visual_actuators import (
    CAMERA_PRESETS,
    VisualActuatorScene,
    apply_camera_preset,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "sim" / "mujoco_models"
MODEL_PATHS: dict[str, Path] = {
    "v2": MODELS_DIR / "table_v2.xml",
    "v1": MODELS_DIR / "table_v1.xml",
    "single_rod": MODELS_DIR / "table_single_rod.xml",
}
DROP_Z = 0.35
DROP_Z = 0.22
KEY_ENTER = 257  # GLFW_KEY_ENTER (unbound in MuJoCo Simulate)
KEY_KP_ENTER = 335  # GLFW_KEY_KP_ENTER
KEY_SPACE = ord(" ")

_rng = np.random.default_rng()


def resolve_model_path(model_name: str) -> Path:
    """Resolve ``v2``, ``v1``, or ``single_rod`` to an existing MJCF XML path."""
    key = model_name.strip().lower()
    if key not in MODEL_PATHS:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {tuple(MODEL_PATHS)}")
    path = MODEL_PATHS[key]
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path


def resolve_camera_id(model: mujoco.MjModel, camera_name: str | None) -> int:
    """Return fixed camera ID for ``camera_name``, or ``-1`` for free camera."""
    if camera_name is None or camera_name.strip().lower() in ("", "free", "default"):
        return -1
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    return int(cam_id)


def drop_ball(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator | None = None) -> None:
    """Place the ball above midfield and push it toward a random side wall."""
    gen = rng or _rng
    mujoco.mj_resetData(model, data)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    qadr = int(model.jnt_qposadr[joint])
    vadr = int(model.jnt_dofadr[joint])
    side = float(gen.choice((-1.0, 1.0)))
    data.qpos[qadr : qadr + 7] = (
        float(gen.uniform(-0.06, 0.06)),
        float(gen.uniform(-0.04, 0.04)),
        DROP_Z,
        1.0,
        0.0,
        0.0,
        0.0,
    )
    data.qvel[vadr] = float(gen.uniform(-0.25, 0.25))
    data.qvel[vadr + 1] = side * float(gen.uniform(0.7, 1.1))
    mujoco.mj_forward(model, data)


def configure_camera(cam: mujoco.MjvCamera, model: mujoco.MjModel, camera_name: str | None) -> int:
    """Configure ``cam`` to ``camera_name`` if present, else fall back to free."""
    cam_id = resolve_camera_id(model, camera_name)
    if cam_id >= 0:
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cam_id
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.fixedcamid = -1
    return cam_id


def handle_key(keycode: int, state: dict[str, bool]) -> None:
    """Handle custom viewer keys without colliding with MuJoCo A-Z shortcuts."""
    if keycode in (KEY_ENTER, KEY_KP_ENTER):
        state["drop_requested"] = True
    elif keycode == KEY_SPACE:
        state["paused"] = not state["paused"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive MuJoCo foosball table viewer.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_PATHS.keys()),
        default="v2",
        help="Table XML variant to load (default: v2).",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="top_angled",
        help="Named camera to select on launch, or 'free' (default: top_angled).",
    )
    parser.add_argument(
        "--no-drop",
        action="store_true",
        help="Leave the ball resting at center instead of dropping it on launch.",
    )
    parser.add_argument(
        "--actuators",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overlay 3D CAD actuators (default: enabled for v2, disabled otherwise).",
    )
    parser.add_argument(
        "--camera-preset",
        choices=tuple(CAMERA_PRESETS),
        default=None,
        help="Named free-camera framing preset (top_angled|showcase|actuator_closeup|broadcast).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_path = resolve_model_path(args.model)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    if not args.no_drop:
        drop_ball(model, data)
    else:
        mujoco.mj_forward(model, data)

    use_actuators = (args.model == "v2") if args.actuators is None else bool(args.actuators)
    vis_scene = VisualActuatorScene(model_path) if use_actuators else None
    display_model = vis_scene.model if vis_scene is not None else model
    display_data = vis_scene.sync(data) if vis_scene is not None else data

    from mujoco import viewer as mj_viewer

    state = {
        "drop_requested": False,
        "paused": False,
    }

    def _on_key(keycode: int) -> None:
        handle_key(keycode, state)

    print(
        f"Viewing {args.model} ({model_path.name}, actuators={'on' if use_actuators else 'off'}). "
        "Keys: [Enter] drop ball, [Esc] free camera, [[]/[]] cycle cameras, [Space] pause, [Backspace] reset."
    )
    with mj_viewer.launch_passive(display_model, display_data, key_callback=_on_key) as viewer:
        if args.camera_preset is not None:
            apply_camera_preset(viewer.cam, display_model, args.camera_preset)
        else:
            configure_camera(viewer.cam, display_model, args.camera)
        prev_time = float(display_data.time)
        dt = float(model.opt.timestep)

        while viewer.is_running():
            step_start = time.perf_counter()
            with viewer.lock():
                if state["drop_requested"] or float(display_data.time) < prev_time:
                    state["drop_requested"] = False
                    drop_ball(model, data)
                    if vis_scene is not None:
                        vis_scene.sync(data)

                if not state["paused"]:
                    # Advance roughly one display frame (~16 ms) per sync cycle.
                    steps = max(1, int(round(1.0 / (60.0 * dt))))
                    for _ in range(steps):
                        mujoco.mj_step(model, data)
                    if vis_scene is not None:
                        vis_scene.sync(data)

                prev_time = float(display_data.time)
            viewer.sync()

            elapsed = time.perf_counter() - step_start
            remaining = (1.0 / 60.0) - elapsed
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
