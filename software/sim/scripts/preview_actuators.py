#!/usr/bin/env python3
"""Render or interactively inspect the 3D CAD visual actuator overlay."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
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

ROD_SLIDE_LIMITS: dict[str, float] = {
    "gk": 0.11,
    "def": 0.185,
    "mid": 0.08,
    "fwd": 0.12,
}


def _set_rod_slides(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    slides: dict[str, float],
    spins: dict[str, float] | None = None,
) -> None:
    mujoco.mj_resetData(model, data)
    for rod_name, val in slides.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{rod_name}_slide")
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = float(val)
    if spins:
        for rod_name, val in spins.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{rod_name}_spin")
            if jid >= 0:
                data.qpos[int(model.jnt_qposadr[jid])] = float(val)
    mujoco.mj_forward(model, data)


def _render_view(
    renderer: mujoco.Renderer,
    vis_scene: VisualActuatorScene,
    base_data: mujoco.MjData,
    *,
    preset: str | None = None,
    lookat: tuple[float, float, float] | None = None,
    distance: float | None = None,
    elevation: float | None = None,
    azimuth: float | None = None,
) -> np.ndarray:
    vis_data = vis_scene.sync(base_data)
    cam = mujoco.MjvCamera()
    if preset is not None:
        apply_camera_preset(
            cam,
            vis_scene.model,
            preset,
            distance=distance,
            elevation=elevation,
            azimuth=azimuth,
        )
    else:
        mujoco.mjv_defaultFreeCamera(vis_scene.model, cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.fixedcamid = -1
        cam.lookat[:] = lookat or (0.0, -0.22, 0.02)
        cam.distance = float(distance if distance is not None else 1.5)
        cam.elevation = float(elevation if elevation is not None else -35.0)
        cam.azimuth = float(azimuth if azimuth is not None else 75.0)
    renderer.update_scene(vis_data, camera=cam)
    return renderer.render().copy()


def render_verification_png(
    base_model: mujoco.MjModel,
    base_data: mujoco.MjData,
    vis_scene: VisualActuatorScene,
    out_png: Path,
) -> None:
    """Render a 2x2 diagnostic grid inspecting scale, detail, clearance, and extreme stroke."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    renderer = mujoco.Renderer(vis_scene.model, height=540, width=800)
    try:
        # Panel 1: showcase 3/4 view at neutral
        _set_rod_slides(base_model, base_data, {})
        img_showcase = _render_view(renderer, vis_scene, base_data, preset="showcase")

        # Panel 2: actuator closeup at slight offset
        _set_rod_slides(
            base_model,
            base_data,
            {"home_gk": 0.04, "home_def": -0.05, "home_mid": 0.03, "home_fwd": -0.04},
        )
        img_closeup = _render_view(renderer, vis_scene, base_data, preset="actuator_closeup")

        # Panel 3: top-down clearance check on home_gk and home_def
        _set_rod_slides(
            base_model,
            base_data,
            {"home_gk": 0.0, "home_def": 0.0, "home_mid": 0.0, "home_fwd": 0.0},
        )
        img_top = _render_view(
            renderer,
            vis_scene,
            base_data,
            lookat=(-0.22, -0.56, 0.00),
            distance=0.95,
            elevation=-88.0,
            azimuth=90.0,
        )

        # Panel 4: extreme stroke test (def at +0.185 toward wall, gk at -0.11 toward idler)
        _set_rod_slides(
            base_model,
            base_data,
            {"home_gk": -0.11, "home_def": +0.185, "home_mid": -0.08, "home_fwd": +0.12},
            spins={"home_def": 1.2, "home_gk": -0.8},
        )
        img_extreme = _render_view(
            renderer,
            vis_scene,
            base_data,
            lookat=(-0.20, -0.56, 0.00),
            distance=1.08,
            elevation=-28.0,
            azimuth=48.0,
        )
    finally:
        renderer.close()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    panels = [
        (img_showcase, "1. Showcase 3/4 View (Neutral Rods)"),
        (img_closeup, "2. Actuator Close-Up (Rails, Belts, Motors, ODrives)"),
        (img_top, "3. Top-Down Clearance (Goalkeeper Mirrored Left vs Defense)"),
        (img_extreme, "4. Extreme Stroke Test (Defense +0.185 m, Goalkeeper -0.11 m)"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved verification PNG: {out_png}", flush=True)


def render_sweep_gif(
    base_model: mujoco.MjModel,
    base_data: mujoco.MjData,
    vis_scene: VisualActuatorScene,
    out_gif: Path,
    *,
    preset: str = "showcase",
    n_frames: int = 60,
    fps: int = 24,
) -> None:
    """Render a smooth sinusoidal stroke+spin sweep GIF across all actuated rods."""
    from PIL import Image

    renderer = mujoco.Renderer(vis_scene.model, height=480, width=720)
    frames: list[np.ndarray] = []
    try:
        for i in range(n_frames):
            phase = 2.0 * np.pi * (i / n_frames)
            slides = {
                f"home_{role}": lim * np.sin(phase + idx * 0.7)
                for idx, (role, lim) in enumerate(ROD_SLIDE_LIMITS.items())
            }
            spins = {
                f"home_{role}": 1.5 * np.sin(2.0 * phase + idx * 0.5)
                for idx, role in enumerate(ROD_SLIDE_LIMITS)
            }
            _set_rod_slides(base_model, base_data, slides, spins=spins)
            frames.append(_render_view(renderer, vis_scene, base_data, preset=preset))
    finally:
        renderer.close()

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(f).quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for f in frames
    ]
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(20, int(round(1000.0 / max(1, fps)))),
        loop=0,
    )
    print(f"Saved sweep GIF: {out_gif}", flush=True)


def run_interactive(
    base_model: mujoco.MjModel,
    base_data: mujoco.MjData,
    vis_scene: VisualActuatorScene,
    *,
    preset: str = "showcase",
) -> None:
    """Launch an interactive passive viewer sweeping the rods smoothly."""
    from mujoco import viewer as mj_viewer

    vis_data = vis_scene.sync(base_data)
    with mj_viewer.launch_passive(vis_scene.model, vis_data) as viewer:
        apply_camera_preset(viewer.cam, vis_scene.model, preset)
        t0 = time.perf_counter()
        while viewer.is_running():
            t = time.perf_counter() - t0
            with viewer.lock():
                slides = {
                    f"home_{role}": lim * np.sin(1.6 * t + idx * 0.7)
                    for idx, (role, lim) in enumerate(ROD_SLIDE_LIMITS.items())
                }
                spins = {
                    f"home_{role}": 2.0 * np.sin(2.4 * t + idx * 0.5)
                    for idx, role in enumerate(ROD_SLIDE_LIMITS)
                }
                _set_rod_slides(base_model, base_data, slides, spins=spins)
                vis_scene.sync(base_data)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview the 3D CAD visual actuator overlay.")
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), default="v2", help="Table XML variant (default: v2).")
    parser.add_argument("--teams", nargs="+", default=["home"], help="Teams to outfit with actuators (default: home).")
    parser.add_argument("--no-belt", action="store_true", help="Omit the timing belt geometry.")
    parser.add_argument(
        "--camera-preset",
        choices=tuple(CAMERA_PRESETS),
        default="showcase",
        help="Camera preset for GIF/interactive mode (default: showcase).",
    )
    parser.add_argument("--out-png", type=str, default=None, help="Output 2x2 verification PNG path.")
    parser.add_argument("--out-gif", type=str, default=None, help="Output animated stroke-sweep GIF path.")
    parser.add_argument("--interactive", action="store_true", help="Open interactive passive MuJoCo viewer.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    xml_path = MODEL_PATHS[args.model]
    base_model = mujoco.MjModel.from_xml_path(str(xml_path))
    base_data = mujoco.MjData(base_model)
    vis_scene = VisualActuatorScene(
        xml_path,
        teams=tuple(args.teams),
        show_belt=not args.no_belt,
    )

    if args.out_png:
        render_verification_png(base_model, base_data, vis_scene, Path(args.out_png))
    if args.out_gif:
        render_sweep_gif(
            base_model,
            base_data,
            vis_scene,
            Path(args.out_gif),
            preset=args.camera_preset,
        )
    if args.interactive or (not args.out_png and not args.out_gif):
        run_interactive(base_model, base_data, vis_scene, preset=args.camera_preset)


if __name__ == "__main__":
    main()
