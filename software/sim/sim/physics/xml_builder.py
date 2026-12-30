"""Procedural MJCF generator for table_v2 and table_single_rod models."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from sim.physics.table_spec import (
    DEFAULT_PHYSICS_CONFIG,
    DEFAULT_TABLE_SPEC,
    PhysicsConfig,
    RodSpec,
    TableSpec,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "mujoco_models"


@dataclass(frozen=True)
class CornerWedgePose:
    """World pose and half-sizes for a tilted box corner ramp."""

    name: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    xyaxes: tuple[float, float, float, float, float, float]


def _fmt(vals: Iterable[float], precision: int = 6) -> str:
    return " ".join(f"{v:.{precision}g}" for v in vals)


def _fmt_fixed(vals: Iterable[float], decimals: int = 6) -> str:
    return " ".join(f"{v:.{decimals}f}" for v in vals)


def compute_corner_wedges(spec: TableSpec = DEFAULT_TABLE_SPEC) -> tuple[CornerWedgePose, ...]:
    """Compute MJX-friendly tilted box poses for all four 7-degree corner wedges.

    Each wedge's top face sits on the exact plane passing through (0, 0, h) at
    the inner wall corner and meeting z=0 along the 0.15 m hypotenuse, with
    box bounds tucked cleanly inside the cabinet wall thickness.
    """
    angle = math.radians(spec.corner_ramp_angle_deg)
    h_corner = math.tan(angle) * spec.corner_ramp_leg / math.sqrt(2.0)

    hx = 0.5 * (spec.corner_ramp_x_max - spec.corner_ramp_x_min)
    hy = spec.corner_ramp_half_width
    hz = spec.corner_ramp_half_thickness
    x_center = 0.5 * (spec.corner_ramp_x_min + spec.corner_ramp_x_max)

    corners = (
        (-1, -1, "ramp_nn"),
        (-1, 1, "ramp_np"),
        (1, -1, "ramp_pn"),
        (1, 1, "ramp_pp"),
    )
    wedges: list[CornerWedgePose] = []
    for sx, sy, name in corners:
        dx = -float(sx) / math.sqrt(2.0)
        dy = -float(sy) / math.sqrt(2.0)

        x_axis = np.array([dx * math.cos(angle), dy * math.cos(angle), -math.sin(angle)])
        z_axis = np.array([dx * math.sin(angle), dy * math.sin(angle), math.cos(angle)])
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        corner_top = np.array([sx * spec.half_x, sy * spec.half_y, h_corner])
        box_center = corner_top + x_center * x_axis - hz * z_axis

        wedges.append(
            CornerWedgePose(
                name=name,
                size=(hx, hy, hz),
                pos=(float(box_center[0]), float(box_center[1]), float(box_center[2])),
                xyaxes=(
                    float(x_axis[0]),
                    float(x_axis[1]),
                    float(x_axis[2]),
                    float(y_axis[0]),
                    float(y_axis[1]),
                    float(y_axis[2]),
                ),
            )
        )
    return tuple(wedges)


def _render_rod_xml(rod: RodSpec, spec: TableSpec) -> list[str]:
    hub_y = -spec.carriage_hub_y_offset if rod.team == "home" else spec.carriage_hub_y_offset
    lines = [
        f'    <body name="{rod.body_name}" pos="{rod.x:.3f} 0 {spec.rod_z:.6f}">',
        f'      <joint name="{rod.slide_joint_name}" class="slide" range="{-rod.slide_limit:g} {rod.slide_limit:g}"/>',
        f'      <joint name="{rod.spin_joint_name}" class="spin"/>',
        f'      <geom class="rod" fromto="0 {-spec.rod_half_length:g} 0 0 {spec.rod_half_length:g} 0"/>',
        f'      <geom name="{rod.name}_carriage_hub" class="carriage_hub" pos="0 {hub_y:g} 0"/>',
    ]
    player_cls = "player" if rod.team == "home" else "player_away"
    foot_cls = "foot" if rod.team == "home" else "foot_away"
    foot_x = rod.foot_x_sign * spec.foot_x_offset
    for idx, py in enumerate(rod.player_ys):
        lines.append(
            f'      <geom name="{rod.name}_p{idx}" class="{player_cls}" '
            f'fromto="0 {py:g} 0 0 {py:g} {spec.player_leg_z:.6f}"/>'
        )
    for idx, py in enumerate(rod.player_ys):
        lines.append(
            f'      <geom name="{rod.name}_p{idx}_foot" class="{foot_cls}" '
            f'pos="{foot_x:g} {py:g} {spec.foot_z:.6f}"/>'
        )
    lines.append("    </body>")
    return lines


def build_xml_string(
    variant: str = "v2",
    *,
    single_rod: bool = False,
    table: TableSpec | None = None,
    physics: PhysicsConfig | None = None,
) -> str:
    """Build an MJCF XML string for ``v2`` (8 rods) or ``single_rod`` (home GK)."""
    normalized = variant.strip().lower()
    if normalized not in ("v2", "single_rod"):
        raise ValueError(f"variant must be 'v2' or 'single_rod', got {variant!r}")
    use_single_rod = single_rod or normalized == "single_rod"
    model_name = "table_single_rod" if use_single_rod else "table_v2"

    spec = table or DEFAULT_TABLE_SPEC
    cfg = physics or DEFAULT_PHYSICS_CONFIG

    rods = spec.rods(single_rod=use_single_rod)
    act_rods = spec.actuators_order(single_rod=use_single_rod)
    wedges = compute_corner_wedges(spec)

    half_wt = 0.5 * spec.wall_thickness
    floor_bottom = -2.0 * spec.floor_half_thickness
    cabinet_top = spec.wall_height + 0.02
    side_wall_half_z = 0.5 * (cabinet_top - floor_bottom)
    side_wall_center_z = floor_bottom + side_wall_half_z
    half_gw = 0.5 * spec.goal_width
    half_gh = 0.5 * spec.goal_height
    half_gd = 0.5 * spec.goal_depth
    end_wing_half_y = 0.5 * (spec.half_y - half_gw)
    end_wing_center_y = half_gw + end_wing_half_y
    end_wing_half_z = 0.5 * (spec.goal_height - floor_bottom)
    end_wing_center_z = floor_bottom + end_wing_half_z
    top_bar_half_z = 0.5 * (cabinet_top - spec.goal_height)
    top_bar_center_z = spec.goal_height + top_bar_half_z

    wall_x_center = spec.half_x + half_wt
    wall_y_center = spec.half_y + half_wt
    side_wall_half_x = spec.half_x + spec.wall_thickness

    goal_floor_x = spec.half_x + half_gd
    goal_back_x = spec.half_x + spec.goal_depth + 0.01
    goal_site_x = spec.half_x + 0.06
    goal_pocket_mid_x = spec.half_x + spec.wall_thickness + 0.5 * (spec.goal_depth - spec.wall_thickness)
    goal_pocket_half_x = 0.5 * (spec.goal_depth - spec.wall_thickness) + 0.01

    lines: list[str] = [
        f'<!-- Foosball {model_name} generated by sim.physics.xml_builder.',
        f"     Playing surface {spec.length:.2f} m x {spec.width:.2f} m (ITSF spec),",
        f"     goal mouth {spec.goal_width:.2f} m x {spec.goal_height:.2f} m.",
        f"     Rods: {len(rods)} (solid 16 mm bars {spec.rod_mass:.2f} kg + {spec.carriage_assembly_mass:.2f} kg M8325s/carriage = {spec.translating_hardware_mass:.2f} kg translating; foot clearance {spec.foot_bottom_z * 1000:.1f} mm).",
        f"     Ball: {spec.ball_diameter * 1000:.0f} mm sphere, {spec.ball_mass * 1000:.0f} g.",
        f"     Corners: {spec.corner_ramp_angle_deg:g} deg MJX-friendly primitive box wedges. -->",
        f'<mujoco model="{model_name}">',
        '  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>',
        f'  <option timestep="{cfg.timestep:g}" gravity="{_fmt(cfg.gravity)}" '
        f'integrator="{cfg.integrator}" cone="{cfg.cone}" '
        f'ccd_iterations="{cfg.ccd_iterations}" viscosity="{cfg.viscosity:g}"/>',
        "  <visual>",
        '    <headlight ambient="0.5 0.5 0.5" diffuse="0.5 0.5 0.5" specular="0.4 0.4 0.4" active="1"/>',
        "  </visual>",
        "",
        "  <default>",
        f'    <joint damping="{cfg.joint_damping:g}" armature="{cfg.joint_armature:g}" limited="true"/>',
        '    <default class="slide">',
        f'      <joint type="slide" axis="0 1 0" damping="{cfg.slide_damping:g}" '
        f'armature="{cfg.slide_armature:g}" limited="true"/>',
        "    </default>",
        '    <default class="spin">',
        f'      <joint type="hinge" axis="0 1 0" damping="{cfg.spin_damping:g}" '
        f'armature="{cfg.spin_armature:g}" frictionloss="{cfg.spin_frictionloss:g}" '
        f'limited="{str(cfg.spin_limited).lower()}" range="{_fmt(cfg.spin_range)}"/>',
        "    </default>",
        f'    <geom friction="{_fmt(cfg.default_friction)}" solref="{_fmt(cfg.default_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        '    <default class="wall">',
        f'      <geom type="box" rgba="0.35 0.22 0.12 1" contype="1" conaffinity="1" '
        f'friction="{_fmt(cfg.wall_friction)}" solref="{_fmt(cfg.wall_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        "    </default>",
        '    <default class="player">',
        f'      <geom type="capsule" size="{spec.player_radius:g}" rgba="0.15 0.35 0.85 1" '
        f'friction="{_fmt(cfg.player_friction)}" contype="1" conaffinity="1" '
        f'mass="{spec.player_mass:g}" solref="{_fmt(cfg.player_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        "    </default>",
        '    <default class="player_away">',
        f'      <geom type="capsule" size="{spec.player_radius:g}" rgba="0.85 0.2 0.15 1" '
        f'friction="{_fmt(cfg.player_friction)}" contype="1" conaffinity="1" '
        f'mass="{spec.player_mass:g}" solref="{_fmt(cfg.player_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        "    </default>",
        '    <default class="foot">',
        f'      <geom type="box" size="{_fmt(spec.foot_half_size)}" rgba="0.15 0.35 0.85 1" '
        f'friction="{_fmt(cfg.foot_friction)}" contype="1" conaffinity="1" '
        f'mass="{spec.foot_mass:g}" solref="{_fmt(cfg.player_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        "    </default>",
        '    <default class="foot_away">',
        f'      <geom type="box" size="{_fmt(spec.foot_half_size)}" rgba="0.85 0.2 0.15 1" '
        f'friction="{_fmt(cfg.foot_friction)}" contype="1" conaffinity="1" '
        f'mass="{spec.foot_mass:g}" solref="{_fmt(cfg.player_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        "    </default>",
        '    <default class="rod">',
        f'      <geom type="cylinder" size="{spec.rod_radius:g}" rgba="0.75 0.75 0.78 1" '
        f'friction="{_fmt(cfg.rod_friction)}" solref="{_fmt(cfg.rod_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}" '
        f'contype="2" conaffinity="0" mass="{spec.rod_mass:g}"/>',
        "    </default>",
        '    <default class="carriage_hub">',
        f'      <geom type="sphere" size="0.001" rgba="0.30 0.33 0.37 0" '
        f'contype="0" conaffinity="0" mass="{spec.carriage_assembly_mass:g}"/>',
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
        '    <texture name="grid" type="2d" builtin="checker" rgb1="0.1 0.35 0.15" '
        'rgb2="0.12 0.4 0.18" width="256" height="256"/>',
        '    <material name="field" texture="grid" texrepeat="8 5" reflectance="0.05"/>',
        '    <texture name="ball_pattern" type="2d" builtin="checker" rgb1="0.97 0.97 0.97" '
        'rgb2="0.12 0.14 0.18" width="128" height="128"/>',
        '    <material name="ball_mat" texture="ball_pattern" texrepeat="3 2" reflectance="0.15"/>',
        "  </asset>",
        "",
        "  <worldbody>",
        f'    <camera name="{cfg.camera_name}" pos="{_fmt(cfg.camera_pos)}" '
        f'xyaxes="{_fmt(cfg.camera_xyaxes)}"/>',
        "",
        "    <!-- Playing surface; top at z=0. -->",
        f'    <geom name="floor" type="box" size="{spec.half_x:g} {spec.half_y:g} {spec.floor_half_thickness:g}" '
        f'pos="0 0 {-spec.floor_half_thickness:g}" material="field" '
        f'friction="{_fmt(cfg.floor_friction)}" solref="{_fmt(cfg.floor_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>',
        f'    <geom name="goal_home_floor" type="box" size="{half_gd:g} {half_gw:g} 0.01" '
        f'pos="{goal_floor_x:g} 0 -0.01" material="field" '
        f'friction="{_fmt(cfg.floor_friction)}" solref="{_fmt(cfg.floor_solref)}" condim="{cfg.condim}"/>',
        f'    <geom name="goal_away_floor" type="box" size="{half_gd:g} {half_gw:g} 0.01" '
        f'pos="{-goal_floor_x:g} 0 -0.01" material="field" '
        f'friction="{_fmt(cfg.floor_friction)}" solref="{_fmt(cfg.floor_solref)}" condim="{cfg.condim}"/>',
        "",
        "    <!-- Side and end cabinet walls. Inner faces at x=+/-0.60, y=+/-0.34. -->",
        f'    <geom name="wall_pos_y" class="wall" size="{side_wall_half_x:g} {half_wt:g} {side_wall_half_z:g}" '
        f'pos="0 {wall_y_center:g} {side_wall_center_z:g}"/>',
        f'    <geom name="wall_neg_y" class="wall" size="{side_wall_half_x:g} {half_wt:g} {side_wall_half_z:g}" '
        f'pos="0 {-wall_y_center:g} {side_wall_center_z:g}"/>',
        f'    <geom name="end_pos_x_left" class="wall" size="{half_wt:g} {end_wing_half_y:g} {end_wing_half_z:g}" '
        f'pos="{wall_x_center:g} {end_wing_center_y:g} {end_wing_center_z:g}"/>',
        f'    <geom name="end_pos_x_right" class="wall" size="{half_wt:g} {end_wing_half_y:g} {end_wing_half_z:g}" '
        f'pos="{wall_x_center:g} {-end_wing_center_y:g} {end_wing_center_z:g}"/>',
        f'    <geom name="end_pos_x_top" class="wall" size="{half_wt:g} {spec.half_y:g} {top_bar_half_z:g}" '
        f'pos="{wall_x_center:g} 0 {top_bar_center_z:g}"/>',
        f'    <geom name="end_neg_x_left" class="wall" size="{half_wt:g} {end_wing_half_y:g} {end_wing_half_z:g}" '
        f'pos="{-wall_x_center:g} {end_wing_center_y:g} {end_wing_center_z:g}"/>',
        f'    <geom name="end_neg_x_right" class="wall" size="{half_wt:g} {end_wing_half_y:g} {end_wing_half_z:g}" '
        f'pos="{-wall_x_center:g} {-end_wing_center_y:g} {end_wing_center_z:g}"/>',
        f'    <geom name="end_neg_x_top" class="wall" size="{half_wt:g} {spec.half_y:g} {top_bar_half_z:g}" '
        f'pos="{-wall_x_center:g} 0 {top_bar_center_z:g}"/>',
        "",
        "    <!-- 7 deg tilted primitive box corner wedges (zero mesh dependencies, MJX-safe). -->",
    ]

    for w in wedges:
        lines.append(
            f'    <geom name="{w.name}" type="box" size="{_fmt_fixed(w.size)}" '
            f'pos="{_fmt_fixed(w.pos)}" xyaxes="{_fmt_fixed(w.xyaxes)}" '
            f'rgba="0.14 0.42 0.20 1" friction="{_fmt(cfg.ramp_friction)}" '
            f'solref="{_fmt(cfg.ramp_solref)}" solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.condim}"/>'
        )

    lines.extend([
        "",
        "    <!-- Goal pocket enclosures and detection sites. -->",
        f'    <geom name="goal_home_back" class="wall" size="0.01 {half_gw:g} {half_gh:g}" '
        f'pos="{goal_back_x:g} 0 {half_gh:g}" rgba="0.2 0.2 0.25 0.4"/>',
        f'    <geom name="goal_home_side_pos" class="wall" size="{goal_pocket_half_x:g} 0.01 {half_gh:g}" '
        f'pos="{goal_pocket_mid_x:g} {half_gw + 0.01:g} {half_gh:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <geom name="goal_home_side_neg" class="wall" size="{goal_pocket_half_x:g} 0.01 {half_gh:g}" '
        f'pos="{goal_pocket_mid_x:g} {-(half_gw + 0.01):g} {half_gh:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <geom name="goal_home_top" class="wall" size="{goal_pocket_half_x:g} {half_gw + 0.02:g} 0.01" '
        f'pos="{goal_pocket_mid_x:g} 0 {spec.goal_height + 0.01:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <geom name="goal_away_back" class="wall" size="0.01 {half_gw:g} {half_gh:g}" '
        f'pos="{-goal_back_x:g} 0 {half_gh:g}" rgba="0.2 0.2 0.25 0.4"/>',
        f'    <geom name="goal_away_side_pos" class="wall" size="{goal_pocket_half_x:g} 0.01 {half_gh:g}" '
        f'pos="{-goal_pocket_mid_x:g} {half_gw + 0.01:g} {half_gh:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <geom name="goal_away_side_neg" class="wall" size="{goal_pocket_half_x:g} 0.01 {half_gh:g}" '
        f'pos="{-goal_pocket_mid_x:g} {-(half_gw + 0.01):g} {half_gh:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <geom name="goal_away_top" class="wall" size="{goal_pocket_half_x:g} {half_gw + 0.02:g} 0.01" '
        f'pos="{-goal_pocket_mid_x:g} 0 {spec.goal_height + 0.01:g}" rgba="0.2 0.2 0.25 0.3"/>',
        f'    <site name="goal_home" pos="{goal_site_x:g} 0 {half_gh:g}" size="0.03 {half_gw:g} {half_gh:g}" '
        f'type="box" rgba="0 1 0 0.2"/>',
        f'    <site name="goal_away" pos="{-goal_site_x:g} 0 {half_gh:g}" size="0.03 {half_gw:g} {half_gh:g}" '
        f'type="box" rgba="1 0 0 0.2"/>',
        "",
    ])

    for rod in rods:
        lines.extend(_render_rod_xml(rod, spec))
        lines.append("")

    lines.extend([
        f'    <body name="ball" pos="0 0 {spec.ball_radius:g}">',
        '      <freejoint name="ball_free"/>',
        f'      <geom name="ball_geom" type="sphere" size="{spec.ball_radius:g}" mass="{spec.ball_mass:g}" '
        f'material="ball_mat" contype="1" conaffinity="3" '
        f'friction="{_fmt(cfg.ball_friction)}" solref="{_fmt(cfg.ball_solref)}" '
        f'solimp="{_fmt(cfg.default_solimp)}" condim="{cfg.ball_condim}"/>',
        '      <site name="ball_site" pos="0 0 0" size="0.005" rgba="1 0 1 0.5"/>',
        "    </body>",
        "  </worldbody>",
        "",
        "  <actuator>",
    ])

    for rod in act_rods:
        lines.append(
            f'    <velocity name="{rod.slide_actuator_name}" joint="{rod.slide_joint_name}" '
            f'kv="{cfg.slide_kv:g}" ctrlrange="{_fmt( (-cfg.slide_v_max, cfg.slide_v_max) )}" '
            f'forcerange="{_fmt(cfg.slide_forcerange)}"/>'
        )
        lines.append(
            f'    <velocity name="{rod.spin_actuator_name}" joint="{rod.spin_joint_name}" '
            f'kv="{cfg.spin_kv:g}" ctrlrange="{_fmt( (-cfg.spin_w_max, cfg.spin_w_max) )}" '
            f'forcerange="{_fmt(cfg.spin_forcerange)}"/>'
        )

    rod_qpos = "  ".join("0 0" for _ in rods)
    rod_qvel = "  ".join("0 0" for _ in rods)
    lines.extend([
        "  </actuator>",
        "",
        "  <sensor>",
        '    <framepos name="ball_pos" objtype="site" objname="ball_site"/>',
        '    <framelinvel name="ball_linvel" objtype="site" objname="ball_site"/>',
        "  </sensor>",
        "",
        "  <keyframe>",
        f'    <key name="kickoff"',
        f'         qpos="{rod_qpos}  0 0 0.35 1 0 0 0"',
        f'         qvel="{rod_qvel}  0 0.9 0  0 0 0"/>',
        "  </keyframe>",
        "</mujoco>",
        "",
    ])
    return "\n".join(lines)


def generate_models(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate ``table_v2.xml`` and ``table_single_rod.xml`` into ``output_dir``."""
    out = output_dir or MODELS_DIR
    out.mkdir(parents=True, exist_ok=True)
    v2_path = out / "table_v2.xml"
    single_path = out / "table_single_rod.xml"
    v2_path.write_text(build_xml_string("v2"), encoding="utf-8")
    single_path.write_text(build_xml_string("single_rod", single_rod=True), encoding="utf-8")
    return v2_path, single_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MuJoCo foosball XML models.")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    v2_path, single_path = generate_models(args.output_dir)
    print(f"Generated {v2_path} and {single_path}")


if __name__ == "__main__":
    main()
