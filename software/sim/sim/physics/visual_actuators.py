"""Zero-physics-impact 3D visual actuator overlay for MuJoCo foosball models.

Generates an augmented visual-only MJCF XML from any unmodified table XML
(e.g., ``table_v2.xml``) by attaching SolidWorks-derived fixed rail/motor
assemblies and mocap-driven moving carriage/spin-motor/ODrive assemblies.
All added geoms use ``contype="0" conaffinity="0"`` and live outside the
physics simulation; physics stepping continues on the untouched base model,
while :class:`VisualActuatorScene` mirrors ``qpos`` and translates mocap
carriages for rendering or interactive viewing.
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ACTUATOR_MESH_DIR = Path(__file__).resolve().parent.parent / "mujoco_models" / "actuators"

# Outer cabinet wall face coordinate (inner face at +/-0.34 m + wall thickness 0.05 m).
CABINET_OUTER_Y = 0.390

# Canonical CAD dimensions (meters, relative to rod centerline on outer wall face).
DRIVE_PULLEY_Y = -0.0400
IDLER_PULLEY_Y = -0.4343
PULLEY_Z = -0.1586
PULLEY_RADIUS = 0.0065
BELT_X = -0.0100
BELT_HALF_WIDTH = 0.0030
BELT_HALF_THICKNESS = 0.0009

# Defense rod has +/-0.185 m stroke (vs <= +/-0.12 m on other rods); scale its rail
# slightly outward and offset its carriage so the coupler never enters the cabinet wall.
DEF_RAIL_Y_SCALE = 1.22
DEF_CARRIAGE_Y_OFFSET = -0.045

CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "top_angled": {
        "lookat": (0.0, 0.0, 0.04),
        "distance": 1.42,
        "elevation": -48.0,
        "azimuth": 90.0,
    },
    "showcase": {
        "lookat": (0.0, -0.13, 0.02),
        "distance": 1.68,
        "elevation": -48.0,
        "azimuth": 87.0,
    },
    "actuator_closeup": {
        "lookat": (-0.12, -0.54, -0.04),
        "distance": 1.12,
        "elevation": -24.0,
        "azimuth": 58.0,
    },
    "broadcast": {
        "lookat": (0.0, -0.08, 0.03),
        "distance": 1.56,
        "elevation": -42.0,
        "azimuth": 84.0,
    },
}

_FIXED_PARTS: tuple[tuple[str, str], ...] = (
    ("fixed_aluminum", "0.72 0.75 0.78 1"),
    ("fixed_steel", "0.38 0.41 0.45 1"),
    ("fixed_motor", "0.22 0.24 0.27 1"),
    ("fixed_copper", "0.62 0.34 0.16 1"),
)

_MOVING_PARTS: tuple[tuple[str, str], ...] = (
    ("moving_aluminum", "0.74 0.77 0.80 1"),
    ("moving_carriage", "0.18 0.45 0.28 1"),
    ("moving_motor", "0.30 0.33 0.37 1"),
    ("moving_dark", "0.14 0.15 0.17 1"),
    ("moving_blue", "0.12 0.34 0.82 1"),
    ("moving_orange", "0.90 0.42 0.08 1"),
)


@dataclass(frozen=True)
class _RodBinding:
    rod_name: str
    slide_joint_name: str
    slide_qpos_adr: int
    mocap_body_name: str
    mocap_id: int
    base_pos: tuple[float, float, float]


def apply_camera_preset(
    cam: mujoco.MjvCamera,
    model: mujoco.MjModel | None = None,
    preset: str = "top_angled",
    *,
    distance: float | None = None,
    elevation: float | None = None,
    azimuth: float | None = None,
) -> None:
    """Configure a MuJoCo ``MjvCamera`` from a named preset and optional overrides."""
    key = preset.strip().lower()
    if key not in CAMERA_PRESETS:
        raise ValueError(f"Unknown camera preset {preset!r}; expected one of {tuple(CAMERA_PRESETS)}")
    cfg = CAMERA_PRESETS[key]
    if model is not None:
        mujoco.mjv_defaultFreeCamera(model, cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.fixedcamid = -1
    cam.lookat[:] = cfg["lookat"]
    cam.distance = float(distance if distance is not None else cfg["distance"])
    cam.elevation = float(elevation if elevation is not None else cfg["elevation"])
    cam.azimuth = float(azimuth if azimuth is not None else cfg["azimuth"])


def _resolve_existing_asset_paths(root: ET.Element, base_dir: Path) -> None:
    """Resolve relative asset file paths to absolute paths so XML string loading is CWD-independent."""
    compiler = root.find("compiler")
    meshdir = base_dir
    texturedir = base_dir
    if compiler is not None:
        if "meshdir" in compiler.attrib:
            meshdir = (base_dir / compiler.attrib["meshdir"]).resolve()
            del compiler.attrib["meshdir"]
        if "texturedir" in compiler.attrib:
            texturedir = (base_dir / compiler.attrib["texturedir"]).resolve()
            del compiler.attrib["texturedir"]

    asset = root.find("asset")
    if asset is None:
        return
    for elem in asset:
        if "file" not in elem.attrib:
            continue
        p = Path(elem.attrib["file"])
        if p.is_absolute():
            continue
        parent = texturedir if elem.tag == "texture" else meshdir
        elem.attrib["file"] = str((parent / p).resolve())


def _parse_vec3(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if not text:
        return default
    vals = [float(x) for x in text.split()]
    if len(vals) != 3:
        return default
    return (vals[0], vals[1], vals[2])


def _mesh_asset_name(part: str, *, mirror_x: bool = False, y_scale: float = 1.0) -> str:
    tag = part
    if mirror_x:
        tag += "_mx"
    if abs(y_scale - 1.0) > 1e-6:
        tag += f"_sy{int(round(y_scale * 100))}"
    return f"vis_{tag}"


def _ensure_mesh_asset(
    asset_el: ET.Element,
    registered: set[str],
    part: str,
    *,
    mirror_x: bool = False,
    y_scale: float = 1.0,
) -> str:
    name = _mesh_asset_name(part, mirror_x=mirror_x, y_scale=y_scale)
    if name in registered:
        return name
    mesh_path = (ACTUATOR_MESH_DIR / f"{part}.obj").resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f"Actuator mesh not found: {mesh_path}")
    attrs: dict[str, str] = {"name": name, "file": str(mesh_path)}
    sx = -1.0 if mirror_x else 1.0
    if mirror_x or abs(y_scale - 1.0) > 1e-6:
        attrs["scale"] = f"{sx:g} {y_scale:g} 1"
    ET.SubElement(asset_el, "mesh", attrs)
    registered.add(name)
    return name


def _add_belt_geoms(
    parent: ET.Element,
    *,
    rod_name: str,
    mirror_x: bool,
    y_scale: float,
) -> None:
    """Add dark timing belt spans and drive/idler pulley wraps in canonical actuator frame."""
    x_belt = -BELT_X if mirror_x else BELT_X
    y_drive = DRIVE_PULLEY_Y * y_scale
    y_idler = IDLER_PULLEY_Y * y_scale
    y_mid = 0.5 * (y_drive + y_idler)
    y_half = 0.5 * abs(y_drive - y_idler)
    belt_rgba = "0.07 0.07 0.08 1"
    wrap_r = PULLEY_RADIUS + BELT_HALF_THICKNESS

    for side, z_sign in (("top", 1.0), ("bot", -1.0)):
        z_span = PULLEY_Z + z_sign * PULLEY_RADIUS
        ET.SubElement(
            parent,
            "geom",
            {
                "name": f"vis_belt_{side}_{rod_name}",
                "type": "box",
                "pos": f"{x_belt:.5f} {y_mid:.5f} {z_span:.5f}",
                "size": f"{BELT_HALF_WIDTH:.5f} {y_half:.5f} {BELT_HALF_THICKNESS:.5f}",
                "rgba": belt_rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )

    for end, y_pulley in (("drive", y_drive), ("idler", y_idler)):
        ET.SubElement(
            parent,
            "geom",
            {
                "name": f"vis_belt_{end}_{rod_name}",
                "type": "cylinder",
                "pos": f"{x_belt:.5f} {y_pulley:.5f} {PULLEY_Z:.5f}",
                "euler": f"0 {math.pi / 2.0:.8f} 0",
                "size": f"{wrap_r:.5f} {BELT_HALF_WIDTH:.5f}",
                "rgba": belt_rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )


def build_visual_actuator_xml(
    base_xml_path: str | Path,
    *,
    teams: tuple[str, ...] = ("home",),
    show_belt: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Build a visual-only MJCF XML string with 3D CAD actuators overlaid on ``base_xml_path``."""
    xml_path = Path(base_xml_path).resolve()
    tree = ET.parse(xml_path)
    root = copy.deepcopy(tree.getroot())
    _resolve_existing_asset_paths(root, xml_path.parent)

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")

    # Ensure offscreen framebuffer supports crisp HD preview/video renders.
    visual_el = root.find("visual")
    if visual_el is None:
        visual_el = ET.SubElement(root, "visual")
    global_el = visual_el.find("global")
    if global_el is None:
        global_el = ET.SubElement(visual_el, "global")
    global_el.attrib["offwidth"] = str(max(1280, int(global_el.attrib.get("offwidth", 640))))
    global_el.attrib["offheight"] = str(max(960, int(global_el.attrib.get("offheight", 480))))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"No <worldbody> found in {xml_path}")

    team_set = {t.strip().lower() for t in teams}
    registered_meshes: set[str] = {
        m.attrib["name"] for m in asset_el.findall("mesh") if "name" in m.attrib
    }

    actuated_rods: list[dict[str, Any]] = []

    for body in list(worldbody.findall("body")):
        body_name = body.attrib.get("name", "")
        if not body_name.endswith("_rod"):
            continue
        rod_name = body_name[: -len("_rod")]
        parts = rod_name.split("_", 1)
        if len(parts) != 2:
            continue
        team, role = parts[0].lower(), parts[1].lower()
        if team not in team_set:
            continue

        rod_x, _, rod_z = _parse_vec3(body.attrib.get("pos"), (0.0, 0.0, 0.079375))
        slide_joint_name = f"{rod_name}_slide"
        for j in body.findall("joint"):
            if j.attrib.get("type") == "slide" or j.attrib.get("name", "").endswith("_slide"):
                slide_joint_name = j.attrib.get("name", slide_joint_name)
                break

        is_away = team == "away"
        is_def = role == "def"
        # Mirror GK assembly outward away from neighboring DEF rod (150 mm spacing) to eliminate overlap.
        mirror_x = role == "gk"
        y_scale = DEF_RAIL_Y_SCALE if is_def else 1.0
        carriage_y_offset = DEF_CARRIAGE_Y_OFFSET if is_def else 0.0

        wall_y = CABINET_OUTER_Y if is_away else -CABINET_OUTER_Y
        y_sign = -1.0 if is_away else 1.0
        euler_str = f"0 0 {math.pi:.8f}" if is_away else "0 0 0"

        # Extend visual steel rod bar so its near end stays seated inside the moving coupler.
        near_ext = 0.62 if is_def else 0.575
        far_ext = 0.58 if is_def else 0.52
        for geom in body.findall("geom"):
            if geom.attrib.get("class") == "rod":
                if is_away:
                    geom.attrib["fromto"] = f"0 -{far_ext:g} 0 0 {near_ext:g} 0"
                else:
                    geom.attrib["fromto"] = f"0 -{near_ext:g} 0 0 {far_ext:g} 0"

        # Fixed rail / bracket / linear-motor assembly anchored on cabinet wall.
        fixed_body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"vis_fixed_{rod_name}",
                "pos": f"{rod_x:.6f} {wall_y:.6f} {rod_z:.6f}",
                "euler": euler_str,
            },
        )
        motor_shift_y = DRIVE_PULLEY_Y * (y_scale - 1.0)
        for part, rgba in _FIXED_PARTS:
            is_motor_part = part in ("fixed_motor", "fixed_copper")
            part_y_scale = 1.0 if is_motor_part else y_scale
            mesh_name = _ensure_mesh_asset(
                asset_el,
                registered_meshes,
                part,
                mirror_x=mirror_x,
                y_scale=part_y_scale,
            )
            geom_attrs: dict[str, str] = {
                "name": f"vis_{part}_{rod_name}",
                "type": "mesh",
                "mesh": mesh_name,
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
            }
            if is_motor_part and abs(motor_shift_y) > 1e-6:
                geom_attrs["pos"] = f"0 {motor_shift_y:.6f} 0"
            ET.SubElement(fixed_body, "geom", geom_attrs)

        if is_def:
            # Extend the MGN12 steel guide rail strip across the full +/-0.185 m defense stroke.
            ET.SubElement(
                fixed_body,
                "geom",
                {
                    "name": f"vis_def_rail_ext_{rod_name}",
                    "type": "box",
                    "pos": "0 -0.305 -0.1836",
                    "size": "0.006 0.215 0.004",
                    "rgba": "0.38 0.41 0.45 1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

        if show_belt:
            _add_belt_geoms(
                fixed_body,
                rod_name=rod_name,
                mirror_x=mirror_x,
                y_scale=y_scale,
            )

        # Moving carriage assembly driven purely via mocap translation (no rod spin).
        carriage_base_y = wall_y + y_sign * carriage_y_offset
        mocap_name = f"vis_carriage_{rod_name}"
        carriage_body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": mocap_name,
                "mocap": "true",
                "pos": f"{rod_x:.6f} {carriage_base_y:.6f} {rod_z:.6f}",
                "euler": euler_str,
            },
        )
        for part, rgba in _MOVING_PARTS:
            mesh_name = _ensure_mesh_asset(
                asset_el,
                registered_meshes,
                part,
                mirror_x=mirror_x,
                y_scale=1.0,
            )
            ET.SubElement(
                carriage_body,
                "geom",
                {
                    "name": f"vis_{part}_{rod_name}",
                    "type": "mesh",
                    "mesh": mesh_name,
                    "rgba": rgba,
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

        actuated_rods.append(
            {
                "rod_name": rod_name,
                "team": team,
                "role": role,
                "slide_joint_name": slide_joint_name,
                "mocap_body_name": mocap_name,
                "base_pos": (rod_x, carriage_base_y, rod_z),
                "mirror_x": mirror_x,
                "y_scale": y_scale,
                "carriage_y_offset": carriage_y_offset,
            }
        )

    xml_str = ET.tostring(root, encoding="unicode")
    meta: dict[str, Any] = {
        "base_xml_path": str(xml_path),
        "teams": tuple(teams),
        "show_belt": bool(show_belt),
        "rods": actuated_rods,
    }
    return xml_str, meta


class VisualActuatorScene:
    """Parallel visual-only MuJoCo scene synced from an unmodified physics ``MjData``."""

    def __init__(
        self,
        base_xml_path: str | Path,
        *,
        teams: tuple[str, ...] = ("home",),
        show_belt: bool = True,
    ) -> None:
        self.xml_string, self.meta = build_visual_actuator_xml(
            base_xml_path,
            teams=teams,
            show_belt=show_belt,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_string)
        self.data = mujoco.MjData(self.model)

        self._bindings: list[_RodBinding] = []
        for entry in self.meta["rods"]:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, entry["slide_joint_name"])
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, entry["mocap_body_name"])
            if jnt_id < 0 or body_id < 0:
                continue
            mocap_id = int(self.model.body_mocapid[body_id])
            if mocap_id < 0:
                continue
            self._bindings.append(
                _RodBinding(
                    rod_name=entry["rod_name"],
                    slide_joint_name=entry["slide_joint_name"],
                    slide_qpos_adr=int(self.model.jnt_qposadr[jnt_id]),
                    mocap_body_name=entry["mocap_body_name"],
                    mocap_id=mocap_id,
                    base_pos=tuple(float(v) for v in entry["base_pos"]),
                )
            )

    def sync(self, base_data: mujoco.MjData) -> mujoco.MjData:
        """Copy physics state from ``base_data`` and update actuator carriage positions."""
        if base_data.qpos.shape != self.data.qpos.shape:
            raise ValueError(
                f"qpos shape mismatch: base={base_data.qpos.shape}, visual={self.data.qpos.shape}"
            )
        np.copyto(self.data.qpos, base_data.qpos)
        if base_data.qvel.shape == self.data.qvel.shape:
            np.copyto(self.data.qvel, base_data.qvel)
        self.data.time = float(base_data.time)

        for b in self._bindings:
            slide = float(self.data.qpos[b.slide_qpos_adr])
            self.data.mocap_pos[b.mocap_id, 0] = b.base_pos[0]
            self.data.mocap_pos[b.mocap_id, 1] = b.base_pos[1] + slide
            self.data.mocap_pos[b.mocap_id, 2] = b.base_pos[2]

        mujoco.mj_forward(self.model, self.data)
        return self.data
