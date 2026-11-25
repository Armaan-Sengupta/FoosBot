"""ITSF-aligned foosball table geometry and Capstone actuator/contact specs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RodSpec:
    """Geometry and joint limits for a single foosball rod."""

    name: str
    team: str
    role: str
    x: float
    player_ys: tuple[float, ...]
    slide_limit: float

    @property
    def body_name(self) -> str:
        return f"{self.name}_rod"

    @property
    def slide_joint_name(self) -> str:
        return f"{self.name}_slide"

    @property
    def spin_joint_name(self) -> str:
        return f"{self.name}_spin"

    @property
    def slide_actuator_name(self) -> str:
        return f"{self.name}_slide_act"

    @property
    def spin_actuator_name(self) -> str:
        return f"{self.name}_spin_act"

    @property
    def foot_x_sign(self) -> float:
        """Home faces +x toward away goal; away faces -x toward home goal."""
        return 1.0 if self.team == "home" else -1.0


@dataclass(frozen=True)
class TableSpec:
    """Physical dimensions of the 1.20 m x 0.68 m ITSF/Capstone foosball table."""

    # Playing surface (inner wall-to-wall dimensions)
    length: float = 1.20
    width: float = 0.68
    half_x: float = 0.60
    half_y: float = 0.34
    floor_half_thickness: float = 0.02

    # Cabinet walls (inner faces remain at +/-half_x, +/-half_y)
    wall_thickness: float = 0.050
    wall_height: float = 0.16

    # Goal pocket geometry
    goal_width: float = 0.20
    goal_height: float = 0.15
    goal_depth: float = 0.10

    # MJX-friendly tilted box corner ramps (7 deg slope, 0.15 m legs at z=0)
    corner_ramp_angle_deg: float = 7.0
    corner_ramp_leg: float = 0.15
    corner_ramp_x_min: float = 0.018
    corner_ramp_x_max: float = 0.112
    corner_ramp_half_width: float = 0.085
    corner_ramp_half_thickness: float = 0.010

    # Rod bar geometry (150 mm spacing, solid 16 mm bar, 2.0 kg)
    rod_spacing: float = 0.150
    rod_z: float = 0.079375
    rod_radius: float = 0.008
    rod_half_length: float = 0.50
    rod_mass: float = 2.0

    # Ordered from -x (home goal) to +x (away goal)
    rod_layout: tuple[tuple[str, str, float], ...] = (
        ("home", "gk", -0.525),
        ("home", "def", -0.375),
        ("away", "fwd", -0.225),
        ("home", "mid", -0.075),
        ("away", "mid", 0.075),
        ("home", "fwd", 0.225),
        ("away", "def", 0.375),
        ("away", "gk", 0.525),
    )

    lineup_ys: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "gk": (0.0,),
            "def": (-0.13, 0.13),
            "mid": (-0.24, -0.12, 0.0, 0.12, 0.24),
            "fwd": (-0.20, 0.0, 0.20),
        }
    )

    slide_limits: dict[str, float] = field(
        default_factory=lambda: {
            "gk": 0.11,
            "def": 0.185,
            "mid": 0.08,
            "fwd": 0.12,
        }
    )

    # Player leg + foot dimensions (foot bottom at z = 0.008 m above field)
    player_radius: float = 0.012
    player_leg_z: float = -0.054375
    player_mass: float = 0.032
    foot_half_size: tuple[float, float, float] = (0.009, 0.011, 0.011)
    foot_x_offset: float = 0.0
    foot_z: float = -0.060375
    foot_mass: float = 0.008

    # Match ball (36 mm diameter, 25 g)
    ball_radius: float = 0.018
    ball_mass: float = 0.025

    @property
    def ball_diameter(self) -> float:
        return 2.0 * self.ball_radius

    @property
    def foot_bottom_z(self) -> float:
        return self.rod_z + self.foot_z - self.foot_half_size[2]

    def rods(self, *, single_rod: bool = False) -> tuple[RodSpec, ...]:
        """Return rod specifications in world x order (or just home_gk)."""
        specs = tuple(
            RodSpec(
                name=f"{team}_{role}",
                team=team,
                role=role,
                x=x,
                player_ys=self.lineup_ys[role],
                slide_limit=self.slide_limits[role],
            )
            for team, role, x in self.rod_layout
        )
        if single_rod:
            return (specs[0],)
        return specs

    def actuators_order(self, *, single_rod: bool = False) -> tuple[RodSpec, ...]:
        """Return rods ordered home (gk..fwd) then away (gk..fwd) to match env indices."""
        if single_rod:
            return self.rods(single_rod=True)
        by_name = {rod.name: rod for rod in self.rods(single_rod=False)}
        order = (
            "home_gk",
            "home_def",
            "home_mid",
            "home_fwd",
            "away_gk",
            "away_def",
            "away_mid",
            "away_fwd",
        )
        return tuple(by_name[name] for name in order)


def direct_solref(stiffness: float, restitution: float) -> tuple[float, float]:
    """MuJoCo direct-format ``solref`` ``(-stiffness, -damping)`` for a normal COR.

    The positive ``(timeconst, dampratio)`` form ties stiffness to ``1/dampratio**2``,
    so raising the damping ratio to kill bounce also makes the contact soft.
    The negative form sets them independently and is the documented way to
    control restitution:

    https://mujoco.readthedocs.io/en/stable/modeling.html#restitution
    https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters

    ``stiffness`` is the acceleration-space spring (1/s^2). Critical damping is
    ``2 * sqrt(stiffness)`` (a ``dampratio`` of 1). For an underdamped
    Kelvin-Voigt impact the coefficient of restitution is

        e = exp(-zeta * pi / sqrt(1 - zeta**2)),
        damping = 2 * zeta * sqrt(stiffness).

    ``restitution`` is that Kelvin target. On this model's 0.5 ms implicitfast
    step a floor target of 0.45 measures about 0.50 in a 20 cm drop, because
    the contact is soft and lasts several steps. Do not treat the argument as
    a guaranteed measured COR.

    When both geoms use this form, MuJoCo combines them with an element-wise
    minimum, so the larger damping (the less elastic geom) wins:

    https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters
    """
    e = min(max(float(restitution), 1e-4), 0.999)
    zeta = -math.log(e) / math.sqrt(math.pi**2 + math.log(e) ** 2)
    damping = 2.0 * zeta * math.sqrt(float(stiffness))
    return (-float(stiffness), -float(damping))


@dataclass(frozen=True)
class PhysicsConfig:
    """MuJoCo solver, contact tuning, and Capstone actuator parameters.

    Ball contacts are a hard plastic / urethane ball on a laminate field and
    wood rails: a modest bounce, then rolling that dies out instead of
    skating. Friction triplets are ``(sliding, torsional, rolling)``.
    Torsional and rolling coefficients are lengths in meters (contact-patch
    scale). MuJoCo takes the element-wise max of the two geoms, so
    ``ball_friction`` sits below every surface and the surface sets the
    contact:

    https://mujoco.readthedocs.io/en/stable/computation/index.html#contact
    """

    # Solver & integration. Pyramidal cone stays for the MJX path; MJX accepts
    # condim 1/3/4/6 (https://mujoco.readthedocs.io/en/stable/mjx.html).
    timestep: float = 0.0005
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    integrator: str = "implicitfast"
    cone: str = "pyramidal"
    ccd_iterations: int = 50
    # Non-ball geoms. The ball overrides this with ball_condim so only ball
    # contacts pay for torsional and rolling rows (contact condim is the max).
    condim: int = 3
    ball_condim: int = 6
    # No fluid viscosity. implicitfast + fluid drag is unsupported in MJX, and
    # viscosity was only standing in for rolling resistance while condim was 3.
    # Rolling friction below is Coulomb, so a hard shot still crosses the table.
    viscosity: float = 0.0

    # Acceleration-space contact stiffness (1/s^2). 2.5e6 matches the previous
    # positive-format contact frequency (timeconst 6 ms, dampratio ~0.10,
    # omega ~= 1/(timeconst*dampratio)) and keeps a 2 m/s impact inside ~1 mm.
    # 1e7 injected energy on this timestep; 5e6 was still stable.
    contact_stiffness: float = 2.5e6
    # Kelvin targets. The ball is the more elastic partner so min() mixing
    # selects the surface. Floor 0.45 measures ~0.50 from 20 cm (5 cm first
    # bounce, then ~1 cm). Wall 0.25 measures ~0.42 horizontal rebound for a
    # ball rolling into the rail (was ~0.67) and the ball stops within ~8 cm.
    # Player 0.15 is deader than the field; a free rod still returns ~0.18 of
    # the incoming speed because the 2 kg bar takes the momentum.
    ball_restitution: float = 0.95
    floor_restitution: float = 0.45
    ramp_restitution: float = 0.45
    wall_restitution: float = 0.25
    player_restitution: float = 0.15

    # solimp (dmin, dmax, width). High impedance, ~1 mm transition.
    default_solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)

    # Laminate field. Sliding 0.70 is textured urethane on melamine (grips
    # within ~50 ms instead of skating). Rolling 2 mm stops a 1.5 m/s roll in
    # about a metre, in the 30-40 inch band reported for a new Tornado ball
    # (https://bayfoos.com/2024/04/13/better-foosball-refurbishing-part-2-measurement/).
    # Torsional 0.8 mm stops a 40 rad/s spin in about 0.6 s.
    default_friction: tuple[float, float, float] = (0.70, 0.0008, 0.0020)
    floor_friction: tuple[float, float, float] = (0.70, 0.0008, 0.0020)
    ramp_friction: tuple[float, float, float] = (0.70, 0.0008, 0.0020)
    # Wood rail: less grip than the field so a glancing hit is not sticky.
    wall_friction: tuple[float, float, float] = (0.35, 0.0005, 0.0004)
    # Textured figure. High sliding/torsional friction is what lets a foot
    # pinch and spin the ball; the 2 kg rod, not this restitution, absorbs
    # most of a straight-on hit.
    player_friction: tuple[float, float, float] = (0.90, 0.0025, 0.0015)
    ball_friction: tuple[float, float, float] = (0.20, 0.0003, 0.0003)

    def solref_for(self, restitution: float) -> tuple[float, float]:
        """Direct solref for ``restitution`` at this config's contact stiffness."""
        return direct_solref(self.contact_stiffness, restitution)

    @property
    def default_solref(self) -> tuple[float, float]:
        return self.solref_for(self.floor_restitution)

    @property
    def floor_solref(self) -> tuple[float, float]:
        return self.solref_for(self.floor_restitution)

    @property
    def ramp_solref(self) -> tuple[float, float]:
        return self.solref_for(self.ramp_restitution)

    @property
    def wall_solref(self) -> tuple[float, float]:
        return self.solref_for(self.wall_restitution)

    @property
    def player_solref(self) -> tuple[float, float]:
        return self.solref_for(self.player_restitution)

    @property
    def ball_solref(self) -> tuple[float, float]:
        return self.solref_for(self.ball_restitution)

    # Joint dynamics
    joint_damping: float = 0.05
    joint_armature: float = 0.001
    slide_damping: float = 1.5
    slide_armature: float = 0.02
    spin_damping: float = 0.04
    spin_armature: float = 0.002

    # Capstone motor sizing limits (tools/motor_sizing*.py)
    slide_v_max: float = 1.5
    slide_kv: float = 60.0
    slide_forcerange: tuple[float, float] = (-120.0, 120.0)

    spin_w_max: float = 40.0
    spin_kv: float = 2.0
    spin_forcerange: tuple[float, float] = (-10.0, 10.0)

    # Default viewing/rendering camera
    camera_name: str = "top_angled"
    camera_pos: tuple[float, float, float] = (0.0, -1.05, 1.15)
    camera_xyaxes: tuple[float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.72,
        0.69,
    )


DEFAULT_TABLE_SPEC = TableSpec()
DEFAULT_PHYSICS_CONFIG = PhysicsConfig()
