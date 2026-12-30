"""ITSF-aligned foosball table geometry and Capstone actuator/contact specs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math


def direct_solref(stiffness: float, restitution: float) -> tuple[float, float]:
    """Return MuJoCo direct-parameter solref (-k, -b) for a target COR."""
    e = min(max(float(restitution), 1e-4), 0.999)
    zeta = -math.log(e) / math.sqrt(math.pi**2 + math.log(e) ** 2)
    damping = 2.0 * zeta * math.sqrt(float(stiffness))
    return (-float(stiffness), -float(damping))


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

    # Rod bar + translating actuator carriage assembly (solid 16 mm bar 2.0 kg + M8325s 0.84 kg + carriage 0.16 kg = 3.0 kg)
    rod_spacing: float = 0.150
    rod_z: float = 0.079375
    rod_radius: float = 0.008
    rod_half_length: float = 0.50
    rod_mass: float = 2.0
    moving_motor_mass: float = 0.84
    linear_carriage_mass: float = 0.16
    carriage_hub_y_offset: float = 0.54

    @property
    def carriage_assembly_mass(self) -> float:
        """Non-rotating mass translating on the linear slide rail (M8325s + carriage = 1.00 kg)."""
        return self.moving_motor_mass + self.linear_carriage_mass

    @property
    def translating_hardware_mass(self) -> float:
        """Total translating hardware mass per rod excluding figures (2.0 + 0.84 + 0.16 = 3.00 kg)."""
        return self.rod_mass + self.carriage_assembly_mass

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


@dataclass(frozen=True)
class PhysicsConfig:
    """MuJoCo solver, contact tuning, and Capstone actuator parameters."""

    # Solver & integration (MJX-friendly pyramidal cone, ball_condim=6 for rolling friction)
    timestep: float = 0.0005
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    integrator: str = "implicitfast"
    cone: str = "pyramidal"
    ccd_iterations: int = 50
    condim: int = 3
    ball_condim: int = 6
    viscosity: float = 0.0

    # Calibrated direct solref (-stiffness, -damping)
    contact_stiffness: float = 1.0e5  # tau = 1/sqrt(k) = 3.16 ms = 6.3*dt (CPU/MJX stable)
    ball_restitution: float = 0.40
    floor_restitution: float = 0.25
    ramp_restitution: float = 0.25
    wall_restitution: float = 0.65
    rod_restitution: float = 0.65
    player_restitution: float = 0.45

    default_solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)

    # Friction triplets (sliding, torsional, rolling) — ITSF 1.0 mm (0.001) rolling friction + grippy player feet
    default_friction: tuple[float, float, float] = (0.50, 0.0010, 0.0010)
    floor_friction: tuple[float, float, float] = (0.50, 0.0010, 0.0010)
    ramp_friction: tuple[float, float, float] = (0.50, 0.0010, 0.0010)
    wall_friction: tuple[float, float, float] = (0.25, 0.0004, 0.0003)
    player_friction: tuple[float, float, float] = (0.60, 0.0012, 0.0010)
    foot_friction: tuple[float, float, float] = (0.60, 0.0150, 0.0020)
    ball_friction: tuple[float, float, float] = (0.35, 0.0008, 0.0010)
    rod_friction: tuple[float, float, float] = (0.18, 0.0005, 0.0005)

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

    @property
    def rod_solref(self) -> tuple[float, float]:
        return self.solref_for(self.rod_restitution)

    # Joint dynamics (3.0 kg translating assembly + 0.18 kg reflected 42BLS rotor inertia; 1.225e-3 kg*m^2 total spin inertia)
    joint_damping: float = 0.05
    joint_armature: float = 0.001
    slide_damping: float = 1.5
    slide_armature: float = 0.18
    spin_damping: float = 0.04
    spin_frictionloss: float = 0.03
    spin_limited: bool = True
    spin_range: tuple[float, float] = (-1.6, 1.6)
    spin_total_inertia: float = 1.225e-3
    spin_armature: float = 0.000974

    # Full Capstone hardware limits: +/-81 N GT2 belt slide cap, +/-3.32 N*m M8325s continuous spin torque cap
    slide_v_max: float = 1.5
    slide_kv: float = 58.0
    slide_forcerange: tuple[float, float] = (-81.0, 81.0)

    spin_w_max: float = 40.0
    spin_kv: float = 0.28
    spin_forcerange: tuple[float, float] = (-3.32, 3.32)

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
