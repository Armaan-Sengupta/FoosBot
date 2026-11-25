"""Physics configuration, geometric specifications, and MJCF builders."""

from sim.physics.table_spec import (
    DEFAULT_PHYSICS_CONFIG,
    DEFAULT_TABLE_SPEC,
    PhysicsConfig,
    RodSpec,
    TableSpec,
)
from sim.physics.xml_builder import (
    build_xml_string,
    compute_corner_wedges,
    generate_models,
)

__all__ = [
    "DEFAULT_PHYSICS_CONFIG",
    "DEFAULT_TABLE_SPEC",
    "PhysicsConfig",
    "RodSpec",
    "TableSpec",
    "build_xml_string",
    "compute_corner_wedges",
    "generate_models",
]
