"""Schema definitions: the columns, types, units and descriptors of every group."""

from __future__ import annotations

from emdata.schema._base import (
    EXTENSION_PREFIX,
    ColumnSpec,
    DType,
    GroupSpec,
    TableSpec,
    Unit,
    extension_namespace,
    is_extension_name,
)
from emdata.schema.particles import (
    MICROGRAPHS,
    OPTICS,
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
    missing_dependencies,
)

__all__ = [
    "EXTENSION_PREFIX",
    "MICROGRAPHS",
    "OPTICS",
    "PARTICLE_ID",
    "STANDARD_GROUPS",
    "TABLES",
    "ColumnSpec",
    "DType",
    "GroupSpec",
    "TableSpec",
    "Unit",
    "extension_namespace",
    "is_extension_name",
    "missing_dependencies",
]
