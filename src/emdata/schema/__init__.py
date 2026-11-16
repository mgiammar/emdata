"""Schema definitions: the columns, types, units and metadata of every group."""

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
    OPTICS_GROUPS,
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
)

__all__ = [
    "EXTENSION_PREFIX",
    "MICROGRAPHS",
    "OPTICS_GROUPS",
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
]
