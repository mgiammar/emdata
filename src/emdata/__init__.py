"""emdata: self-describing HDF5 particle sets and micrograph maps for cryo-EM."""

from __future__ import annotations

from emdata.columns import Column, ColumnGroup
from emdata.file import EMFile, write_file
from emdata.images import extract, write_stacks
from emdata.io import Categorical
from emdata.maps import Field, FieldMeta, FieldRole, FieldSet, Grid, MicrographMaps
from emdata.micrographs import MicrographRef
from emdata.particles import ParticleSet, StackShape
from emdata.spec import SPEC_NAME, SPEC_VERSION, package_version

__all__ = [
    "SPEC_NAME",
    "SPEC_VERSION",
    "Categorical",
    "Column",
    "ColumnGroup",
    "EMFile",
    "Field",
    "FieldMeta",
    "FieldRole",
    "FieldSet",
    "Grid",
    "MicrographMaps",
    "MicrographRef",
    "ParticleSet",
    "StackShape",
    "__version__",
    "extract",
    "write_file",
    "write_stacks",
]

__version__ = package_version()
