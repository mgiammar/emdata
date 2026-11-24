"""emdata: self-describing HDF5 particle sets and micrograph maps for cryo-EM."""

from __future__ import annotations

from emdata.columns import Column, ColumnGroup
from emdata.errors import Problem
from emdata.file import EMFile, read, write_file
from emdata.images import extract, write_stacks
from emdata.io import Categorical
from emdata.maps import Field, FieldMeta, FieldRole, FieldSet, Grid, MicrographMaps
from emdata.metadata import ImageState, MicrographsMeta, PickScore, TemplateMatchScore
from emdata.micrographs import (
    MicrographRef,
    MicrographTable,
    OpticsGroup,
    OpticsGroupTable,
)
from emdata.particles import ParticleSet, StackShape, concat
from emdata.spec import SPEC_NAME, SPEC_VERSION, package_version
from emdata.template_match import SparseSpec, particles_from_maps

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
    "ImageState",
    "MicrographMaps",
    "MicrographRef",
    "MicrographTable",
    "MicrographsMeta",
    "OpticsGroup",
    "OpticsGroupTable",
    "ParticleSet",
    "PickScore",
    "Problem",
    "SparseSpec",
    "StackShape",
    "TemplateMatchScore",
    "__version__",
    "concat",
    "extract",
    "particles_from_maps",
    "read",
    "write_file",
    "write_stacks",
]

__version__ = package_version()
