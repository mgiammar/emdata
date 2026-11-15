"""emdata: self-describing HDF5 particle sets and micrograph maps for cryo-EM."""

from __future__ import annotations

from emdata.columns import Column, ColumnGroup
from emdata.file import EMFile
from emdata.io import Categorical
from emdata.particles import ParticleSet, StackShape
from emdata.spec import SPEC_NAME, SPEC_VERSION, package_version

__all__ = [
    "SPEC_NAME",
    "SPEC_VERSION",
    "Categorical",
    "Column",
    "ColumnGroup",
    "EMFile",
    "ParticleSet",
    "StackShape",
    "__version__",
]

__version__ = package_version()
