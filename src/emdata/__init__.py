"""emdata: self-describing HDF5 particle sets and micrograph maps for cryo-EM."""

from __future__ import annotations

from emdata.spec import SPEC_NAME, SPEC_VERSION, package_version

__all__ = ["SPEC_NAME", "SPEC_VERSION", "__version__"]

__version__ = package_version()
