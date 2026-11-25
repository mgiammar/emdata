"""Specification identity and version compatibility independent of package version."""

from __future__ import annotations

import json
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import Final, Literal, NamedTuple, Self

import h5py
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from emdata.errors import SpecVersionError
from emdata.io.attrs import read_attrs, write_attrs

__all__ = [
    "CONVENTIONS",
    "SPEC_NAME",
    "SPEC_VERSION",
    "RootAttrs",
    "SpecVersion",
    "check_readable",
    "package_version",
    "write_root_attrs",
]

SPEC_NAME: Final = "emdata"

_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


class SpecVersion(NamedTuple):
    """A ``major.minor.patch`` specification version; compares as a tuple."""

    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, text: str) -> Self:
        """Parse ``"major.minor.patch"``.

        Raises
        ------
        SpecVersionError
            If ``text`` is not three dot-separated non-negative integers.
        """
        match = _VERSION_RE.match(text)
        if match is None:
            raise SpecVersionError(f"malformed specification version {text!r}")
        major, minor, patch = (int(part) for part in match.groups())
        return cls(major, minor, patch)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


SPEC_VERSION = SpecVersion(0, 2, 0)

# What stored values mean, fixed by the specification version. Written to every file
# as the root ``conventions`` attribute, so files explain themselves.
CONVENTIONS: Final = {
    "position": "Particle center in pixels of the source micrograph; (0, 0) is the "
    "center of the first stored pixel; x along columns, y along rows, in stored row "
    "order (/micrographs/y_flipped records a flip relative to the file).",
    "shift": "Angstrom, in image axes before rotation; center = position + shift.",
    "pose": "Intrinsic ZYZ Euler angles (phi, theta, psi) in degrees, psi in-plane; "
    "the rotation matrix is the transpose of scipy's "
    "Rotation.from_euler('ZYZ', angles, degrees=True), as RELION's "
    "Euler_angles2matrix; it rotates the reference into the particle, so reference "
    "point r (x, y, z) projects to image (x, y) = (A r)[:2] from the box center.",
    "ctf": "Defocus in Angstrom, underfocus positive, as U and V; U lies along the "
    "astigmatism angle (degrees, from +x toward +y in array axes) and need not "
    "exceed V; phase shift in degrees; B-factor envelope exp(-B s^2 / 4). The optics "
    "group may hold a reference CTF; a particle's ctf holds offsets from it: "
    "U = U_ref + defocus_offset + astigmatism_offset, V = V_ref + defocus_offset "
    "(U_ref = V_ref = 0 without a reference). The CTF's sign is "
    "not stored.",
    "template_match": "score, mean and std (fields and columns) are in unit-variance "
    "correlation units: a correlation with noise alone has a per-position standard "
    "deviation of about 1. z_score = (score - mean) / std. A producer that computes "
    "correlations in other units divides by its scale before writing and records it "
    "as a scalar of its maps (ext.<producer>.correlation_scale[s]).",
    "template_refine": "score is in template_match units. z_score = (score - mean) / "
    "sigma_0, with mean the detection maps' mean at the refined position and sigma_0 "
    "= 1 the standard deviation of a correlation with noise alone; it does not use "
    "the detection maps' std, which at a particle includes the particle's own "
    "correlations and so depends on the program and search that detected it.",
    "optics": "Voltage in kV, spherical aberration in mm, amplitude contrast as a "
    "fraction, pixel size in Angstrom.",
    "image": "Axes (row, column); the particle center is pixel N // 2 of a box of "
    "size N; image/index is 0-based.",
    "split, class": "0-based labels.",
    "maps": "Grid index i is at micrograph pixel i * scale + translation, at pixel "
    "centers.",
}


def check_readable(
    found: str | SpecVersion, *, reader: SpecVersion = SPEC_VERSION
) -> SpecVersion:
    """Check that a file's specification version can be read.

    Parameters
    ----------
    found
        The file's ``spec_version`` attribute.
    reader
        The specification version of the reader; defaults to this package's.

    Returns
    -------
    SpecVersion
        The parsed version.

    Raises
    ------
    SpecVersionError
        If the version is malformed or newer than the reader's in a breaking way:
        a newer major version, or before 1.0 a newer minor version.
    """
    parsed = found if isinstance(found, SpecVersion) else SpecVersion.parse(found)
    breaking = 2 if reader.major == 0 else 1  # 0.x: minor versions break
    if parsed[:breaking] > reader[:breaking]:
        supported = ".".join(map(str, reader[:breaking]))
        raise SpecVersionError(
            f"file uses specification {parsed}, but this reader supports only "
            f"{supported}.x; upgrade emdata"
        )
    return parsed


def package_version() -> str:
    """Installed version of the emdata distribution, or ``"unknown"``."""
    try:
        return _dist_version("emdata")
    except PackageNotFoundError:  # pragma: no cover - only when run from a bare tree
        return "unknown"


class RootAttrs(BaseModel):
    """Attributes on the root group of every emdata file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: Literal["emdata"] = SPEC_NAME
    spec_version: str = Field(default=str(SPEC_VERSION))
    writer: str = Field(default="emdata", min_length=1)
    writer_version: str = Field(default_factory=package_version, min_length=1)
    conventions: str = Field(default_factory=lambda: json.dumps(CONVENTIONS))

    @field_validator("spec_version")
    @classmethod
    def _well_formed(cls, value: str) -> str:
        try:
            SpecVersion.parse(value)
        except SpecVersionError as error:
            raise ValueError(str(error)) from None
        return value

    @property
    def version(self) -> SpecVersion:
        """Parsed specification version."""
        return SpecVersion.parse(self.spec_version)


def write_root_attrs(file: h5py.File) -> None:
    """Mark an open HDF5 file as an emdata file written by this package."""
    write_attrs(file, RootAttrs().model_dump())


def read_root_attrs(file: h5py.File) -> RootAttrs:
    """Read the root attributes of an open file and check that this package can read it.

    Raises
    ------
    SpecVersionError
        If the file is not an emdata file or its version cannot be read.
    """
    attrs = read_attrs(file)
    if attrs.get("spec") != SPEC_NAME:
        raise SpecVersionError(f"{file.filename} is not an emdata file")
    known = {k: v for k, v in attrs.items() if k in RootAttrs.model_fields}
    try:
        root = RootAttrs.model_validate(known)
    except ValidationError as error:
        raise SpecVersionError(
            f"{file.filename} is not an emdata file: {error}"
        ) from None
    check_readable(root.version)
    return root
