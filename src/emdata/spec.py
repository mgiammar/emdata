"""Specification identity and version compatibility independent of package version."""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import Final, Literal, NamedTuple, Self

import h5py
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from emdata.errors import SpecVersionError
from emdata.io.attrs import read_attrs, write_attrs

__all__ = [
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


SPEC_VERSION = SpecVersion(0, 1, 0)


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
        If the version is malformed or its major version is newer than the reader's.
    """
    parsed = found if isinstance(found, SpecVersion) else SpecVersion.parse(found)
    if parsed.major > reader.major:
        raise SpecVersionError(
            f"file uses specification {parsed}, but this reader supports only "
            f"major version {reader.major}; upgrade emdata"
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
        If the file is not an emdata file or was written under a newer major version.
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
