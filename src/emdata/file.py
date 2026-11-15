"""Opening and writing emdata files."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from types import TracebackType
from typing import Any, Self

import h5py
import pydantic

from emdata.errors import SpecVersionError
from emdata.io import atomic_h5, read_attrs
from emdata.maps import MicrographMaps, read_maps, write_maps
from emdata.particles import ParticleSet
from emdata.spec import (
    SPEC_NAME,
    RootAttrs,
    SpecVersion,
    check_readable,
    write_root_attrs,
)

__all__ = ["EMFile", "write_file"]


class EMFile:
    """An emdata file open for reading.

    Lazy columns read from the file until it is closed, so use it as a context
    manager around all access::

        with EMFile.open("particles.h5") as f:
            particles = f.particles()
    """

    def __init__(self, file: h5py.File) -> None:
        attrs = read_attrs(file)
        if attrs.get("spec") != SPEC_NAME:
            raise SpecVersionError(f"{file.filename} is not an emdata file")
        known = {k: v for k, v in attrs.items() if k in RootAttrs.model_fields}
        try:
            self.root = RootAttrs.model_validate(known)
        except pydantic.ValidationError as error:
            raise SpecVersionError(
                f"{file.filename} is not an emdata file: {error}"
            ) from None
        check_readable(self.root.spec_version)
        self._file = file

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> EMFile:
        """Open a file read-only and check its specification version."""
        file = h5py.File(path, "r")
        try:
            return cls(file)
        except BaseException:
            file.close()
            raise

    @property
    def path(self) -> str:
        """Path of the file."""
        return str(self._file.filename)

    @property
    def spec_version(self) -> SpecVersion:
        """Specification version the file was written under."""
        return self.root.version

    @property
    def h5(self) -> h5py.File:
        """The underlying h5py file."""
        return self._file

    def particles(self) -> ParticleSet:
        """Return the file's particle set, with lazily read columns."""
        return ParticleSet.read_from(self._file)

    def maps(self) -> dict[str, MicrographMaps]:
        """Return the file's micrograph maps by micrograph name; data stays lazy."""
        return read_maps(self._file)

    def close(self) -> None:
        """Close the file; lazy columns not yet read become unreadable."""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def write_file(
    path: str | os.PathLike[str],
    *,
    particles: ParticleSet | None = None,
    maps: Iterable[MicrographMaps] = (),
    dataset_options: Mapping[str, Any] | None = None,
) -> None:
    """Write a particle set and any number of micrograph maps to one file atomically."""
    with atomic_h5(path) as file:
        write_root_attrs(file)
        if particles is not None:
            particles.write_into(file, dataset_options)
        write_maps(file, maps, dataset_options)
