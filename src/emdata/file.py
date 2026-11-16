"""Opening and writing emdata files."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from types import TracebackType
from typing import Any, Self

import h5py

from emdata.io import atomic_h5
from emdata.maps import MicrographMaps, read_maps, write_maps
from emdata.particles import ParticleSet, raise_problems
from emdata.rules import maps_problems
from emdata.spec import SpecVersion, read_root_attrs, write_root_attrs
from emdata.validate import Report, validate

__all__ = ["EMFile", "read", "write_file"]


class EMFile:
    """An emdata file open for reading.

    Lazy columns read from the file until it is closed, so use it as a context
    manager around all access::

        with EMFile.open("particles.h5") as f:
            particles = f.particles()
    """

    def __init__(self, file: h5py.File) -> None:
        self.root = read_root_attrs(file)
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

    def particles(self, *, check: bool = True) -> ParticleSet:
        """Return the file's particle set, with lazily read columns.

        Parameters
        ----------
        check : bool, default True
            If True, check the particle set for problems and raise an exception if any
            are found. If False, return the particle set even if it has problems.
        """
        particles = ParticleSet.read_from(self._file)
        if check:
            raise_problems(particles.check())
        return particles

    def maps(self) -> dict[str, MicrographMaps]:
        """Return the file's micrograph maps by micrograph name; data stays lazy."""
        return read_maps(self._file)

    def validate(self) -> Report:
        """Report every problem in the file; see :func:`emdata.validate.validate`."""
        return validate(self._file)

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


def read(path: str | os.PathLike[str], *, check: bool = True) -> ParticleSet:
    """Read a file's particle set into memory, embedded arrays included.

    Use :class:`EMFile` to read large files lazily.

    Parameters
    ----------
    path
        The emdata file.
    check : bool, default True
        Raise if the set has problems; False reads it anyway, for repair.
    """
    with EMFile.open(path) as file:
        return file.particles(check=check)._loaded()


def write_file(
    path: str | os.PathLike[str],
    *,
    particles: ParticleSet | None = None,
    maps: Iterable[MicrographMaps] = (),
    dataset_options: Mapping[str, Any] | None = None,
) -> None:
    """Check, then write a particle set and micrograph maps to one file atomically."""
    maps = list(maps)
    if particles is not None:
        raise_problems([*particles.check(), *maps_problems(maps, particles)])
    with atomic_h5(path) as file:
        write_root_attrs(file)
        if particles is not None:
            particles.write_into(file, dataset_options)
        write_maps(file, maps, dataset_options)
