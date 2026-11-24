"""Validation of emdata files against the specification."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, TypeVar

import h5py
import numpy as np

from emdata.errors import EmdataError, Problem, describe
from emdata.io import Encoding, encoding_of, read_attrs
from emdata.maps import FieldSet, MicrographMaps
from emdata.particles import ParticleSet
from emdata.rules import maps_problems, problems
from emdata.schema import (
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
    ColumnSpec,
    is_extension_name,
)
from emdata.spec import read_root_attrs

__all__ = ["Issue", "Report", "Severity", "validate"]

T = TypeVar("T")

_ROOT_MEMBERS: Final = frozenset({"particles", "provenance", "maps", *TABLES})
_PARTICLE_MEMBERS: Final = frozenset({"id", "arrays"})
_NULLABLE: Final = frozenset(
    {
        Encoding.NULLABLE_INTEGER,
        Encoding.NULLABLE_BOOLEAN,
        Encoding.NULLABLE_STRING_ARRAY,
    }
)
_STRING: Final = frozenset(
    {Encoding.STRING_ARRAY, Encoding.CATEGORICAL, Encoding.NULLABLE_STRING_ARRAY}
)
# Errors that mean "this part of the file is invalid", as opposed to bugs.
_INVALID: Final = (EmdataError, ValueError, KeyError, TypeError)


class Severity(StrEnum):
    """How serious an issue is."""

    ERROR = "error"  # The file does not follow the specification.
    WARNING = "warning"  # Allowed, but probably not intended.


@dataclass(frozen=True)
class Issue:
    """One problem found in a file."""

    path: str
    message: str
    severity: Severity = Severity.ERROR

    def __str__(self) -> str:
        return f"{self.severity}: {self.path}: {self.message}"


@dataclass(frozen=True)
class Report:
    """Every issue found in one file."""

    file: str
    issues: tuple[Issue, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the file has no errors; warnings are allowed."""
        return all(i.severity is not Severity.ERROR for i in self.issues)

    def __str__(self) -> str:
        if not self.issues:
            return f"{self.file}: valid"
        errors = sum(i.severity is Severity.ERROR for i in self.issues)
        lines = [f"{self.file}: {errors} errors, {len(self.issues) - errors} warnings"]
        return "\n".join([*lines, *(f"  {issue}" for issue in self.issues)])


def validate(target: str | os.PathLike[str] | h5py.File) -> Report:
    """Check a file against the specification and report every problem found.

    Parameters
    ----------
    target
        Path of the file, or an HDF5 file open for reading.
    """
    if isinstance(target, h5py.File):
        return _Validator(target).run()
    try:
        file = h5py.File(target, "r")
    except OSError as error:
        return Report(str(target), (Issue("/", f"cannot open as HDF5: {error}"),))
    with file:
        return _Validator(file).run()


class _Validator:
    def __init__(self, file: h5py.File) -> None:
        self.file = file
        self.issues: list[Issue] = []

    def error(self, path: str, message: str) -> None:
        self.issues.append(Issue(path, message))

    def warn(self, path: str, message: str) -> None:
        self.issues.append(Issue(path, message, Severity.WARNING))

    def report(self, found: list[Problem]) -> None:
        for problem in found:
            self.error(problem.where, problem.message)

    def has_errors(self) -> bool:
        return any(i.severity is Severity.ERROR for i in self.issues)

    def attempt(self, path: str, fn: Callable[..., T], *args: Any) -> T | None:
        """Call ``fn``, recording an error and returning ``None`` if it fails."""
        try:
            return fn(*args)
        except _INVALID as error:
            self.error(path, describe(error))
            return None

    def node(self, path: str, kind: type[T]) -> T | None:
        """Return the object at ``path`` if it exists and is of ``kind``."""
        obj = self.file.get(path)
        if obj is not None and not isinstance(obj, kind):
            noun = "group" if kind is h5py.Group else "dataset"
            self.error(path, f"must be a {noun}")
            return None
        return obj

    def run(self) -> Report:
        if self.attempt("/", read_root_attrs, self.file) is not None:
            for name in sorted(set(self.file) - _ROOT_MEMBERS):
                self.warn(f"/{name}", "not in the specification; readers ignore it")
            if "particles" not in self.file and "maps" not in self.file:
                self.warn("/", "holds neither a particle set nor micrograph maps")
            particles = self.check_particles()
            self.check_maps(particles)
        return Report(str(self.file.filename), tuple(self.issues))

    # ------------------------------------------------------------------
    # Particle set
    # ------------------------------------------------------------------

    def check_particles(self) -> ParticleSet | None:
        """Check the stored structure, then read the set; see :meth:`read_particles`."""
        for name, table in TABLES.items():
            node = self.node(f"/{name}", h5py.Group)
            if node is not None:
                self.check_columns(node, {c.name: c for c in table.columns}, any_=False)
        node = self.node("/particles", h5py.Group)
        if node is None:
            return None
        self.check_ids(node)
        self.check_groups(node)
        if "provenance" in self.file:
            self.node("/provenance", h5py.Dataset)
        if self.has_errors():
            return None
        return self.read_particles(node)

    def check_ids(self, node: h5py.Group) -> None:
        if "id" not in node:
            self.error(node.name, "missing the id column")
        else:
            for problem in _column_problems(node["id"], PARTICLE_ID):
                self.error(node["id"].name, problem)
            n = len(node["id"])
            if read_attrs(node).get("n") != n:
                self.error(node.name, f"attribute n disagrees with the {n} ids")

    def check_groups(self, node: h5py.Group) -> None:
        for name in sorted(set(node) - _PARTICLE_MEMBERS):
            group = self.node(f"{node.name}/{name}", h5py.Group)
            if group is None:
                continue
            spec = STANDARD_GROUPS.get(name)
            if spec is None and not is_extension_name(name):
                self.error(group.name, "neither a standard group nor ext.<namespace>")
                continue
            columns = {} if spec is None else {c.name: c for c in spec.columns}
            self.check_columns(group, columns, any_=spec is None)
        arrays = self.node(f"{node.name}/arrays", h5py.Group)
        for child in [] if arrays is None else arrays.values():
            if not isinstance(child, h5py.Dataset):
                self.error(child.name, "must be a dataset")

    def read_particles(self, node: h5py.Group) -> ParticleSet | None:
        """Read leniently, then apply the rules about the whole set."""
        found: list[Problem] = []
        particles = self.attempt(node.name, ParticleSet.read_from, self.file, found)
        self.report(found)
        if particles is None:
            return None
        seen = {p.where for p in found}
        self.report([p for p in problems(particles) if p.where not in seen])
        return None if found else particles

    def check_columns(
        self, node: h5py.Group, specs: dict[str, ColumnSpec], *, any_: bool
    ) -> None:
        """Check stored columns against their specs; ``any_`` allows other columns."""
        order = read_attrs(node).get("column-order")
        if isinstance(order, list) and sorted(map(str, order)) != sorted(node):
            self.warn(
                node.name, "column-order does not list exactly the stored columns"
            )
        unknown = sorted(set(node) - set(specs))
        if unknown and not any_:
            self.error(
                node.name,
                f"columns {unknown} are not in the schema; program-specific columns "
                "belong in an ext.<namespace> group",
            )
        for name, child in node.items():
            if name in specs:
                for problem in _column_problems(child, specs[name]):
                    self.error(child.name, problem)
            else:
                self.attempt(child.name, encoding_of, child)

    # ------------------------------------------------------------------
    # Micrograph maps
    # ------------------------------------------------------------------

    def check_maps(self, particles: ParticleSet | None) -> None:
        node = self.node("/maps", h5py.Group)
        if node is None:
            return
        entries = []
        for name, entry in node.items():
            if not isinstance(entry, h5py.Group):
                self.error(entry.name, "must be a group")
                continue
            maps = self.attempt(entry.name, MicrographMaps.read_from, entry)
            if maps is None:
                continue
            if maps.micrograph.name != name:
                self.error(
                    entry.name, f"holds the maps of micrograph {maps.micrograph.name!r}"
                )
            for fs_name, fs in maps.fieldsets.items():
                self.check_fieldset(f"{entry.name}/fieldsets/{fs_name}", fs)
                if fs_name.startswith("ext.") and not _EXTENSION_NODE.match(fs_name):
                    self.error(
                        f"{entry.name}/fieldsets/{fs_name}",
                        "extension fieldsets are named ext.<namespace>[.<suffix>]",
                    )
            for array_name in maps.arrays:
                if array_name.startswith("ext.") and not _EXTENSION_NODE.match(
                    array_name
                ):
                    self.error(
                        f"{entry.name}/arrays/{array_name}",
                        "extension arrays are named ext.<namespace>[.<suffix>]",
                    )
            entries.append(maps)
        self.report(maps_problems(entries, particles))

    def check_fieldset(self, path: str, fs: FieldSet) -> None:
        unlisted = sorted(set(self.file[path]) - set(fs.fields) - {"index"})
        if unlisted:
            self.warn(path, f"{unlisted} not in column-order; readers skip them")
        if fs.index is not None:
            # Rebuild with the index in memory, which checks its range.
            index = np.asarray(fs.index[()])
            self.attempt(path, FieldSet, fs.grid, fs.fields, index, fs.producer)


_EXTENSION_NODE = re.compile(r"^ext\.[a-z][a-z0-9_]*(\.[A-Za-z0-9_]+)*$")


def _column_problems(node: h5py.Group | h5py.Dataset, spec: ColumnSpec) -> list[str]:
    """Compare a stored standard column with its schema."""
    try:
        encoding = encoding_of(node)
    except EmdataError as error:
        return [str(error)]
    problems = []
    if encoding in _NULLABLE and not spec.nullable:
        problems.append("is stored as nullable but the column is not nullable")
    if spec.dtype.numpy is None:
        if encoding not in _STRING:
            problems.append(f"is stored as {encoding}, expected strings")
    elif encoding in _STRING:
        problems.append(f"is stored as {encoding}, expected {spec.dtype}")
    else:
        data = node if isinstance(node, h5py.Dataset) else node["values"]
        if data.dtype != spec.dtype.numpy or data.ndim != 1:
            problems.append(
                f"is stored as {data.ndim}D {data.dtype}, expected 1D {spec.dtype}"
            )
    units = read_attrs(node).get("units")
    if units != spec.units.value:
        problems.append(f"has units {units!r}, expected {spec.units.value!r}")
    return problems
