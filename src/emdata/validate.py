"""Validation of emdata files against the specification."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, TypeVar

import h5py
import numpy as np
import pydantic

from emdata.columns import ColumnGroup
from emdata.conventions import parse_convention
from emdata.errors import EmdataError
from emdata.io import Encoding, column_length, encoding_of, read_attrs, read_column
from emdata.maps import FieldSet, _read_micrograph_ref
from emdata.micrographs import MicrographRef
from emdata.particles import _RESERVED, ParticleSet, _group_order, _layout_problems
from emdata.provenance import Provenance
from emdata.schema import (
    MICROGRAPHS,
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
    ColumnSpec,
    GroupSpec,
    TableSpec,
    is_extension_name,
)
from emdata.spec import read_root_attrs

__all__ = ["Issue", "Report", "Severity", "validate"]

T = TypeVar("T")

_ROOT_MEMBERS: Final = frozenset({"particles", "provenance", "maps", *TABLES})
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
        self.micrographs: dict[str, MicrographRef] = {}

    def error(self, path: str, message: str) -> None:
        self.issues.append(Issue(path, message))

    def warn(self, path: str, message: str) -> None:
        self.issues.append(Issue(path, message, Severity.WARNING))

    def has_errors(self, *prefixes: str) -> bool:
        """Whether an error was recorded at or below any of ``prefixes``."""
        return any(
            i.severity is Severity.ERROR and i.path.startswith(prefixes)
            for i in self.issues
        )

    def attempt(self, path: str, fn: Callable[..., T], *args: Any) -> T | None:
        """Call ``fn``, recording an error and returning ``None`` if it fails."""
        try:
            return fn(*args)
        except _INVALID as error:
            self.error(path, _describe(error))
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
            self.check_tables()
            self.check_particles()
            self.check_maps()
        return Report(str(self.file.filename), tuple(self.issues))

    # ------------------------------------------------------------------
    # Column groups and tables
    # ------------------------------------------------------------------

    def check_group(
        self, node: h5py.Group, spec: GroupSpec | TableSpec | None, n: int | None
    ) -> None:
        """Check a group's descriptors and columns."""
        path, attrs = node.name, read_attrs(node)
        self.check_convention(path, attrs, spec)

        order = attrs.get("column-order")
        if isinstance(order, list) and sorted(map(str, order)) != sorted(node):
            self.warn(path, "column-order does not list exactly the stored columns")
        if spec is not None:
            missing = [c for c in spec.required_columns if c not in node]
            if missing:
                self.error(path, f"missing required columns {missing}")
            unknown = sorted(set(node) - set(spec.column_names))
            if unknown:
                self.error(
                    path,
                    f"columns {unknown} are not in the schema; program-specific "
                    "columns belong in an ext.<namespace> group",
                )

        lengths = {}
        for name, child in node.items():
            length = self.attempt(child.name, column_length, child)
            if length is None:
                continue
            lengths[child.name] = length
            if spec is not None and name in spec.column_names:
                for problem in _column_problems(child, spec.column(name)):
                    self.error(child.name, problem)
        if n is not None:
            for column, length in lengths.items():
                if length != n:
                    self.error(column, f"has {length} rows, expected {n}")
        elif len(set(lengths.values())) > 1:
            self.error(
                path, f"columns differ in length {sorted(set(lengths.values()))}"
            )

    def check_convention(
        self, path: str, attrs: dict[str, Any], spec: GroupSpec | TableSpec | None
    ) -> None:
        """Check descriptors: canonical in standard groups, parseable elsewhere."""
        model = spec.convention if spec is not None else None
        if model is None and "convention" not in attrs:
            return
        convention = self.attempt(path, parse_convention, attrs)
        if convention is None or model is None:
            return
        if not isinstance(convention, model):
            self.error(path, f"needs a {model.__name__} descriptor")
        else:
            self.attempt(path, convention.require_canonical)

    def check_tables(self) -> None:
        for name, spec in TABLES.items():
            node = self.node(f"/{name}", h5py.Group)
            if node is not None:
                self.check_group(node, spec, None)
        node = self.file.get("/micrographs")
        if isinstance(node, h5py.Group) and not self.has_errors(node.name):
            table = ColumnGroup.from_node("micrographs", node, MICROGRAPHS)
            refs = self.attempt(node.name, MicrographRef.from_table, table) or []
            names = [r.name for r in refs]
            duplicates = sorted({x for x in names if names.count(x) > 1})
            if duplicates:
                self.error(node.name, f"micrograph names {duplicates} are not unique")
            self.micrographs = {r.name: r for r in refs}

    # ------------------------------------------------------------------
    # Particle set
    # ------------------------------------------------------------------

    def check_particles(self) -> None:
        node = self.node("/particles", h5py.Group)
        if node is None:
            return
        path, attrs = node.name, read_attrs(node)
        if attrs.get("kind") != "particle_set":
            self.error(path, "kind must be 'particle_set'")

        n = self.check_ids(node)
        if n is not None and attrs.get("n") != n:
            self.error(path, f"attribute n = {attrs.get('n')} but id has {n} rows")

        columns: dict[str, list[str]] = {}
        for name in sorted(set(node) - _RESERVED, key=_group_order):
            group = self.node(f"{path}/{name}", h5py.Group)
            if group is None:
                continue
            if name not in STANDARD_GROUPS and not is_extension_name(name):
                self.error(group.name, "neither a standard group nor ext.<namespace>")
                continue
            self.check_group(group, STANDARD_GROUPS.get(name), n)
            columns[name] = list(group)

        arrays = self.node(f"{path}/arrays", h5py.Group)
        array_nodes = [] if arrays is None else list(arrays.values())
        array_names = [child.name.rsplit("/", 1)[-1] for child in array_nodes]
        for child in array_nodes:
            length = self.attempt(child.name, column_length, child)
            if n is not None and length is not None and length != n:
                self.error(child.name, f"has {length} rows, expected {n}")

        tables = [t for t in TABLES if t in self.file]
        for problem in _layout_problems(columns, array_names, tables):
            self.error(path, problem)

        if "provenance" in self.file:
            self.attempt("/provenance", _read_provenance, self.file["provenance"])

        # Row references are checked only once the structure is valid.
        if not self.has_errors(path, "/optics", "/micrographs", "/provenance"):
            particles = ParticleSet.read_from(self.file)
            for problem in particles._reference_problems():
                self.error(path, problem)

    def check_ids(self, node: h5py.Group) -> int | None:
        """Check the id column; return the number of particles if known."""
        if "id" not in node:
            self.error(node.name, "missing the id column")
            return None
        column = node["id"]
        ids = self.attempt(column.name, read_column, column)
        if ids is None:
            return None
        for problem in _column_problems(column, PARTICLE_ID):
            self.error(column.name, problem)
        values = np.asarray(ids)
        duplicates = len(values) - len(np.unique(values))
        if duplicates:
            self.error(column.name, f"duplicate ids: {duplicates}")
        return len(values)

    # ------------------------------------------------------------------
    # Micrograph maps
    # ------------------------------------------------------------------

    def check_maps(self) -> None:
        maps = self.node("/maps", h5py.Group)
        if maps is None:
            return
        for name, entry in maps.items():
            if not isinstance(entry, h5py.Group):
                self.error(entry.name, "must be a group")
                continue
            ref = self.attempt(entry.name, _read_micrograph_ref, entry)
            if ref is not None:
                if ref.name != name:
                    self.error(entry.name, f"holds the maps of micrograph {ref.name!r}")
                row = self.micrographs.get(ref.name)
                if row is not None and not row.matches(ref):
                    self.error(
                        entry.name,
                        "micrograph disagrees with the /micrographs row of that name",
                    )
            for member in ("fieldsets", "scalars"):
                if self.node(f"{entry.name}/{member}", h5py.Group) is None:
                    self.error(entry.name, f"missing the {member} group")
            if "provenance" not in entry:
                self.error(entry.name, "missing provenance")
            else:
                self.attempt(
                    entry["provenance"].name, _read_provenance, entry["provenance"]
                )
            fieldsets = entry.get("fieldsets")
            if isinstance(fieldsets, h5py.Group):
                for node in fieldsets.values():
                    self.check_fieldset(node)

    def check_fieldset(self, node: h5py.Group) -> None:
        fs = self.attempt(node.name, FieldSet.read_from, node)
        if fs is None:
            return
        unlisted = sorted(set(node) - set(fs.fields) - {"index"})
        if unlisted:
            self.warn(node.name, f"{unlisted} not in column-order; readers skip them")
        if fs.index is not None:
            # Re-run the FieldSet checks with the index in memory to check its range.
            index = np.asarray(fs.index[()])
            self.attempt(node.name, lambda: dataclasses.replace(fs, index=index))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _column_problems(node: h5py.Group | h5py.Dataset, spec: ColumnSpec) -> list[str]:
    """Compare a stored standard column with its schema."""
    problems = []
    encoding = encoding_of(node)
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


def _read_provenance(dataset: h5py.Dataset) -> Provenance:
    return Provenance.model_validate_json(dataset.asstr()[()])


def _describe(error: Exception) -> str:
    """Render an exception as a one-line message."""
    if isinstance(error, pydantic.ValidationError):
        parts = []
        for e in error.errors():
            loc = ".".join(map(str, e["loc"]))
            msg = e["msg"].removeprefix("Value error, ")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts)
    return (
        str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
    )
