"""The particle set: an identifier column plus optional column groups and arrays."""

from __future__ import annotations

import dataclasses
import itertools
import os
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Self, overload

import h5py
import numpy as np
import numpy.typing as npt

from emdata.columns import Column, ColumnGroup
from emdata.errors import MissingGroupError, SchemaError
from emdata.io import (
    Categorical,
    ColumnValues,
    Rows,
    atomic_h5,
    concat_values,
    read_attrs,
    row_indices,
    to_list,
    write_attrs,
)
from emdata.micrographs import MicrographRef
from emdata.provenance import Operation, Provenance
from emdata.schema import (
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
    GroupSpec,
    is_extension_name,
    missing_dependencies,
)
from emdata.spec import write_root_attrs

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["ParticleSet", "StackShape"]

PARTICLE_SET_VERSION = "0.1.0"
_RESERVED = frozenset({"id", "arrays"})
# Columns that index rows of a root table: (group, column) -> table.
_TABLE_REFERENCES = {
    ("source", "micrograph"): "micrographs",
    ("optics", "group"): "optics",
}


class _GroupAccessor:
    """Read-only attribute returning a standard group of a particle set."""

    def __init__(self, group: str) -> None:
        self.group = group

    @overload
    def __get__(self, obj: None, owner: type[Any]) -> Self: ...
    @overload
    def __get__(self, obj: ParticleSet, owner: type[Any]) -> ColumnGroup: ...
    def __get__(self, obj: ParticleSet | None, owner: type[Any]) -> Self | ColumnGroup:
        return self if obj is None else obj.group(self.group)


class StackShape(StrEnum):
    """What a particle set holds (plan section 2.2)."""

    COORDINATES = "coordinates"
    IMAGES = "images"
    BOTH = "both"
    NEITHER = "neither"


@dataclass(frozen=True, eq=False)
class ParticleSet:
    """Particles with ``id`` column plus groups, per-particle arrays and tables."""

    id: Column
    groups: Mapping[str, ColumnGroup] = field(default_factory=dict)
    arrays: Mapping[str, Column] = field(default_factory=dict)
    tables: Mapping[str, ColumnGroup] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        n = len(self.id)
        for key, group in self.groups.items():
            if key != group.name or key in _RESERVED:
                raise SchemaError(f"invalid group key {key!r} for group {group.name!r}")
            if group.spec is not None and not isinstance(group.spec, GroupSpec):
                raise SchemaError(f"{key!r} is a table, not a particle group")
            if group.n not in (None, n):
                raise SchemaError(f"group {key!r} has {group.n} rows, expected {n}")
        for key, array in self.arrays.items():
            if len(array) != n:
                raise SchemaError(f"array {key!r} has {len(array)} rows, expected {n}")
        for key, table in self.tables.items():
            if TABLES.get(key) is not table.spec:
                raise SchemaError(f"{key!r} is not a root table")

        problems = _layout_problems(
            {k: list(g.columns) for k, g in self.groups.items()},
            self.arrays,
            self.tables,
        )
        if problems:
            raise SchemaError("; ".join(problems))

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        groups: Iterable[ColumnGroup] = (),
        *,
        ids: npt.ArrayLike | None = None,
        arrays: Mapping[str, npt.ArrayLike] | None = None,
        tables: Iterable[ColumnGroup] = (),
        provenance: Provenance | None = None,
    ) -> ParticleSet:
        """Build a particle set, checking identifiers and table references.

        Parameters
        ----------
        groups
            Column groups, from :meth:`ColumnGroup.create`.
        ids
            Unique non-negative identifiers; default ``0 .. n-1``.
        arrays
            Per-particle arrays of shape ``(n, ...)``, e.g. ``{"image": stack}``.
        tables
            Root tables (``optics``, ``micrographs``) the groups refer to.
        provenance
            Producer and history.
        """
        group_list = sorted(groups, key=lambda g: _group_order(g.name))
        array_columns = {k: Column.from_values(v) for k, v in (arrays or {}).items()}

        if ids is None:
            lengths = [g.n for g in group_list if g.n is not None]
            lengths += [len(a) for a in array_columns.values()]
            if not lengths:
                raise SchemaError("cannot infer the number of particles; pass ids")
            ids = np.arange(lengths[0], dtype=np.uint64)
        id_values = np.asarray(PARTICLE_ID.coerce(ids))
        if len(np.unique(id_values)) != len(id_values):
            raise SchemaError("particle ids must be unique")

        particles = cls(
            id=Column.from_values(
                id_values, PARTICLE_ID.units.value, PARTICLE_ID.description
            ),
            groups={g.name: g for g in group_list},
            arrays=array_columns,
            tables={t.name: t for t in tables},
            provenance=provenance or Provenance(),
        )
        problems = particles._reference_problems()
        if problems:
            raise SchemaError("; ".join(problems))
        return particles

    def _reference_problems(self) -> list[str]:
        """Describe duplicate micrograph names and row references out of range."""
        problems = []
        if "micrographs" in self.tables:
            names = self.tables["micrographs"]["name"]
            if len(set(names.tolist())) != len(names):
                problems.append("micrograph names must be unique")
        for (group, column), table in _TABLE_REFERENCES.items():
            if group in self.groups and table in self.tables:
                rows = np.asarray(self.groups[group][column])
                size = self.tables[table].n or 0
                if rows.size and (rows.min() < 0 or rows.max() >= size):
                    problems.append(
                        f"{group}/{column} must index rows of /{table} (0..{size - 1})"
                    )
        return problems

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def ids(self) -> npt.NDArray[np.uint64]:
        """Particle identifiers."""
        return self.id.to_numpy()

    @property
    def n(self) -> int:
        """Number of particles."""
        return len(self.id)

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> StackShape:
        """Whether the set holds coordinates, images, both or neither."""
        coordinates = self.has("source", "position")
        images = self.has("image") or "image" in self.arrays
        if coordinates and images:
            return StackShape.BOTH
        if coordinates:
            return StackShape.COORDINATES
        return StackShape.IMAGES if images else StackShape.NEITHER

    def has(self, *groups: str) -> bool:
        """Whether every named group is present."""
        return all(g in self.groups for g in groups)

    def require(self, *groups: str) -> None:
        """Raise :class:`~emdata.errors.MissingGroupError` naming absent groups."""
        missing = [g for g in groups if g not in self.groups]
        if missing:
            present = ", ".join(self.groups) or "none"
            raise MissingGroupError(
                f"particle set lacks groups {missing} (present: {present})"
            )

    def group(self, name: str) -> ColumnGroup:
        """Return the named group; raise MissingGroupError if absent."""
        self.require(name)
        return self.groups[name]

    def table(self, name: str) -> ColumnGroup:
        """Return the named root table; raise MissingGroupError if absent."""
        if name not in self.tables:
            raise MissingGroupError(f"particle set has no /{name} table")
        return self.tables[name]

    def images(
        self, rows: Rows | None = None, *, root: str | os.PathLike[str] | None = None
    ) -> npt.NDArray[Any]:
        """Return particle images as an ``(n, h, w)`` array.

        Notes
        -----
        Images come from ``arrays/image`` if embedded, else from the MRC stacks named by
        ``image/path`` and ``image/index``.

        Parameters
        ----------
        rows
            Slice, indices or mask of the particles; default all.
        root
            Directory that relative stack paths are relative to.
        """
        # NOTE: Is it possible to re-structure code layout to avoid circular import?
        from emdata.images import read_images  # noqa: PLC0415 - circular import

        return read_images(self, rows, root=root)

    image = _GroupAccessor("image")
    source = _GroupAccessor("source")
    position = _GroupAccessor("position")
    shift = _GroupAccessor("shift")
    pose = _GroupAccessor("pose")
    ctf = _GroupAccessor("ctf")
    optics = _GroupAccessor("optics")
    split = _GroupAccessor("split")
    class_ = _GroupAccessor("class")
    pick = _GroupAccessor("pick")
    template_match = _GroupAccessor("template_match")

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def select(self, rows: Rows) -> ParticleSet:
        """Select particles by slice, indices or mask; lazy columns stay lazy."""
        index = row_indices(rows, self.n)
        operation = Operation(
            name="select", parameters={"n_in": self.n, "n_out": len(index)}
        )
        return dataclasses.replace(
            self,
            id=self.id.take(index),
            groups={k: g.take(index) for k, g in self.groups.items()},
            arrays={k: a.take(index) for k, a in self.arrays.items()},
            provenance=self.provenance.with_operation(operation),
        )

    def concat(self, *others: ParticleSet, renumber_ids: bool = False) -> ParticleSet:
        """Concatenate particle sets with the same groups, columns and conventions.

        Root tables are concatenated and deduplicated (micrographs by identity, see
        :meth:`MicrographRef.matches`; optics by identical rows), and the indices
        into them are remapped. Arrays are loaded into memory. With
        ``renumber_ids``, ids become ``0 .. n-1``; otherwise they must not repeat.
        """
        sets = (self, *others)
        _check_compatible(sets)

        tables: dict[str, ColumnGroup] = {}
        remaps: dict[str, list[npt.NDArray[np.intp]]] = {}
        for name in self.tables:
            merge = _merge_micrographs if name == "micrographs" else _merge_rows
            tables[name], remaps[name] = merge([s.tables[name] for s in sets])

        groups: dict[str, ColumnGroup] = {}
        for name, group in self.groups.items():
            columns = {}
            for column_name, column in group.columns.items():
                parts = [s.groups[name].columns[column_name].values for s in sets]
                table = _TABLE_REFERENCES.get((name, column_name))
                if table is not None:
                    parts = [
                        remaps[table][i][np.asarray(p)] for i, p in enumerate(parts)
                    ]
                columns[column_name] = column.with_values(concat_values(parts))
            groups[name] = dataclasses.replace(group, columns=columns)

        ids = np.concatenate([s.ids for s in sets])
        if renumber_ids:
            ids = np.arange(len(ids), dtype=np.uint64)
        elif len(np.unique(ids)) != len(ids):
            raise SchemaError("particle ids are not unique across the sets")
        operation = Operation(name="concat", parameters={"n": [s.n for s in sets]})
        return ParticleSet(
            id=self.id.with_values(ids),
            groups=groups,
            arrays={
                k: a.with_values(concat_values([s.arrays[k].values for s in sets]))
                for k, a in self.arrays.items()
            },
            tables=tables,
            provenance=self.provenance.merged(
                *(s.provenance for s in others)
            ).with_operation(operation),
        )

    def by_micrograph(self) -> Iterator[tuple[int, ParticleSet]]:
        """Yield ``(micrograph row, particles on it)`` for each micrograph present."""
        rows = np.asarray(self.source["micrograph"])
        order = np.argsort(rows, kind="stable")
        micrographs, starts = np.unique(rows[order], return_index=True)
        for micrograph, chunk in zip(
            micrographs, np.split(order, starts[1:]), strict=True
        ):
            yield int(micrograph), self.select(chunk)

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten groups into a pandas DataFrame with ``group/column`` names."""
        try:
            import pandas as pd  # noqa: PLC0415 - optional dependency
        except ImportError:  # pragma: no cover
            raise ImportError(
                "to_dataframe requires pandas: pip install emdata[pandas]"
            ) from None
        data: dict[str, Any] = {"id": self.id.values}
        for group in self.groups.values():
            for name, column in group.columns.items():
                data[f"{group.name}/{name}"] = _to_pandas(column.values)
        return pd.DataFrame(data)

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        dataset_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write to a new emdata file atomically.

        Parameters
        ----------
        path
            Destination; replaced only once fully written.
        dataset_options
            ``h5py.Group.create_dataset`` keyword arguments (compression, chunks).
        """
        with atomic_h5(path) as file:
            write_root_attrs(file)
            self.write_into(file, dataset_options)

    def write_into(
        self, file: h5py.File, dataset_options: Mapping[str, Any] | None = None
    ) -> None:
        """Write ``/particles``, the tables and ``/provenance`` into an open file."""
        node = file.create_group("particles")
        write_attrs(
            node, {"kind": "particle_set", "version": PARTICLE_SET_VERSION, "n": self.n}
        )
        self.id.write(node, "id", dataset_options)

        for group in self.groups.values():
            group.write(node, dataset_options)

        if self.arrays:
            arrays = node.create_group("arrays")
            for name, array in self.arrays.items():
                array.write(arrays, name, dataset_options)

        for table in self.tables.values():
            table.write(file, dataset_options)

        file.create_dataset(
            "provenance",
            data=self.provenance.model_dump_json(),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    @classmethod
    def read_from(cls, file: h5py.File) -> ParticleSet:
        """Read the particle set of an open file; columns stay lazy."""
        if "particles" not in file:
            raise MissingGroupError(f"{file.filename} holds no particle set")

        node = file["particles"]

        if read_attrs(node).get("kind") != "particle_set":
            raise SchemaError(f"{node.name} is not a particle set")

        groups = {
            name: ColumnGroup.from_node(name, node[name], STANDARD_GROUPS.get(name))
            for name in sorted(set(node) - _RESERVED, key=_group_order)
        }
        arrays = (
            {name: Column.from_node(child) for name, child in node["arrays"].items()}
            if "arrays" in node
            else {}
        )
        tables = {
            name: ColumnGroup.from_node(name, file[name], spec)
            for name, spec in TABLES.items()
            if name in file
        }
        provenance = (
            Provenance.model_validate_json(file["provenance"].asstr()[()])
            if "provenance" in file
            else Provenance()
        )

        return cls(Column.from_node(node["id"]), groups, arrays, tables, provenance)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _layout_problems(
    groups: Mapping[str, Collection[str]],
    arrays: Collection[str],
    tables: Collection[str],
) -> list[str]:
    """Describe groups, tables and arrays that a particle set lacks.

    Parameters
    ----------
    groups
        Column names of each group present, by group name.
    arrays, tables
        Names of the arrays and root tables present.
    """
    known = [g for g in groups if g in STANDARD_GROUPS or is_extension_name(g)]
    problems = missing_dependencies(known, tables)
    if "image" in groups:
        has_path, has_index = "path" in groups["image"], "index" in groups["image"]
        if has_path != has_index:
            problems.append("image needs both path and index, or neither")
        elif not has_path and "image" not in arrays:
            problems.append("image without path and index needs arrays['image']")
    return problems


def _group_order(name: str) -> tuple[int, str]:
    """Sort key: standard groups in schema order, then other groups by name."""
    standard = list(STANDARD_GROUPS)
    return (
        (standard.index(name), "") if name in STANDARD_GROUPS else (len(standard), name)
    )


def _check_compatible(sets: Sequence[ParticleSet]) -> None:
    first = sets[0]
    for other in sets[1:]:
        if list(other.groups) != list(first.groups):
            raise SchemaError(
                f"groups differ: {list(first.groups)} vs {list(other.groups)}"
            )
        if set(other.arrays) != set(first.arrays) or set(other.tables) != set(
            first.tables
        ):
            raise SchemaError("arrays or tables differ between particle sets")
        pairs = [*zip(first.groups.values(), other.groups.values(), strict=True)]
        pairs += [(first.tables[k], other.tables[k]) for k in first.tables]
        for a, b in pairs:
            if list(a.columns) != list(b.columns):
                raise SchemaError(f"columns of {a.name!r} differ")
            if a.convention != b.convention:
                raise SchemaError(f"conventions of {a.name!r} differ")


Merged = tuple[ColumnGroup, list[npt.NDArray[np.intp]]]


def _split_remap(
    remap: list[int], tables: Sequence[ColumnGroup]
) -> list[npt.NDArray[np.intp]]:
    bounds = np.cumsum([0, *(t.n or 0 for t in tables)])
    array = np.asarray(remap, dtype=np.intp)
    return [array[a:b] for a, b in itertools.pairwise(bounds)]


def _merge_micrographs(tables: Sequence[ColumnGroup]) -> Merged:
    """Merge micrograph tables by identity; return the table and per-table remaps."""
    merged: dict[str, MicrographRef] = {}
    remap: list[int] = []
    for ref in (r for t in tables for r in MicrographRef.from_table(t)):
        kept = merged.setdefault(ref.name, ref)
        if not kept.matches(ref):
            raise SchemaError(f"micrographs named {ref.name!r} differ")
        remap.append(list(merged).index(ref.name))
    return MicrographRef.to_table(list(merged.values())), _split_remap(remap, tables)


def _merge_rows(tables: Sequence[ColumnGroup]) -> Merged:
    """Merge tables keeping one copy of identical rows; return per-table remaps."""
    first = tables[0]
    lists = [
        to_list(concat_values([t.columns[c].values for t in tables]))
        for c in first.columns
    ]
    seen: dict[tuple[Any, ...], int] = {}
    keep: list[int] = []
    remap: list[int] = []
    for i, row in enumerate(zip(*lists, strict=True)):
        if row not in seen:
            seen[row] = len(keep)
            keep.append(i)
        remap.append(seen[row])

    index = np.asarray(keep, dtype=np.intp)
    columns = {
        name: column.with_values(
            concat_values([t.columns[name].values for t in tables]).take(index, axis=0)
        )
        for name, column in first.columns.items()
    }
    return dataclasses.replace(first, columns=columns), _split_remap(remap, tables)


def _to_pandas(values: ColumnValues) -> Any:
    import pandas as pd  # noqa: PLC0415 - optional dependency

    if isinstance(values, Categorical):
        return pd.Categorical.from_codes(
            values.codes, pd.Index(values.categories), values.ordered
        )
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        kind = values.dtype.kind
        if kind in "iu":
            return pd.arrays.IntegerArray(values.data, mask)
        if kind == "b":
            return pd.arrays.BooleanArray(values.data, mask)
        return pd.array(to_list(values), dtype="string")
    return values
