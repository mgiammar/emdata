"""Columns and column groups: the building blocks of particle sets."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Self

import h5py
import numpy as np
import numpy.typing as npt

from emdata.errors import Problem, SchemaError, describe
from emdata.io import (
    Categorical,
    ColumnValues,
    Encoding,
    Rows,
    column_length,
    encoding_of,
    read_attrs,
    read_column,
    row_indices,
    write_attrs,
    write_column,
)
from emdata.metadata import Metadata
from emdata.schema import STANDARD_GROUPS, GroupSpec, is_extension_name

__all__ = ["Column", "ColumnGroup", "check_meta", "group_spec", "make_column"]

_COPY_CHUNK_BYTES = 64 * 2**20


@dataclass(frozen=True, eq=False)
class Column:
    """A column or per-particle array, held in memory or read lazily from HDF5.

    A lazy column keeps its HDF5 node (and a row selection) and reads on first
    access to :attr:`values`; its file must stay open until then.
    """

    units: str | None = None
    description: str | None = None
    _values: ColumnValues | None = field(default=None, repr=False)
    _node: h5py.Group | h5py.Dataset | None = field(default=None, repr=False)
    _rows: npt.NDArray[np.intp] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (self._values is None) == (self._node is None):
            raise ValueError("a column needs exactly one of values or an HDF5 node")

    @classmethod
    def from_values(
        cls, values: Any, units: str | None = None, description: str | None = None
    ) -> Column:
        """Create an in-memory column."""
        if not isinstance(values, Categorical | np.ma.MaskedArray):
            values = np.asarray(values)
        return cls(units, description, _values=values)

    @classmethod
    def from_node(cls, node: h5py.Group | h5py.Dataset) -> Column:
        """Create a lazy column backed by an HDF5 node written by :meth:`write`."""
        attrs = read_attrs(node)
        units, description = attrs.get("units"), attrs.get("description")
        return cls(
            units if isinstance(units, str) else None,
            description if isinstance(description, str) else None,
            _node=node,
        )

    @property
    def is_loaded(self) -> bool:
        """Whether values are in memory."""
        return self._node is None or "values" in self.__dict__

    @cached_property
    def values(self) -> ColumnValues:
        """All values, read and cached on first access."""
        if self._values is not None:
            return self._values
        assert self._node is not None
        return read_column(self._node, self._rows)

    def to_numpy(self) -> npt.NDArray[Any]:
        """Return all values as a read-only array; categoricals are decoded."""
        values = self.values
        array = values.to_values() if isinstance(values, Categorical) else values
        view = array.view()
        view.flags.writeable = False
        return view

    def __len__(self) -> int:
        if self._values is not None:
            return len(self._values)
        if self._rows is not None:
            return len(self._rows)
        assert self._node is not None
        return column_length(self._node)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the values: ``(n,)`` for a column, ``(n, ...)`` for an array."""
        if isinstance(self._node, h5py.Dataset):
            return (len(self), *self._node.shape[1:])
        values = self.values
        return (len(values),) if isinstance(values, Categorical) else values.shape

    def take(self, rows: Rows) -> Column:
        """Select rows; lazy columns stay lazy."""
        index = row_indices(rows, len(self))
        if self.is_loaded:
            return self.with_values(self.values.take(index, axis=0))
        base = index if self._rows is None else self._rows[index]
        return dataclasses.replace(self, _rows=base)

    def with_values(self, values: ColumnValues) -> Column:
        """Return an in-memory column with the same metadata."""
        return Column.from_values(values, self.units, self.description)

    def write(
        self,
        parent: h5py.Group,
        name: str,
        dataset_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write as ``parent[name]``; lazy dense arrays are copied without loading."""
        attrs = {
            k: v
            for k, v in (("units", self.units), ("description", self.description))
            if v is not None
        }
        node = self._node
        if self.is_loaded or node is None or encoding_of(node) is not Encoding.ARRAY:
            write_column(
                parent, name, self.values, attrs=attrs, dataset_options=dataset_options
            )
            return
        assert isinstance(node, h5py.Dataset)
        if self._rows is None and not dataset_options:
            parent.copy(node, name)
            return
        out = parent.create_dataset(
            name, shape=self.shape, dtype=node.dtype, **(dataset_options or {})
        )
        write_attrs(out, {**read_attrs(node), **attrs})
        row_bytes = max(node.dtype.itemsize * int(np.prod(self.shape[1:])), 1)
        step = max(_COPY_CHUNK_BYTES // row_bytes, 1)
        for start in range(0, len(self), step):
            stop = min(start + step, len(self))
            out[start:stop] = self.take(slice(start, stop)).values


@dataclass(frozen=True, eq=False)
class ColumnGroup:
    """A named set of equal-length columns of a particle set, with its metadata.

    Standard groups follow their schema (``spec``); extension groups
    (``ext.<namespace>``) hold any columns and no metadata. A group may be
    incomplete while it is being filled; :func:`emdata.rules.problems` reports it.
    """

    name: str
    columns: Mapping[str, Column]
    meta: Metadata | None = None
    spec: GroupSpec | None = field(default=None, repr=False)

    @classmethod
    def create(
        cls, name: str, columns: Mapping[str, Any], meta: Metadata | None = None
    ) -> ColumnGroup:
        """Build a group from values, checking each value as it enters.

        Standard columns are cast to their schema dtype (as copies) and get their
        units and description; unknown columns and metadata of the wrong model are
        rejected, and all columns must have the same length.
        """
        spec = group_spec(name)
        check_meta(name, spec, meta)
        built = {c: make_column(name, spec, c, v) for c, v in columns.items()}
        if spec is not None:  # schema order
            built = {c.name: built[c.name] for c in spec.columns if c.name in built}
        lengths = {len(column) for column in built.values()}
        if len(lengths) > 1:
            raise SchemaError(f"{name}: columns differ in length {sorted(lengths)}")
        return cls(name, built, meta, spec)

    @classmethod
    def from_node(
        cls, name: str, node: h5py.Group, problems: list[Problem] | None = None
    ) -> ColumnGroup:
        """Read a group written by :meth:`write`; columns stay lazy."""
        spec = STANDARD_GROUPS.get(name)
        attrs = read_attrs(node)
        listed = [str(c) for c in attrs.get("column-order", [])]  # type: ignore[union-attr]
        order = [c for c in listed if c in node] + sorted(set(node) - set(listed))
        meta = None
        model = None if spec is None else spec.meta
        if model is not None and any(k in attrs for k in model.model_fields):
            try:
                meta = model.from_attrs(attrs)
            except ValueError as error:
                if problems is None:
                    raise
                problems.append(Problem(node.name, describe(error)))
        return cls(name, {c: Column.from_node(node[c]) for c in order}, meta, spec)

    def write(
        self, parent: h5py.Group, dataset_options: Mapping[str, Any] | None = None
    ) -> None:
        """Write as a subgroup of ``parent``."""
        node = parent.create_group(self.name)
        attrs: dict[str, Any] = {"column-order": list(self.columns)}
        if self.meta is not None:
            attrs.update(self.meta.to_attrs())
        write_attrs(node, attrs)
        for name, column in self.columns.items():
            column.write(node, name, dataset_options)

    @property
    def n(self) -> int | None:
        """Number of rows, or ``None`` for a group without columns."""
        first = next(iter(self.columns.values()), None)
        return None if first is None else len(first)

    def __getitem__(self, column: str) -> npt.NDArray[Any]:
        """Return a column's values as an array; categoricals are decoded."""
        try:
            return self.columns[column].to_numpy()
        except KeyError:
            raise KeyError(f"group {self.name!r} has no column {column!r}") from None

    def __contains__(self, column: object) -> bool:
        return column in self.columns

    def take(self, rows: Rows) -> Self:
        """Select rows of every column."""
        return dataclasses.replace(
            self, columns={k: c.take(rows) for k, c in self.columns.items()}
        )


def group_spec(name: str) -> GroupSpec | None:
    """Return the schema of a standard group, or ``None`` for an extension group."""
    spec = STANDARD_GROUPS.get(name)
    if spec is None and not is_extension_name(name):
        raise SchemaError(f"{name!r} is not a standard group or ext.<namespace>")
    return spec


def check_meta(name: str, spec: GroupSpec | None, meta: Metadata | None) -> None:
    """Raise if ``meta`` is not the metadata model of the group, when given."""
    if meta is None:
        return
    model = None if spec is None else spec.meta
    if model is None:
        raise SchemaError(f"group {name!r} has no metadata")
    if not isinstance(meta, model):
        raise SchemaError(f"group {name!r} needs a {model.__name__}")


def make_column(group: str, spec: GroupSpec | None, name: str, values: Any) -> Column:
    """Check one column's values as they enter a group and copy them."""
    if spec is None:
        if isinstance(values, Categorical | np.ma.MaskedArray):
            return Column.from_values(values)
        return Column.from_values(np.array(values))
    if name not in spec.column_names:
        raise SchemaError(f"group {group!r} has no column {name!r}")
    column = spec.column(name)
    return Column.from_values(
        column.coerce(values), column.units.value, column.description
    )
