"""Columns and column groups: the building blocks of particle sets and tables."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Self

import h5py
import numpy as np
import numpy.typing as npt

from emdata.conventions import Convention, parse_convention
from emdata.errors import ConventionError, SchemaError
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
from emdata.schema import (
    STANDARD_GROUPS,
    TABLES,
    GroupSpec,
    TableSpec,
    is_extension_name,
)

__all__ = ["Column", "ColumnGroup"]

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
        """Return all values as an array; categoricals are decoded."""
        values = self.values
        return values.to_values() if isinstance(values, Categorical) else values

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
    """A named set of equal-length columns with a convention descriptor.

    Standard particle groups and root tables are checked against their schema and
    must hold the canonical convention. Extension groups (``ext.<namespace>``)
    may hold any columns and any declared convention.
    """

    name: str
    columns: Mapping[str, Column]
    convention: Convention | None = None
    spec: GroupSpec | TableSpec | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        lengths = {len(column) for column in self.columns.values()}
        if len(lengths) > 1:
            raise SchemaError(
                f"{self.name}: columns differ in length {sorted(lengths)}"
            )
        if self.spec is None:  # extension, or a group from a newer writer
            return
        missing = [c for c in self.spec.required_columns if c not in self.columns]
        if missing:
            raise SchemaError(f"group {self.name!r} is missing columns {missing}")
        model = self.spec.convention
        if model is not None:
            if not isinstance(self.convention, model):
                raise ConventionError(f"group {self.name!r} needs a {model.__name__}")
            self.convention.require_canonical(self.name)

    @classmethod
    def create(
        cls,
        name: str,
        columns: Mapping[str, Any],
        convention: Convention | None = None,
        *,
        table: bool = False,
    ) -> ColumnGroup:
        """Build a group from values, checking them against the schema.

        Parameters
        ----------
        name
            Standard group name, root table name (with ``table=True``) or
            ``ext.<namespace>``.
        columns
            Column values by name. Standard columns are cast to their schema dtype
            and get their units and description; unknown columns are rejected.
        convention
            Descriptor. Defaults to the canonical one when it has no declared fields.
        table
            Whether ``name`` is a root table (``optics``, ``micrographs``).
        """
        spec = TABLES.get(name) if table else STANDARD_GROUPS.get(name)
        if spec is None:
            if table or not is_extension_name(name):
                kind = "table" if table else "standard group or ext.<namespace>"
                raise SchemaError(f"{name!r} is not a {kind}")
            return cls(
                name, {k: Column.from_values(v) for k, v in columns.items()}, convention
            )

        unknown = sorted(set(columns) - set(spec.column_names))
        if unknown:
            raise SchemaError(f"group {name!r} has no columns {unknown}")
        built = {
            c.name: Column.from_values(
                c.coerce(columns[c.name]), c.units.value, c.description
            )
            for c in spec.columns  # schema order
            if c.name in columns
        }
        if convention is None and spec.convention is not None:
            try:
                convention = spec.convention.model_validate({})
            except ValueError:
                needed = ", ".join(sorted(spec.convention.declared_fields()))
                raise ConventionError(
                    f"group {name!r} needs an explicit "
                    f"{spec.convention.__name__} stating {needed}"
                ) from None
        return cls(name, built, convention, spec)

    @classmethod
    def from_node(
        cls, name: str, node: h5py.Group, spec: GroupSpec | TableSpec | None
    ) -> ColumnGroup:
        """Read a group written by :meth:`write`; columns stay lazy."""
        attrs = read_attrs(node)
        order = [str(c) for c in attrs.get("column-order", [])]  # type: ignore[union-attr]
        order += sorted(set(node) - set(order))
        convention = parse_convention(attrs) if "convention" in attrs else None
        return cls(
            name, {c: Column.from_node(node[c]) for c in order}, convention, spec
        )

    def write(
        self, parent: h5py.Group, dataset_options: Mapping[str, Any] | None = None
    ) -> None:
        """Write as a subgroup of ``parent``."""
        node = parent.create_group(self.name)
        attrs: dict[str, Any] = {"column-order": list(self.columns)}
        if self.spec is not None:
            attrs["version"] = self.spec.version
        if self.convention is not None:
            attrs.update(self.convention.to_attrs())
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
