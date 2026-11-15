"""Column encodings, identical to AnnData's on-disk element encodings.

In memory a column is one of:

* ``numpy.ndarray`` of numbers or booleans (``array``),
* ``numpy.ndarray`` of ``str`` (``string-array``),
* ``numpy.ma.MaskedArray`` of integers, booleans or ``str``, masked where missing
  (``nullable-integer``, ``nullable-boolean``, ``nullable-string-array``),
* :class:`Categorical` (``categorical``).

Floating-point columns mark missing values with NaN; AnnData has no nullable float.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from emdata.errors import SchemaError
from emdata.io.attrs import read_attrs, write_attrs

__all__ = [
    "Categorical",
    "ColumnValues",
    "Encoding",
    "Rows",
    "column_length",
    "concat_values",
    "encoding_for",
    "encoding_of",
    "read_column",
    "row_indices",
    "to_list",
    "write_column",
]

_STR = h5py.string_dtype(encoding="utf-8")
_STRING_KINDS = frozenset("OUT")
# Read the whole span between the first and last selected row when it is small;
# otherwise read only the selected rows.
_SPAN_BYTES = 64 * 2**20


class Encoding(StrEnum):
    """AnnData ``encoding-type`` of a column."""

    ARRAY = "array"
    STRING_ARRAY = "string-array"
    CATEGORICAL = "categorical"
    NULLABLE_INTEGER = "nullable-integer"
    NULLABLE_BOOLEAN = "nullable-boolean"
    NULLABLE_STRING_ARRAY = "nullable-string-array"

    @property
    def version(self) -> str:
        """AnnData ``encoding-version`` written for this encoding."""
        return _VERSIONS[self]


_VERSIONS = {
    Encoding.ARRAY: "0.2.0",
    Encoding.STRING_ARRAY: "0.2.0",
    Encoding.CATEGORICAL: "0.2.0",
    Encoding.NULLABLE_INTEGER: "0.1.0",
    Encoding.NULLABLE_BOOLEAN: "0.1.0",
    Encoding.NULLABLE_STRING_ARRAY: "0.1.0",
}


@dataclass(frozen=True, eq=False)
class Categorical:
    """Categorical column: integer ``codes`` into ``categories``, -1 where missing."""

    codes: npt.NDArray[np.signedinteger[Any]]
    categories: npt.NDArray[Any]
    ordered: bool = field(default=False)

    def __post_init__(self) -> None:
        codes = np.asarray(self.codes)
        categories = _as_column_array(self.categories)
        if codes.ndim != 1 or codes.dtype.kind != "i":
            raise SchemaError(f"codes must be 1D signed integers, got {codes.dtype}")
        if categories.ndim != 1:
            raise SchemaError("categories must be 1D")
        if len(np.unique(categories)) != len(categories):
            raise SchemaError("categories must be unique")
        if codes.size and (codes.min() < -1 or codes.max() >= len(categories)):
            raise SchemaError("codes must lie in [-1, len(categories))")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "categories", categories)

    @classmethod
    def from_values(
        cls,
        values: Sequence[Any] | npt.NDArray[Any],
        categories: Sequence[Any] | npt.NDArray[Any] | None = None,
        *,
        ordered: bool = False,
    ) -> Categorical:
        """Encode values; ``None`` is missing. Categories default to sorted values."""
        items = list(values)
        present = [v for v in items if v is not None]
        cats = _as_column_array(
            np.unique(present) if categories is None else categories
        )
        lookup = {v: i for i, v in enumerate(cats.tolist())}
        try:
            codes = [-1 if v is None else lookup[v] for v in items]
        except KeyError as error:
            raise SchemaError(f"value {error.args[0]!r} is not a category") from None
        dtype = np.min_scalar_type(-max(len(cats), 1))
        return cls(np.asarray(codes, dtype=dtype), cats, ordered)

    def to_values(self) -> npt.NDArray[np.object_]:
        """Decode to an object array, ``None`` where missing."""
        out = np.empty(len(self.codes), dtype=object)
        present = self.codes >= 0
        out[present] = self.categories[self.codes[present]]
        out[~present] = None
        return out

    def take(self, indices: npt.ArrayLike, axis: int = 0) -> Categorical:
        """Select rows, with the signature of ``numpy.ndarray.take``."""
        codes = np.take(self.codes, np.asarray(indices, dtype=np.intp), axis=axis)
        return Categorical(codes, self.categories, self.ordered)

    @classmethod
    def concat(cls, parts: Sequence[Categorical]) -> Categorical:
        """Concatenate unordered categoricals; categories become the sorted union."""
        if any(p.ordered for p in parts):
            raise SchemaError("concatenating ordered categoricals is not supported")
        categories = np.unique(np.concatenate([p.categories for p in parts]))
        return cls.from_values(
            np.concatenate([p.to_values() for p in parts]), categories
        )

    def __len__(self) -> int:
        return len(self.codes)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Categorical)
            and self.ordered == other.ordered
            and np.array_equal(self.codes, other.codes)
            and np.array_equal(self.categories, other.categories)
        )

    __hash__ = None  # type: ignore[assignment]


ColumnValues = npt.NDArray[Any] | np.ma.MaskedArray[Any, Any] | Categorical
Rows = slice | Sequence[int] | npt.NDArray[np.integer[Any]] | npt.NDArray[np.bool_]


def concat_values(parts: Sequence[ColumnValues]) -> ColumnValues:
    """Concatenate column values of the same kind along the first axis."""
    if all(isinstance(p, Categorical) for p in parts):
        return Categorical.concat(parts)  # type: ignore[arg-type]
    if any(isinstance(p, Categorical) for p in parts):
        raise SchemaError("cannot concatenate categorical with other values")
    if any(isinstance(p, np.ma.MaskedArray) for p in parts):
        return np.ma.concatenate(parts)
    return np.concatenate(parts)


def to_list(values: ColumnValues) -> list[Any]:
    """Return column values as a Python list, ``None`` where missing."""
    if isinstance(values, Categorical):
        return list(values.to_values())
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values).tolist()
        return [
            None if m else v for v, m in zip(values.data.tolist(), mask, strict=True)
        ]
    return list(values.tolist())


def _as_column_array(values: Any) -> npt.NDArray[Any]:
    """Array with string data as an object array of ``str``."""
    array = np.asarray(values)
    if array.dtype.kind in _STRING_KINDS:
        array = array.astype(object)
        if not all(isinstance(item, str) for item in array.flat):
            raise SchemaError("object arrays must hold only str")
    return array


def encoding_for(values: ColumnValues) -> Encoding:
    """Return the encoding used to store ``values``."""
    if isinstance(values, Categorical):
        return Encoding.CATEGORICAL
    kind = np.asarray(values).dtype.kind
    if isinstance(values, np.ma.MaskedArray):
        if kind in "iu":
            return Encoding.NULLABLE_INTEGER
        if kind == "b":
            return Encoding.NULLABLE_BOOLEAN
        if kind in _STRING_KINDS:
            return Encoding.NULLABLE_STRING_ARRAY
        raise SchemaError(
            f"masked {values.dtype} columns are not supported; "
            "use NaN for missing floats"
        )
    if kind in "iufb":
        return Encoding.ARRAY
    if kind in _STRING_KINDS:
        return Encoding.STRING_ARRAY
    raise SchemaError(f"unsupported column dtype {np.asarray(values).dtype}")


def encoding_of(node: h5py.Group | h5py.Dataset) -> Encoding:
    """Return the encoding recorded on an HDF5 node."""
    name = node.attrs.get("encoding-type")
    if name is None:
        raise SchemaError(f"{node.name} has no encoding-type attribute")
    if isinstance(name, bytes):
        name = name.decode()
    try:
        return Encoding(name)
    except ValueError:
        raise SchemaError(f"{node.name} has unsupported encoding {name!r}") from None


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _encoding_attrs(encoding: Encoding) -> dict[str, Any]:
    return {"encoding-type": encoding.value, "encoding-version": encoding.version}


def _write_dataset(
    parent: h5py.Group,
    name: str,
    data: npt.NDArray[Any],
    options: Mapping[str, Any],
) -> h5py.Dataset:
    if data.dtype.kind in _STRING_KINDS:
        data = _as_column_array(data)
        dataset = parent.create_dataset(name, data=data, dtype=_STR, **options)
        write_attrs(dataset, _encoding_attrs(Encoding.STRING_ARRAY))
    else:
        dataset = parent.create_dataset(name, data=data, **options)
        write_attrs(dataset, _encoding_attrs(Encoding.ARRAY))
    return dataset


def write_column(
    parent: h5py.Group,
    name: str,
    values: ColumnValues,
    *,
    attrs: Mapping[str, Any] | None = None,
    dataset_options: Mapping[str, Any] | None = None,
) -> h5py.Group | h5py.Dataset:
    """Write a column under ``parent``.

    Parameters
    ----------
    parent
        Group to create the column in.
    name
        Name of the new dataset or group.
    values
        Column values; their type selects the encoding (see module docstring).
    attrs
        Extra attributes for the column node, e.g. ``units`` and ``description``.
    dataset_options
        Keyword arguments for ``h5py.Group.create_dataset`` (compression, chunks),
        applied to every dataset written.

    Returns
    -------
    h5py.Group or h5py.Dataset
        The node holding the column.
    """
    encoding = encoding_for(values)
    options = dict(dataset_options or {})
    node: h5py.Group | h5py.Dataset

    if encoding in (Encoding.ARRAY, Encoding.STRING_ARRAY):
        assert not isinstance(values, Categorical)
        node = _write_dataset(parent, name, np.asarray(values), options)
    elif encoding is Encoding.CATEGORICAL:
        assert isinstance(values, Categorical)
        node = parent.create_group(name)
        _write_dataset(node, "codes", values.codes, options)
        _write_dataset(node, "categories", values.categories, {})
        write_attrs(node, {**_encoding_attrs(encoding), "ordered": values.ordered})
    else:
        assert isinstance(values, np.ma.MaskedArray)
        if values.ndim != 1:
            raise SchemaError("nullable columns must be 1D")
        mask = np.ma.getmaskarray(values)
        data = values.data
        if encoding is Encoding.NULLABLE_STRING_ARRAY:
            data = np.where(mask, "", data.astype(object))
        node = parent.create_group(name)
        _write_dataset(node, "values", data, options)
        _write_dataset(node, "mask", mask, options)
        extra = {"na-value": "NA"} if encoding is Encoding.NULLABLE_STRING_ARRAY else {}
        write_attrs(node, {**_encoding_attrs(encoding), **extra})

    if attrs:
        write_attrs(node, attrs)
    return node


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def row_indices(rows: Rows, n: int) -> npt.NDArray[np.intp]:
    """Return ``rows`` of an ``n``-row column as non-negative integer indices."""
    if isinstance(rows, slice):
        return np.arange(n, dtype=np.intp)[rows]
    index = np.asarray(rows)
    if index.dtype.kind == "b":
        if index.shape != (n,):
            raise IndexError(f"boolean selection must have shape ({n},)")
        return np.flatnonzero(index)
    if index.size == 0:
        return np.empty(0, dtype=np.intp)
    if index.dtype.kind not in "iu" or index.ndim != 1:
        raise IndexError("rows must be a slice, 1D integer indices or a boolean mask")
    index = np.where(index < 0, index + n, index).astype(np.intp)
    if int(np.min(index)) < 0 or int(np.max(index)) >= n:
        raise IndexError(f"row index out of range for {n} rows")
    return index


def _read_dataset(dataset: h5py.Dataset, rows: Rows | None) -> npt.NDArray[Any]:
    source = dataset.asstr() if h5py.check_string_dtype(dataset.dtype) else dataset
    if rows is None:
        return np.asarray(source[()])
    if isinstance(rows, slice):
        return np.asarray(source[rows])
    index = row_indices(rows, dataset.shape[0])
    if index.size == 0:
        return np.asarray(source[0:0])
    lo, hi = int(np.min(index)), int(np.max(index)) + 1
    row_bytes = dataset.dtype.itemsize * int(np.prod(dataset.shape[1:]))
    if (hi - lo) * row_bytes <= _SPAN_BYTES:
        return np.asarray(source[lo:hi])[index - lo]
    unique, inverse = np.unique(index, return_inverse=True)
    return np.asarray(source[unique])[inverse]


def read_column(
    node: h5py.Group | h5py.Dataset, rows: Rows | None = None
) -> ColumnValues:
    """Read a column, or the selected ``rows`` of it, into memory.

    Parameters
    ----------
    node
        The column's dataset or group.
    rows
        Slice, integer indices (any order, repeats allowed) or boolean mask along
        the first axis. ``None`` reads everything.
    """
    encoding = encoding_of(node)
    if encoding in (Encoding.ARRAY, Encoding.STRING_ARRAY):
        assert isinstance(node, h5py.Dataset)
        data = _read_dataset(node, rows)
        return data.astype(object) if encoding is Encoding.STRING_ARRAY else data

    assert isinstance(node, h5py.Group)
    if encoding is Encoding.CATEGORICAL:
        categories = _read_dataset(node["categories"], None)
        return Categorical(
            codes=_read_dataset(node["codes"], rows),
            categories=categories,
            ordered=bool(read_attrs(node).get("ordered", False)),
        )

    values = _read_dataset(node["values"], rows)
    mask = _read_dataset(node["mask"], rows).astype(bool)
    if encoding is Encoding.NULLABLE_STRING_ARRAY:
        values = values.astype(object)
    return np.ma.MaskedArray(values, mask=mask)


def column_length(node: h5py.Group | h5py.Dataset) -> int:
    """Return the number of rows in a column without reading it."""
    encoding = encoding_of(node)
    if encoding in (Encoding.ARRAY, Encoding.STRING_ARRAY):
        assert isinstance(node, h5py.Dataset)
        return int(node.shape[0])
    child = "codes" if encoding is Encoding.CATEGORICAL else "values"
    return int(node[child].shape[0])
