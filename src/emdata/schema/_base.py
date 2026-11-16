"""Schema building blocks: column, group and table specifications."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from emdata.errors import SchemaError
from emdata.io.encoding import Categorical, ColumnValues
from emdata.metadata import Metadata

__all__ = [
    "EXTENSION_PREFIX",
    "ColumnSpec",
    "DType",
    "GroupSpec",
    "TableSpec",
    "Unit",
    "extension_namespace",
    "is_extension_name",
]

EXTENSION_PREFIX = "ext."
_EXTENSION_RE = re.compile(r"^ext\.([a-z][a-z0-9_]*)$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class DType(StrEnum):
    """Logical column type; encodings on disk follow AnnData's."""

    BOOL = "bool"
    INT8 = "int8"
    INT32 = "int32"
    INT64 = "int64"
    UINT64 = "uint64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    STRING = "string"
    CATEGORICAL = "categorical"

    @property
    def numpy(self) -> np.dtype[np.generic] | None:
        """The numpy dtype of the values, or ``None`` for string and categorical."""
        if self in (DType.STRING, DType.CATEGORICAL):
            return None
        return np.dtype(self.value)

    @property
    def is_integer(self) -> bool:
        """Whether values are integers."""
        return self in (DType.INT8, DType.INT32, DType.INT64, DType.UINT64)

    @property
    def is_float(self) -> bool:
        """Whether values are floating point."""
        return self in (DType.FLOAT32, DType.FLOAT64)


class Unit(StrEnum):
    """Units written to a column's ``units`` attribute."""

    DIMENSIONLESS = "dimensionless"
    PIXEL = "pixel"
    ANGSTROM = "angstrom"
    ANGSTROM_SQUARED = "angstrom^2"
    DEGREE = "degree"
    FRACTION = "fraction"
    KILOVOLT = "kilovolt"
    MILLIMETER = "millimeter"


class _Frozen(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True
    )


class ColumnSpec(_Frozen):
    """One column of a group or table."""

    name: str = Field(pattern=_NAME_RE.pattern)
    dtype: DType
    units: Unit
    description: str = Field(min_length=1)
    required: bool = True
    nullable: bool = False

    def coerce(self, values: Any) -> ColumnValues:
        """Check values against this column and return a copy cast to its dtype.

        String and categorical columns accept a :class:`~emdata.io.Categorical` or
        strings; categorical columns always store a categorical. Only nullable
        columns accept a masked array.
        """
        where = f"column {self.name!r}"
        text = self.dtype in (DType.STRING, DType.CATEGORICAL)
        if isinstance(values, Categorical):
            if not text:
                raise SchemaError(f"{where} is {self.dtype}, not categorical")
            return values
        masked = isinstance(values, np.ma.MaskedArray)
        if masked and not self.nullable:
            raise SchemaError(f"{where} is not nullable")
        array = values if masked else np.asarray(values)
        if array.ndim != 1:
            raise SchemaError(f"{where} must be 1D, got shape {array.shape}")

        if text:
            if array.size and array.dtype.kind not in "OUT":
                raise SchemaError(f"{where} must hold strings, got {array.dtype}")
            if self.dtype is DType.CATEGORICAL:
                return Categorical.from_values(array.astype(str))
            result: ColumnValues = array.astype(object)
            return result
        target = self.dtype.numpy
        assert target is not None
        if array.dtype.kind in "iu" and self.dtype.is_integer:
            info, data = np.iinfo(self.dtype.value), np.ma.getdata(array)
            if data.size and (data.min() < info.min or data.max() > info.max):
                raise SchemaError(f"{where} has values outside the {self.dtype} range")
        elif not np.can_cast(array.dtype, target, "same_kind"):
            raise SchemaError(f"{where} must be {self.dtype}, got {array.dtype}")
        result = array.astype(target)
        return result


class _ColumnContainer(_Frozen):
    """Shared behavior of groups and tables: named column sets."""

    name: str
    description: str = Field(min_length=1)
    columns: tuple[ColumnSpec, ...]
    meta: type[Metadata] | None = None

    @model_validator(mode="after")
    def _unique_columns(self) -> _ColumnContainer:
        names = [column.name for column in self.columns]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"{self.name}: duplicate columns {duplicates}")
        return self

    def column(self, name: str) -> ColumnSpec:
        """Specification of the column called ``name``.

        Raises
        ------
        KeyError
            If the group has no such column.
        """
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(f"{self.name} has no column {name!r}")

    @property
    def column_names(self) -> tuple[str, ...]:
        """Names of all columns, in declaration order."""
        return tuple(column.name for column in self.columns)

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Names of the columns that must be present."""
        return tuple(column.name for column in self.columns if column.required)


class GroupSpec(_ColumnContainer):
    """A standard column group of a particle set (``/particles/<name>``)."""

    name: str = Field(pattern=_NAME_RE.pattern)
    requires_groups: tuple[str, ...] = ()


class TableSpec(_ColumnContainer):
    """A root-level table (``/optics``, ``/micrographs``), one row per item."""

    name: str = Field(pattern=_NAME_RE.pattern)


def is_extension_name(name: str) -> bool:
    """Whether ``name`` is a valid extension group name, ``ext.<namespace>``."""
    return _EXTENSION_RE.match(name) is not None


def extension_namespace(name: str) -> str:
    """Namespace of an extension group name, e.g. ``"relion"`` for ``"ext.relion"``.

    Raises
    ------
    ValueError
        If ``name`` is not a valid extension group name.
    """
    match = _EXTENSION_RE.match(name)
    if match is None:
        raise ValueError(
            f"{name!r} is not an extension group name; expected "
            f"'{EXTENSION_PREFIX}<namespace>' with a lowercase namespace"
        )
    return match.group(1)
