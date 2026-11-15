"""Reading and writing HDF5 attributes as plain Python values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import h5py
import numpy as np

__all__ = ["read_attrs", "to_python", "write_attrs"]

PlainValue = str | int | float | bool | list[Any]

_STR = h5py.string_dtype(encoding="utf-8")


def to_python(value: Any) -> PlainValue:
    """Convert an attribute value read by h5py to a plain Python value."""
    if isinstance(value, bytes):
        return value.decode("utf-8")

    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return to_python(value[()])
        return [to_python(item) for item in value.tolist()]

    if isinstance(value, np.generic):
        return to_python(value.item())

    if isinstance(value, list):
        return [to_python(item) for item in value]

    if isinstance(value, str | int | float | bool):
        return value

    raise TypeError(f"unsupported attribute value {value!r} of type {type(value)}")


def _to_h5(value: Any) -> Any:
    if isinstance(value, str):
        return value

    if isinstance(value, bool | int | float | np.generic):
        return value

    if isinstance(value, Sequence):
        items = list(value)
        if not items:
            raise ValueError("empty lists cannot be stored as attributes unambiguously")
        if all(isinstance(item, str) for item in items):
            return np.array(items, dtype=_STR)
        if all(isinstance(item, bool) for item in items):
            return np.array(items, dtype=np.bool_)
        if all(isinstance(item, int) and not isinstance(item, bool) for item in items):
            return np.array(items, dtype=np.int64)
        if all(
            isinstance(item, int | float) and not isinstance(item, bool)
            for item in items
        ):
            return np.array(items, dtype=np.float64)
        raise TypeError(f"attribute list must be homogeneous, got {items!r}")

    raise TypeError(f"unsupported attribute value {value!r} of type {type(value)}")


def write_attrs(obj: h5py.Group | h5py.Dataset, attrs: Mapping[str, Any]) -> None:
    """Write plain Python values as attributes of an HDF5 group or dataset."""
    for key, value in attrs.items():
        converted = _to_h5(value)
        if isinstance(converted, str):
            obj.attrs.create(key, converted, dtype=_STR)
        else:
            obj.attrs[key] = converted


def read_attrs(obj: h5py.Group | h5py.Dataset) -> dict[str, PlainValue]:
    """Read every attribute of an HDF5 group or dataset as plain Python values."""
    return {key: to_python(value) for key, value in obj.attrs.items()}
