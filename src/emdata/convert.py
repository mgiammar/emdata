"""Conversion of column values between a declared convention and the canonical one."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, TypeVar

import numpy as np
import numpy.typing as npt

from emdata.conventions import Convention, PositionConvention
from emdata.conventions.vocabulary import IndexBase
from emdata.errors import ConventionError

__all__ = ["from_canonical", "to_canonical"]

C = TypeVar("C", bound=Convention)
Columns = Mapping[str, npt.ArrayLike]

# The column each index_base descriptor applies to.
_INDEX_COLUMNS: Final = {"split": "half_set", "class": "label", "image": "index"}
# Fields that only qualify a non-canonical value; reset once it is converted.
_QUALIFIERS: Final = {("position", "anchor"): "anchor_box_size"}


def to_canonical(columns: Columns, convention: C) -> tuple[dict[str, Any], C]:
    """Convert a group's columns from ``convention`` to the canonical convention.

    Parameters
    ----------
    columns
        Column values by canonical column name; columns not affected by any deviating
        descriptor pass through unchanged.
    convention
        The convention the values are in.

    Returns
    -------
    tuple
        The converted columns and the canonical convention (``convention`` with
        every canonical field reset, and fields qualifying a converted one cleared).

    Raises
    ------
    ConventionError
        If a deviating descriptor has no conversion.
    """
    out = _convert(columns, convention, to_canonical=True)
    update = convention.canonical_values()
    for field in convention.deviations():
        qualifier = _QUALIFIERS.get((convention.convention, field))
        if qualifier is not None:
            update[qualifier] = None
    return out, type(convention).model_validate({**convention.model_dump(), **update})


def from_canonical(columns: Columns, convention: Convention) -> dict[str, Any]:
    """Convert canonical columns of a group into ``convention``."""
    return _convert(columns, convention, to_canonical=False)


def _convert(
    columns: Columns, convention: Convention, *, to_canonical: bool
) -> dict[str, Any]:
    out = dict(columns)
    group = convention.convention
    for field, (value, canonical) in sorted(convention.deviations().items()):
        if (group, field) == ("shift", "sign"):
            # center = position - shift  <=>  center = position + (-shift)
            for axis in ("x", "y"):
                if axis in out:
                    out[axis] = -np.asarray(out[axis])
        elif (group, field) == ("position", "anchor"):
            # A corner anchor marks pixel 0 of a box; its center is pixel N // 2.
            assert isinstance(convention, PositionConvention)
            assert convention.anchor_box_size is not None
            for axis, size in zip(("y", "x"), convention.anchor_box_size, strict=True):
                if axis in out:
                    offset = size // 2 if to_canonical else -(size // 2)
                    out[axis] = np.asarray(out[axis]) + offset
        elif field == "index_base" and group in _INDEX_COLUMNS:
            assert isinstance(value, IndexBase)
            assert isinstance(canonical, IndexBase)
            column = _INDEX_COLUMNS[group]
            offset = value.offset - canonical.offset
            if column in out:
                values = np.asarray(out[column])
                out[column] = values - offset if to_canonical else values + offset
        else:
            raise ConventionError(
                f"no conversion for {group} descriptor {field} = "
                f"{getattr(value, 'value', value)!r}"
            )
    return out
