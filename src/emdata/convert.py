"""Conversion of column values between a declared convention and the canonical one."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, TypeVar

import numpy as np
import numpy.typing as npt

from emdata.conventions import Convention
from emdata.conventions.vocabulary import IndexBase
from emdata.errors import ConventionError

__all__ = ["from_canonical", "to_canonical"]

C = TypeVar("C", bound=Convention)
Columns = Mapping[str, npt.ArrayLike]

# The column each index_base descriptor applies to.
_INDEX_COLUMNS: Final = {"split": "half_set", "class": "label", "image": "index"}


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
        every canonical field reset).

    Raises
    ------
    ConventionError
        If a deviating descriptor has no conversion.
    """
    out = _convert(columns, convention, to_canonical=True)
    return out, convention.model_copy(update=convention.canonical_values())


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
