from __future__ import annotations

import numpy as np
import pytest

from emdata.conventions import (
    ClassConvention,
    PositionConvention,
    ShiftConvention,
    SplitConvention,
)
from emdata.conventions import vocabulary as v
from emdata.convert import from_canonical, to_canonical
from emdata.errors import ConventionError


def test_shift_sign() -> None:
    relion = ShiftConvention(sign=v.ShiftSign.CENTER_IS_POSITION_MINUS_SHIFT)
    columns, convention = to_canonical({"x": [1.5, -2.0], "y": [0.0, 3.0]}, relion)
    np.testing.assert_array_equal(columns["x"], [-1.5, 2.0])
    np.testing.assert_array_equal(columns["y"], [0.0, -3.0])
    assert convention == ShiftConvention()
    back = from_canonical(columns, relion)
    np.testing.assert_array_equal(back["x"], [1.5, -2.0])


@pytest.mark.parametrize(
    ("convention", "column"),
    [
        (SplitConvention(index_base=v.IndexBase.ONE), "half_set"),
        (ClassConvention(index_base=v.IndexBase.ONE), "label"),
    ],
)
def test_index_base(convention: SplitConvention | ClassConvention, column: str) -> None:
    columns, canonical = to_canonical({column: [1, 2, 2]}, convention)
    np.testing.assert_array_equal(columns[column], [0, 1, 1])
    assert canonical.is_canonical()
    np.testing.assert_array_equal(
        from_canonical(columns, convention)[column], [1, 2, 2]
    )


def test_canonical_is_unchanged() -> None:
    columns = {"x": np.array([1.0])}
    converted, convention = to_canonical(columns, ShiftConvention())
    assert converted["x"] is columns["x"]
    assert convention == ShiftConvention()


def test_template_corner_anchor() -> None:
    # Leopard-EM: a 64 x 63 template whose top-left corner is at (y, x) = (10, 20).
    corner = PositionConvention(
        anchor=v.Anchor.TEMPLATE_CORNER, anchor_box_size=(64, 63)
    )
    columns, convention = to_canonical({"x": [20.0], "y": [10.0]}, corner)
    np.testing.assert_array_equal(columns["y"], [42.0])
    np.testing.assert_array_equal(columns["x"], [51.0])
    assert convention == PositionConvention()  # anchor_box_size cleared
    back = from_canonical(columns, corner)
    np.testing.assert_array_equal(back["x"], [20.0])
    np.testing.assert_array_equal(back["y"], [10.0])


def test_unsupported_descriptor() -> None:
    fractional = PositionConvention(units=v.PositionUnits.FRACTION)
    with pytest.raises(ConventionError, match="no conversion for position descriptor"):
        to_canonical({"x": [0.5]}, fractional)
