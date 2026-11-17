from __future__ import annotations

import pydantic
import pytest

from emdata.schema import (
    STANDARD_GROUPS,
    ColumnSpec,
    DType,
    GroupSpec,
    Unit,
    extension_namespace,
    is_extension_name,
)


def test_unknown_column_lookup() -> None:
    with pytest.raises(KeyError, match="no column 'w'"):
        STANDARD_GROUPS["position"].column("w")


def test_duplicate_columns_rejected() -> None:
    col = ColumnSpec(name="x", dtype=DType.FLOAT64, units=Unit.PIXEL, description="x")
    with pytest.raises(pydantic.ValidationError, match="duplicate columns"):
        GroupSpec(name="bad", description="bad", columns=(col, col))


def test_column_names_are_validated() -> None:
    with pytest.raises(pydantic.ValidationError):
        ColumnSpec(
            name="rlnCoordinateX",
            dtype=DType.FLOAT64,
            units=Unit.PIXEL,
            description="x",
        )


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def test_dependencies() -> None:
    requires = {
        name: spec.requires_groups
        for name, spec in STANDARD_GROUPS.items()
        if spec.requires_groups
    }
    assert requires == {"position": ("source",), "ctf": ("source",)}


@pytest.mark.parametrize(
    ("name", "namespace"),
    [("ext.relion", "relion"), ("ext.leopard_em", "leopard_em"), ("ext.m2", "m2")],
)
def test_extension_names(name: str, namespace: str) -> None:
    assert is_extension_name(name)
    assert extension_namespace(name) == namespace


@pytest.mark.parametrize("name", ["ext.", "ext.Relion", "relion", "ext.a.b", "ext.2x"])
def test_invalid_extension_names(name: str) -> None:
    assert not is_extension_name(name)
    with pytest.raises(ValueError, match="not an extension group name"):
        extension_namespace(name)
