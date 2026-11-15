from __future__ import annotations

import numpy as np
import pydantic
import pytest

from emdata.conventions import (
    CONVENTIONS,
    CTFConvention,
    PoseConvention,
    PositionConvention,
    ShiftConvention,
)
from emdata.schema import (
    MICROGRAPHS,
    OPTICS,
    PARTICLE_ID,
    STANDARD_GROUPS,
    TABLES,
    ColumnSpec,
    DType,
    GroupSpec,
    Unit,
    extension_namespace,
    is_extension_name,
    missing_dependencies,
)


def test_group_keys_match_names() -> None:
    for name, spec in STANDARD_GROUPS.items():
        assert spec.name == name
    for name, table in TABLES.items():
        assert table.name == name


def test_dependencies_refer_to_known_groups_and_tables() -> None:
    for spec in STANDARD_GROUPS.values():
        assert set(spec.requires_groups) <= set(STANDARD_GROUPS), spec.name
        assert set(spec.requires_tables) <= set(TABLES), spec.name


def test_group_conventions_are_registered() -> None:
    for spec in (*STANDARD_GROUPS.values(), *TABLES.values()):
        if spec.convention is not None:
            name = spec.convention.model_fields["convention"].default
            assert CONVENTIONS[name] is spec.convention


@pytest.mark.parametrize(
    ("group", "columns", "unit"),
    [
        ("position", ("x", "y"), PositionConvention().units.value),
        ("shift", ("x", "y"), ShiftConvention().units),
        ("pose", ("phi", "theta", "psi"), PoseConvention().units.value),
        ("ctf", ("defocus_u", "defocus_v"), CTFConvention().defocus_units.value),
        ("ctf", ("astigmatism_angle",), CTFConvention().astigmatism_angle_units.value),
        ("ctf", ("phase_shift",), CTFConvention().phase_shift_units.value),
        ("template_match", ("phi", "theta", "psi"), PoseConvention().units.value),
    ],
)
def test_column_units_match_canonical_convention(
    group: str, columns: tuple[str, ...], unit: str
) -> None:
    spec = STANDARD_GROUPS[group]
    for column in columns:
        assert spec.column(column).units.value == unit


def test_pose_column_names_match_canonical_angles() -> None:
    assert PoseConvention().angles == STANDARD_GROUPS["pose"].column_names


def test_particle_id_is_uint64() -> None:
    assert PARTICLE_ID.dtype is DType.UINT64
    assert PARTICLE_ID.dtype.numpy == np.dtype(np.uint64)


def test_required_columns() -> None:
    assert STANDARD_GROUPS["ctf"].required_columns == (
        "defocus_u",
        "defocus_v",
        "astigmatism_angle",
    )
    assert STANDARD_GROUPS["image"].required_columns == ()
    assert "image_size" in OPTICS.required_columns
    assert OPTICS.column("image_size").nullable
    assert "checksum" not in MICROGRAPHS.required_columns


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


def test_dtype_properties() -> None:
    assert DType.STRING.numpy is None
    assert DType.CATEGORICAL.numpy is None
    assert DType.FLOAT32.is_float
    assert not DType.FLOAT32.is_integer
    assert DType.INT8.is_integer


# ---------------------------------------------------------------------------
# Dependencies: the cases of plan section 5.2
# ---------------------------------------------------------------------------

ALL_TABLES = ("optics", "micrographs")


@pytest.mark.parametrize(
    ("case", "groups"),
    [
        ("blob or BoxNet picks", {"source", "position", "pick"}),
        (
            "2DTM picks",
            {"source", "position", "template_match", "pose", "ctf", "optics"},
        ),
        ("SPA stack, no micrographs", {"image", "ctf", "optics", "shift", "pose"}),
        ("local shifts only", {"image", "shift", "optics"}),
        ("extracted and refined", set(STANDARD_GROUPS)),
    ],
)
def test_section_5_2_cases_are_consistent(case: str, groups: set[str]) -> None:
    assert missing_dependencies(groups, ALL_TABLES) == [], case


def test_shift_without_optics_is_reported() -> None:
    assert missing_dependencies({"image", "shift"}, ALL_TABLES) == [
        "group 'shift' requires group 'optics'"
    ]


def test_missing_tables_are_reported() -> None:
    assert missing_dependencies({"source", "position"}) == [
        "group 'source' requires table '/micrographs'"
    ]


def test_extension_groups_have_no_dependencies() -> None:
    assert missing_dependencies({"ext.relion", "ext.warp"}) == []


def test_unknown_group_is_an_error() -> None:
    with pytest.raises(KeyError, match="neither a standard group"):
        missing_dependencies({"rln"})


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
