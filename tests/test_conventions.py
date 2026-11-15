from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import pydantic
import pytest

from emdata.conventions import (
    CONVENTIONS,
    ClassConvention,
    Convention,
    CTFConvention,
    GridConvention,
    ImageConvention,
    MicrographsConvention,
    OpticsConvention,
    PickConvention,
    PoseConvention,
    PositionConvention,
    ShiftConvention,
    SplitConvention,
    TemplateMatchConvention,
    parse_convention,
)
from emdata.conventions import vocabulary as v
from emdata.errors import ConventionError
from emdata.io import read_attrs, write_attrs

# One valid instance of every descriptor model, with declared fields filled in.
EXAMPLES: dict[str, Convention] = {
    "position": PositionConvention(),
    "shift": ShiftConvention(),
    "pose": PoseConvention(),
    "ctf": CTFConvention(),
    "optics": OpticsConvention(),
    "image": ImageConvention(
        contrast=v.Contrast.DARK_PARTICLES,
        normalization=v.Normalization.BACKGROUND_MEAN0_STD1,
        normalization_diameter=180.0,
        ctf_applied=v.CtfApplied.NONE,
        whitened=v.Tristate.FALSE,
        dose_weighted=v.Tristate.TRUE,
    ),
    "split": SplitConvention(),
    "class": ClassConvention(),
    "pick": PickConvention(score_kind=v.ScoreKind.PROBABILITY, higher_is_better=True),
    "template_match": TemplateMatchConvention(
        score_kind=v.ScoreKind.MIP,
        higher_is_better=True,
        z_score_form=v.ZScoreForm.PER_PIXEL,
        correlation_units=v.CorrelationUnits.PRODUCER,
    ),
    "micrographs": MicrographsConvention(checksum_algorithm=v.ChecksumAlgorithm.NONE),
    "grid": GridConvention(interpolation=v.Interpolation.CUBIC_SPLINE),
}


def test_every_model_has_an_example() -> None:
    assert set(EXAMPLES) == set(CONVENTIONS)


@pytest.mark.parametrize("name", sorted(CONVENTIONS))
def test_examples_are_canonical(name: str) -> None:
    convention = EXAMPLES[name]
    assert convention.is_canonical()
    assert convention.deviations() == {}
    convention.require_canonical()


@pytest.mark.parametrize("name", sorted(CONVENTIONS))
def test_attrs_round_trip_through_hdf5(name: str, tmp_path: Path) -> None:
    convention = EXAMPLES[name]
    with h5py.File(tmp_path / "c.h5", "w") as f:
        group = f.create_group("g")
        write_attrs(group, convention.to_attrs())
        group.attrs["version"] = "0.1.0"  # a non-descriptor attribute
    with h5py.File(tmp_path / "c.h5", "r") as f:
        parsed = parse_convention(read_attrs(f["g"]))
    assert type(parsed) is type(convention)
    assert parsed == convention


# The serialized canonical descriptors are part of the file specification.
# Changing any of these strings is a breaking change to the format.
CANONICAL_ATTRS: dict[str, dict[str, Any]] = {
    "position": {
        "convention": "position",
        "frame": "source_micrograph",
        "origin": "first_pixel_center",
        "axis_order": "x_column_y_row",
        "y_direction": "stored_order",
        "anchor": "particle_center",
        "units": "pixel",
    },
    "shift": {
        "convention": "shift",
        "sign": "center = position + shift",
        "units": "angstrom",
        "axes": "image_axes_before_rotation",
    },
    "pose": {
        "convention": "pose",
        "sequence": "ZYZ",
        "composition": "intrinsic",
        "angles": ["phi", "theta", "psi"],
        "matrix": "relion_euler_angles2matrix",
        "units": "degree",
        "handedness": "right",
        "projection_axis": "z",
    },
    "ctf": {
        "convention": "ctf",
        "defocus_sign": "underfocus_positive",
        "defocus_reference": "absolute",
        "defocus_parameterization": "u_v",
        "defocus_units": "angstrom",
        "u_meaning": "along_astigmatism_angle",
        "angle_from": "+x",
        "angle_direction": "from +x toward +y",
        "astigmatism_angle_units": "degree",
        "phase_shift_units": "degree",
        "b_factor_form": "exp(-B s^2 / 4)",
    },
    "optics": {
        "convention": "optics",
        "pixel_size_of": "stored_particle_image",
        "amplitude_contrast_units": "fraction",
    },
    "split": {"convention": "split", "index_base": "0"},
    "class": {"convention": "class", "index_base": "0"},
}


@pytest.mark.parametrize("name", sorted(CANONICAL_ATTRS))
def test_canonical_attrs_are_stable(name: str) -> None:
    assert EXAMPLES[name].to_attrs() == CANONICAL_ATTRS[name]


def test_descriptor_values_are_unique_within_each_enum() -> None:
    for enum in (getattr(v, name) for name in v.__all__):
        values = [member.value for member in enum]
        assert len(values) == len(set(values)), enum


# ---------------------------------------------------------------------------
# Non-canonical conventions (e.g. a source program's preset)
# ---------------------------------------------------------------------------


def test_deviations_name_each_non_canonical_field() -> None:
    cryosparc_like = PositionConvention(
        units=v.PositionUnits.FRACTION, y_direction=v.YDirection.FLIPPED
    )
    assert not cryosparc_like.is_canonical()
    assert cryosparc_like.deviations() == {
        "units": (v.PositionUnits.FRACTION, v.PositionUnits.PIXEL),
        "y_direction": (v.YDirection.FLIPPED, v.YDirection.STORED_ORDER),
    }
    with pytest.raises(
        ConventionError, match=r"/particles/position.*units = 'fraction'"
    ):
        cryosparc_like.require_canonical("/particles/position")


def test_relion_shift_is_not_canonical() -> None:
    relion = ShiftConvention(sign=v.ShiftSign.CENTER_IS_POSITION_MINUS_SHIFT)
    assert set(relion.deviations()) == {"sign"}


def test_declared_fields_do_not_affect_canonicity() -> None:
    bright = EXAMPLES["image"].model_copy(
        update={"contrast": v.Contrast.BRIGHT_PARTICLES}
    )
    assert bright.is_canonical()


def test_models_are_frozen() -> None:
    with pytest.raises(pydantic.ValidationError):
        PositionConvention().units = v.PositionUnits.ANGSTROM  # type: ignore[misc]


def test_unknown_descriptor_fields_are_rejected_on_construction() -> None:
    with pytest.raises(pydantic.ValidationError):
        PositionConvention(color="blue")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Cross-field rules
# ---------------------------------------------------------------------------


def test_corner_anchor_requires_box_size() -> None:
    with pytest.raises(pydantic.ValidationError, match="requires anchor_box_size"):
        PositionConvention(anchor=v.Anchor.TEMPLATE_CORNER)
    leopard = PositionConvention(
        anchor=v.Anchor.TEMPLATE_CORNER, anchor_box_size=(512, 512)
    )
    assert leopard.deviations() == {
        "anchor": (v.Anchor.TEMPLATE_CORNER, v.Anchor.PARTICLE_CENTER)
    }


def test_center_anchor_rejects_box_size() -> None:
    with pytest.raises(pydantic.ValidationError, match="only meaningful"):
        PositionConvention(anchor_box_size=(64, 64))


def test_angstrom_shift_rejects_pixel_size() -> None:
    with pytest.raises(pydantic.ValidationError, match="only meaningful for pixel"):
        ShiftConvention(pixel_size=1.0)
    ShiftConvention(units="pixel", pixel_size=1.06)


def test_pose_is_always_euler() -> None:
    # Rotation vectors are converted on read and write (emdata.rotations);
    # the descriptor cannot describe any other representation.
    with pytest.raises(pydantic.ValidationError):
        PoseConvention(parameterization="rotation_vector")  # type: ignore[call-arg]
    with pytest.raises(pydantic.ValidationError):
        PoseConvention(sequence=None)  # type: ignore[arg-type]
    radians = PoseConvention(units=v.AngleUnits.RADIAN)
    assert set(radians.deviations()) == {"units"}


def test_background_normalization_requires_diameter() -> None:
    image = EXAMPLES["image"]
    assert isinstance(image, ImageConvention)
    fields = image.model_dump(exclude={"normalization_diameter"})
    with pytest.raises(
        pydantic.ValidationError, match="requires normalization_diameter"
    ):
        ImageConvention(**fields)
    fields["normalization"] = v.Normalization.NONE
    ImageConvention(**fields)


def test_contrast_must_be_stated() -> None:
    with pytest.raises(pydantic.ValidationError, match="contrast"):
        ImageConvention(
            normalization=v.Normalization.NONE,
            ctf_applied=v.CtfApplied.NONE,
            whitened=v.Tristate.UNKNOWN,
            dose_weighted=v.Tristate.UNKNOWN,
        )  # type: ignore[call-arg]
    assert "unknown" not in {c.value for c in v.Contrast}


def test_pose_rotates_and_maps_are_not_yet_canonical() -> None:
    assert {"rotates", "maps"}.isdisjoint(PoseConvention.canonical_fields())
    assert "rotates" not in PoseConvention().to_attrs()


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parse_requires_convention_attribute() -> None:
    with pytest.raises(ConventionError, match="no 'convention'"):
        parse_convention({"origin": "first_pixel_center"})


def test_parse_rejects_unknown_convention() -> None:
    with pytest.raises(ConventionError, match="unknown convention 'color'"):
        parse_convention({"convention": "color"})


def test_from_attrs_rejects_other_convention() -> None:
    with pytest.raises(ConventionError, match="'shift' convention, not 'position'"):
        PositionConvention.from_attrs({"convention": "shift"})


def test_from_attrs_ignores_unknown_descriptors() -> None:
    attrs = {**PositionConvention().to_attrs(), "added_in_a_later_minor": "x"}
    assert PositionConvention.from_attrs(attrs) == PositionConvention()


def test_from_attrs_rejects_invalid_values() -> None:
    attrs = {**PositionConvention().to_attrs(), "origin": "somewhere"}
    with pytest.raises(pydantic.ValidationError):
        parse_convention(attrs)


def test_index_base_offset() -> None:
    assert v.IndexBase.ZERO.offset == 0
    assert v.IndexBase.ONE.offset == 1
