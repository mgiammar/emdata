"""Concrete convention descriptor models, one per kind of quantity."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from emdata.conventions._base import Convention, canonical
from emdata.conventions.vocabulary import (
    AmplitudeContrastUnits,
    Anchor,
    AngleDirection,
    AngleReferenceAxis,
    AngleUnits,
    AstigmatismUMeaning,
    AxisOrder,
    BFactorForm,
    ChecksumAlgorithm,
    Composition,
    Contrast,
    CorrelationUnits,
    CtfApplied,
    DefocusParameterization,
    DefocusReference,
    DefocusSign,
    DefocusUnits,
    Handedness,
    ImageAxisOrder,
    ImageCenter,
    IndexBase,
    Interpolation,
    MicrographNameRule,
    Normalization,
    Origin,
    PhaseShiftUnits,
    PixelSizeOf,
    PoseMaps,
    PoseMatrixDefinition,
    PoseRotates,
    PositionFrame,
    PositionUnits,
    ProjectionAxis,
    RotationSequence,
    ScoreKind,
    ShiftAxes,
    ShiftSign,
    Tristate,
    YDirection,
    ZScoreForm,
)

__all__ = [
    "CTFConvention",
    "ClassConvention",
    "GridConvention",
    "ImageConvention",
    "MicrographsConvention",
    "OpticsConvention",
    "PickConvention",
    "PoseConvention",
    "PositionConvention",
    "ShiftConvention",
    "SplitConvention",
    "TemplateMatchConvention",
]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


class PositionConvention(Convention):
    """Meaning of the particle position coordinates in a ``/position`` group."""

    convention: Literal["position"] = "position"

    frame: PositionFrame = canonical(
        PositionFrame.SOURCE_MICROGRAPH, "Image which the coordinates index."
    )
    origin: Origin = canonical(Origin.FIRST_PIXEL_CENTER, "Location of (0, 0).")
    axis_order: AxisOrder = canonical(
        AxisOrder.X_COLUMN_Y_ROW, "Which array axis each coordinate runs along."
    )
    y_direction: YDirection = canonical(
        YDirection.STORED_ORDER,
        "Direction of increasing y relative to the stored row order.",
    )
    anchor: Anchor = canonical(
        Anchor.PARTICLE_CENTER, "Which point of the particle the position marks."
    )
    units: PositionUnits = canonical(PositionUnits.PIXEL, "Units of x and y.")
    anchor_box_size: tuple[PositiveInt, PositiveInt] | None = Field(
        default=None,
        description="Box or template size (y, x) in pixels; required for a "
        "corner anchor.",
    )

    @model_validator(mode="after")
    def _box_size_matches_anchor(self) -> Self:
        corner = self.anchor in (Anchor.BOX_CORNER, Anchor.TEMPLATE_CORNER)
        if corner and self.anchor_box_size is None:
            raise ValueError(f"anchor {self.anchor.value!r} requires anchor_box_size")
        if not corner and self.anchor_box_size is not None:
            raise ValueError(
                f"anchor_box_size is only meaningful for a corner anchor, "
                f"not {self.anchor.value!r}"
            )
        return self


class ShiftConvention(Convention):
    """Meaning of a sub-pixel shift (origin offset) in particle ``/shift`` group."""

    convention: Literal["shift"] = "shift"

    sign: ShiftSign = canonical(
        ShiftSign.CENTER_IS_POSITION_PLUS_SHIFT, "Direction of the correction."
    )
    units: Literal["angstrom", "pixel"] = canonical("angstrom", "Units of x and y.")
    axes: ShiftAxes = canonical(
        ShiftAxes.IMAGE_BEFORE_ROTATION, "Frame in which x and y are expressed."
    )
    pixel_size: PositiveFloat | None = Field(
        default=None,
        description="Pixel size (Angstrom) of pixel shifts, if not the stored image's.",
    )

    @model_validator(mode="after")
    def _pixel_size_only_for_pixels(self) -> Self:
        if self.units == "angstrom" and self.pixel_size is not None:
            raise ValueError("pixel_size is only meaningful for pixel shifts")
        return self


class PoseConvention(Convention):
    """Meaning of particle pose (orientation) coordinates, always Euler angles.

    Other representations are converted by :class:`emdata.rotations.PoseFormat`.
    """

    convention: Literal["pose"] = "pose"

    sequence: RotationSequence = canonical(RotationSequence.ZYZ, "Euler axis sequence.")
    composition: Composition = canonical(
        Composition.INTRINSIC, "Moving (intrinsic) or fixed (extrinsic) axes."
    )
    angles: tuple[str, str, str] = canonical(
        ("phi", "theta", "psi"),
        "Column names of the first, second and third rotation; the third is in-plane.",
    )
    matrix: PoseMatrixDefinition = canonical(
        PoseMatrixDefinition.RELION_EULER_ANGLES2MATRIX,
        "Operational definition of the rotation matrix the values stand for.",
    )
    units: AngleUnits = canonical(AngleUnits.DEGREE, "Units of the angles.")
    handedness: Handedness = canonical(
        Handedness.RIGHT, "Handedness of the coordinate system."
    )
    projection_axis: ProjectionAxis = canonical(
        ProjectionAxis.Z, "Axis along which the reference is projected."
    )
    rotates: PoseRotates | None = Field(
        default=None,
        description="Whether the matrix rotates the molecule (active) or the "
        "frame (passive). Unset until fixed by the Phase 0 projection test.",
    )
    maps: PoseMaps | None = Field(
        default=None,
        description="Direction of the transform the matrix applies. Unset until "
        "fixed by the Phase 0 projection test.",
    )


# ---------------------------------------------------------------------------
# CTF and optics
# ---------------------------------------------------------------------------


class CTFConvention(Convention):
    """Meaning of per-particle CTF parameters in a ``/ctf`` group."""

    convention: Literal["ctf"] = "ctf"

    defocus_sign: DefocusSign = canonical(
        DefocusSign.UNDERFOCUS_POSITIVE,
        "Sign of stored defocus (the processing convention; optics uses the "
        "opposite sign).",
    )
    defocus_reference: DefocusReference = canonical(
        DefocusReference.ABSOLUTE, "Absolute defocus, or an offset."
    )
    defocus_parameterization: DefocusParameterization = canonical(
        DefocusParameterization.U_V, "How astigmatic defocus is stored."
    )
    defocus_units: DefocusUnits = canonical(DefocusUnits.ANGSTROM, "Units of defocus.")
    u_meaning: AstigmatismUMeaning = canonical(
        AstigmatismUMeaning.ALONG_ANGLE, "Which principal defocus is U."
    )
    angle_from: AngleReferenceAxis = canonical(
        AngleReferenceAxis.PLUS_X, "Reference axis of the astigmatism angle."
    )
    angle_direction: AngleDirection = canonical(
        AngleDirection.X_TOWARD_Y,
        "Sense of rotation in array axes; counter-clockwise only when y is drawn "
        "upward.",
    )
    astigmatism_angle_units: AngleUnits = canonical(
        AngleUnits.DEGREE, "Units of the astigmatism angle."
    )
    phase_shift_units: PhaseShiftUnits = canonical(
        PhaseShiftUnits.DEGREE, "Units of the phase-plate phase shift."
    )
    b_factor_form: BFactorForm = canonical(
        BFactorForm.EXP_MINUS_B_S2_OVER_4, "Definition of the B-factor envelope."
    )


class OpticsConvention(Convention):
    """Meaning of microscope optics parameters in a ``/optics`` group."""

    convention: Literal["optics"] = "optics"

    pixel_size_of: PixelSizeOf = canonical(
        PixelSizeOf.STORED_PARTICLE_IMAGE,
        "Which image the pixel size describes; the micrograph's is in /micrographs.",
    )
    amplitude_contrast_units: AmplitudeContrastUnits = canonical(
        AmplitudeContrastUnits.FRACTION, "Units of the amplitude-contrast ratio."
    )


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


class ImageConvention(Convention):
    """Metadata about processing applied to images in a ``/image`` group."""

    convention: Literal["image"] = "image"

    contrast: Contrast = Field(description="Brightness of particles.")
    normalization: Normalization = Field(description="How images were normalized.")
    normalization_diameter: PositiveFloat | None = Field(
        default=None,
        description="Diameter (pixels) excluded from background statistics; "
        "required for background normalization.",
    )
    ctf_applied: CtfApplied = Field(description="Whether the CTF has been applied.")
    whitened: Tristate = Field(description="Whether images were whitened.")
    dose_weighted: Tristate = Field(description="Whether images were dose weighted.")
    center_pixel: ImageCenter = canonical(
        ImageCenter.N_FLOORDIV_2, "Which pixel of a box is its center."
    )
    axis_order: ImageAxisOrder = canonical(
        ImageAxisOrder.ROW_COLUMN, "Order of the axes of a stored image."
    )
    index_base: IndexBase = canonical(
        IndexBase.ZERO, "First index of image/index within a stack file."
    )

    @model_validator(mode="after")
    def _diameter_matches_normalization(self) -> Self:
        background = self.normalization is Normalization.BACKGROUND_MEAN0_STD1
        if background and self.normalization_diameter is None:
            raise ValueError("background normalization requires normalization_diameter")
        if not background and self.normalization_diameter is not None:
            raise ValueError(
                "normalization_diameter is only meaningful for background normalization"
            )
        return self


# ---------------------------------------------------------------------------
# Labels and scores
# ---------------------------------------------------------------------------


class SplitConvention(Convention):
    """How half-set labels are numbered."""

    convention: Literal["split"] = "split"

    index_base: IndexBase = canonical(IndexBase.ZERO, "Label of the first half-set.")


class ClassConvention(Convention):
    """How class labels are numbered."""

    convention: Literal["class"] = "class"

    index_base: IndexBase = canonical(IndexBase.ZERO, "Label of the first class.")


class PickConvention(Convention):
    """What a picker's score means."""

    convention: Literal["pick"] = "pick"

    score_kind: ScoreKind = Field(description="What the score is.")
    higher_is_better: bool = Field(description="Whether larger scores rank higher.")


class TemplateMatchConvention(Convention):
    """What a 2D template-matching detection's statistics mean."""

    convention: Literal["template_match"] = "template_match"

    score_kind: ScoreKind = Field(description="What the score column is.")
    higher_is_better: bool = Field(description="Whether larger scores rank higher.")
    z_score_form: ZScoreForm = Field(description="How the z-score was formed.")
    correlation_units: CorrelationUnits = Field(
        description="Scale of the correlation values."
    )


# ---------------------------------------------------------------------------
# Tables and grids
# ---------------------------------------------------------------------------


class MicrographsConvention(Convention):
    """How rows of the ``/micrographs`` table identify micrographs."""

    convention: Literal["micrographs"] = "micrographs"

    name_rule: MicrographNameRule = canonical(
        MicrographNameRule.FILE_STEM, "How a micrograph's name is derived."
    )
    checksum_algorithm: ChecksumAlgorithm = Field(
        description="How the checksum column was computed."
    )


class GridConvention(Convention):
    """How a grid's indices sit on the micrograph and how values interpolate."""

    convention: Literal["grid"] = "grid"

    pixel_center: Literal["index_is_pixel_center"] = canonical(
        "index_is_pixel_center", "Index i is the center of pixel i."
    )
    interpolation: Interpolation = Field(
        description="How values between grid nodes are obtained."
    )
