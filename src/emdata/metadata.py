"""Metadata that varies with the data, stored as attributes of a group or table.

The conventions of the stored values (units, signs, axes, index bases) are fixed by the
specification (:data:`emdata.spec.CONVENTIONS`) and are not stored per group. What does
vary between datasets is described here: the state of particle images, what a score
means, and how micrographs are checksummed.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

__all__ = [
    "AngleUnits",
    "ChecksumAlgorithm",
    "Contrast",
    "CorrelationUnits",
    "CtfApplied",
    "ImageState",
    "Interpolation",
    "Metadata",
    "MicrographsMeta",
    "Normalization",
    "PickScore",
    "ScoreKind",
    "TemplateMatchScore",
    "Tristate",
    "ZScoreForm",
]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class AngleUnits(StrEnum):
    """Units of an angle in a source program's files."""

    DEGREE = "degree"
    RADIAN = "radian"


class Tristate(StrEnum):
    """A yes/no fact about image state that a source program may not record."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class Contrast(StrEnum):
    """Brightness of particles relative to background in the stored images."""

    DARK_PARTICLES = "dark_particles"
    BRIGHT_PARTICLES = "bright_particles"


class Normalization(StrEnum):
    """How stored images were normalized."""

    NONE = "none"
    BACKGROUND_MEAN0_STD1 = "background_mean0_std1"
    WHOLE_IMAGE = "whole_image"
    UNKNOWN = "unknown"


class CtfApplied(StrEnum):
    """Whether, and how, the CTF has been applied to stored images."""

    NONE = "none"
    PHASE_FLIPPED = "phase_flipped"
    MULTIPLIED = "multiplied"
    UNKNOWN = "unknown"


class ScoreKind(StrEnum):
    """What a detection score is."""

    NCC = "ncc"
    MIP = "mip"
    Z_SCORE = "z_score"
    SNR = "snr"
    PROBABILITY = "probability"
    LOG_LIKELIHOOD_RATIO = "log_likelihood_ratio"
    FIGURE_OF_MERIT = "figure_of_merit"
    OTHER = "other"


class ZScoreForm(StrEnum):
    """How a 2DTM z-score was formed."""

    PER_PIXEL = "per_pixel"
    GLOBAL = "global"


class CorrelationUnits(StrEnum):
    """Scale of correlation values."""

    UNIT_NOISE = "unit_noise"
    PRODUCER = "producer"


class ChecksumAlgorithm(StrEnum):
    """How a micrograph's checksum identifies it beyond its path."""

    NONE = "none"
    SHA256 = "sha256"
    WARP_SHA1_NAME_FIRST_512KIB = "warp_sha1_name_first_512kib"


class Interpolation(StrEnum):
    """How values between grid nodes are obtained."""

    NEAREST = "nearest"
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Metadata(BaseModel):
    """Base of metadata models; each field is one HDF5 attribute of its group."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True
    )

    def to_attrs(self) -> dict[str, Any]:
        """Attribute values, omitting unset optional fields."""
        return self.model_dump(mode="json", exclude_none=True)

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> Self:
        """Parse a group's attributes, ignoring those that are not fields."""
        return cls.model_validate(
            {k: v for k, v in attrs.items() if k in cls.model_fields}
        )


class ImageState(Metadata):
    """Processing state of the stored particle images (``image`` group)."""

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
    assumed: bool = Field(
        default=False,
        description="Whether the state was assumed rather than read from the source.",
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


class PickScore(Metadata):
    """What a picker's score means (``pick`` group)."""

    score_kind: ScoreKind = Field(description="What the score is.")
    higher_is_better: bool = Field(description="Whether larger scores rank higher.")


class TemplateMatchScore(PickScore):
    """What a 2D template-matching detection's statistics mean (``template_match``)."""

    z_score_form: ZScoreForm = Field(description="How the z-score was formed.")
    correlation_units: CorrelationUnits = Field(
        description="Scale of the correlation values."
    )


class MicrographsMeta(Metadata):
    """How rows of the ``/micrographs`` table are checksummed."""

    checksum_algorithm: ChecksumAlgorithm = Field(
        default=ChecksumAlgorithm.NONE,
        description="How the checksum column was computed.",
    )
