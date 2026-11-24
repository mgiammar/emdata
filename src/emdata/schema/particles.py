"""Standard column groups of a particle set and its root tables."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from emdata.metadata import (
    ImageState,
    MicrographsMeta,
    PickScore,
    TemplateMatchScore,
)
from emdata.schema._base import (
    ColumnSpec,
    DType,
    GroupSpec,
    TableSpec,
    Unit,
)

__all__ = [
    "MICROGRAPHS",
    "OPTICS_GROUPS",
    "PARTICLE_ID",
    "STANDARD_GROUPS",
    "TABLES",
]

F64, I64 = DType.FLOAT64, DType.INT64


def _col(
    name: str,
    dtype: DType,
    units: Unit,
    description: str,
    *,
    required: bool = True,
    nullable: bool = False,
) -> ColumnSpec:
    return ColumnSpec(
        name=name,
        dtype=dtype,
        units=units,
        description=description,
        required=required,
        nullable=nullable,
    )


PARTICLE_ID = _col(
    "id",
    DType.UINT64,
    Unit.DIMENSIONLESS,
    "Stable particle identifier, unique within the set and independent of row "
    "order. Unsigned 64-bit so cryoSPARC uids are preserved.",
)


# ---------------------------------------------------------------------------
# Particle groups
# ---------------------------------------------------------------------------

_GROUPS = (
    GroupSpec(
        name="image",
        description="Each particle's stored image: path + index into existing stacks, "
        "or an embedded array at arrays/image. The image state describes the images "
        "in both cases.",
        columns=(
            _col(
                "path",
                DType.STRING,
                Unit.DIMENSIONLESS,
                "Image stack file (MRC).",
                required=False,
            ),
            _col(
                "index",
                I64,
                Unit.DIMENSIONLESS,
                "Index of the image within the stack, 0-based.",
                required=False,
            ),
            _col("pixel_size", F64, Unit.ANGSTROM, "Pixel size of the stored image."),
            _col("size", I64, Unit.PIXEL, "Edge of the stored square image."),
        ),
        meta=ImageState,
    ),
    GroupSpec(
        name="source",
        description="The micrograph each particle came from.",
        columns=(
            _col(
                "micrograph",
                DType.CATEGORICAL,
                Unit.DIMENSIONLESS,
                "Name of the particle's micrograph in /micrographs.",
            ),
        ),
    ),
    GroupSpec(
        name="position",
        description="Particle position on its source micrograph.",
        columns=(
            _col("x", F64, Unit.PIXEL, "Column coordinate of the particle center."),
            _col("y", F64, Unit.PIXEL, "Row coordinate of the particle center."),
            _col(
                "z",
                F64,
                Unit.PIXEL,
                "Depth coordinate; reserved for tomography.",
                required=False,
            ),
        ),
        requires_groups=("source",),
    ),
    GroupSpec(
        name="shift",
        description="Correction from the stored position to the true center: "
        "center = position + shift.",
        columns=(
            _col("x", F64, Unit.ANGSTROM, "Shift along image x before rotation."),
            _col("y", F64, Unit.ANGSTROM, "Shift along image y before rotation."),
        ),
    ),
    GroupSpec(
        name="pose",
        description="Current orientation estimate; refinement updates it.",
        columns=(
            _col("phi", F64, Unit.DEGREE, "First Euler angle (RELION rot)."),
            _col("theta", F64, Unit.DEGREE, "Second Euler angle (RELION tilt)."),
            _col("psi", F64, Unit.DEGREE, "Third, in-plane Euler angle (RELION psi)."),
        ),
    ),
    GroupSpec(
        name="ctf",
        description="Current per-particle CTF, as offsets from the reference CTF of "
        "the micrograph's optics group: defocus_u = U + defocus_offset + "
        "astigmatism_offset, defocus_v = V + defocus_offset. Without a reference "
        "(U = V = 0) the offsets are absolute. Microscope constants come from the "
        "optics group.",
        columns=(
            _col(
                "defocus_offset",
                F64,
                Unit.ANGSTROM,
                "Mean-defocus offset, added to both U and V.",
            ),
            _col(
                "astigmatism_offset",
                F64,
                Unit.ANGSTROM,
                "Change of defocus_u - defocus_v, added to U only.",
                required=False,
            ),
            _col(
                "astigmatism_angle",
                F64,
                Unit.DEGREE,
                "Angle of the defocus_u axis from +x toward +y; replaces the optics "
                "group's. NaN keeps the group's.",
                required=False,
            ),
            _col(
                "phase_shift",
                F64,
                Unit.DEGREE,
                "Phase-plate phase shift; replaces the optics group's.",
                required=False,
            ),
            _col(
                "b_factor",
                F64,
                Unit.ANGSTROM_SQUARED,
                "Envelope B-factor, exp(-B s^2 / 4); replaces the optics group's.",
                required=False,
            ),
            _col("scale", F64, Unit.DIMENSIONLESS, "CTF scale factor.", required=False),
        ),
        requires_groups=("source",),
    ),
    GroupSpec(
        name="optics",
        description="Per-particle optics, e.g. from per-particle refinement; each "
        "column replaces the value of the micrograph's optics group.",
        columns=(
            _col("voltage", F64, Unit.KILOVOLT, "Voltage.", required=False),
            _col(
                "spherical_aberration",
                F64,
                Unit.MILLIMETER,
                "Spherical aberration coefficient.",
                required=False,
            ),
            _col(
                "amplitude_contrast",
                F64,
                Unit.FRACTION,
                "Amplitude-contrast ratio.",
                required=False,
            ),
            _col(
                "pixel_size",
                F64,
                Unit.ANGSTROM,
                "Calibrated pixel size of the particle's micrograph region.",
                required=False,
            ),
        ),
    ),
    GroupSpec(
        name="split",
        description="Half-set assignment for gold-standard refinement.",
        columns=(
            _col("half_set", DType.INT8, Unit.DIMENSIONLESS, "Half-set label, 0 or 1."),
        ),
    ),
    GroupSpec(
        name="class",
        description="Classification result.",
        columns=(
            _col("label", I64, Unit.DIMENSIONLESS, "Class label, 0-based."),
            _col(
                "probability",
                F64,
                Unit.FRACTION,
                "Posterior probability of the assigned class.",
                required=False,
            ),
        ),
    ),
    GroupSpec(
        name="pick",
        description="Score from a particle picker.",
        columns=(
            _col(
                "score",
                F64,
                Unit.DIMENSIONLESS,
                "Picker score; its meaning is the score_kind descriptor.",
            ),
            _col(
                "size", F64, Unit.ANGSTROM, "Picked particle diameter.", required=False
            ),
        ),
        meta=PickScore,
    ),
    GroupSpec(
        name="template_match",
        description="The 2D template-matching detection (cisTEM, Leopard-EM, "
        "Panther-EM). Kept fixed when pose and ctf are refined.",
        columns=(
            _col("score", F64, Unit.DIMENSIONLESS, "Detection score at the peak."),
            _col("z_score", F64, Unit.DIMENSIONLESS, "Score as a z-score."),
            _col(
                "mean",
                F64,
                Unit.DIMENSIONLESS,
                "Mean of the correlation over the search at the peak.",
            ),
            _col(
                "std",
                F64,
                Unit.DIMENSIONLESS,
                "Standard deviation of the correlation over the search at the peak.",
            ),
            _col(
                "n_correlations",
                I64,
                Unit.DIMENSIONLESS,
                "Number of correlations searched.",
                required=False,
            ),
            _col("phi", F64, Unit.DEGREE, "First Euler angle at detection."),
            _col("theta", F64, Unit.DEGREE, "Second Euler angle at detection."),
            _col("psi", F64, Unit.DEGREE, "In-plane Euler angle at detection."),
            _col(
                "defocus_offset",
                F64,
                Unit.ANGSTROM,
                "Defocus offset from the micrograph defocus at detection.",
                required=False,
            ),
        ),
        meta=TemplateMatchScore,
    ),
    GroupSpec(
        name="template_refine",
        description="Template-matching score at the current pose, shift and ctf (e.g. "
        "after Leopard-EM refinement); template_match keeps the detection.",
        columns=(
            _col("score", F64, Unit.DIMENSIONLESS, "Score at the refined parameters."),
            _col("z_score", F64, Unit.DIMENSIONLESS, "Refined score as a z-score."),
            _col(
                "n_correlations",
                I64,
                Unit.DIMENSIONLESS,
                "Number of correlations of the refinement search.",
                required=False,
            ),
        ),
        meta=TemplateMatchScore,
    ),
)

STANDARD_GROUPS: Mapping[str, GroupSpec] = MappingProxyType(
    {group.name: group for group in _GROUPS}
)


# ---------------------------------------------------------------------------
# Root tables
# ---------------------------------------------------------------------------

OPTICS_GROUPS = TableSpec(
    name="optics_groups",
    description="One row per optics group: the microscope, pixel size and optional "
    "reference CTF of its micrographs.",
    columns=(
        _col("name", DType.STRING, Unit.DIMENSIONLESS, "Unique name of the group."),
        _col("voltage", F64, Unit.KILOVOLT, "Voltage; NaN if unknown."),
        _col(
            "spherical_aberration",
            F64,
            Unit.MILLIMETER,
            "Spherical aberration coefficient; NaN if unknown.",
        ),
        _col(
            "amplitude_contrast",
            F64,
            Unit.FRACTION,
            "Amplitude-contrast ratio; NaN if unknown.",
        ),
        _col(
            "pixel_size",
            F64,
            Unit.ANGSTROM,
            "Pixel size of the group's micrographs; NaN if unknown.",
        ),
        _col(
            "defocus_u",
            F64,
            Unit.ANGSTROM,
            "Reference defocus along the astigmatism angle; NaN if none.",
            required=False,
        ),
        _col(
            "defocus_v",
            F64,
            Unit.ANGSTROM,
            "Reference defocus across the astigmatism angle; NaN if none.",
            required=False,
        ),
        _col(
            "astigmatism_angle",
            F64,
            Unit.DEGREE,
            "Reference astigmatism angle; NaN if none.",
            required=False,
        ),
        _col(
            "phase_shift",
            F64,
            Unit.DEGREE,
            "Reference phase-plate phase shift; NaN if none.",
            required=False,
        ),
        _col(
            "b_factor",
            F64,
            Unit.ANGSTROM_SQUARED,
            "Reference envelope B-factor; NaN if none.",
            required=False,
        ),
    ),
)

MICROGRAPHS = TableSpec(
    name="micrographs",
    description="One row per micrograph that particles or maps refer to.",
    columns=(
        _col(
            "name",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Micrograph identity (file stem); unique in the table.",
        ),
        _col(
            "optics_group",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Name of the micrograph's optics group in /optics_groups, if known.",
            nullable=True,
        ),
        _col(
            "path",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Micrograph file, if available.",
            nullable=True,
        ),
        _col("height", I64, Unit.PIXEL, "Number of rows, if known.", nullable=True),
        _col("width", I64, Unit.PIXEL, "Number of columns, if known.", nullable=True),
        _col(
            "checksum",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Checksum by the table's checksum_algorithm.",
            required=False,
            nullable=True,
        ),
        _col(
            "y_flipped",
            DType.BOOL,
            Unit.DIMENSIONLESS,
            "Whether stored rows are flipped relative to the source file.",
            required=False,
        ),
    ),
    meta=MicrographsMeta,
)

TABLES: Mapping[str, TableSpec] = MappingProxyType(
    {MICROGRAPHS.name: MICROGRAPHS, OPTICS_GROUPS.name: OPTICS_GROUPS}
)
