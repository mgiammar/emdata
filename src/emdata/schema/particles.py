"""Standard column groups of a particle set and its root tables."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from emdata.conventions import (
    ClassConvention,
    CTFConvention,
    ImageConvention,
    MicrographsConvention,
    OpticsConvention,
    PickConvention,
    PoseConvention,
    PositionConvention,
    ShiftConvention,
    SplitConvention,
    TemplateMatchConvention,
)
from emdata.schema._base import (
    ColumnSpec,
    DType,
    GroupSpec,
    TableSpec,
    Unit,
    is_extension_name,
)

__all__ = [
    "MICROGRAPHS",
    "OPTICS",
    "PARTICLE_ID",
    "STANDARD_GROUPS",
    "TABLES",
    "missing_dependencies",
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
        description="Storage location to each particle image. Either path + index into "
        "existing stacks, or an embedded array at arrays/image; the descriptors "
        "describe the images in both cases.",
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
        ),
        convention=ImageConvention,
    ),
    GroupSpec(
        name="source",
        description="The micrograph each particle came from.",
        columns=(
            _col("micrograph", I64, Unit.DIMENSIONLESS, "Row index into /micrographs."),
        ),
        requires_tables=("micrographs",),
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
        convention=PositionConvention,
        requires_groups=("source",),
    ),
    GroupSpec(
        name="shift",
        description="Correction from the stored position to the true center: "
        "center = position + shift. Needs optics for the pixel size.",
        columns=(
            _col("x", F64, Unit.ANGSTROM, "Shift along image x before rotation."),
            _col("y", F64, Unit.ANGSTROM, "Shift along image y before rotation."),
        ),
        convention=ShiftConvention,
        requires_groups=("optics",),
    ),
    GroupSpec(
        name="pose",
        description="Current orientation estimate; refinement updates it.",
        columns=(
            _col("phi", F64, Unit.DEGREE, "First Euler angle (RELION rot)."),
            _col("theta", F64, Unit.DEGREE, "Second Euler angle (RELION tilt)."),
            _col("psi", F64, Unit.DEGREE, "Third, in-plane Euler angle (RELION psi)."),
        ),
        convention=PoseConvention,
    ),
    GroupSpec(
        name="ctf",
        description="Current per-particle CTF estimate; microscope constants are "
        "in /optics.",
        columns=(
            _col(
                "defocus_u", F64, Unit.ANGSTROM, "Defocus along the astigmatism angle."
            ),
            _col(
                "defocus_v",
                F64,
                Unit.ANGSTROM,
                "Defocus perpendicular to the astigmatism angle.",
            ),
            _col(
                "astigmatism_angle",
                F64,
                Unit.DEGREE,
                "Angle of the defocus_u axis from +x toward +y.",
            ),
            _col(
                "phase_shift",
                F64,
                Unit.DEGREE,
                "Phase-plate phase shift.",
                required=False,
            ),
            _col(
                "b_factor",
                F64,
                Unit.ANGSTROM_SQUARED,
                "Envelope B-factor, exp(-B s^2 / 4).",
                required=False,
            ),
            _col("scale", F64, Unit.DIMENSIONLESS, "CTF scale factor.", required=False),
        ),
        convention=CTFConvention,
        requires_groups=("optics",),
    ),
    GroupSpec(
        name="optics",
        description="The optics group of each particle.",
        columns=(_col("group", I64, Unit.DIMENSIONLESS, "Row index into /optics."),),
        requires_tables=("optics",),
    ),
    GroupSpec(
        name="split",
        description="Half-set assignment for gold-standard refinement.",
        columns=(
            _col("half_set", DType.INT8, Unit.DIMENSIONLESS, "Half-set label, 0 or 1."),
        ),
        convention=SplitConvention,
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
        convention=ClassConvention,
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
        convention=PickConvention,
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
        convention=TemplateMatchConvention,
    ),
)

STANDARD_GROUPS: Mapping[str, GroupSpec] = MappingProxyType(
    {group.name: group for group in _GROUPS}
)


# ---------------------------------------------------------------------------
# Root tables
# ---------------------------------------------------------------------------

OPTICS = TableSpec(
    name="optics",
    description="One row per optics group.",
    columns=(
        _col("voltage", F64, Unit.KILOVOLT, "Acceleration voltage."),
        _col(
            "spherical_aberration",
            F64,
            Unit.MILLIMETER,
            "Spherical aberration coefficient.",
        ),
        _col("amplitude_contrast", F64, Unit.FRACTION, "Amplitude-contrast ratio."),
        _col(
            "pixel_size",
            F64,
            Unit.ANGSTROM,
            "Pixel size of the stored particle images.",
        ),
        _col(
            "image_size",
            I64,
            Unit.PIXEL,
            "Box size of the stored particle images; missing for picks.",
            nullable=True,
        ),
    ),
    convention=OpticsConvention,
)

MICROGRAPHS = TableSpec(
    name="micrographs",
    description="One row per micrograph that particles or maps refer to.",
    columns=(
        _col(
            "id",
            DType.UINT64,
            Unit.DIMENSIONLESS,
            "Stable micrograph identifier, unique within the file.",
        ),
        _col(
            "name",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Micrograph name, by the name_rule descriptor.",
        ),
        _col(
            "path",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Micrograph file, if available.",
            nullable=True,
        ),
        _col("height", I64, Unit.PIXEL, "Number of rows."),
        _col("width", I64, Unit.PIXEL, "Number of columns."),
        _col("pixel_size", F64, Unit.ANGSTROM, "Pixel size of the micrograph."),
        _col(
            "checksum",
            DType.STRING,
            Unit.DIMENSIONLESS,
            "Checksum by the checksum_algorithm descriptor.",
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
    convention=MicrographsConvention,
)

TABLES: Mapping[str, TableSpec] = MappingProxyType(
    {OPTICS.name: OPTICS, MICROGRAPHS.name: MICROGRAPHS}
)


def missing_dependencies(
    groups: Iterable[str], tables: Iterable[str] = ()
) -> list[str]:
    """Explain which dependencies of the present groups are absent.

    Parameters
    ----------
    groups
        Names of the groups present under ``/particles``. Extension groups are
        allowed and have no dependencies.
    tables
        Names of the root tables present.

    Returns
    -------
    list[str]
        One message per missing dependency; empty when all are satisfied.

    Raises
    ------
    KeyError
        If a group name is neither standard nor a valid extension name.
    """
    present = set(groups)
    present_tables = set(tables)
    problems: list[str] = []
    for name in sorted(present):
        if is_extension_name(name):
            continue
        if name not in STANDARD_GROUPS:
            raise KeyError(
                f"{name!r} is neither a standard group nor 'ext.<namespace>'"
            )
        spec = STANDARD_GROUPS[name]
        problems.extend(
            f"group {name!r} requires group {needed!r}"
            for needed in spec.requires_groups
            if needed not in present
        )
        problems.extend(
            f"group {name!r} requires table '/{needed}'"
            for needed in spec.requires_tables
            if needed not in present_tables
        )
    return problems
