"""Controlled vocabulary for convention descriptors."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "AmplitudeContrastUnits",
    "Anchor",
    "AngleDirection",
    "AngleReferenceAxis",
    "AngleUnits",
    "AstigmatismUMeaning",
    "AxisOrder",
    "BFactorForm",
    "ChecksumAlgorithm",
    "Composition",
    "Contrast",
    "CorrelationUnits",
    "CtfApplied",
    "DefocusParameterization",
    "DefocusReference",
    "DefocusSign",
    "DefocusUnits",
    "Handedness",
    "ImageAxisOrder",
    "ImageCenter",
    "IndexBase",
    "Interpolation",
    "LengthUnits",
    "MicrographNameRule",
    "Normalization",
    "Origin",
    "PhaseShiftUnits",
    "PixelSizeOf",
    "PoseMaps",
    "PoseMatrixDefinition",
    "PoseRotates",
    "PositionFrame",
    "PositionUnits",
    "ProjectionAxis",
    "RotationSequence",
    "ScoreKind",
    "ShiftAxes",
    "ShiftSign",
    "Tristate",
    "YDirection",
    "ZScoreForm",
]


# ---------------------------------------------------------------------------
# Generic
# ---------------------------------------------------------------------------


class AngleUnits(StrEnum):
    """Units of an angle."""

    DEGREE = "degree"
    RADIAN = "radian"


class LengthUnits(StrEnum):
    """Units of a length measured in the specimen or image plane."""

    ANGSTROM = "angstrom"
    NANOMETER = "nanometer"
    MICROMETER = "micrometer"
    PIXEL = "pixel"


class IndexBase(StrEnum):
    """Value of the first index of an integer index or label column."""

    ZERO = "0"
    ONE = "1"

    @property
    def offset(self) -> int:
        """Integer value of the first index."""
        return int(self.value)


class Tristate(StrEnum):
    """A yes/no fact about image state that a source program may not record."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------


class PositionFrame(StrEnum):
    """Which image a position indexes."""

    SOURCE_MICROGRAPH = "source_micrograph"


class Origin(StrEnum):
    """Where coordinate (0, 0) lies in the frame."""

    FIRST_PIXEL_CENTER = "first_pixel_center"
    FIRST_PIXEL_CORNER = "first_pixel_corner"
    IMAGE_CENTER = "image_center"


class AxisOrder(StrEnum):
    """Which array axis each coordinate runs along."""

    X_COLUMN_Y_ROW = "x_column_y_row"


class YDirection(StrEnum):
    """Direction of increasing y relative to the stored row order of the frame."""

    STORED_ORDER = "stored_order"
    FLIPPED = "flipped"


class Anchor(StrEnum):
    """Which point of the particle a position marks."""

    PARTICLE_CENTER = "particle_center"
    BOX_CORNER = "box_corner"
    TEMPLATE_CORNER = "template_corner"


class PositionUnits(StrEnum):
    """Units of a position."""

    PIXEL = "pixel"
    ANGSTROM = "angstrom"
    FRACTION = "fraction"  # in [0, 1] relative to the image size


# ---------------------------------------------------------------------------
# Shift
# ---------------------------------------------------------------------------


class ShiftSign(StrEnum):
    """How a shift relates the stored position to the true particle center."""

    CENTER_IS_POSITION_PLUS_SHIFT = "center = position + shift"
    CENTER_IS_POSITION_MINUS_SHIFT = "center = position - shift"


class ShiftAxes(StrEnum):
    """Frame in which a shift's x and y are expressed."""

    IMAGE_BEFORE_ROTATION = "image_axes_before_rotation"


# ---------------------------------------------------------------------------
# Pose
# ---------------------------------------------------------------------------


class RotationSequence(StrEnum):
    """Axis sequence of Euler angles."""

    ZYZ = "ZYZ"
    ZXZ = "ZXZ"


class Composition(StrEnum):
    """Whether successive Euler rotations are about moving or fixed axes."""

    INTRINSIC = "intrinsic"
    EXTRINSIC = "extrinsic"


class PoseRotates(StrEnum):
    """Which object the rotation is said to move."""

    MOLECULE = "molecule"  # Molecule or structure is rotated in a fixed frame.
    FRAME = "frame"  # The frame is rotated about a fixed molecule or structure.


class PoseMaps(StrEnum):
    """Direction of the transform the rotation matrix applies."""

    REFERENCE_TO_IMAGE = "reference_to_image"
    IMAGE_TO_REFERENCE = "image_to_reference"


class Handedness(StrEnum):
    """Handedness of the coordinate system rotations are expressed in."""

    RIGHT = "right"
    LEFT = "left"


class PoseMatrixDefinition(StrEnum):
    """Operational definition: which rotation matrix a set of angles stands for."""

    RELION_EULER_ANGLES2MATRIX = "relion_euler_angles2matrix"


class ProjectionAxis(StrEnum):
    """Axis along which the reference is projected to form an image."""

    Z = "z"


# ---------------------------------------------------------------------------
# CTF and optics
# ---------------------------------------------------------------------------


class DefocusSign(StrEnum):
    """Sign convention of stored defocus values."""

    UNDERFOCUS_POSITIVE = "underfocus_positive"
    OVERFOCUS_POSITIVE = "overfocus_positive"


class DefocusReference(StrEnum):
    """Whether defocus is absolute or an offset from a per-micrograph value."""

    ABSOLUTE = "absolute"
    RELATIVE_TO_MICROGRAPH = "relative_to_micrograph"


class DefocusParameterization(StrEnum):
    """How astigmatic defocus is stored."""

    U_V = "u_v"
    MEAN_DELTA = "mean_delta"


class DefocusUnits(StrEnum):
    """Units of defocus."""

    ANGSTROM = "angstrom"
    NANOMETER = "nanometer"
    MICROMETER = "micrometer"


class AstigmatismUMeaning(StrEnum):
    """Which principal defocus is called U."""

    ALONG_ANGLE = "along_astigmatism_angle"
    MAJOR = "major"


class AngleReferenceAxis(StrEnum):
    """Axis from which the astigmatism angle is measured."""

    PLUS_X = "+x"
    PLUS_Y = "+y"


class AngleDirection(StrEnum):
    """Sense of positive rotation, in array axes."""

    X_TOWARD_Y = "from +x toward +y"
    Y_TOWARD_X = "from +y toward +x"


class PhaseShiftUnits(StrEnum):
    """Units of the phase-plate phase shift."""

    DEGREE = "degree"
    RADIAN = "radian"
    PI = "pi"


class BFactorForm(StrEnum):
    """Definition of the CTF B-factor envelope."""

    EXP_MINUS_B_S2_OVER_4 = "exp(-B s^2 / 4)"


class PixelSizeOf(StrEnum):
    """Which image an optics pixel size describes."""

    STORED_PARTICLE_IMAGE = "stored_particle_image"
    MICROGRAPH = "micrograph"


class AmplitudeContrastUnits(StrEnum):
    """Units of the amplitude-contrast ratio."""

    FRACTION = "fraction"
    PERCENT = "percent"


# ---------------------------------------------------------------------------
# Image state
# ---------------------------------------------------------------------------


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


class ImageAxisOrder(StrEnum):
    """Order of the two axes of a stored 2D image array."""

    ROW_COLUMN = "(row, column)"


class ImageCenter(StrEnum):
    """Which pixel of a box is its center."""

    N_FLOORDIV_2 = "N // 2"


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Micrographs and grids
# ---------------------------------------------------------------------------


class ChecksumAlgorithm(StrEnum):
    """How a micrograph's checksum identifies it beyond its path."""

    NONE = "none"
    SHA256 = "sha256"
    WARP_SHA1_NAME_FIRST_512KIB = "warp_sha1_name_first_512kib"


class MicrographNameRule(StrEnum):
    """How a micrograph's ``name`` is derived from its file."""

    FILE_STEM = "file_stem"


class Interpolation(StrEnum):
    """How values between grid nodes are obtained."""

    NEAREST = "nearest"
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"
