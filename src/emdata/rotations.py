"""Conversion between canonical Euler angles and other pose representations.

Canonical angles ``(phi, theta, psi)`` are intrinsic ZYZ in degrees.
``euler_to_rotation(angles).as_matrix().T`` is RELION's ``Euler_angles2matrix``.

A cryoSPARC pose is ``euler_to_rotation(angles).as_rotvec()`` in radians, currently.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy.spatial.transform import Rotation

from emdata.conventions.vocabulary import AngleUnits

if TYPE_CHECKING:
    from emdata.columns import ColumnGroup

__all__ = [
    "PoseFormat",
    "PoseRepresentation",
    "euler_to_rotation",
    "pose_rotation",
    "rotation_to_euler",
]

_SEQUENCE: Final = "ZYZ"


def euler_to_rotation(angles: npt.ArrayLike) -> Rotation:
    """Rotation of canonical Euler angles, shape ``(..., 3)`` in degrees."""
    return Rotation.from_euler(_SEQUENCE, angles, degrees=True)


def rotation_to_euler(rotation: Rotation) -> npt.NDArray[np.float64]:
    """Canonical Euler angles in degrees; ``psi`` is 0 when ``theta`` is 0 or 180."""
    angles = rotation.as_euler(_SEQUENCE, degrees=True, suppress_warnings=True)
    return np.asarray(angles, dtype=np.float64)


def pose_rotation(pose: ColumnGroup) -> Rotation:
    """Rotations of a ``pose`` group; ``.as_matrix().T`` is RELION's matrix."""
    return euler_to_rotation(
        np.stack([pose[c] for c in ("phi", "theta", "psi")], axis=-1)
    )


class PoseRepresentation(StrEnum):
    """How a source program stores a pose."""

    EULER = "euler"
    ROTATION_VECTOR = "rotation_vector"


class PoseFormat(BaseModel):
    """A source program's pose representation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    representation: PoseRepresentation
    units: AngleUnits

    @property
    def _degrees(self) -> bool:
        return self.units is AngleUnits.DEGREE

    def parse(self, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Convert ``(..., 3)`` external values to canonical angles in degrees."""
        array = np.asarray(values, dtype=np.float64)
        if self.representation is PoseRepresentation.EULER:
            # Copy degrees unchanged so round trips are exact.
            return array.copy() if self._degrees else np.rad2deg(array)
        return rotation_to_euler(Rotation.from_rotvec(array, degrees=self._degrees))

    def write(self, angles: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Convert ``(..., 3)`` canonical angles in degrees to external values."""
        array = np.asarray(angles, dtype=np.float64)
        if self.representation is PoseRepresentation.EULER:
            return array.copy() if self._degrees else np.deg2rad(array)
        rotvecs = euler_to_rotation(array).as_rotvec(degrees=self._degrees)
        return np.asarray(rotvecs, dtype=np.float64)
