"""Conversion between canonical Euler angles and other pose representations.

Canonical angles ``(phi, theta, psi)`` are intrinsic ZYZ in degrees.
``euler_to_rotation(angles).as_matrix().T`` is RELION's ``Euler_angles2matrix``.

A cryoSPARC pose is ``euler_to_rotation(angles).as_rotvec()`` in radians, currently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from emdata.columns import ColumnGroup

__all__ = [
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
