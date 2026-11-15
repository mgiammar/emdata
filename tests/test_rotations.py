from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pydantic
import pytest

from emdata.conventions.vocabulary import AngleUnits
from emdata.rotations import (
    PoseFormat,
    PoseRepresentation,
    euler_to_rotation,
    rotation_to_euler,
)

RNG = np.random.default_rng(20261114)
RELION = PoseFormat(representation=PoseRepresentation.EULER, units=AngleUnits.DEGREE)
CRYOSPARC = PoseFormat(
    representation=PoseRepresentation.ROTATION_VECTOR, units=AngleUnits.RADIAN
)


def random_angles(n: int) -> npt.NDArray[np.float64]:
    """Canonical angles in degrees with theta away from 0 and 180."""
    return np.stack(
        [RNG.uniform(-180, 180, n), RNG.uniform(1, 179, n), RNG.uniform(-180, 180, n)],
        axis=-1,
    )


def relion_euler_angles2matrix(
    rot: float, tilt: float, psi: float
) -> npt.NDArray[np.float64]:
    """Transcription of RELION's Euler_angles2matrix (src/euler.cpp)."""
    a, b, g = np.deg2rad([rot, tilt, psi])
    ca, cb, cg = np.cos([a, b, g])
    sa, sb, sg = np.sin([a, b, g])
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array(
        [
            [cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
            [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
            [sc, ss, cb],
        ]
    )


def test_matrix_transpose_is_relion_euler_angles2matrix() -> None:
    for angles in random_angles(20):
        np.testing.assert_allclose(
            euler_to_rotation(angles).as_matrix().T,
            relion_euler_angles2matrix(*angles),
            atol=1e-12,
        )


def test_euler_round_trip() -> None:
    angles = random_angles(200)
    np.testing.assert_allclose(
        rotation_to_euler(euler_to_rotation(angles)), angles, atol=1e-9
    )


@pytest.mark.parametrize("theta", [0.0, 180.0])
def test_gimbal_lock_is_silent_and_equivalent(theta: float) -> None:
    angles = np.array([40.0, theta, 25.0])
    recovered = rotation_to_euler(euler_to_rotation(angles))  # warnings are errors
    assert recovered[2] == 0.0
    assert euler_to_rotation(recovered).approx_equal(euler_to_rotation(angles))


def test_euler_degrees_round_trip_exactly() -> None:
    angles = random_angles(10)
    np.testing.assert_array_equal(RELION.parse(angles), angles)
    np.testing.assert_array_equal(RELION.write(angles), angles)


def test_euler_radians() -> None:
    fmt = PoseFormat(representation=PoseRepresentation.EULER, units=AngleUnits.RADIAN)
    angles = random_angles(10)
    np.testing.assert_allclose(fmt.parse(np.deg2rad(angles)), angles)
    np.testing.assert_allclose(fmt.write(angles), np.deg2rad(angles))


def test_cryosparc_rotvec_about_z_is_phi_plus_psi() -> None:
    angles = CRYOSPARC.parse([0.0, 0.0, np.deg2rad(30.0)])
    assert angles[1] == pytest.approx(0.0)
    assert angles[0] + angles[2] == pytest.approx(30.0)


@pytest.mark.parametrize("units", list(AngleUnits))
def test_rotvec_round_trip(units: AngleUnits) -> None:
    fmt = PoseFormat(representation=PoseRepresentation.ROTATION_VECTOR, units=units)
    angles = random_angles(300)
    np.testing.assert_allclose(fmt.parse(fmt.write(angles)), angles, atol=1e-9)


def test_pose_format_is_frozen() -> None:
    with pytest.raises(pydantic.ValidationError):
        CRYOSPARC.units = AngleUnits.DEGREE  # type: ignore[misc]
