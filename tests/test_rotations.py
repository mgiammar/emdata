from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.transform import Rotation

from emdata.rotations import euler_to_rotation, rotation_to_euler

RNG = np.random.default_rng(20261114)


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


def test_cryosparc_rotvec_about_z_is_phi_plus_psi() -> None:
    angles = rotation_to_euler(Rotation.from_rotvec([0.0, 0.0, np.deg2rad(30.0)]))
    assert angles[1] == pytest.approx(0.0)
    assert angles[0] + angles[2] == pytest.approx(30.0)


def test_rotvec_round_trip() -> None:
    angles = random_angles(300)
    rotvecs = euler_to_rotation(angles).as_rotvec()
    recovered = rotation_to_euler(Rotation.from_rotvec(rotvecs))
    np.testing.assert_allclose(recovered, angles, atol=1e-9)
