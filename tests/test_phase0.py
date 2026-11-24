"""Phase 0 numeric tests of emdata's pose and CTF conventions.

RELION is C++, so its CTF is transcribed below (``src/ctf.h``, ``CTF::getCTF``); its
Euler matrix is checked in ``test_rotations.py``. Leopard-EM's own calls (roma,
torch-fourier-slice, torch-ctf; Leopard-EM v1.3.1 ``utils/fourier_slice.py`` and
``utils/ctf_utils.py``) are run for real when the ``reference`` dependency group is
installed (``uv run --group reference pytest``) and skipped otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.transform import Rotation

SHAPE = (48, 64)  # non-square, so rows and columns cannot be confused
OPTICS = {"kv": 300.0, "cs": 2.7, "q0": 0.07}
ANGLES = [[0, 0, 0], [30, 0, 0], [0, 40, 0], [0, 0, 25], [20, 50, -70], [-120, 95, 160]]


def relion_ctf(
    u: float, v: float, angle: float, *, phase: float = 0.0, apix: float = 1.0
) -> npt.NDArray[np.float64]:
    """Transcription of RELION's ``CTF::getCTF`` (no envelope), unshifted full FFT.

    ``X`` is the column frequency and ``Y`` the row frequency, as in RELION.
    """
    volts = OPTICS["kv"] * 1e3
    lam = 12.2643247 / np.sqrt(volts * (1 + volts * 0.978466e-6))
    k1 = np.pi / 2 * 2 * lam
    k2 = np.pi / 2 * OPTICS["cs"] * 1e7 * lam**3
    q0 = OPTICS["q0"]
    k3 = np.arctan(q0 / np.sqrt(1 - q0 * q0))
    k5 = np.deg2rad(phase)
    average, deviation = -(u + v) / 2, -(u - v) / 2
    y, x = np.meshgrid(
        np.fft.fftfreq(SHAPE[0], apix), np.fft.fftfreq(SHAPE[1], apix), indexing="ij"
    )
    u2 = x**2 + y**2
    deltaf = average + deviation * np.cos(2 * (np.arctan2(y, x) - np.deg2rad(angle)))
    return np.asarray(-np.sin(k1 * deltaf * u2 + k2 * u2**2 - k5 - k3), np.float64)


def test_defocus_u_lies_along_the_angle() -> None:
    # Along the angle the CTF is that of an unastigmatic defocus_u, across it defocus_v.
    ctf = relion_ctf(15000.0, 10000.0, 0.0)
    np.testing.assert_allclose(ctf[0], relion_ctf(15000.0, 15000.0, 0.0)[0])
    np.testing.assert_allclose(ctf[:, 0], relion_ctf(10000.0, 10000.0, 0.0)[:, 0])


@pytest.mark.parametrize("angle", [0.0, 30.0, -75.0, 150.0])
def test_defocus_u_need_not_exceed_v(angle: float) -> None:
    np.testing.assert_allclose(
        relion_ctf(10000.0, 15000.0, angle),
        relion_ctf(15000.0, 10000.0, angle + 90),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Against the libraries Leopard-EM runs
# ---------------------------------------------------------------------------


def torch_ctf(u: float, v: float, angle: float, *, signed: bool = False) -> Any:
    """torch-ctf as Leopard-EM calls it (``abs`` astigmatism), or with its sign.

    torch-ctf >= 0.7 (teamtomo #173) returns the CTF of dark-particle images: positive
    potential times the CTF images dark at underfocus, so its value at zero frequency
    is ``-q0``. RELION's ``getCTF`` has the opposite sign (``+q0`` at zero frequency,
    for particles extracted with inverted, bright contrast), so ``torch_ctf ==
    -relion_ctf`` below.
    """
    pytest.importorskip("torch")
    calculate_ctf_2d = pytest.importorskip("torch_ctf").calculate_ctf_2d
    astigmatism = (u - v) / 2 if signed else abs(u - v) / 2
    ctf = calculate_ctf_2d(
        defocus=(u + v) / 2 * 1e-4,  # micrometers
        astigmatism=astigmatism * 1e-4,
        astigmatism_angle=angle,
        voltage=OPTICS["kv"],
        spherical_aberration=OPTICS["cs"],
        amplitude_contrast=OPTICS["q0"],
        phase_shift=0.0,
        pixel_size=1.0,
        image_shape=SHAPE,
        rfft=False,
        fftshift=False,
    )
    return ctf.numpy()


def test_torch_ctf_is_dark_particle_sign() -> None:
    # The source of truth is torch-ctf >= 0.7: -q0 at zero frequency, opposite RELION
    ctf = torch_ctf(15000.0, 10000.0, 0.0)
    np.testing.assert_allclose(ctf[0, 0], -OPTICS["q0"], atol=1e-6)
    np.testing.assert_allclose(relion_ctf(15000.0, 10000.0, 0.0)[0, 0], OPTICS["q0"])


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, -120.0])
def test_torch_ctf_matches_relion(angle: float) -> None:
    # torch-ctf documents angle 0 as "along y", but measures from +x like RELION.
    # Same CTF up to the sign convention (see ``torch_ctf``).
    np.testing.assert_allclose(
        -torch_ctf(15000.0, 10000.0, angle),
        relion_ctf(15000.0, 10000.0, angle),
        atol=5e-3,  # float32
    )


def test_leopard_em_puts_the_larger_defocus_along_the_angle() -> None:
    # Leopard-EM passes |u - v| / 2 (torch-ctf gives NaN for a negative one), so for
    # u < v its CTF is RELION's with u and v swapped; (v, u, angle + 90) is the same
    # CTF as RELION's (u, v, angle).
    u, v, angle = 10000.0, 15000.0, 30.0
    # (negated: torch-ctf >= 0.7 has the opposite sign of RELION, see ``torch_ctf``)
    leopard = -torch_ctf(u, v, angle)
    np.testing.assert_allclose(leopard, relion_ctf(v, u, angle), atol=5e-3)
    assert np.abs(leopard - relion_ctf(u, v, angle)).max() > 1
    assert np.isnan(torch_ctf(u, v, angle, signed=True)).all()
    np.testing.assert_allclose(
        -torch_ctf(v, u, angle + 90), relion_ctf(u, v, angle), atol=5e-3
    )


@pytest.mark.parametrize("angles", ANGLES)
def test_roma_matrix_is_the_canonical_rotation(angles: list[float]) -> None:
    torch = pytest.importorskip("torch")
    roma = pytest.importorskip("roma")
    matrix = roma.euler_to_rotmat(
        "ZYZ", torch.tensor(angles, dtype=torch.float64), degrees=True
    )
    np.testing.assert_allclose(
        matrix.numpy(), Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    )


def leopard_em_projection(volume: Any, angles: list[float]) -> Any:
    """Real-space projection as Leopard-EM computes it (``fourier_slice.py``)."""
    torch = pytest.importorskip("torch")
    roma = pytest.importorskip("roma")
    tfs = pytest.importorskip("torch_fourier_slice")
    from torch_fourier_slice.volume_utils import (  # noqa: PLC0415
        separable_sinc2_correction,
    )

    volume = volume / separable_sinc2_correction(volume.shape, device=volume.device)
    volume = torch.fft.fftshift(volume, dim=(0, 1, 2))
    volume = torch.fft.rfftn(volume, dim=(0, 1, 2))
    volume = torch.fft.fftshift(volume, dim=(0, 1))
    matrix = roma.euler_to_rotmat(
        "ZYZ", torch.tensor([angles], dtype=torch.float32), degrees=True
    )
    slices = tfs.extract_central_slices_rfft_3d(
        volume_rfft=volume, rotation_matrices=matrix
    )
    slices = torch.fft.fftshift(slices, dim=(-2,))
    projection = torch.fft.irfftn(slices, dim=(-2, -1))
    return torch.fft.ifftshift(projection, dim=(-2, -1))[0].numpy()


@pytest.mark.parametrize("angles", ANGLES)
def test_pose_rotates_the_reference_into_the_particle(angles: list[float]) -> None:
    """A reference point ``r`` projects to ``(A r)[:2]`` from the box center.

    ``A`` is RELION's matrix, the transpose of the canonical rotation, so emdata's pose
    rotates the reference into the particle as in RELION's projector.
    """
    torch = pytest.importorskip("torch")
    size, center = 48, 24  # center is pixel size // 2
    point = np.array([9.0, -5.0, 3.0])  # x (column), y (row), z (section)
    z, y, x = np.meshgrid(*(np.arange(size) - center,) * 3, indexing="ij")
    blob = np.exp(
        -((x - point[0]) ** 2 + (y - point[1]) ** 2 + (z - point[2]) ** 2) / 4.5
    )
    image = leopard_em_projection(torch.tensor(blob, dtype=torch.float32), angles)

    weights = np.where(image > 0.2 * image.max(), image, 0)
    rows, columns = np.indices(image.shape) - center
    found = np.array([(weights * columns).sum(), (weights * rows).sum()])
    found /= weights.sum()
    relion_matrix = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix().T
    np.testing.assert_allclose(found, (relion_matrix @ point)[:2], atol=0.1)
