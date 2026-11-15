from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import starfile

from emdata import ColumnGroup, EMFile, MicrographRef, ParticleSet, StackShape
from emdata.conventions import ImageConvention
from emdata.conventions import vocabulary as v
from emdata.converters import relion
from emdata.errors import SchemaError
from emdata.validate import validate

# A RELION 5.0 Refine3D-style particle file from cryoDRGN's test data (GPL-3.0),
# downloaded at test time and not committed. Pinned to a commit and checksum.
RELION5_URL = (
    "https://raw.githubusercontent.com/ml-struct-bio/cryodrgn/"
    "c69095c6052c12edb76acded6ffe3bbf53000054/tests/data/relion5.star"
)
RELION5_SHA256 = "7629fb9015d614a6cdb17d0640e881263889a38a61c60ef4d8ced63e7bdd5fcb"
DOWNLOADS = Path(__file__).parent / ".downloads"


@pytest.fixture(scope="session")
def relion5() -> Path:
    target = DOWNLOADS / "relion5.star"
    if not target.exists():
        try:
            with urllib.request.urlopen(RELION5_URL, timeout=30) as response:
                data = response.read()
        except OSError as error:
            pytest.skip(f"cannot download the RELION 5 example: {error}")
        DOWNLOADS.mkdir(exist_ok=True)
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != RELION5_SHA256:
        target.unlink()
        pytest.fail("the downloaded RELION 5 example does not match its checksum")
    return target


def blocks(path: Path) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = starfile.read(path, always_dict=True)
    return result


def image_names(names: Any) -> list[tuple[int, str]]:
    return [(int(i), p) for i, p in (str(n).split("@", 1) for n in names)]


def assert_same_star(a: Path, b: Path) -> None:
    """Same blocks, columns and values; image names compared as (index, stack)."""
    first, second = blocks(a), blocks(b)
    assert set(first) == set(second)
    for name in first:
        x, y = first[name], second[name]
        assert set(x.columns) == set(y.columns), name
        for column in x.columns:
            if column == "rlnImageName":
                assert image_names(x[column]) == image_names(y[column])
            else:
                assert x[column].dtype == y[column].dtype, column
                np.testing.assert_array_equal(
                    x[column].to_numpy(), y[column].to_numpy(), err_msg=column
                )


# ---------------------------------------------------------------------------
# The RELION 5 example
# ---------------------------------------------------------------------------


def test_read_relion5(relion5: Path) -> None:
    particles = relion.read(relion5)
    star = blocks(relion5)["particles"]

    assert particles.n == 17
    assert particles.shape is StackShape.BOTH
    assert set(particles.groups) == {
        "image",
        "source",
        "position",
        "shift",
        "pose",
        "ctf",
        "optics",
        "split",
        "class",
        "pick",
        "ext.relion",
        "ext.relion_optics",
    }
    # Conventions converted at the boundary.
    np.testing.assert_array_equal(particles.shift["x"], -star["rlnOriginXAngst"])
    np.testing.assert_array_equal(particles.shift["y"], -star["rlnOriginYAngst"])
    np.testing.assert_array_equal(
        particles.split["half_set"], star["rlnRandomSubset"] - 1
    )
    np.testing.assert_array_equal(particles.class_["label"], star["rlnClassNumber"] - 1)
    index_path = image_names(star["rlnImageName"])
    np.testing.assert_array_equal(
        particles.image["index"], [i - 1 for i, _ in index_path]
    )
    assert particles.image["path"].tolist() == [p for _, p in index_path]
    # Copied unchanged.
    np.testing.assert_array_equal(particles.pose["psi"], star["rlnAnglePsi"])
    np.testing.assert_array_equal(particles.ctf["defocus_u"], star["rlnDefocusU"])
    np.testing.assert_array_equal(particles.position["x"], star["rlnCoordinateX"])
    np.testing.assert_array_equal(
        particles.pick["score"], star["rlnAutopickFigureOfMerit"]
    )
    # Unmapped columns keep their RELION names.
    assert "rlnLogLikeliContribution" in particles.group("ext.relion")
    assert "rlnEvenZernike" in particles.group("ext.relion_optics")


def test_relion5_micrographs_and_optics(relion5: Path) -> None:
    particles = relion.read(relion5)
    refs = MicrographRef.from_table(particles.table("micrographs"))
    assert [r.name for r in refs] == [
        "FoilHole_353510_Data_342200_1_20250401_174947_EER",
        "FoilHole_353511_Data_342200_6_20250401_175002_EER",
    ]
    assert refs[0].path is not None
    assert refs[0].path.startswith("MotionCorr/job003/Movies/")
    assert not refs[0].is_complete  # RELION does not record the shape
    np.testing.assert_array_equal(np.bincount(particles.source["micrograph"]), [11, 6])

    optics = particles.table("optics")
    assert optics["pixel_size"].tolist() == [0.89]
    assert optics["image_size"].tolist() == [448]
    assert particles.optics["group"].tolist() == [0] * 17


def test_relion5_assumed_image_state(relion5: Path) -> None:
    particles = relion.read(relion5)
    assert particles.image.convention == ImageConvention(
        contrast=v.Contrast.DARK_PARTICLES,
        normalization=v.Normalization.BACKGROUND_MEAN0_STD1,
        normalization_diameter=0.75 * 448,
        ctf_applied=v.CtfApplied.NONE,  # rlnCtfDataAreCtfPremultiplied = 0
        whitened=v.Tristate.FALSE,
        dose_weighted=v.Tristate.UNKNOWN,
    )
    (operation,) = particles.provenance.history
    assert operation.parameters["image_state_assumed"] is True
    (source,) = particles.provenance.sources
    assert source.checksum == f"sha256:{RELION5_SHA256}"


def test_relion5_stated_image_state(relion5: Path) -> None:
    stated = ImageConvention(
        contrast=v.Contrast.BRIGHT_PARTICLES,
        normalization=v.Normalization.NONE,
        ctf_applied=v.CtfApplied.NONE,
        whitened=v.Tristate.TRUE,
        dose_weighted=v.Tristate.TRUE,
    )
    particles = relion.read(relion5, image=stated)
    assert particles.image.convention == stated
    assert particles.provenance.history[0].parameters["image_state_assumed"] is False


def test_relion5_known_micrographs(relion5: Path) -> None:
    name = "FoilHole_353510_Data_342200_1_20250401_174947_EER"
    known = MicrographRef(name=name, height=4096, width=4096, pixel_size=0.89)
    refs = MicrographRef.from_table(
        relion.read(relion5, micrographs=[known]).table("micrographs")
    )
    assert refs[0].is_complete
    assert refs[0].shape == (4096, 4096)
    assert refs[0].path is not None
    assert not refs[1].is_complete


def test_relion5_is_a_valid_emdata_file(relion5: Path, tmp_path: Path) -> None:
    relion.read(relion5).write(tmp_path / "particles.h5")
    report = validate(tmp_path / "particles.h5")
    assert report.ok
    assert report.issues == ()


def test_relion5_star_round_trip(relion5: Path, tmp_path: Path) -> None:
    relion.write(relion.read(relion5), tmp_path / "out.star")
    assert_same_star(relion5, tmp_path / "out.star")


def test_relion5_round_trip_through_hdf5(relion5: Path, tmp_path: Path) -> None:
    relion.read(relion5).write(tmp_path / "particles.h5")
    with EMFile.open(tmp_path / "particles.h5") as f:
        relion.write(f.particles(), tmp_path / "out.star")
    assert_same_star(relion5, tmp_path / "out.star")


def test_relion5_subset(relion5: Path, tmp_path: Path) -> None:
    particles = relion.read(relion5)
    half = particles.select(particles.split["half_set"] == 0)
    relion.write(half, tmp_path / "half1.star")
    star = blocks(tmp_path / "half1.star")["particles"]
    assert len(star) == half.n
    assert set(star["rlnRandomSubset"]) == {1}


# ---------------------------------------------------------------------------
# Synthetic files: conventions and errors
# ---------------------------------------------------------------------------


def write_star(path: Path, particles: dict[str, Any], **optics: Any) -> Path:
    optics_block = {
        "rlnOpticsGroup": [1],
        "rlnVoltage": [300.0],
        "rlnSphericalAberration": [2.7],
        "rlnAmplitudeContrast": [0.1],
        "rlnImagePixelSize": [1.0],
        "rlnImageSize": [64],
        **optics,
    }
    starfile.write(
        {"optics": pd.DataFrame(optics_block), "particles": pd.DataFrame(particles)},
        path,
    )
    return path


def test_minimal_file(tmp_path: Path) -> None:
    path = write_star(
        tmp_path / "p.star",
        {"rlnImageName": ["000003@a.mrcs"], "rlnOpticsGroup": [1]},
    )
    particles = relion.read(path)
    assert set(particles.groups) == {"image", "optics"}
    assert particles.image["index"].tolist() == [2]
    assert particles.shape is StackShape.IMAGES


def test_partial_groups_go_to_the_extension(tmp_path: Path) -> None:
    # 2D classification output has rlnAnglePsi but not a full pose.
    path = write_star(
        tmp_path / "p.star",
        {"rlnImageName": ["1@a.mrcs"], "rlnOpticsGroup": [1], "rlnAnglePsi": [30.0]},
    )
    particles = relion.read(path)
    assert not particles.has("pose")
    assert particles.group("ext.relion")["rlnAnglePsi"].tolist() == [30.0]


def test_not_a_relion5_particle_file(tmp_path: Path) -> None:
    path = tmp_path / "p.star"
    starfile.write(pd.DataFrame({"rlnCoordinateX": [1.0]}), path)
    with pytest.raises(SchemaError, match="data_optics and data_particles"):
        relion.read(path)


def test_unknown_optics_group(tmp_path: Path) -> None:
    path = write_star(
        tmp_path / "p.star", {"rlnImageName": ["1@a.mrcs"], "rlnOpticsGroup": [2]}
    )
    with pytest.raises(SchemaError, match="rlnOpticsGroup 2 is not in data_optics"):
        relion.read(path)


def test_micrograph_stems_must_be_unique(tmp_path: Path) -> None:
    path = write_star(
        tmp_path / "p.star",
        {
            "rlnImageName": ["1@a.mrcs", "2@a.mrcs"],
            "rlnOpticsGroup": [1, 1],
            "rlnMicrographName": ["job1/mic.mrc", "job2/mic.mrc"],
            "rlnCoordinateX": [1.0, 2.0],
            "rlnCoordinateY": [1.0, 2.0],
        },
    )
    with pytest.raises(SchemaError, match="share a file stem"):
        relion.read(path)


def test_mixed_optics_need_a_stated_image_state(tmp_path: Path) -> None:
    path = tmp_path / "p.star"
    write_star(
        path,
        {"rlnImageName": ["1@a.mrcs", "1@b.mrcs"], "rlnOpticsGroup": [1, 2]},
        rlnOpticsGroup=[1, 2],
        rlnVoltage=[300.0, 300.0],
        rlnSphericalAberration=[2.7, 2.7],
        rlnAmplitudeContrast=[0.1, 0.1],
        rlnImagePixelSize=[1.0, 2.0],
        rlnImageSize=[64, 32],
    )
    with pytest.raises(SchemaError, match="pass image="):
        relion.read(path)


def test_embedded_images_cannot_be_written(tmp_path: Path) -> None:
    path = write_star(
        tmp_path / "p.star", {"rlnImageName": ["1@a.mrcs"], "rlnOpticsGroup": [1]}
    )
    particles = relion.read(path)
    embedded = ParticleSet.create(
        [
            ColumnGroup.create("image", {}, particles.image.convention),
            particles.optics,
        ],
        arrays={"image": np.zeros((1, 4, 4), np.float32)},
        tables=particles.tables.values(),
    )
    with pytest.raises(SchemaError, match="stacks on disk"):
        relion.write(embedded, tmp_path / "out.star")
