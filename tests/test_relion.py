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

DOWNLOADS = Path(__file__).parent / ".downloads"

# A RELION 5.0 Refine3D-style particle file from cryoDRGN's test data (GPL-3.0),
# downloaded at test time and not committed. Pinned to a commit and checksum.
RELION5_URL = (
    "https://raw.githubusercontent.com/ml-struct-bio/cryodrgn/"
    "c69095c6052c12edb76acded6ffe3bbf53000054/tests/data/relion5.star"
)
RELION5_SHA256 = "7629fb9015d614a6cdb17d0640e881263889a38a61c60ef4d8ced63e7bdd5fcb"

# RELION's own test files (3dem/em-testdata) from the beta-galactosidase tutorial
# (EMPIAR-10204): the autopick index, one micrograph's picks, and its micrograph
# STAR files. Their layout is unchanged in RELION 5.
EM_TESTDATA = (
    "https://raw.githubusercontent.com/3dem/em-testdata/"
    "50c7f5ea70463b36bcf1029b60e0eb9a29ee8dc6/metadata/"
)
EM_TESTDATA_SHA256 = {
    "autopick.star": "75d41a294fb95fb8c5a983fc83435b22a87ba277b6a1517c479733f0589d16ce",
    "20170629_00049_frameImage_autopick.star": (
        "af2769a4b733329aefec1027a20d409b88593f39f90b0b61d029c7f05f4f20c5"
    ),
    "micrographs_ctf.star": (
        "f606e083aa33390a1eae3ecd69ea0c830df654b654850da104139dc156115c47"
    ),
    "corrected_micrographs.star": (
        "03f90735f07e8343f217b71efdaf8c3234c10523b0f23e5546732c525b74ef7e"
    ),
}
MICROGRAPH = "MotionCorr/job002/Movies/20170629_00049_frameImage.mrc"


def download(url: str, name: str, sha256: str) -> Path:
    """Download once into tests/.downloads; skip the test when offline."""
    target = DOWNLOADS / name
    if not target.exists():
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        except OSError as error:
            pytest.skip(f"cannot download {url}: {error}")
        DOWNLOADS.mkdir(exist_ok=True)
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
        target.unlink()
        pytest.fail(f"{url} does not match its checksum")
    return target


@pytest.fixture(scope="session")
def relion5() -> Path:
    return download(RELION5_URL, "relion5.star", RELION5_SHA256)


@pytest.fixture(scope="session")
def em_testdata() -> dict[str, Path]:
    return {
        name: download(EM_TESTDATA + name, name, sha256)
        for name, sha256 in EM_TESTDATA_SHA256.items()
    }


@pytest.fixture
def project(em_testdata: dict[str, Path], tmp_path: Path) -> Path:
    """A RELION project holding the one micrograph whose picks are available."""
    movies = tmp_path / "AutoPick/job004/Movies"
    movies.mkdir(parents=True)
    picks = "20170629_00049_frameImage_autopick.star"
    (movies / picks).write_bytes(em_testdata[picks].read_bytes())
    index = blocks(em_testdata["autopick.star"])["coordinate_files"]
    starfile.write(
        {"coordinate_files": index[index["rlnMicrographName"] == MICROGRAPH]},
        tmp_path / "AutoPick/job004/autopick.star",
    )
    for name in ("micrographs_ctf.star", "corrected_micrographs.star"):
        (tmp_path / name).write_bytes(em_testdata[name].read_bytes())
    return tmp_path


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
    with pytest.raises(SchemaError, match="has no data_optics, data_particles block"):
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


# ---------------------------------------------------------------------------
# Picks and micrographs (RELION's own test files)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["micrographs_ctf.star", "corrected_micrographs.star"])
def test_read_micrographs(project: Path, name: str) -> None:
    refs = relion.read_micrographs(project / name)
    assert len(refs) == 24
    assert refs[0] == MicrographRef(
        name="20170629_00021_frameImage",
        path="MotionCorr/job002/Movies/20170629_00021_frameImage.mrc",
        pixel_size=0.885,
    )


def test_read_coordinates(project: Path) -> None:
    picks = relion.read_coordinates(
        project / "AutoPick/job004/autopick.star", project_dir=project
    )
    original = blocks(
        project / "AutoPick/job004/Movies/20170629_00049_frameImage_autopick.star"
    )[""]
    assert picks.n == len(original) == 195
    assert picks.shape is StackShape.COORDINATES
    assert set(picks.groups) == {"source", "position", "pick", "ext.relion"}
    np.testing.assert_array_equal(picks.position["x"], original["rlnCoordinateX"])
    np.testing.assert_array_equal(
        picks.pick["score"], original["rlnAutopickFigureOfMerit"]
    )
    # LoG picking writes rlnClassNumber = 0: no class, kept as is.
    assert set(picks.group("ext.relion")["rlnClassNumber"]) == {0}
    (ref,) = MicrographRef.from_table(picks.table("micrographs"))
    assert (ref.name, ref.path, ref.pixel_size) == (
        "20170629_00049_frameImage",
        MICROGRAPH,
        None,
    )


def test_read_coordinates_with_ctf(project: Path, tmp_path: Path) -> None:
    picks = relion.read_coordinates(
        project / "AutoPick/job004/autopick.star",
        ctf=project / "micrographs_ctf.star",
        project_dir=project,
    )
    micrographs = blocks(project / "micrographs_ctf.star")["micrographs"]
    row = micrographs[micrographs["rlnMicrographName"] == MICROGRAPH].iloc[0]
    assert set(picks.ctf["defocus_u"]) == {row["rlnDefocusU"]}
    assert set(picks.ctf["astigmatism_angle"]) == {row["rlnDefocusAngle"]}

    optics = picks.table("optics")
    assert optics["pixel_size"].tolist() == [0.885]
    assert optics["voltage"].tolist() == [200.0]
    assert np.ma.is_masked(optics["image_size"])
    (ref,) = MicrographRef.from_table(picks.table("micrographs"))
    assert ref.pixel_size == 0.885
    assert "rlnMtfFileName" in picks.group("ext.relion_optics")

    roles = {s.role for s in picks.provenance.sources}
    assert roles == {"relion_coordinates", "relion_micrographs_ctf"}
    picks.write(tmp_path / "picks.h5")
    assert validate(tmp_path / "picks.h5").ok


def test_write_coordinates_round_trip(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picks = relion.read_coordinates(
        project / "AutoPick/job004/autopick.star",
        ctf=project / "micrographs_ctf.star",
        project_dir=project,
    )
    monkeypatch.chdir(project)  # RELION paths are relative to the project
    index = relion.write_coordinates(picks, "Import/job100")
    assert index == Path("Import/job100/coordinates.star")

    entries = blocks(project / index)["coordinate_files"]
    assert entries.to_dict("records") == [
        {
            "rlnMicrographName": MICROGRAPH,
            "rlnMicrographCoordinates": "Import/job100/20170629_00049_frameImage.star",
        }
    ]
    original = blocks(
        project / "AutoPick/job004/Movies/20170629_00049_frameImage_autopick.star"
    )[""]
    written = blocks(project / "Import/job100/20170629_00049_frameImage.star")[""]
    assert list(written.columns) == list(original.columns)
    for column in original.columns:
        assert written[column].dtype == original[column].dtype
        np.testing.assert_array_equal(written[column], original[column])

    again = relion.read_coordinates(project / index, project_dir=project)
    np.testing.assert_array_equal(again.position["y"], picks.position["y"])


def test_picks_with_ctf_as_a_particle_file(project: Path, tmp_path: Path) -> None:
    picks = relion.read_coordinates(
        project / "AutoPick/job004/autopick.star",
        ctf=project / "micrographs_ctf.star",
        project_dir=project,
    )
    relion.write(picks, tmp_path / "picks.star")
    back = relion.read(tmp_path / "picks.star")
    np.testing.assert_array_equal(back.position["x"], picks.position["x"])
    np.testing.assert_array_equal(back.ctf["defocus_v"], picks.ctf["defocus_v"])


def test_micrograph_missing_from_ctf(project: Path) -> None:
    ctf = blocks(project / "micrographs_ctf.star")
    ctf["micrographs"] = ctf["micrographs"].iloc[:3]
    starfile.write(ctf, project / "few_ctf.star")
    with pytest.raises(SchemaError, match="20170629_00049_frameImage"):
        relion.read_coordinates(
            project / "AutoPick/job004/autopick.star",
            ctf=project / "few_ctf.star",
            project_dir=project,
        )


def test_unset_scores_are_not_mapped(tmp_path: Path) -> None:
    starfile.write(
        pd.DataFrame(
            {
                "rlnCoordinateX": [10.0, 20.0],
                "rlnCoordinateY": [5.0, 6.0],
                "rlnAutopickFigureOfMerit": [-999.0, -999.0],  # manual picks
            }
        ),
        tmp_path / "mic_manualpick.star",
    )
    starfile.write(
        {
            "coordinate_files": pd.DataFrame(
                {
                    "rlnMicrographName": ["Movies/mic.mrc"],
                    "rlnMicrographCoordinates": ["mic_manualpick.star"],
                }
            )
        },
        tmp_path / "manualpick.star",
    )
    picks = relion.read_coordinates(tmp_path / "manualpick.star", project_dir=tmp_path)
    assert not picks.has("pick")
    assert picks.group("ext.relion")["rlnAutopickFigureOfMerit"].tolist() == [
        -999.0,
        -999.0,
    ]
