from __future__ import annotations

from pathlib import Path

import h5py
import mrcfile
import numpy as np
import pandas as pd
import pytest

from conftest import Download
from emdata import MicrographRef, OpticsGroup
from emdata import metadata as v
from emdata.converters import leopard_em
from emdata.errors import MissingGroupError, SchemaError
from emdata.validate import validate

# Leopard-EM's constrained-search tutorial (Zenodo 10.5281/zenodo.16423583,
# CC-BY-4.0): one xenon_131 micrograph searched with a 512 px 60S template.
ZENODO = "https://zenodo.org/records/16423583/files/"
TABLES = {
    "results_match_template_60S.csv": (
        "97a9ea8f2b7faa07152d8c915ac1e14c28ac779eafb930233b9f03c4fd1b49b9"
    ),
    "results_refine_template_60S.csv": (
        "97484f69c141ca10d6b7de9748e3b86888f6fb00cdc69f9cd3be08a6792be273"
    ),
    "constrained_search_results_step1.csv": (
        "47a6692e25ba3c9c0eff9dad1cb709d96bad1dd521d23d56049ee6b5128db974"
    ),
}
TEMPLATE = (512, 512)
# Regenerated from position and pixel size; may differ from the file by an ulp.
DERIVED = {
    f"{prefix}pos_{axis}_img_angstrom" for prefix in ("", "refined_") for axis in "xy"
}


@pytest.fixture(scope="session")
def tables(download: Download) -> dict[str, Path]:
    return {
        name: download(f"{ZENODO}{name}?download=1", name, sha256)
        for name, sha256 in TABLES.items()
    }


def original(path: Path) -> pd.DataFrame:
    # These files carry a row-index column; round_trip parses floats exactly.
    return pd.read_csv(path, index_col=0, float_precision="round_trip")


def assert_same_table(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert set(a.columns) == set(b.columns)
    for column in a.columns:
        x, y = a[column].to_numpy(), b[column].to_numpy()
        assert x.dtype == y.dtype, column
        if column in DERIVED:
            np.testing.assert_allclose(x, y, rtol=1e-15, atol=0, err_msg=column)
        else:
            np.testing.assert_array_equal(x, y, err_msg=column)


# ---------------------------------------------------------------------------
# Particle stacks: real files
# ---------------------------------------------------------------------------


def test_read_match_template_table(tables: dict[str, Path], tmp_path: Path) -> None:
    path = tables["results_match_template_60S.csv"]
    particles = leopard_em.read(path, template_shape=TEMPLATE)
    df = original(path)

    assert particles.n == 417
    assert set(particles.groups) == {
        "source",
        "position",
        "pose",
        "ctf",
        "optics",  # refined_pixel_size, per particle
        "template_match",
        "ext.leopard_em",
    }
    # Template corner -> particle center; Leopard-EM's own pos_*_img agrees.
    np.testing.assert_array_equal(particles.position["x"], df["pos_x"] + 256)
    np.testing.assert_array_equal(particles.position["y"], df["pos_y_img"])
    # The micrograph's CTF is its optics group's reference; particles hold offsets.
    np.testing.assert_array_equal(
        particles.ctf["defocus_offset"], df["relative_defocus"]
    )
    np.testing.assert_array_equal(
        particles.absolute_ctf()["defocus_u"], df["defocus_u"] + df["relative_defocus"]
    )
    assert "defocus_u" not in particles.group("ext.leopard_em")
    # Detection statistics; correlation_variance is a standard deviation.
    tm = particles.template_match
    np.testing.assert_array_equal(tm["score"], df["mip"])
    np.testing.assert_array_equal(tm["std"], df["correlation_variance"])
    np.testing.assert_array_equal(tm["defocus_offset"], df["relative_defocus"])
    np.testing.assert_array_equal(particles.pose["psi"], df["psi"])

    (ref,) = particles.micrographs
    assert (ref.name, ref.path, ref.optics_group) == (
        "xenon_131_000_0.0_DWS",
        "mgraphs/xenon_131_000_0.0_DWS.mrc",
        "xenon_131_000_0.0_DWS",
    )
    (group,) = particles.optics_groups
    assert (group.voltage, group.pixel_size) == (300.0, 0.936)
    assert (group.defocus_u, group.defocus_v) == (
        df["defocus_u"].iloc[0],
        df["defocus_v"].iloc[0],
    )
    assert particles.check() == []
    assert particles.provenance.config["original_template_size"] == [512, 512]

    particles.write(tmp_path / "p.h5")
    assert validate(tmp_path / "p.h5").ok


def test_read_refined_table(tables: dict[str, Path]) -> None:
    path = tables["constrained_search_results_step1.csv"]
    particles = leopard_em.read(path, template_shape=TEMPLATE)
    df = original(path)

    np.testing.assert_array_equal(
        particles.shift["x"], (df["refined_pos_x"] - df["pos_x"]) * 0.936
    )
    assert np.any(particles.shift["x"] != 0)
    np.testing.assert_array_equal(particles.pose["phi"], df["refined_phi"])
    np.testing.assert_array_equal(particles.template_match["phi"], df["phi"])
    np.testing.assert_array_equal(
        particles.absolute_ctf()["defocus_v"],
        df["defocus_v"] + df["refined_relative_defocus"],
    )
    assert "original_offset_phi" in particles.group("ext.leopard_em")
    # The refined pixel size is per particle.
    np.testing.assert_array_equal(
        particles["optics/pixel_size"], df["refined_pixel_size"]
    )


@pytest.mark.parametrize("name", list(TABLES))
def test_csv_round_trip(tables: dict[str, Path], tmp_path: Path, name: str) -> None:
    particles = leopard_em.read(tables[name], template_shape=TEMPLATE)
    leopard_em.write(particles, tmp_path / "out.csv")
    assert_same_table(
        original(tables[name]),
        pd.read_csv(tmp_path / "out.csv", float_precision="round_trip"),
    )


@pytest.mark.parametrize("name", list(TABLES))
def test_hdf5_round_trip(tables: dict[str, Path], tmp_path: Path, name: str) -> None:
    particles = leopard_em.read(tables[name], template_shape=TEMPLATE)
    leopard_em.write(particles, tmp_path / "stack.h5")

    with h5py.File(tmp_path / "stack.h5") as f:
        assert f.attrs["format_version"] == 2
        assert list(f.attrs["original_template_size"]) == [512, 512]
        assert not f.attrs["image_stack_stored"]
        group = f["particles"]
        assert group.attrs["columns"][0] == "particle_id"
        assert group["particle_id"].asstr()[0] == "xenon_131_000_0.0_DWS_00000"
        assert group["mip"].attrs["encoding"] == "numeric"
        assert group["template_path"].attrs["encoding"] == "str"

    back = leopard_em.read(tmp_path / "stack.h5")  # template size from the file
    leopard_em.write(back, tmp_path / "out.csv")
    written = pd.read_csv(tmp_path / "out.csv", float_precision="round_trip").drop(
        columns="particle_id"
    )
    assert_same_table(original(tables[name]), written)


def test_template_shape_is_checked(tables: dict[str, Path]) -> None:
    path = tables["results_match_template_60S.csv"]
    with pytest.raises(SchemaError, match="pass template_shape"):
        leopard_em.read(path)
    with pytest.raises(SchemaError, match="wrong template_shape"):
        leopard_em.read(path, template_shape=(384, 384))


def test_write_needs_a_detection(tables: dict[str, Path], tmp_path: Path) -> None:
    particles = leopard_em.read(
        tables["results_match_template_60S.csv"], template_shape=TEMPLATE
    )
    del particles["template_match"]
    with pytest.raises(MissingGroupError, match="template_match"):
        leopard_em.write(particles, tmp_path / "out.csv")


# ---------------------------------------------------------------------------
# Particle stacks: synthetic files in Leopard-EM's layouts
# ---------------------------------------------------------------------------


def small_table(n: int = 3, **columns: object) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "particle_index": np.arange(n),
            "mip": rng.uniform(8, 12, n),
            "scaled_mip": rng.uniform(7, 11, n),
            "correlation_mean": np.zeros(n),
            "correlation_variance": np.ones(n),
            "total_correlations": np.full(n, 1000),
            "pos_x": np.arange(n) * 10,
            "pos_y": np.arange(n) * 5,
            "phi": rng.uniform(0, 360, n),
            "theta": rng.uniform(0, 180, n),
            "psi": rng.uniform(0, 360, n),
            "relative_defocus": np.full(n, -200.0),
            "defocus_u": np.full(n, 12000.0),
            "defocus_v": np.full(n, 11000.0),
            "astigmatism_angle": np.full(n, 30.0),
            "pixel_size": np.full(n, 1.0),
            "voltage": np.full(n, 300.0),
            "spherical_aberration": np.full(n, 2.7),
            "amplitude_contrast_ratio": np.full(n, 0.07),
            "phase_shift": np.zeros(n),
            "ctf_B_factor": np.zeros(n),
            "micrograph_path": ["mics/a.mrc"] * n,
            **columns,
        }
    )


def stack_hdf5(path: Path, df: pd.DataFrame, box: int, template: int) -> None:
    """A ParticleStackHDF5 file as Leopard-EM v1.3.1 writes it, with images."""
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = 2
        f.attrs["leopard_em_version"] = "1.3.1"
        f.attrs["extracted_box_size"] = [box, box]
        f.attrs["original_template_size"] = [template, template]
        f.attrs["local_whitening_applied"] = True
        group = f.create_group("particles")
        group.attrs["columns"] = list(df.columns)
        for column in df.columns:
            if df[column].dtype.kind in "biuf":
                group.create_dataset(column, data=df[column].to_numpy())
            else:
                group.create_dataset(
                    column, data=df[column].astype(str), dtype=h5py.string_dtype()
                )
        stack = np.random.default_rng(1).normal(size=(len(df), box, box))
        f.create_dataset("image_stack", data=stack.astype(np.float32))
        f.attrs["image_stack_stored"] = True


def test_hdf5_stack_with_images(tmp_path: Path) -> None:
    stack_hdf5(tmp_path / "stack.h5", small_table(), box=12, template=8)
    particles = leopard_em.read(tmp_path / "stack.h5")
    assert particles.arrays["image"].shape == (3, 12, 12)
    assert set(particles["image/size"]) == {12}
    assert particles.check() == []
    state = particles.image.meta
    assert isinstance(state, v.ImageState)
    assert state.whitened is v.Tristate.TRUE
    np.testing.assert_array_equal(particles.position["x"], [4.0, 14.0, 24.0])
    assert particles.provenance.producer_version == "1.3.1"

    leopard_em.write(particles, tmp_path / "out.h5")
    with h5py.File(tmp_path / "out.h5") as f:
        assert f.attrs["image_stack_stored"]
        assert f.attrs["local_whitening_applied"]
        assert list(f.attrs["extracted_box_size"]) == [12, 12]
        np.testing.assert_array_equal(
            f["image_stack"][()], particles.arrays["image"].to_numpy()
        )


def test_box_center_must_match(tmp_path: Path) -> None:
    stack_hdf5(tmp_path / "stack.h5", small_table(), box=8, template=5)
    with pytest.raises(SchemaError, match="off the box center"):
        leopard_em.read(tmp_path / "stack.h5")


def test_template_shape_from_the_template_file(tmp_path: Path) -> None:
    with mrcfile.new(tmp_path / "template.mrc") as mrc:
        mrc.set_data(np.zeros((6, 6, 6), np.float32))
    df = small_table(template_path=str(tmp_path / "template.mrc"))
    df.to_csv(tmp_path / "p.csv", index=False)
    particles = leopard_em.read(tmp_path / "p.csv")
    np.testing.assert_array_equal(particles.position["y"], [3.0, 8.0, 13.0])


# ---------------------------------------------------------------------------
# Match-template results
# ---------------------------------------------------------------------------

MIC = MicrographRef(name="mic", optics_group="og", height=64, width=80)
OPTICS = OpticsGroup(name="og", voltage=300.0, pixel_size=1.0)
VALID = (64 - 8 + 1, 80 - 8 + 1)
TENSORS = (
    "mip",
    "scaled_mip",
    "correlation_average",
    "correlation_variance",
    "orientation_phi",
    "orientation_theta",
    "orientation_psi",
    "relative_defocus",
)


def result_tensors(shape: tuple[int, int] = VALID) -> dict[str, np.ndarray]:
    tensors = {name: np.zeros(shape, np.float32) for name in TENSORS}
    tensors["scaled_mip"][20, 30] = 9.0  # one detection, template corner (20, 30)
    tensors["orientation_psi"][20, 30] = 45.0
    return tensors


def result_hdf5(path: Path, shape: tuple[int, int] = VALID) -> None:
    """A MatchTemplateResultHDF5 file as Leopard-EM v1.3.1 writes it."""
    with h5py.File(path, "w") as f:
        f.attrs["leopard_em_version"] = "1.3.1"
        f.attrs["total_projections"] = 1000
        f.attrs["total_orientations"] = 100
        f.attrs["total_defocus"] = 10
        group = f.create_group("tensors")
        for name, data in result_tensors(shape).items():
            group.create_dataset(name, data=data, compression="gzip")


def test_read_match_template_hdf5(tmp_path: Path) -> None:
    result_hdf5(tmp_path / "result.h5")
    maps = leopard_em.read_match_template(tmp_path / "result.h5", MIC, OPTICS, (8, 8))
    fieldset = maps.fieldsets["template_match"]
    assert fieldset.grid.shape == VALID
    assert fieldset.grid.translation == (4.0, 4.0)
    assert set(fieldset.fields) == {
        "score",
        "z_score",
        "mean",
        "std",
        "phi",
        "theta",
        "psi",
        "defocus_offset",
    }
    assert maps.scalars["total_projections"] == 1000
    assert maps.provenance.producer_version == "1.3.1"

    picks = maps.pick("template_match", "z_score", threshold=7.0, min_distance=10)
    assert (picks.position["y"][0], picks.position["x"][0]) == (24.0, 34.0)

    maps.write(tmp_path / "maps.h5")
    assert validate(tmp_path / "maps.h5").ok


def test_read_match_template_mrc(tmp_path: Path) -> None:
    paths = {}
    for name, data in result_tensors().items():
        paths[name] = tmp_path / f"output_{name}.mrc"
        with mrcfile.new(paths[name]) as mrc:
            mrc.set_data(data)
    maps = leopard_em.read_match_template(paths, MIC, OPTICS, (8, 8))
    psi = maps.fieldsets["template_match"].fields["psi"].values
    assert psi[20, 30] == 45.0
    assert len(maps.provenance.sources) == 8


def test_uncropped_results_are_cropped(tmp_path: Path) -> None:
    result_hdf5(tmp_path / "result.h5", shape=MIC.shape)
    maps = leopard_em.read_match_template(tmp_path / "result.h5", MIC, OPTICS, (8, 8))
    assert maps.fieldsets["template_match"].fields["score"].shape == VALID
