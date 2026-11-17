from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

import emdata
from emdata import (
    Categorical,
    ColumnGroup,
    EMFile,
    MicrographRef,
    OpticsGroup,
    ParticleSet,
    StackShape,
)
from emdata import metadata as v
from emdata.errors import MissingGroupError, SchemaError, SpecVersionError
from emdata.io import write_attrs
from emdata.provenance import Provenance
from emdata.rotations import pose_rotation

RNG = np.random.default_rng(7)
IMAGE = v.ImageState(
    contrast=v.Contrast.DARK_PARTICLES,
    normalization=v.Normalization.NONE,
    ctf_applied=v.CtfApplied.NONE,
    whitened=v.Tristate.UNKNOWN,
    dose_weighted=v.Tristate.TRUE,
)
BLOB = v.PickScore(score_kind=v.ScoreKind.NCC, higher_is_better=True)
OPTICS = OpticsGroup(
    name="og1",
    voltage=300.0,
    spherical_aberration=2.7,
    amplitude_contrast=0.07,
    pixel_size=1.06,
)


def mic(name: str, height: int = 4096) -> MicrographRef:
    return MicrographRef(
        name=name, optics_group="og1", height=height, width=4096, path=f"{name}.mrc"
    )


def messages(particles: ParticleSet) -> list[str]:
    return [str(p) for p in particles.check()]


@pytest.fixture
def two_dtm() -> ParticleSet:
    particles = ParticleSet(
        ids=[100, 101, 102, 103, 104],
        micrographs=[mic("mic_7"), mic("mic_8")],
        optics_groups=[OPTICS],
        provenance=Provenance(producer="leopard_em"),
    )
    particles["source/micrograph"] = ["mic_7", "mic_8", "mic_7", "mic_8", "mic_8"]
    particles["position"] = {"x": [10.0, 20, 30, 40, 50], "y": [1.0, 2, 3, 4, 5]}
    particles["pose"] = {
        "phi": [0.0, 10, 20, 30, 40],
        "theta": [90.0] * 5,
        "psi": [0.0] * 5,
    }
    particles["ctf"] = {
        "defocus_u": [1e4] * 5,
        "defocus_v": [9e3] * 5,
        "astigmatism_angle": [45.0] * 5,
    }
    particles["ext.leopard_em"] = {
        "zeta": [5, 4, 3, 2, 1],
        "alpha": ["a", "b", "c", "d", "e"],
    }
    return particles


@pytest.fixture
def spa() -> ParticleSet:
    particles = ParticleSet(
        6,
        micrographs=[MicrographRef(name="stack", optics_group="og1")],
        optics_groups=[OPTICS],
    )
    particles["source/micrograph"] = ["stack"] * 6
    particles.set_group("image", {"pixel_size": [1.06] * 6, "size": [8] * 6}, IMAGE)
    particles["arrays/image"] = RNG.normal(size=(6, 8, 8)).astype(np.float32)
    particles["ctf"] = {
        "defocus_u": [1e4] * 6,
        "defocus_v": [1e4] * 6,
        "astigmatism_angle": [0.0] * 6,
    }
    particles["shift"] = {"x": np.linspace(-1, 1, 6), "y": np.zeros(6)}
    particles["split/half_set"] = [0, 1, 0, 1, 0, 1]
    return particles


# ---------------------------------------------------------------------------
# Building and changing sets
# ---------------------------------------------------------------------------


def test_assignment_fills_schema_metadata(two_dtm: ParticleSet) -> None:
    position = two_dtm.position
    assert position.meta is None
    assert position.columns["x"].units == "pixel"
    assert two_dtm["position/x"].dtype == np.float64
    assert two_dtm.ids.dtype == np.uint64
    source = two_dtm.source.columns["micrograph"].values
    assert isinstance(source, Categorical)  # names are stored compactly
    assert two_dtm.check() == []


def test_default_ids_and_shape(spa: ParticleSet, two_dtm: ParticleSet) -> None:
    assert list(spa.ids) == list(range(6))
    assert spa.shape is StackShape.BOTH or spa.shape is StackShape.IMAGES
    assert two_dtm.shape is StackShape.COORDINATES
    with pytest.raises(SchemaError, match="pass n or ids"):
        ParticleSet()


def test_require_names_missing_groups(spa: ParticleSet) -> None:
    spa.require("image", "ctf")
    with pytest.raises(MissingGroupError, match=r"lacks groups \['pose', 'class'\]"):
        spa.require("pose", "ctf", "class")
    with pytest.raises(MissingGroupError):
        _ = spa.pose
    assert not spa.has("pose")


def test_values_are_read_only_and_copied_in(two_dtm: ParticleSet) -> None:
    with pytest.raises(ValueError, match="read-only"):
        two_dtm["position/x"][0] = 1.0
    phi = np.array([1.0, 2, 3, 4, 5])
    two_dtm["pose/phi"] = phi
    phi[0] = 99.0
    assert two_dtm["pose/phi"][0] == 1.0


def test_set_replace_and_delete(two_dtm: ParticleSet) -> None:
    two_dtm["pose/phi"] = np.zeros(5)
    assert two_dtm["pose/theta"].tolist() == [90.0] * 5  # rest of the group kept
    two_dtm["class/label"] = [0, 1, 0, 1, 0]
    assert "class/label" in two_dtm
    del two_dtm["class/label"]
    assert "class" in two_dtm
    assert "class/label" not in two_dtm
    del two_dtm["ext.leopard_em"]
    assert not two_dtm.has("ext.leopard_em")
    two_dtm["pose"] = two_dtm.pose  # a ColumnGroup can be set back
    with pytest.raises(SchemaError, match="cannot be set as"):
        two_dtm["shift"] = two_dtm.pose


def test_metadata_is_set_and_kept(two_dtm: ParticleSet) -> None:
    two_dtm.set_group("pick", {"score": [0.1] * 5}, BLOB)
    two_dtm["pick"] = {"score": [0.2] * 5}
    assert two_dtm.meta["pick"] == BLOB  # kept when the columns are replaced
    with pytest.raises(SchemaError, match="needs a PickScore"):
        two_dtm.meta["pick"] = IMAGE
    with pytest.raises(SchemaError, match="has no metadata"):
        two_dtm.meta["pose"] = BLOB


def test_integers_are_widened_floats_are_not_truncated(two_dtm: ParticleSet) -> None:
    two_dtm["split/half_set"] = np.array([0, 1, 0, 1, 0])
    assert two_dtm["split/half_set"].dtype == np.int8
    with pytest.raises(SchemaError, match="must be int64"):
        two_dtm["class/label"] = [0.5] * 5
    with pytest.raises(SchemaError, match="outside the int8 range"):
        two_dtm["split/half_set"] = [0, 300, 0, 0, 0]


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("position/w", [0.0] * 5, "has no column 'w'"),
        ("position/x", [1.0, 2.0], "has 2 rows, expected 5"),
        ("rln/x", [1.0] * 5, "not a standard group"),
        ("class/label", np.ma.MaskedArray([1] * 5, mask=[True] * 5), "not nullable"),
        ("position/x", [[1.0]] * 5, "1D"),
        ("position", {"x": [1.0] * 5, "y": [1.0] * 4}, "differ in length"),
        ("id", [0] * 5, "cannot set"),
        ("arrays/image", np.zeros((4, 2, 2)), "has 4 rows"),
    ],
)
def test_values_are_checked_as_they_enter(
    two_dtm: ParticleSet, key: str, value: object, message: str
) -> None:
    with pytest.raises(SchemaError, match=message):
        two_dtm[key] = value


def test_string_columns_accept_categoricals(spa: ParticleSet) -> None:
    paths = Categorical.from_values(["a.mrcs", "a.mrcs", "b.mrcs"] * 2)
    spa["image/path"] = paths
    spa["image/index"] = [0, 1, 0] * 2
    assert spa.image.columns["path"].values == paths
    assert spa["image/path"].tolist() == ["a.mrcs", "a.mrcs", "b.mrcs"] * 2


# ---------------------------------------------------------------------------
# Rules about the whole set
# ---------------------------------------------------------------------------


def test_incomplete_groups_are_reported(two_dtm: ParticleSet) -> None:
    del two_dtm["position/y"]
    two_dtm["pick/score"] = [1.0] * 5
    assert messages(two_dtm) == [
        "/particles/position: missing required columns ['y']",
        "/particles/pick: needs its PickScore",
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda p: p.micrographs.remove("mic_8"),
            "/particles/source/micrograph: micrographs ['mic_8'] are not in "
            "/micrographs",
        ),
        (
            lambda p: p.optics_groups.remove("og1"),
            "/micrographs: optics group 'og1' of 'mic_7' is not defined",
        ),
        (
            lambda p: p.optics_groups.update("og1", voltage=None),
            "/particles/ctf: micrographs ['mic_7', 'mic_8'] have no optics group",
        ),
        (
            lambda p: p.micrographs.update("mic_8", path="mic_7.mrc"),
            "/micrographs: micrographs ['mic_7', 'mic_8'] share a path",
        ),
        (lambda p: p.__delitem__("source"), "/particles/position: requires group"),
    ],
)
def test_set_rules(
    two_dtm: ParticleSet, change: object, message: str, tmp_path: Path
) -> None:
    change(two_dtm)  # type: ignore[operator]
    assert any(m.startswith(message) for m in messages(two_dtm)), messages(two_dtm)
    with pytest.raises(SchemaError, match="/"):
        two_dtm.write(tmp_path / "never.h5")
    assert not (tmp_path / "never.h5").exists()


def test_duplicate_ids_are_reported() -> None:
    assert messages(ParticleSet(ids=[1, 1])) == ["/particles/id: 1 duplicate ids"]
    with pytest.raises(SchemaError, match="outside the uint64 range"):
        ParticleSet(ids=[-1, 1])


def test_image_rules(spa: ParticleSet) -> None:
    spa["image/path"] = ["a.mrcs"] * 6
    assert "/particles/image: needs both path and index, or neither" in messages(spa)
    del spa["image/path"]
    spa["image/size"] = [9] * 6
    assert "/particles/image/size: differs from the images' 8" in messages(spa)
    del spa["arrays/image"]
    assert "/particles/image: without path and index needs arrays/image" in messages(
        spa
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def test_tables_merge_records_by_name(two_dtm: ParticleSet) -> None:
    two_dtm.micrographs.add(MicrographRef(name="mic_7", checksum="abc"))
    assert two_dtm.micrographs["mic_7"].checksum == "abc"  # filled in
    assert two_dtm.micrographs["mic_7"].path == "mic_7.mrc"  # kept
    with pytest.raises(SchemaError, match="differ"):
        two_dtm.micrographs.add(mic("mic_7", height=2048))
    two_dtm.micrographs.add(mic("mic_7", height=2048), replace=True)
    assert two_dtm.micrographs["mic_7"].height == 2048
    with pytest.raises(SchemaError, match="differs"):
        two_dtm.optics_groups.add(OpticsGroup(name="og1", voltage=200.0))
    with pytest.raises(KeyError, match="has no 'og2'"):
        two_dtm.optics_groups["og2"]


def test_micrograph_pixel_sizes(two_dtm: ParticleSet) -> None:
    np.testing.assert_array_equal(two_dtm.micrograph_pixel_sizes(), [1.06] * 5)
    two_dtm.optics_groups.update("og1", pixel_size=None)
    assert np.isnan(two_dtm.micrograph_pixel_sizes()).all()


def test_optics_value_prefers_the_particle(two_dtm: ParticleSet) -> None:
    np.testing.assert_array_equal(two_dtm.optics_value("voltage"), [300.0] * 5)
    two_dtm["optics/pixel_size"] = [1.0, np.nan, 1.1, np.nan, 1.2]
    np.testing.assert_array_equal(
        two_dtm.optics_value("pixel_size"), [1.0, 1.06, 1.1, 1.06, 1.2]
    )
    np.testing.assert_array_equal(two_dtm.micrograph_pixel_sizes(), [1.06] * 5)
    with pytest.raises(KeyError, match="not an optics value"):
        two_dtm.optics_value("name")


def test_centers(two_dtm: ParticleSet) -> None:
    position = np.stack([two_dtm["position/x"], two_dtm["position/y"]], axis=1)
    np.testing.assert_array_equal(two_dtm.centers(), position)
    two_dtm["shift"] = {"x": [2.12] * 5, "y": [-1.06] * 5}
    np.testing.assert_allclose(two_dtm.centers(), position + np.array([2.0, -1.0]))
    np.testing.assert_allclose(
        two_dtm.centers("angstrom"), position * 1.06 + np.array([2.12, -1.06])
    )
    two_dtm.optics_groups.update("og1", pixel_size=None)
    assert np.isnan(two_dtm.centers()).all()
    with pytest.raises(ValueError, match="units"):
        two_dtm.centers("nm")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def test_round_trip_is_lazy_and_exact(two_dtm: ParticleSet, tmp_path: Path) -> None:
    path = tmp_path / "picks.h5"
    two_dtm.write(path)
    with EMFile.open(path) as f:
        particles = f.particles()
        assert not particles.position.columns["x"].is_loaded
        assert particles.n == 5
        assert set(particles.groups) == set(two_dtm.groups)
        for name, group in two_dtm.groups.items():
            read = particles.groups[name]
            assert read.meta == group.meta
            assert list(read.columns) == list(group.columns)  # order kept
            for column in group.columns:
                np.testing.assert_array_equal(read[column], group[column])
                assert read.columns[column].units == group.columns[column].units
        np.testing.assert_array_equal(particles.ids, two_dtm.ids)
        assert list(particles.micrographs) == list(two_dtm.micrographs)
        assert list(particles.optics_groups) == [OPTICS]
        assert particles.provenance == two_dtm.provenance
        assert set(f.h5) == {"particles", "micrographs", "optics_groups", "provenance"}


def test_unknown_values_round_trip(two_dtm: ParticleSet, tmp_path: Path) -> None:
    two_dtm.optics_groups.add(OpticsGroup(name="og2"))
    two_dtm.micrographs.update("mic_8", height=None)
    two_dtm.write(tmp_path / "a.h5")
    with EMFile.open(tmp_path / "a.h5") as f:
        particles = f.particles()
        assert particles.optics_groups["og2"] == OpticsGroup(name="og2")
        assert particles.micrographs["mic_8"].height is None


def test_read_loads_everything(spa: ParticleSet, tmp_path: Path) -> None:
    spa.write(tmp_path / "spa.h5")
    particles = emdata.read(tmp_path / "spa.h5")  # the file is closed again
    columns = [c for g in particles.groups.values() for c in g.columns.values()]
    assert all(c.is_loaded for c in [*columns, *particles.arrays.values()])
    np.testing.assert_array_equal(particles["arrays/image"], spa["arrays/image"])
    assert list(particles.groups) == list(spa.groups)  # schema order in both
    assert particles.to_dataframe().equals(spa.to_dataframe())
    assert particles.image.meta == IMAGE
    assert spa.concat(particles, renumber_ids=True).n == 12


def test_embedded_images_round_trip(spa: ParticleSet, tmp_path: Path) -> None:
    spa.write(tmp_path / "spa.h5", dataset_options={"compression": "gzip"})
    with EMFile.open(tmp_path / "spa.h5") as f:
        particles = f.particles()
        images = particles.arrays["image"]
        assert images.shape == (6, 8, 8)
        assert not images.is_loaded
        np.testing.assert_array_equal(
            images.take([5, 0]).values, spa["arrays/image"][[5, 0]]
        )
        assert particles.image.meta == IMAGE
        assert f.h5["particles/arrays/image"].compression == "gzip"


def test_select_from_file_stays_lazy(spa: ParticleSet, tmp_path: Path) -> None:
    spa.write(tmp_path / "spa.h5")
    with EMFile.open(tmp_path / "spa.h5") as f:
        particles = f.particles()
        half = particles.select(particles["split/half_set"] == 1)
        assert not half.arrays["image"].is_loaded
        assert not half.shift.columns["x"].is_loaded
        np.testing.assert_array_equal(half.ids, [1, 3, 5])
        np.testing.assert_array_equal(
            half.arrays["image"].values, spa["arrays/image"][[1, 3, 5]]
        )
        np.testing.assert_array_equal(
            half.select([2, 0])["shift/x"], spa["shift/x"][[5, 1]]
        )
        assert half.provenance.history[-1].name == "select"


@pytest.mark.parametrize("rows", [None, [4, 2]], ids=["copy", "chunked"])
def test_rewrite_lazy_set(
    spa: ParticleSet,
    tmp_path: Path,
    rows: list[int] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("emdata.columns._COPY_CHUNK_BYTES", 8 * 8 * 4)  # one image
    spa.write(tmp_path / "a.h5")
    with EMFile.open(tmp_path / "a.h5") as f:
        particles = f.particles()
        subset = particles if rows is None else particles.select(rows)
        subset.write(tmp_path / "b.h5")
    expected = spa["arrays/image"] if rows is None else spa["arrays/image"][rows]
    with EMFile.open(tmp_path / "b.h5") as f:
        np.testing.assert_array_equal(f.particles().arrays["image"].values, expected)


def test_overwrite_file_being_read(spa: ParticleSet, tmp_path: Path) -> None:
    path = tmp_path / "a.h5"
    spa.write(path)
    with EMFile.open(path) as f:
        f.particles().select([0, 1]).write(path)
    with EMFile.open(path) as f:
        assert f.particles().n == 2


def test_newer_major_version_is_rejected(spa: ParticleSet, tmp_path: Path) -> None:
    path = tmp_path / "a.h5"
    spa.write(path)
    with h5py.File(path, "a") as f:
        write_attrs(f, {"spec_version": "9.0.0", "added_later": "x"})
    with pytest.raises(SpecVersionError, match=r"9\.0\.0"):
        EMFile.open(path)


def test_non_emdata_file_is_rejected(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f.create_dataset("x", data=[1])
    with pytest.raises(SpecVersionError, match="not an emdata file"):
        EMFile.open(tmp_path / "x.h5")


def test_problems_on_disk_are_rejected_unless_unchecked(
    spa: ParticleSet, tmp_path: Path
) -> None:
    path = tmp_path / "a.h5"
    spa.write(path)
    with h5py.File(path, "a") as f:
        write_attrs(f["particles/image"], {"contrast": "glowing"})
        f["particles"].create_group("pick")  # no score, no metadata
    with EMFile.open(path) as f, pytest.raises(SchemaError, match="contrast"):
        f.particles()
    with h5py.File(path, "a") as f:
        write_attrs(f["particles/image"], {"contrast": "dark_particles"})
    with EMFile.open(path) as f:
        with pytest.raises(SchemaError, match="needs its PickScore"):
            f.particles()
        particles = f.particles(check=False)  # read anyway, to repair
        del particles["pick"]
        particles.write(tmp_path / "fixed.h5")


def test_unknown_groups_from_newer_writers_are_kept(
    spa: ParticleSet, tmp_path: Path
) -> None:
    path = tmp_path / "a.h5"
    spa.write(path)
    with h5py.File(path, "a") as f:
        ColumnGroup.create("ext.x", {"q": np.arange(6)}).write(f["particles"])
        f.move("particles/ext.x", "particles/motion")
    with EMFile.open(path) as f:
        particles = f.particles()
        assert "motion" in particles.groups
        particles.write(tmp_path / "b.h5")
    with h5py.File(tmp_path / "b.h5") as f:
        assert list(f["particles/motion/q"][()]) == list(range(6))


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def test_copy_and_select_are_independent(two_dtm: ParticleSet) -> None:
    copy = two_dtm.copy()
    copy["pose/phi"] = np.ones(5)
    copy.micrographs.remove("mic_7")
    assert two_dtm["pose/phi"][1] == 10.0
    assert "mic_7" in two_dtm.micrographs
    subset = two_dtm.select([0])
    subset.optics_groups.update("og1", voltage=200.0)
    assert two_dtm.optics_groups["og1"].voltage == 300.0


def test_concat_merges_tables_by_name(two_dtm: ParticleSet) -> None:
    other = two_dtm.select([0, 1])
    other.micrographs.add(mic("mic_9"))
    other["source/micrograph"] = ["mic_9", "mic_8"]
    merged = two_dtm.concat(other, renumber_ids=True)
    assert merged.n == 7
    assert merged.micrographs.names == ["mic_7", "mic_8", "mic_9"]
    assert len(merged.optics_groups) == 1
    assert merged["source/micrograph"].tolist()[-2:] == ["mic_9", "mic_8"]
    assert merged["ext.leopard_em/alpha"].tolist() == list("abcdeab")
    assert merged.provenance.history[-1].name == "concat"
    assert merged.check() == []


def test_concat_rejects_conflicts(two_dtm: ParticleSet) -> None:
    with pytest.raises(SchemaError, match="ids are not unique"):
        two_dtm.concat(two_dtm)
    other = two_dtm.copy()
    other.micrographs.add(mic("mic_7", height=2048), replace=True)
    with pytest.raises(SchemaError, match="micrographs 'mic_7' differs"):
        two_dtm.concat(other, renumber_ids=True)
    split_only = ParticleSet(1)
    split_only["split/half_set"] = [0]
    with pytest.raises(SchemaError, match="groups differ"):
        two_dtm.concat(split_only)


def test_concat_function(two_dtm: ParticleSet) -> None:
    parts = [p for _, p in two_dtm.by_micrograph()]
    merged = emdata.concat(parts)
    assert sorted(merged.ids.tolist()) == two_dtm.ids.tolist()
    with pytest.raises(ValueError, match="no particle sets"):
        emdata.concat([])


def test_concat_embedded_images(spa: ParticleSet) -> None:
    merged = spa.concat(spa.select([0]), renumber_ids=True)
    assert merged.arrays["image"].shape == (7, 8, 8)


def test_by_micrograph(two_dtm: ParticleSet) -> None:
    groups = {m: p.ids.tolist() for m, p in two_dtm.by_micrograph()}
    assert groups == {"mic_7": [100, 102], "mic_8": [101, 103, 104]}


def test_pose_rotation(two_dtm: ParticleSet) -> None:
    rotation = pose_rotation(two_dtm.pose)
    assert len(rotation) == 5
    np.testing.assert_allclose(
        rotation[1].as_euler("ZYZ", degrees=True), [10, 90, 0], atol=1e-9
    )


def test_to_dataframe(two_dtm: ParticleSet) -> None:
    pytest.importorskip("pandas")
    frame = two_dtm.to_dataframe()
    assert list(frame.columns[:3]) == ["id", "source/micrograph", "position/x"]
    assert frame["ext.leopard_em/alpha"].tolist() == ["a", "b", "c", "d", "e"]
    assert frame["source/micrograph"].tolist()[:2] == ["mic_7", "mic_8"]
    assert len(frame) == 5


def test_from_dataframe_inverts_to_dataframe(two_dtm: ParticleSet) -> None:
    pytest.importorskip("pandas")
    two_dtm["ext.leopard_em/count"] = np.ma.MaskedArray(
        [1, 2, 3, 4, 5], mask=[False, True, False, False, False]
    )
    two_dtm["ext.leopard_em/note"] = np.ma.MaskedArray(
        list("vwxyz"), mask=[True, False, False, False, False]
    )
    two_dtm.set_group("pick", {"score": [0.1, 0.2, 0.3, 0.4, 0.5]}, BLOB)
    frame = two_dtm.to_dataframe()
    rebuilt = ParticleSet.from_dataframe(
        frame,
        meta={"pick": BLOB},
        micrographs=two_dtm.micrographs.to_dataframe(),
        optics_groups=two_dtm.optics_groups,
    )
    assert rebuilt.to_dataframe().equals(frame)
    assert list(rebuilt.micrographs) == list(two_dtm.micrographs)
    assert list(rebuilt.optics_groups) == [OPTICS]
    assert rebuilt.meta["pick"] == BLOB
    assert isinstance(rebuilt.source.columns["micrograph"].values, Categorical)
    note = rebuilt.groups["ext.leopard_em"].columns["note"].values
    assert isinstance(note, np.ma.MaskedArray)
    assert note[0] is np.ma.masked
    assert rebuilt.check() == []


def test_from_dataframe_rejects_bad_input(two_dtm: ParticleSet) -> None:
    pytest.importorskip("pandas")
    frame = two_dtm.to_dataframe()
    with pytest.raises(SchemaError, match="not named group/column"):
        ParticleSet.from_dataframe(frame.rename(columns={"pose/phi": "phi"}))
    with pytest.raises(SchemaError, match="without columns"):
        ParticleSet.from_dataframe(frame, meta={"image": IMAGE})
    with pytest.raises(SchemaError, match="no column"):
        ParticleSet.from_dataframe(frame.rename(columns={"pose/phi": "pose/rot"}))
