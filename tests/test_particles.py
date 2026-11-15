from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from emdata import Categorical, ColumnGroup, EMFile, ParticleSet, StackShape
from emdata.conventions import (
    ImageConvention,
    MicrographsConvention,
    PickConvention,
    PositionConvention,
    ShiftConvention,
)
from emdata.conventions import vocabulary as v
from emdata.errors import (
    ConventionError,
    MissingGroupError,
    SchemaError,
    SpecVersionError,
)
from emdata.io import write_attrs
from emdata.micrographs import MicrographRef
from emdata.provenance import Provenance
from emdata.rotations import pose_rotation

RNG = np.random.default_rng(7)
IMAGE = ImageConvention(
    contrast=v.Contrast.DARK_PARTICLES,
    normalization=v.Normalization.NONE,
    ctf_applied=v.CtfApplied.NONE,
    whitened=v.Tristate.UNKNOWN,
    dose_weighted=v.Tristate.TRUE,
)
BLOB = PickConvention(score_kind=v.ScoreKind.NCC, higher_is_better=True)


def micrographs(names: list[str], height: int = 4096) -> ColumnGroup:
    return MicrographRef.to_table(
        [
            MicrographRef(
                name=n, height=height, width=4096, pixel_size=1.06, path=f"{n}.mrc"
            )
            for n in names
        ]
    )


def optics(rows: int = 1) -> ColumnGroup:
    return ColumnGroup.create(
        "optics",
        {
            "voltage": [300.0] * rows,
            "spherical_aberration": [2.7] * rows,
            "amplitude_contrast": [0.07] * rows,
            "pixel_size": [1.06] * rows,
            "image_size": np.ma.MaskedArray([256] * rows, mask=[True] * rows),
        },
        table=True,
    )


@pytest.fixture
def two_dtm() -> ParticleSet:
    return ParticleSet.create(
        [
            ColumnGroup.create("source", {"micrograph": [0, 1, 0, 1, 1]}),
            ColumnGroup.create(
                "position", {"x": [10.0, 20, 30, 40, 50], "y": [1.0, 2, 3, 4, 5]}
            ),
            ColumnGroup.create(
                "pose",
                {"phi": [0.0, 10, 20, 30, 40], "theta": [90.0] * 5, "psi": [0.0] * 5},
            ),
            ColumnGroup.create(
                "ctf",
                {
                    "defocus_u": [1e4] * 5,
                    "defocus_v": [9e3] * 5,
                    "astigmatism_angle": [45.0] * 5,
                },
            ),
            ColumnGroup.create("optics", {"group": [0] * 5}),
            ColumnGroup.create(
                "ext.leopard_em",
                {"zeta": [5, 4, 3, 2, 1], "alpha": ["a", "b", "c", "d", "e"]},
            ),
        ],
        ids=[100, 101, 102, 103, 104],
        tables=[micrographs(["mic_7", "mic_8"]), optics()],
        provenance=Provenance(producer="leopard_em"),
    )


@pytest.fixture
def spa() -> ParticleSet:
    stack = RNG.normal(size=(6, 8, 8)).astype(np.float32)
    return ParticleSet.create(
        [
            ColumnGroup.create("image", {}, IMAGE),
            ColumnGroup.create(
                "ctf",
                {
                    "defocus_u": [1e4] * 6,
                    "defocus_v": [1e4] * 6,
                    "astigmatism_angle": [0.0] * 6,
                },
            ),
            ColumnGroup.create("optics", {"group": [0] * 6}),
            ColumnGroup.create("shift", {"x": np.linspace(-1, 1, 6), "y": np.zeros(6)}),
            ColumnGroup.create("split", {"half_set": [0, 1, 0, 1, 0, 1]}),
        ],
        arrays={"image": stack},
        tables=[optics()],
    )


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def test_create_fills_schema_metadata_and_conventions(two_dtm: ParticleSet) -> None:
    position = two_dtm.position
    assert position.convention == PositionConvention()
    assert position.columns["x"].units == "pixel"
    assert position["x"].dtype == np.float64
    assert two_dtm.ids.dtype == np.uint64
    assert list(two_dtm.groups) == [
        "source",
        "position",
        "pose",
        "ctf",
        "optics",
        "ext.leopard_em",
    ]


def test_default_ids_and_shape(spa: ParticleSet, two_dtm: ParticleSet) -> None:
    assert list(spa.ids) == list(range(6))
    assert spa.shape is StackShape.IMAGES
    assert two_dtm.shape is StackShape.COORDINATES


def test_require_names_missing_groups(spa: ParticleSet) -> None:
    spa.require("image", "ctf")
    with pytest.raises(MissingGroupError, match=r"lacks groups \['pose', 'source'\]"):
        spa.require("pose", "ctf", "source")
    with pytest.raises(MissingGroupError):
        _ = spa.pose
    assert not spa.has("pose")


def test_integers_are_widened_floats_are_not_truncated() -> None:
    assert (
        ColumnGroup.create("split", {"half_set": np.array([0, 1])})["half_set"].dtype
        == np.int8
    )
    assert (
        ColumnGroup.create("position", {"x": [1, 2], "y": [3, 4]})["x"].dtype
        == np.float64
    )
    with pytest.raises(SchemaError, match="must be int64"):
        ColumnGroup.create("class", {"label": [0.5, 1.0]})
    with pytest.raises(SchemaError, match="outside the int8 range"):
        ColumnGroup.create("split", {"half_set": [0, 300]})


@pytest.mark.parametrize(
    ("name", "columns", "convention", "error", "message"),
    [
        ("position", {"x": [1.0]}, None, SchemaError, r"missing columns \['y'\]"),
        (
            "position",
            {"x": [1.0], "y": [1.0], "w": [0.0]},
            None,
            SchemaError,
            "no columns",
        ),
        (
            "position",
            {"x": [1.0, 2.0], "y": [1.0]},
            None,
            SchemaError,
            "differ in length",
        ),
        ("rln", {"x": [1.0]}, None, SchemaError, "not a standard group"),
        ("image", {}, None, ConventionError, "contrast"),
        ("pick", {"score": [1.0]}, None, ConventionError, "higher_is_better"),
        (
            "shift",
            {"x": [0.0], "y": [0.0]},
            ShiftConvention(units="pixel"),
            ConventionError,
            "not canonical",
        ),
        (
            "shift",
            {"x": [0.0], "y": [0.0]},
            PositionConvention(),
            ConventionError,
            "needs a ShiftConvention",
        ),
        (
            "class",
            {"label": np.ma.MaskedArray([1], mask=[True])},
            None,
            SchemaError,
            "not nullable",
        ),
        ("position", {"x": [[1.0]], "y": [[1.0]]}, None, SchemaError, "1D"),
    ],
)
def test_group_creation_errors(
    name: str,
    columns: dict[str, object],
    convention: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        ColumnGroup.create(name, columns, convention)  # type: ignore[arg-type]


def test_nullable_columns_accept_masked_or_plain_values() -> None:
    image_size = optics()["image_size"]
    assert isinstance(image_size, np.ma.MaskedArray)
    paths = ColumnGroup.create(
        "micrographs",
        {
            "name": ["m"],
            "path": ["m.mrc"],
            "height": [1],
            "width": [1],
            "pixel_size": [1.0],
        },
        MicrographsConvention(checksum_algorithm=v.ChecksumAlgorithm.NONE),
        table=True,
    )
    assert paths["path"].tolist() == ["m.mrc"]  # plain list accepted


def test_string_columns_accept_categoricals() -> None:
    paths = Categorical.from_values(["stack_a.mrcs", "stack_a.mrcs", "stack_b.mrcs"])
    image = ColumnGroup.create("image", {"path": paths, "index": [0, 1, 0]}, IMAGE)
    assert image.columns["path"].values == paths
    assert image["path"].tolist() == ["stack_a.mrcs", "stack_a.mrcs", "stack_b.mrcs"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ids": [1, 1, 2, 3, 4]}, "unique"),
        ({"ids": [-1, 1, 2, 3, 4]}, "outside the uint64 range"),
        ({"tables": [optics()]}, "requires table '/micrographs'"),
        (
            {"tables": [micrographs(["mic_7"]), optics()]},
            r"source/micrograph must index rows of /micrographs \(0..0\)",
        ),
    ],
)
def test_set_creation_errors(
    two_dtm: ParticleSet, kwargs: dict[str, object], message: str
) -> None:
    arguments: dict[str, object] = {
        "ids": two_dtm.ids,
        "tables": list(two_dtm.tables.values()),
    }
    arguments.update(kwargs)
    with pytest.raises(SchemaError, match=message):
        ParticleSet.create(two_dtm.groups.values(), **arguments)  # type: ignore[arg-type]


def test_shift_requires_optics() -> None:
    with pytest.raises(SchemaError, match="'shift' requires group 'optics'"):
        ParticleSet.create([ColumnGroup.create("shift", {"x": [0.0], "y": [0.0]})])


def test_image_group_needs_paths_or_embedded_images() -> None:
    with pytest.raises(SchemaError, match="needs arrays\\['image'\\]"):
        ParticleSet.create([ColumnGroup.create("image", {}, IMAGE)], ids=[0])
    with pytest.raises(SchemaError, match="both path and index"):
        ParticleSet.create([ColumnGroup.create("image", {"path": ["a"]}, IMAGE)])


def test_group_length_must_match(two_dtm: ParticleSet) -> None:
    with pytest.raises(SchemaError, match="has 2 rows, expected 5"):
        ParticleSet(
            two_dtm.id,
            {
                **two_dtm.groups,
                "split": ColumnGroup.create("split", {"half_set": [0, 1]}),
            },
            tables=two_dtm.tables,
        )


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
        assert list(particles.groups) == list(two_dtm.groups)
        for name, group in two_dtm.groups.items():
            read = particles.groups[name]
            assert read.convention == group.convention
            assert list(read.columns) == list(
                group.columns
            )  # order kept, not alphabetical
            for column in group.columns:
                np.testing.assert_array_equal(read[column], group[column])
                assert read.columns[column].units == group.columns[column].units
        np.testing.assert_array_equal(particles.ids, two_dtm.ids)
        assert particles.table("micrographs")["name"].tolist() == ["mic_7", "mic_8"]
        assert np.ma.getmaskarray(particles.table("optics")["image_size"]).all()
        assert particles.provenance == two_dtm.provenance


def test_embedded_images_round_trip(spa: ParticleSet, tmp_path: Path) -> None:
    spa.write(tmp_path / "spa.h5", dataset_options={"compression": "gzip"})
    with EMFile.open(tmp_path / "spa.h5") as f:
        particles = f.particles()
        images = particles.arrays["image"]
        assert images.shape == (6, 8, 8)
        assert not images.is_loaded
        np.testing.assert_array_equal(
            images.take([5, 0]).values, spa.arrays["image"].to_numpy()[[5, 0]]
        )
        assert particles.image.convention == IMAGE
        assert f.h5["particles/arrays/image"].compression == "gzip"


def test_select_from_file_stays_lazy(spa: ParticleSet, tmp_path: Path) -> None:
    spa.write(tmp_path / "spa.h5")
    with EMFile.open(tmp_path / "spa.h5") as f:
        particles = f.particles()
        half = particles.select(particles.split["half_set"] == 1)
        assert not half.arrays["image"].is_loaded
        assert not half.shift.columns["x"].is_loaded
        np.testing.assert_array_equal(half.ids, [1, 3, 5])
        np.testing.assert_array_equal(
            half.arrays["image"].values, spa.arrays["image"].to_numpy()[[1, 3, 5]]
        )
        np.testing.assert_array_equal(
            half.select([2, 0]).shift["x"], spa.shift["x"][[5, 1]]
        )
        assert half.provenance.history[-1].name == "select"


@pytest.mark.parametrize("rows", [None, [4, 2]], ids=["copy", "chunked"])
def test_rewrite_lazy_set(
    spa: ParticleSet,
    tmp_path: Path,
    rows: list[int] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "emdata.columns._COPY_CHUNK_BYTES", 8 * 8 * 4
    )  # one image per chunk
    spa.write(tmp_path / "a.h5")
    with EMFile.open(tmp_path / "a.h5") as f:
        particles = f.particles()
        subset = particles if rows is None else particles.select(rows)
        subset.write(tmp_path / "b.h5")
    expected = (
        spa.arrays["image"].to_numpy()
        if rows is None
        else spa.arrays["image"].to_numpy()[rows]
    )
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


def test_non_canonical_standard_group_on_disk_is_rejected(
    spa: ParticleSet, tmp_path: Path
) -> None:
    path = tmp_path / "a.h5"
    spa.write(path)
    with h5py.File(path, "a") as f:
        write_attrs(f["particles/shift"], {"sign": "center = position - shift"})
    with EMFile.open(path) as f, pytest.raises(ConventionError, match="shift"):
        f.particles()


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


def test_concat_merges_tables_and_remaps_indices(two_dtm: ParticleSet) -> None:
    # Second set shares micrograph 8 and adds micrograph 9; optics rows identical.
    other = ParticleSet.create(
        [g.take([0, 1]) for g in two_dtm.groups.values()],
        ids=[200, 201],
        tables=[micrographs(["mic_9", "mic_8"]), optics()],
    )
    merged = two_dtm.concat(other)
    assert merged.n == 7
    assert merged.table("micrographs")["name"].tolist() == ["mic_7", "mic_8", "mic_9"]
    assert merged.table("optics").n == 1
    # other's rows 0 and 1 pointed at its micrographs 9 and 8.
    assert merged.source["micrograph"].tolist() == [0, 1, 0, 1, 1, 2, 1]
    assert merged.groups["ext.leopard_em"]["alpha"].tolist() == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "a",
        "b",
    ]
    assert merged.provenance.history[-1].name == "concat"
    assert merged.provenance.producer is None


def test_concat_rejects_conflicts(two_dtm: ParticleSet) -> None:
    with pytest.raises(SchemaError, match="ids are not unique"):
        two_dtm.concat(two_dtm)
    renamed = ParticleSet.create(
        two_dtm.groups.values(),
        ids=[1, 2, 3, 4, 5],
        tables=[micrographs(["mic_7", "mic_8"], height=2048), optics()],
    )
    with pytest.raises(SchemaError, match="micrographs named 'mic_7' differ"):
        two_dtm.concat(renamed)
    split_only = ParticleSet.create(
        [ColumnGroup.create("split", {"half_set": [0]})], ids=[999]
    )
    with pytest.raises(SchemaError, match="groups differ"):
        two_dtm.concat(split_only)


def test_concat_embedded_images(spa: ParticleSet) -> None:
    other = ParticleSet.create(
        [g.take([0]) for g in spa.groups.values()],
        ids=[50],
        arrays={"image": spa.arrays["image"].to_numpy()[:1]},
        tables=[optics()],
    )
    merged = spa.concat(other)
    assert merged.arrays["image"].shape == (7, 8, 8)


def test_by_micrograph(two_dtm: ParticleSet) -> None:
    groups = {m: p.ids.tolist() for m, p in two_dtm.by_micrograph()}
    assert groups == {0: [100, 102], 1: [101, 103, 104]}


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
    assert len(frame) == 5
