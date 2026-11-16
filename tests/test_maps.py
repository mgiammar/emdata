from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pydantic
import pytest

from emdata import (
    EMFile,
    Field,
    FieldMeta,
    FieldRole,
    FieldSet,
    Grid,
    MicrographMaps,
    MicrographRef,
    MicrographTable,
    OpticsGroup,
    StackShape,
    write_file,
)
from emdata.errors import MissingGroupError, SchemaError
from emdata.metadata import ChecksumAlgorithm, MicrographsMeta, PickScore, ScoreKind
from emdata.provenance import Provenance
from emdata.schema import MICROGRAPHS

MIC = MicrographRef(
    name="mic_0042", optics_group="og1", height=64, width=80, path="mic_0042.mrc"
)
OPTICS = OpticsGroup(name="og1", voltage=300.0, pixel_size=1.06)
TEMPLATE = (8, 8)
SCORE = FieldMeta(
    score_kind=ScoreKind.Z_SCORE, higher_is_better=True, description="SNR"
)


def score_maps(
    peaks: dict[tuple[int, int], float], micrograph: MicrographRef = MIC
) -> MicrographMaps:
    """2DTM-style maps: z-scores on the valid-correlation grid with given peaks."""
    grid = Grid.valid_correlation(micrograph, TEMPLATE)
    scores = np.zeros(grid.shape, dtype=np.float32)
    for (row, col), value in peaks.items():
        scores[row, col] = value
    psi = np.full(grid.shape, 30.0, dtype=np.float32)
    return MicrographMaps(
        micrograph,
        OPTICS,
        {
            "match_template": FieldSet(
                grid,
                {
                    "z_score": Field(scores, SCORE),
                    "psi": Field(psi, FieldMeta(units="degree")),
                },
                producer="leopard_em",
            )
        },
        scalars={"threshold": 7.5, "n_templates": 3},
        provenance=Provenance(producer="leopard_em", config={"defocus_step": 200}),
    )


# ---------------------------------------------------------------------------
# Micrograph references
# ---------------------------------------------------------------------------


def test_ref_fields_match_micrographs_table() -> None:
    assert set(MicrographRef.model_fields) - {"checksum_algorithm"} == set(
        MICROGRAPHS.column_names
    )


def test_ref_table_round_trip(tmp_path: Path) -> None:
    refs = [
        MIC,
        MIC.model_copy(update={"name": "mic_0043", "path": None, "y_flipped": True}),
        MicrographRef(
            name="mic_0044",
            checksum="ab",
            checksum_algorithm=ChecksumAlgorithm.SHA256,
        ),
    ]
    with h5py.File(tmp_path / "t.h5", "w") as f:
        MicrographTable(refs).write_into(f)
    with h5py.File(tmp_path / "t.h5", "r") as f:
        assert list(MicrographTable.read_from(f)) == refs
        assert MicrographsMeta.from_attrs(dict(f["micrographs"].attrs)) == (
            MicrographsMeta(checksum_algorithm=ChecksumAlgorithm.SHA256)
        )


@pytest.mark.parametrize("name", ["a/b", ".", "..", ""])
def test_ref_names_must_be_hdf5_group_names(name: str) -> None:
    with pytest.raises(pydantic.ValidationError):
        MicrographRef(name=name, height=1, width=1)


def test_ref_matching() -> None:
    sha = {"checksum_algorithm": ChecksumAlgorithm.SHA256}
    a = MIC.model_copy(update={"checksum": "aa", **sha})
    assert a.matches(MIC)  # one side has no checksum
    assert a.matches(a.model_copy(update={"path": "/elsewhere/mic_0042.mrc"}))
    assert not a.matches(a.model_copy(update={"checksum": "bb"}))
    assert not a.matches(a.model_copy(update={"height": 32}))


def test_ref_shape_may_be_unknown() -> None:
    unknown = MicrographRef(name="mic_0042")
    with pytest.raises(ValueError, match="unknown"):
        _ = unknown.shape
    assert unknown.matches(MIC)
    assert MIC.matches(unknown)
    assert not unknown.matches(MIC.model_copy(update={"y_flipped": True}))
    assert unknown.merged(MIC) == MIC


def test_maps_need_shape_pixel_size_and_matching_optics() -> None:
    with pytest.raises(SchemaError, match="height and width"):
        MicrographMaps(MicrographRef(name="mic_0042", optics_group="og1"), OPTICS)
    with pytest.raises(SchemaError, match="pixel size"):
        MicrographMaps(MIC, OpticsGroup(name="og1"))
    with pytest.raises(SchemaError, match="names optics group 'og1', not 'og2'"):
        MicrographMaps(MIC, OPTICS.model_copy(update={"name": "og2"}))


# ---------------------------------------------------------------------------
# Grids, fields and fieldsets
# ---------------------------------------------------------------------------


def test_valid_correlation_grid_lands_on_template_centers() -> None:
    grid = Grid.valid_correlation(MIC, TEMPLATE)
    assert grid.shape == (64 - 8 + 1, 80 - 8 + 1)
    y, x = grid.to_micrograph([0], [grid.shape[1] - 1])
    # Top-left template corner at (0, 0) has its center (N // 2) at (4, 4).
    assert (y[0], x[0]) == (4.0, 72 + 4.0)


def test_binned_grid_lands_on_bin_centers() -> None:
    grid = Grid.binned(MIC, 4)
    assert grid.shape == (16, 20)
    y, x = grid.to_micrograph([0, 1], [0, 1])
    np.testing.assert_array_equal(y, [1.5, 5.5])  # mean of pixels 0..3 and 4..7
    np.testing.assert_array_equal(x, [1.5, 5.5])


def test_grid_attrs_round_trip() -> None:
    grid = Grid(shape=(5, 6), scale=(8, 8), translation=(3.5, 3.5))
    assert Grid.from_attrs(grid.to_attrs()) == grid
    assert grid.to_attrs()["interpolation"] == "nearest"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"role": FieldRole.LABEL},
        {"class_names": ("a",)},
        {"score_kind": ScoreKind.NCC},
    ],
)
def test_field_meta_consistency(kwargs: dict[str, object]) -> None:
    with pytest.raises(pydantic.ValidationError):
        FieldMeta(**kwargs)  # type: ignore[arg-type]


def test_label_fields_hold_integers() -> None:
    labels = FieldMeta(
        role=FieldRole.LABEL, class_names=("background", "particle", "mask")
    )
    Field(np.zeros((2, 2), dtype=np.uint8), labels)
    with pytest.raises(SchemaError, match="integers"):
        Field(np.zeros((2, 2)), labels)


def test_dense_fields_must_cover_the_grid() -> None:
    with pytest.raises(SchemaError, match=r"shape \(2, 2\), expected \(3, 3\)"):
        FieldSet(Grid(shape=(3, 3)), {"s": Field(np.zeros((2, 2)))})


def test_sparse_fieldset() -> None:
    grid = Grid(shape=(3, 4))
    sparse = FieldSet(
        grid,
        {
            "score": Field(np.array([5.0, 6.0])),
            "label": Field(np.array([1, 2]), FieldMeta(role=FieldRole.INDEX, fill=-1)),
        },
        index=np.array([1, 11]),
    )
    assert sparse.support == "sparse"
    dense = sparse.dense("score")
    assert dense[0, 1] == 5.0
    assert dense[2, 3] == 6.0
    assert np.isnan(dense).sum() == 10
    assert sparse.dense("label")[1, 1] == -1
    with pytest.raises(SchemaError, match="outside the grid"):
        FieldSet(grid, {"s": Field(np.zeros(1))}, index=np.array([12]))
    with pytest.raises(SchemaError, match="needs a fill"):
        FieldSet(grid, {"i": Field(np.array([1]))}, index=np.array([0])).dense("i")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def test_maps_file_round_trip_without_particles(tmp_path: Path) -> None:
    maps = score_maps({(10, 10): 9.0})
    maps.write(tmp_path / "mic_0042_maps.h5", dataset_options={"compression": "gzip"})
    with EMFile.open(tmp_path / "mic_0042_maps.h5") as f:
        with pytest.raises(MissingGroupError):
            f.particles()
        read = f.maps()["mic_0042"]
        fs = read.fieldsets["match_template"]
        assert isinstance(fs.fields["z_score"].data, h5py.Dataset)  # lazy
        assert read.micrograph == MIC
        assert read.optics == OPTICS
        assert fs.grid == maps.fieldsets["match_template"].grid
        assert fs.producer == "leopard_em"
        assert list(fs.fields) == ["z_score", "psi"]
        assert fs.fields["z_score"].meta == SCORE
        np.testing.assert_array_equal(
            fs.fields["z_score"].values,
            maps.fieldsets["match_template"].fields["z_score"].data,
        )
        np.testing.assert_array_equal(
            fs.fields["psi"].read(np.s_[0:2, 0:3]), np.full((2, 3), 30.0)
        )
        assert read.scalars == {"threshold": 7.5, "n_templates": 3}
        assert read.provenance == maps.provenance
        assert (
            f.h5["maps/mic_0042/fieldsets/match_template/z_score"].compression == "gzip"
        )


def test_many_entries_and_particles_in_one_file(tmp_path: Path) -> None:
    other = MIC.model_copy(update={"name": "mic_0043"})
    picks = score_maps({(5, 5): 9.0}).pick("match_template", "z_score", 7.0, 4.0)
    write_file(
        tmp_path / "all.h5",
        particles=picks,
        maps=[score_maps({}), score_maps({}, other)],
    )
    with EMFile.open(tmp_path / "all.h5") as f:
        assert sorted(f.maps()) == ["mic_0042", "mic_0043"]
        assert f.particles().n == 1
    taller = MIC.model_copy(update={"height": 72})
    with pytest.raises(SchemaError, match="disagrees with /micrographs 'mic_0042'"):
        write_file(tmp_path / "bad.h5", particles=picks, maps=[score_maps({}, taller)])


def test_rewrite_lazy_maps(tmp_path: Path) -> None:
    score_maps({(3, 3): 9.0}).write(tmp_path / "a.h5")
    with EMFile.open(tmp_path / "a.h5") as f:
        f.maps()["mic_0042"].write(tmp_path / "b.h5")
    with EMFile.open(tmp_path / "b.h5") as f:
        assert (
            f.maps()["mic_0042"]
            .fieldsets["match_template"]
            .fields["z_score"]
            .values[3, 3]
            == 9.0
        )


def test_micrograph_image_can_be_stored_as_a_field(tmp_path: Path) -> None:
    image = np.random.default_rng(0).normal(size=MIC.shape).astype(np.float32)
    maps = MicrographMaps(
        MIC,
        OPTICS,
        {"micrograph": FieldSet(Grid(shape=MIC.shape), {"image": Field(image)})},
    )
    maps.write(tmp_path / "m.h5")
    with EMFile.open(tmp_path / "m.h5") as f:
        stored = f.maps()["mic_0042"].fieldsets["micrograph"].fields["image"]
        np.testing.assert_array_equal(stored.values, image)


def test_sparse_round_trip(tmp_path: Path) -> None:
    fs = FieldSet(
        Grid(shape=(3, 4)),
        {"score": Field(np.array([5.0, 6.0]))},
        index=np.array([1, 11]),
    )
    MicrographMaps(MIC, OPTICS, {"kept": fs}).write(tmp_path / "s.h5")
    with EMFile.open(tmp_path / "s.h5") as f:
        read = f.maps()["mic_0042"].fieldsets["kept"]
        assert read.support == "sparse"
        np.testing.assert_array_equal(read.dense("score"), fs.dense("score"))


def test_wrong_kind_is_rejected(tmp_path: Path) -> None:
    score_maps({}).write(tmp_path / "a.h5")
    with h5py.File(tmp_path / "a.h5", "a") as f:
        f["maps/mic_0042"].attrs["kind"] = "something_else"
    with (
        EMFile.open(tmp_path / "a.h5") as f,
        pytest.raises(SchemaError, match="not a micrograph maps"),
    ):
        f.maps()


# ---------------------------------------------------------------------------
# Picking
# ---------------------------------------------------------------------------


def test_pick_peaks_on_the_valid_grid() -> None:
    maps = score_maps({(10, 20): 9.0, (11, 21): 8.0, (40, 50): 12.0, (30, 5): 6.0})
    picks = maps.pick("match_template", "z_score", threshold=7.0, min_distance=5.0)
    assert picks.shape is StackShape.COORDINATES
    # Best first; (11, 21) is within 5 px of (10, 20); (30, 5) is below threshold.
    np.testing.assert_array_equal(picks.position["y"], [44.0, 14.0])
    np.testing.assert_array_equal(picks.position["x"], [54.0, 24.0])
    np.testing.assert_array_equal(picks.pick["score"], [12.0, 9.0])
    assert picks.pick.meta == PickScore(
        score_kind=ScoreKind.Z_SCORE, higher_is_better=True
    )
    assert list(picks.micrographs) == [MIC]
    assert list(picks.optics_groups) == [OPTICS]
    assert picks.check() == []
    operation = picks.provenance.history[-1]
    assert operation.name == "maps.pick"
    assert operation.parameters["threshold"] == 7.0
    assert picks.provenance.producer == "leopard_em"


def test_pick_lower_is_better_and_mask() -> None:
    maps = score_maps({(10, 20): -9.0, (40, 50): -12.0})
    fs = maps.fieldsets["match_template"]
    lower = FieldMeta(score_kind=ScoreKind.LOG_LIKELIHOOD_RATIO, higher_is_better=False)
    fs = FieldSet(fs.grid, {"llr": Field(fs.fields["z_score"].data, lower)})
    maps = MicrographMaps(MIC, OPTICS, {"m": fs})
    picks = maps.pick("m", "llr", threshold=-7.0, min_distance=3.0)
    np.testing.assert_array_equal(picks.pick["score"], [-12.0, -9.0])
    mask = np.zeros(fs.grid.shape, dtype=bool)
    mask[:20] = True
    assert maps.pick("m", "llr", -7.0, 3.0, mask=mask).n == 1


def test_pick_needs_a_score_field() -> None:
    with pytest.raises(SchemaError, match="no score_kind"):
        score_maps({}).pick("match_template", "psi", 0.0, 1.0)


def test_pick_with_no_peaks_is_empty() -> None:
    assert score_maps({}).pick("match_template", "z_score", 1.0, 3.0).n == 0


def test_picks_from_many_micrographs_concatenate() -> None:
    a = score_maps({(10, 10): 9.0}).pick("match_template", "z_score", 7.0, 4.0)
    b = score_maps({(20, 20): 9.0}, MIC.model_copy(update={"name": "mic_0043"})).pick(
        "match_template", "z_score", 7.0, 4.0
    )
    with pytest.raises(SchemaError, match="ids are not unique"):
        a.concat(b)
    merged = a.concat(b, renumber_ids=True)
    assert merged.micrographs.names == ["mic_0042", "mic_0043"]
    assert merged.source["micrograph"].tolist() == ["mic_0042", "mic_0043"]
    assert merged.ids.tolist() == [0, 1]
