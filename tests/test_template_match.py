"""Reference CTF on optics groups, sparse maps and 2D template-matching results."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import emdata
from emdata import (
    EMFile,
    Field,
    FieldMeta,
    FieldSet,
    Grid,
    MicrographMaps,
    MicrographRef,
    OpticsGroup,
    ParticleSet,
    SparseSpec,
    particles_from_maps,
    write_file,
)
from emdata.converters import leopard_em
from emdata.errors import SchemaError
from emdata.maps import support_around, support_from_mask
from emdata.schema import OPTICS_GROUPS
from emdata.template_match import (
    FIELDSET,
    LARGE_STD,
    SPARSE_FIELDSET,
    field_values,
    template_match_fieldsets,
)
from emdata.validate import validate

MIC = MicrographRef(name="mic_1", optics_group="mic_1", height=40, width=48)
OPTICS = OpticsGroup(
    name="mic_1",
    voltage=300.0,
    spherical_aberration=2.7,
    amplitude_contrast=0.07,
    pixel_size=1.0,
    defocus_u=12000.0,
    defocus_v=11000.0,
    astigmatism_angle=30.0,
)
TEMPLATE = (8, 8)
GRID = Grid.valid_correlation(MIC, TEMPLATE)
RNG = np.random.default_rng(0)


def result_fields(peaks: dict[tuple[int, int], float]) -> dict[str, np.ndarray]:
    """Dense template-matching fields with z-score peaks."""
    shape = GRID.shape
    z = RNG.normal(size=shape).astype(np.float32)
    for (row, col), value in peaks.items():
        z[row, col] = value
    phi = RNG.uniform(0, 360, shape).astype(np.float32)
    return {
        "score": z.copy(),
        "z_score": z,
        "mean": np.zeros(shape, np.float32),
        "std": np.ones(shape, np.float32),
        "phi": phi,
        "theta": np.full(shape, 90.0, np.float32),
        "psi": np.full(shape, 15.0, np.float32),
        "defocus_offset": RNG.uniform(-500, 500, shape).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Reference CTF on the optics group
# ---------------------------------------------------------------------------


def test_optics_fields_match_the_table() -> None:
    assert set(OpticsGroup.model_fields) == set(OPTICS_GROUPS.column_names)


def test_reference_defocus_needs_its_pair_and_angle() -> None:
    with pytest.raises(ValueError, match="go together"):
        OpticsGroup(name="g", defocus_u=1e4)
    with pytest.raises(ValueError, match="astigmatism_angle"):
        OpticsGroup(name="g", defocus_u=1e4, defocus_v=1e4)


def test_absolute_ctf_adds_offsets_to_the_reference() -> None:
    particles = ParticleSet(3, micrographs=[MIC], optics_groups=[OPTICS])
    particles["source/micrograph"] = ["mic_1"] * 3
    particles["ctf"] = {
        "defocus_offset": [0.0, -200.0, 150.0],
        "astigmatism_offset": [0.0, 0.0, 50.0],
        "astigmatism_angle": [np.nan, 45.0, np.nan],
    }
    ctf = particles.absolute_ctf()
    np.testing.assert_array_equal(ctf["defocus_u"], [12000.0, 11800.0, 12200.0])
    np.testing.assert_array_equal(ctf["defocus_v"], [11000.0, 10800.0, 11150.0])
    np.testing.assert_array_equal(ctf["astigmatism_angle"], [30.0, 45.0, 30.0])
    np.testing.assert_array_equal(ctf["phase_shift"], [0.0] * 3)
    assert particles.check() == []


def test_without_a_reference_offsets_are_absolute() -> None:
    bare = OPTICS.model_copy(
        update={"defocus_u": None, "defocus_v": None, "astigmatism_angle": None}
    )
    particles = ParticleSet(2, micrographs=[MIC], optics_groups=[bare])
    particles["source/micrograph"] = ["mic_1"] * 2
    particles["ctf"] = {"defocus_offset": [9000.0, 9500.0]}
    np.testing.assert_array_equal(particles.absolute_ctf()["defocus_u"], [9000, 9500])
    # No angle from the particle or its group.
    assert [p.where for p in particles.check()] == ["/particles/ctf"]


def test_reference_ctf_round_trips(tmp_path: Path) -> None:
    particles = ParticleSet(1, micrographs=[MIC], optics_groups=[OPTICS])
    particles["source/micrograph"] = ["mic_1"]
    particles["ctf"] = {"defocus_offset": [100.0]}
    particles.write(tmp_path / "p.h5")
    back = emdata.read(tmp_path / "p.h5")
    assert back.optics_groups["mic_1"] == OPTICS

    maps = MicrographMaps(
        MIC, OPTICS, template_match_fieldsets(GRID, result_fields({}))
    )
    maps.write(tmp_path / "m.h5")
    with EMFile.open(tmp_path / "m.h5") as f:
        assert f.maps()["mic_1"].optics == OPTICS


# ---------------------------------------------------------------------------
# Sparse fieldsets
# ---------------------------------------------------------------------------


def test_support_helpers() -> None:
    mask = np.zeros(GRID.shape, bool)
    mask[5, 5] = True
    index = support_from_mask(mask, dilate=1, grid=GRID)
    assert index.dtype == np.int32
    rows, cols = np.unravel_index(index, GRID.shape)
    assert set(zip(rows.tolist(), cols.tolist(), strict=True)) == {
        (r, c) for r in (4, 5, 6) for c in (4, 5, 6)
    }
    around = support_around(GRID, [0, 10], [0, 10], (1, 2))
    assert len(around) == 2 * 3 + 3 * 5  # the corner window is clipped
    assert np.all(np.diff(around) > 0)


@pytest.mark.parametrize("shuffle", [False, True])
def test_restrict_sample_and_read_region(shuffle: bool) -> None:
    fields = result_fields({})
    dense = FieldSet(GRID, {"phi": Field(fields["phi"], FieldMeta())})
    index = support_around(GRID, [10], [12], (3, 3))
    sparse = dense.restrict(index)
    if shuffle:  # unsorted indices are allowed on disk
        order = RNG.permutation(len(sparse.index))
        sparse = FieldSet(
            GRID,
            {"phi": Field(sparse.fields["phi"].values[order], FieldMeta())},
            index=np.asarray(sparse.index)[order],
        )
    assert sparse.support == "sparse"
    window = np.s_[7:14, 9:16]
    np.testing.assert_array_equal(
        sparse.read_region("phi", *window), dense.read_region("phi", *window)
    )
    outside = sparse.read_region("phi", slice(0, 2), slice(0, 2))
    assert np.isnan(outside).all()
    np.testing.assert_array_equal(
        sparse.sample("phi", [10, 0], [12, 0])[:1], fields["phi"][10, 12]
    )
    # Restricting a sparse fieldset keeps what it has of the new support.
    smaller = sparse.restrict(np.ravel_multi_index(([10, 0], [12, 0]), GRID.shape))
    assert len(smaller.index) == 1


def test_windowed_maps_keep_windows_of_chosen_fieldsets() -> None:
    fields = result_fields({})
    phi = FieldSet(GRID, {"phi": Field(fields["phi"], FieldMeta())})
    maps = MicrographMaps(
        MIC,
        OPTICS,
        {"template_match": phi, "ext.test": phi},
        scalars={"total_projections": 3},
    )
    window = maps.windowed([10], [12], (1, 1), fieldsets=["template_match"])
    assert list(window.fieldsets) == ["template_match"]
    kept = window.fieldsets["template_match"]
    assert kept.support == "sparse"
    assert len(kept.index) == 9
    np.testing.assert_array_equal(
        kept.read_region("phi", slice(9, 12), slice(11, 14)), fields["phi"][9:12, 11:14]
    )
    assert window.scalars == maps.scalars
    assert set(maps.windowed([0], [0], (0, 0)).fieldsets) == set(maps.fieldsets)


def test_integer_fields_are_compressed_floats_not(tmp_path: Path) -> None:
    labels = Field(np.zeros(GRID.shape, np.int8), FieldMeta())
    floats = Field(np.zeros(GRID.shape, np.float32), FieldMeta())
    maps = MicrographMaps(
        MIC, OPTICS, {"ext.test": FieldSet(GRID, {"l": labels, "f": floats})}
    )
    maps.write(tmp_path / "m.h5")
    with h5py.File(tmp_path / "m.h5") as f:
        node = f["maps/mic_1/fieldsets/ext.test"]
        assert node["l"].compression == "gzip"
        assert node["f"].compression is None


def test_arrays_round_trip_and_extension_names_are_checked(tmp_path: Path) -> None:
    table = np.linspace(0, 180, 50)
    maps = MicrographMaps(
        MIC,
        OPTICS,
        template_match_fieldsets(GRID, result_fields({})),
        arrays={"ext.panther_em.theta_deg": table},
    )
    maps.write(tmp_path / "m.h5")
    with EMFile.open(tmp_path / "m.h5") as f:
        np.testing.assert_array_equal(
            f.maps()["mic_1"].arrays["ext.panther_em.theta_deg"][()], table
        )
    assert validate(tmp_path / "m.h5").ok

    bad = MicrographMaps(MIC, OPTICS, {"ext.Bad-Name": FieldSet(GRID, {})})
    bad.write(tmp_path / "bad.h5")
    assert not validate(tmp_path / "bad.h5").ok


# ---------------------------------------------------------------------------
# Template-matching results
# ---------------------------------------------------------------------------


def test_dense_and_sparse_results_agree_at_peaks(tmp_path: Path) -> None:
    fields = result_fields({(10, 12): 9.0, (25, 30): 8.0})
    dense = MicrographMaps(MIC, OPTICS, template_match_fieldsets(GRID, fields))
    spec = SparseSpec(z_threshold=7.5, z_margin=0.5, dilate=2)
    sparse = MicrographMaps(
        MIC, OPTICS, template_match_fieldsets(GRID, fields, sparse=spec)
    )
    assert set(sparse.fieldsets) == {FIELDSET, SPARSE_FIELDSET}
    assert set(sparse.fieldsets[FIELDSET].fields) == {"score", "z_score"}
    assert len(sparse.fieldsets[SPARSE_FIELDSET].index) == 2 * 25

    rows, cols = [10, 25], [12, 30]
    for name in ("phi", "defocus_offset", "std"):
        np.testing.assert_array_equal(
            field_values(sparse, name, rows, cols),
            field_values(dense, name, rows, cols),
        )
    # Unstored std reads as LARGE_STD, so a z-score there is 0.
    assert field_values(sparse, "std", [0], [0])[0] == LARGE_STD

    picks = particles_from_maps(sparse, rows, cols)
    assert picks.n == 2
    np.testing.assert_array_equal(picks.position["y"], [14.0, 29.0])
    np.testing.assert_array_equal(picks.template_match["z_score"], [9.0, 8.0])
    np.testing.assert_array_equal(picks.pose["phi"], fields["phi"][rows, cols])
    np.testing.assert_allclose(
        picks.absolute_ctf()["defocus_u"],
        12000.0 + fields["defocus_offset"][rows, cols],
    )

    write_file(tmp_path / "result.h5", particles=picks, maps=[sparse])
    report = validate(tmp_path / "result.h5")
    assert report.ok, report
    with EMFile.open(tmp_path / "result.h5") as f:
        back = f.maps()["mic_1"]
        np.testing.assert_array_equal(
            field_values(back, "phi", rows, cols), fields["phi"][rows, cols]
        )


def test_fieldsets_need_the_standard_fields() -> None:
    fields = result_fields({})
    del fields["std"]
    with pytest.raises(SchemaError, match=r"missing \['std'\]"):
        template_match_fieldsets(GRID, fields)


# ---------------------------------------------------------------------------
# Leopard-EM tables in memory
# ---------------------------------------------------------------------------


def test_leopard_dataframe_round_trip() -> None:
    fields = result_fields({(10, 12): 9.0})
    maps = MicrographMaps(MIC, OPTICS, template_match_fieldsets(GRID, fields))
    picks = particles_from_maps(maps, [10], [12])
    picks.micrographs.update("mic_1", path="mic_1.mrc")
    picks.provenance = picks.provenance.model_copy(
        update={"config": {"original_template_size": list(TEMPLATE)}}
    )
    frame = leopard_em.to_dataframe(picks)
    assert frame["pos_y"].iloc[0] == 10
    assert frame["defocus_u"].iloc[0] == 12000.0
    assert frame["relative_defocus"].iloc[0] == fields["defocus_offset"][10, 12]

    back = leopard_em.from_dataframe(frame, template_shape=TEMPLATE)
    pd.testing.assert_frame_equal(leopard_em.to_dataframe(back), frame)
    # Leopard-EM always has phase_shift and ctf_B_factor columns (0 when unset).
    assert back.optics_groups["mic_1"] == OPTICS.model_copy(
        update={"phase_shift": 0.0, "b_factor": 0.0}
    )
