from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from emdata import (
    ColumnGroup,
    EMFile,
    Field,
    FieldMeta,
    FieldSet,
    Grid,
    MicrographMaps,
    MicrographRef,
    ParticleSet,
    write_file,
)
from emdata.__main__ import main
from emdata.conventions.vocabulary import ScoreKind
from emdata.io import write_column
from emdata.provenance import Provenance
from emdata.validate import Report, Severity, validate

MICS = [
    MicrographRef(name=f"mic_{i}", height=64, width=80, pixel_size=1.06) for i in (7, 8)
]
SCORE = FieldMeta(score_kind=ScoreKind.Z_SCORE, higher_is_better=True)


def particles() -> ParticleSet:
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
            ColumnGroup.create("ext.leopard_em", {"zeta": [5, 4, 3, 2, 1]}),
        ],
        ids=[100, 101, 102, 103, 104],
        tables=[
            MicrographRef.to_table(MICS),
            ColumnGroup.create(
                "optics",
                {
                    "voltage": [300.0],
                    "spherical_aberration": [2.7],
                    "amplitude_contrast": [0.07],
                    "pixel_size": [1.06],
                    "image_size": np.ma.MaskedArray([256], mask=[True]),
                },
                table=True,
            ),
        ],
    )


def maps(micrograph: MicrographRef = MICS[0]) -> MicrographMaps:
    grid = Grid.valid_correlation(micrograph, (8, 8))
    dense = FieldSet(grid, {"z_score": Field(np.zeros(grid.shape, np.float32), SCORE)})
    sparse = FieldSet(
        grid,
        {"z_score": Field(np.array([7.5, 8.0], np.float32), SCORE)},
        index=np.array([3, 40]),
    )
    return MicrographMaps(
        micrograph,
        {"match_template": dense, "kept": sparse},
        provenance=Provenance(producer="leopard_em"),
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    out = tmp_path / "run.h5"
    write_file(out, particles=particles(), maps=[maps()])
    return out


def corrupted(path: Path, mutate: Callable[[h5py.File], object]) -> Report:
    with h5py.File(path, "r+") as file:
        mutate(file)
    return validate(path)


def messages(report: Report) -> list[tuple[str, str]]:
    return [(i.path, i.message) for i in report.issues]


def assert_reports(report: Report, path: str, text: str) -> None:
    assert not report.ok
    assert any(p == path and text in m for p, m in messages(report)), str(report)


# ---------------------------------------------------------------------------
# Valid files
# ---------------------------------------------------------------------------


def test_valid_file_has_no_issues(path: Path) -> None:
    report = validate(path)
    assert report.ok
    assert report.issues == ()
    assert str(report).endswith("valid")


def test_emfile_validate(path: Path) -> None:
    with EMFile.open(path) as f:
        assert f.validate().ok


def test_maps_only_and_particles_only_files_are_valid(tmp_path: Path) -> None:
    maps().write(tmp_path / "maps.h5")
    particles().write(tmp_path / "particles.h5")
    assert validate(tmp_path / "maps.h5").ok
    assert validate(tmp_path / "particles.h5").ok


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


def test_not_hdf5(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.h5"
    bogus.write_text("not hdf5")
    assert_reports(validate(bogus), "/", "cannot open as HDF5")


def test_not_emdata(path: Path) -> None:
    report = corrupted(path, lambda f: f.attrs.__delitem__("spec"))
    assert messages(report) == [("/", f"{path} is not an emdata file")]


def test_newer_major_version_stops_validation(path: Path) -> None:
    report = corrupted(path, lambda f: f.attrs.__setitem__("spec_version", "9.0.0"))
    assert len(report.issues) == 1
    assert_reports(report, "/", "upgrade emdata")


def test_unknown_root_member_is_a_warning(path: Path) -> None:
    report = corrupted(path, lambda f: f.create_group("scratch"))
    assert report.ok
    assert [(i.path, i.severity) for i in report.issues] == [
        ("/scratch", Severity.WARNING)
    ]


# ---------------------------------------------------------------------------
# Particle groups
# ---------------------------------------------------------------------------


def replace_column(
    file: h5py.File, path: str, values: np.ndarray, units: str = "pixel"
) -> None:
    parent, name = path.rsplit("/", 1)
    del file[path]
    write_column(file[parent], name, values, attrs={"units": units})


@pytest.mark.parametrize(
    ("mutate", "where", "text"),
    [
        pytest.param(
            lambda f: f["particles/pose"].attrs.__setitem__("units", "radian"),
            "/particles/pose",
            "units = 'radian' (canonical: 'degree')",
            id="non-canonical descriptor",
        ),
        pytest.param(
            lambda f: f["particles/ctf"].attrs.__delitem__("convention"),
            "/particles/ctf",
            "no 'convention' descriptor",
            id="missing descriptors",
        ),
        pytest.param(
            lambda f: f["particles/ext.leopard_em"].attrs.__setitem__(
                "convention", "nonsense"
            ),
            "/particles/ext.leopard_em",
            "unknown convention 'nonsense'",
            id="undeclared extension convention",
        ),
        pytest.param(
            lambda f: f["particles/position"].__delitem__("x"),
            "/particles/position",
            "missing required columns ['x']",
            id="missing column",
        ),
        pytest.param(
            lambda f: write_column(f["particles/pose"], "tilt", np.zeros(5)),
            "/particles/pose",
            "columns ['tilt'] are not in the schema",
            id="unknown column",
        ),
        pytest.param(
            lambda f: replace_column(
                f, "particles/position/x", np.zeros(5, np.float32)
            ),
            "/particles/position/x",
            "stored as 1D float32, expected 1D float64",
            id="wrong dtype",
        ),
        pytest.param(
            lambda f: replace_column(f, "particles/pose/phi", np.zeros(5), "radian"),
            "/particles/pose/phi",
            "has units 'radian', expected 'degree'",
            id="wrong units",
        ),
        pytest.param(
            lambda f: replace_column(f, "particles/pose/psi", np.zeros(4), "degree"),
            "/particles/pose/psi",
            "has 4 rows, expected 5",
            id="wrong length",
        ),
        pytest.param(
            lambda f: f["particles"].create_group("picks"),
            "/particles/picks",
            "neither a standard group nor ext.<namespace>",
            id="unknown group",
        ),
        pytest.param(
            lambda f: f.__delitem__("optics"),
            "/particles",
            "requires table '/optics'",
            id="missing dependency",
        ),
        pytest.param(
            lambda f: f["particles"].attrs.__setitem__("n", 3),
            "/particles",
            "attribute n = 3 but id has 5 rows",
            id="wrong n",
        ),
        pytest.param(
            lambda f: f["particles/id"].__setitem__(1, 100),
            "/particles/id",
            "duplicate ids: 1",
            id="duplicate ids",
        ),
        pytest.param(
            lambda f: replace_column(
                f, "particles/id", np.arange(5, dtype=np.int64), "dimensionless"
            ),
            "/particles/id",
            "expected 1D uint64",
            id="signed ids",
        ),
        pytest.param(
            lambda f: f["particles/source/micrograph"].__setitem__(0, 2),
            "/particles",
            "source/micrograph must index rows of /micrographs (0..1)",
            id="reference out of range",
        ),
        pytest.param(
            lambda f: f["provenance"].__setitem__((), "{not json"),
            "/provenance",
            "Invalid JSON",
            id="bad provenance",
        ),
    ],
)
def test_particle_problems(
    path: Path, mutate: Callable[[h5py.File], object], where: str, text: str
) -> None:
    assert_reports(corrupted(path, mutate), where, text)


def test_every_problem_is_reported(path: Path) -> None:
    def mutate(f: h5py.File) -> None:
        f["particles/pose"].attrs["units"] = "radian"
        del f["particles/position/x"]
        f["particles/id"][1] = 100

    paths = {p for p, _ in messages(corrupted(path, mutate))}
    assert paths == {"/particles/pose", "/particles/position", "/particles/id"}


def test_column_order_mismatch_is_a_warning(path: Path) -> None:
    report = corrupted(
        path, lambda f: f["particles/pose"].attrs.__setitem__("column-order", ["phi"])
    )
    assert report.ok
    assert messages(report) == [
        ("/particles/pose", "column-order does not list exactly the stored columns")
    ]


def test_duplicate_micrograph_names(path: Path) -> None:
    def mutate(f: h5py.File) -> None:
        f["micrographs/name"][1] = "mic_7"

    assert_reports(
        corrupted(path, mutate), "/micrographs", "names ['mic_7'] are not unique"
    )


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "where", "text"),
    [
        pytest.param(
            lambda f: f["maps/mic_7"].attrs.__setitem__("height", 128),
            "/maps/mic_7",
            "disagrees with the /micrographs row",
            id="disagrees with table",
        ),
        pytest.param(
            lambda f: f["maps"].move("mic_7", "mic_9"),
            "/maps/mic_9",
            "holds the maps of micrograph 'mic_7'",
            id="entry name",
        ),
        pytest.param(
            lambda f: f["maps/mic_7"].attrs.__setitem__("kind", "other"),
            "/maps/mic_7",
            "is not a micrograph maps entry",
            id="wrong kind",
        ),
        pytest.param(
            lambda f: f["maps/mic_7/fieldsets/match_template"].attrs.__setitem__(
                "grid_shape", [10, 10]
            ),
            "/maps/mic_7/fieldsets/match_template",
            "expected (10, 10)",
            id="field shape",
        ),
        pytest.param(
            lambda f: f["maps/mic_7/fieldsets/kept/index"].__setitem__(1, 10**6),
            "/maps/mic_7/fieldsets/kept",
            "sparse index lies outside the grid",
            id="sparse index range",
        ),
        pytest.param(
            lambda f: f["maps/mic_7/fieldsets/kept"].__delitem__("index"),
            "/maps/mic_7/fieldsets/kept",
            "support 'sparse' disagrees with index",
            id="sparse without index",
        ),
        pytest.param(
            lambda f: f["maps/mic_7/fieldsets/kept/z_score"].attrs.__setitem__(
                "role", "label"
            ),
            "/maps/mic_7/fieldsets/kept",
            "class_names",
            id="bad field metadata",
        ),
        pytest.param(
            lambda f: f["maps/mic_7"].__delitem__("provenance"),
            "/maps/mic_7",
            "missing provenance",
            id="missing provenance",
        ),
    ],
)
def test_maps_problems(
    path: Path, mutate: Callable[[h5py.File], object], where: str, text: str
) -> None:
    assert_reports(corrupted(path, mutate), where, text)


def test_unlisted_field_is_a_warning(path: Path) -> None:
    report = corrupted(
        path,
        lambda f: f["maps/mic_7/fieldsets/match_template"].create_dataset(
            "extra", data=np.zeros(3)
        ),
    )
    assert report.ok
    assert messages(report) == [
        (
            "/maps/mic_7/fieldsets/match_template",
            "['extra'] not in column-order; readers skip them",
        )
    ]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_command_line(path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(path)]) == 0
    assert capsys.readouterr().out.strip() == f"{path}: valid"

    with h5py.File(path, "r+") as f:
        f["particles/pose"].attrs["units"] = "radian"
    assert main(["validate", str(path)]) == 1
    out = capsys.readouterr().out
    assert "1 errors, 0 warnings" in out
    assert "error: /particles/pose:" in out
