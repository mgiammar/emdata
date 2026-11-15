from __future__ import annotations

from pathlib import Path

import mrcfile
import numpy as np
import pytest
import starfile

from emdata import ColumnGroup, EMFile, ParticleSet, extract, write_stacks
from emdata.conventions import vocabulary as v
from emdata.converters import relion
from emdata.errors import MissingGroupError, SchemaError
from emdata.images import RAW_MICROGRAPH, Padding
from emdata.micrographs import MicrographRef

PIXEL = 1.5
SHAPE = (40, 50)  # (height, width) of each synthetic micrograph


def write_micrograph(path: Path, offset: float = 0.0) -> np.ndarray:
    """Micrograph whose every pixel value is unique: 1000 * row + column."""
    rows, columns = np.indices(SHAPE)
    data = (1000.0 * rows + columns + offset).astype(np.float32)
    mrcfile.write(path, data)
    return data


def make_set(
    tmp_path: Path,
    x: list[float],
    y: list[float],
    *,
    micrograph: list[int] | None = None,
    shift: tuple[list[float], list[float]] | None = None,
    with_optics: bool = True,
    refs: list[MicrographRef] | None = None,
) -> ParticleSet:
    n = len(x)
    if refs is None:
        refs = []
        for i, name in enumerate(("mic_a", "mic_b")):
            write_micrograph(tmp_path / f"{name}.mrc", offset=0.5 * i)
            refs.append(MicrographRef(name=name, pixel_size=PIXEL, path=f"{name}.mrc"))
    groups = [
        ColumnGroup.create("source", {"micrograph": micrograph or [0] * n}),
        ColumnGroup.create("position", {"x": x, "y": y}),
    ]
    tables = [MicrographRef.to_table(refs)]
    if with_optics:
        groups.append(ColumnGroup.create("optics", {"group": [0] * n}))
        tables.append(
            ColumnGroup.create(
                "optics",
                {
                    "voltage": [300.0],
                    "spherical_aberration": [2.7],
                    "amplitude_contrast": [0.07],
                    "pixel_size": [PIXEL],
                    "image_size": np.ma.masked_all(1, dtype=np.int64),
                },
                table=True,
            )
        )
    if shift is not None:
        groups.append(ColumnGroup.create("shift", {"x": shift[0], "y": shift[1]}))
    return ParticleSet.create(groups, ids=np.arange(n) + 10, tables=tables)


def centers(particles: ParticleSet) -> np.ndarray:
    x, y = particles.position["x"], particles.position["y"]
    if particles.has("shift"):
        refs = MicrographRef.from_table(particles.table("micrographs"))
        pixel = np.array([r.pixel_size for r in refs])[particles.source["micrograph"]]
        x, y = x + particles.shift["x"] / pixel, y + particles.shift["y"] / pixel
    return np.stack([x, y], axis=1)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box", [8, 9])
def test_box_center_pixel_is_the_particle(tmp_path: Path, box: int) -> None:
    particles = make_set(tmp_path, [10.0, 25, 30], [12.0, 20, 25], micrograph=[0, 1, 0])
    boxed = extract(particles, box, root=tmp_path)

    images = boxed.images()
    assert images.shape == (3, box, box)
    assert images.dtype == np.float32
    # value = 1000 * row + column (+ 0.5 on mic_b) at the box center pixel N // 2
    np.testing.assert_array_equal(
        images[:, box // 2, box // 2], [12010.0, 20025.5, 25030.0]
    )
    mic = mrcfile.read(tmp_path / "mic_a.mrc")
    np.testing.assert_array_equal(
        images[0], mic[12 - box // 2 : 12 - box // 2 + box, 10 - box // 2 :][:, :box]
    )
    assert boxed.ids.tolist() == [10, 11, 12]
    assert not boxed.has("shift")  # integer positions: nothing to keep
    assert boxed.image.convention == RAW_MICROGRAPH
    assert boxed.provenance.history[-1].parameters["image_state_assumed"] is True


def test_optics_and_micrographs_are_updated(tmp_path: Path) -> None:
    particles = make_set(tmp_path, [10.0, 25], [12.0, 20], micrograph=[0, 1])
    boxed = extract(particles, 16, root=tmp_path)

    optics = boxed.table("optics")
    assert optics["image_size"].tolist() == [16]
    assert optics["pixel_size"].tolist() == [PIXEL]
    refs = MicrographRef.from_table(boxed.table("micrographs"))
    assert [r.shape for r in refs] == [SHAPE, SHAPE]


def test_optics_groups_split_by_micrograph_pixel_size(tmp_path: Path) -> None:
    write_micrograph(tmp_path / "a.mrc")
    write_micrograph(tmp_path / "b.mrc")
    refs = [
        MicrographRef(name="a", pixel_size=1.0, path="a.mrc"),
        MicrographRef(name="b", pixel_size=2.0, path="b.mrc"),
    ]
    particles = make_set(
        tmp_path, [10.0, 20, 30], [10.0] * 3, micrograph=[0, 1, 0], refs=refs
    )
    boxed = extract(particles, 8, root=tmp_path)

    assert boxed.table("optics")["pixel_size"].tolist() == [1.0, 2.0]
    assert boxed.optics["group"].tolist() == [0, 1, 0]


def test_subpixel_positions_are_kept_as_shift(tmp_path: Path) -> None:
    particles = make_set(tmp_path, [10.3, 20.5, 30.0], [12.7, 19.5, 25.0])
    boxed = extract(particles, 8, root=tmp_path)

    assert boxed.position["x"].tolist() == [10.0, 21.0, 30.0]  # half rounds up
    assert boxed.position["y"].tolist() == [13.0, 20.0, 25.0]
    np.testing.assert_allclose(centers(boxed), centers(particles), atol=1e-12)


def test_existing_shift_is_updated_or_recentered(tmp_path: Path) -> None:
    shift = ([3.0, -4.5], [0.0, 6.2])  # Angstrom
    particles = make_set(tmp_path, [10.0, 20.4], [12.0, 20.0], shift=shift)

    kept = extract(particles, 8, root=tmp_path)
    assert kept.position["x"].tolist() == [10.0, 20.0]
    assert kept.shift["x"][0] == 3.0  # untouched where the position was integral
    np.testing.assert_allclose(centers(kept), centers(particles), atol=1e-12)

    moved = extract(particles, 8, root=tmp_path, recenter=True)
    np.testing.assert_array_equal(
        moved.position["x"], np.floor(centers(particles)[:, 0] + 0.5)
    )
    assert np.all(np.abs(moved.shift["x"] / PIXEL) <= 0.5)
    np.testing.assert_allclose(centers(moved), centers(particles), atol=1e-12)


def test_subpixel_positions_need_optics_and_pixel_size(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match="optics"):
        extract(make_set(tmp_path, [10.5], [12.0], with_optics=False), 8, root=tmp_path)

    write_micrograph(tmp_path / "c.mrc")
    unknown = [MicrographRef(name="c", path="c.mrc")]
    with pytest.raises(SchemaError, match="pixel size"):
        extract(
            make_set(tmp_path, [10.5], [12.0], refs=unknown, with_optics=False),
            8,
            root=tmp_path,
        )
    # Integral positions need neither.
    boxed = extract(
        make_set(tmp_path, [10.0], [12.0], refs=unknown, with_optics=False),
        8,
        root=tmp_path,
    )
    assert boxed.images().shape == (1, 8, 8)


@pytest.mark.parametrize("padding", ["reflect", "edge", "mean", "constant"])
def test_edge_boxes_are_padded(tmp_path: Path, padding: Padding) -> None:
    particles = make_set(tmp_path, [1.0, 48.0], [2.0, 38.0])
    boxed = extract(particles, 10, root=tmp_path, padding=padding, fill=-1.0)

    mic = mrcfile.read(tmp_path / "mic_a.mrc")
    if padding == "constant":
        padded = np.pad(mic, ((3, 3), (4, 3)), constant_values=-1.0)
    else:
        padded = np.pad(mic, ((3, 3), (4, 3)), mode=padding)
    expected = [
        padded[2 - 5 + 3 : 2 + 5 + 3, 1 - 5 + 4 : 1 + 5 + 4],
        padded[38 - 5 + 3 : 38 + 5 + 3, 48 - 5 + 4 : 48 + 5 + 4],
    ]
    np.testing.assert_array_equal(boxed.images(), expected)
    assert boxed.provenance.history[-1].parameters["n_padded"] == 2


def test_default_padding_is_reflect(tmp_path: Path) -> None:
    boxed = extract(make_set(tmp_path, [0.0], [20.0]), 4, root=tmp_path)
    np.testing.assert_array_equal(boxed.images()[0, 2, :2], [20002.0, 20001.0])


def test_edge_boxes_can_raise(tmp_path: Path) -> None:
    particles = make_set(tmp_path, [1.0, 25.0], [20.0, 20.0])
    with pytest.raises(SchemaError, match="1 boxes cross the edge"):
        extract(particles, 8, root=tmp_path, bounds="error")


def test_y_flipped_micrograph(tmp_path: Path) -> None:
    write_micrograph(tmp_path / "f.mrc")
    refs = [MicrographRef(name="f", pixel_size=PIXEL, path="f.mrc", y_flipped=True)]
    boxed = extract(make_set(tmp_path, [10.0], [5.0], refs=refs), 4, root=tmp_path)
    assert boxed.images()[0, 2, 2] == 1000.0 * (SHAPE[0] - 1 - 5) + 10


def test_micrograph_problems(tmp_path: Path) -> None:
    write_micrograph(tmp_path / "m.mrc")
    wrong = [MicrographRef(name="m", height=10, width=10, path="m.mrc")]
    with pytest.raises(SchemaError, match="but /micrographs says"):
        extract(make_set(tmp_path, [5.0], [5.0], refs=wrong), 4, root=tmp_path)

    no_path = [MicrographRef(name="m", pixel_size=PIXEL)]
    with pytest.raises(SchemaError, match="has no path"):
        extract(make_set(tmp_path, [5.0], [5.0], refs=no_path), 4, root=tmp_path)


def test_relative_paths_resolve_against_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    particles = make_set(tmp_path, [10.0], [12.0])
    monkeypatch.chdir(tmp_path)
    assert extract(particles, 4).images()[0, 2, 2] == 12010.0


def test_stated_image_state_and_existing_stacks_are_replaced(tmp_path: Path) -> None:
    state = RAW_MICROGRAPH.model_copy(update={"dose_weighted": v.Tristate.TRUE})
    stacked = write_stacks(
        extract(make_set(tmp_path, [10.0], [12.0]), 4, root=tmp_path), tmp_path / "s"
    )
    boxed = extract(stacked, 6, root=tmp_path, image=state)

    assert "path" not in boxed.image
    assert boxed.images().shape == (1, 6, 6)
    assert boxed.image.convention == state
    assert boxed.provenance.history[-1].parameters["image_state_assumed"] is False


# ---------------------------------------------------------------------------
# Reading images and writing stacks
# ---------------------------------------------------------------------------


def test_write_stacks_and_read_them_back(tmp_path: Path) -> None:
    particles = make_set(
        tmp_path, [10.0, 25, 30, 12], [12.0, 20, 25, 30], micrograph=[1, 0, 1, 0]
    )
    boxed = extract(particles, 8, root=tmp_path)
    stacked = write_stacks(boxed, tmp_path / "stacks")

    assert "image" not in stacked.arrays
    assert stacked.image["path"].tolist() == [
        str(tmp_path / "stacks" / f"{n}.mrcs") for n in ("mic_b", "mic_a") * 2
    ]
    assert stacked.image["index"].tolist() == [0, 0, 1, 1]
    assert stacked.image.convention == boxed.image.convention
    np.testing.assert_array_equal(stacked.images(), boxed.images())
    np.testing.assert_array_equal(stacked.images([3, 0]), boxed.images()[[3, 0]])

    with mrcfile.open(tmp_path / "stacks" / "mic_a.mrcs") as mrc:
        assert mrc.is_image_stack()
        assert mrc.voxel_size.x == pytest.approx(PIXEL)
    assert not list((tmp_path / "stacks").glob(".*"))  # no temporary files left


def test_single_image_stack_and_mixed_shapes(tmp_path: Path) -> None:
    mrcfile.write(tmp_path / "one.mrc", np.ones((4, 4), dtype=np.float32))
    mrcfile.write(tmp_path / "two.mrcs", np.zeros((2, 5, 5), dtype=np.float32))
    image = ColumnGroup.create(
        "image", {"path": ["one.mrc", "two.mrcs"], "index": [0, 1]}, RAW_MICROGRAPH
    )
    particles = ParticleSet.create([image])

    assert particles.images([0], root=tmp_path).shape == (1, 4, 4)
    with pytest.raises(SchemaError, match="differ in shape"):
        particles.images(root=tmp_path)
    with pytest.raises(SchemaError, match="out of range"):
        ParticleSet.create(
            [
                ColumnGroup.create(
                    "image", {"path": ["one.mrc"], "index": [3]}, RAW_MICROGRAPH
                )
            ]
        ).images(root=tmp_path)


def test_images_from_file_read_only_selected_rows(tmp_path: Path) -> None:
    boxed = extract(
        make_set(tmp_path, [10.0, 25, 30], [12.0, 20, 25]), 8, root=tmp_path
    )
    boxed.write(tmp_path / "boxed.h5")

    with EMFile.open(tmp_path / "boxed.h5") as file:
        particles = file.particles()
        np.testing.assert_array_equal(particles.images([2, 0]), boxed.images()[[2, 0]])
        assert particles.select([1]).images().shape == (1, 8, 8)
        assert not particles.arrays["image"].is_loaded


def test_set_without_images(tmp_path: Path) -> None:
    particles = make_set(tmp_path, [10.0], [12.0])
    with pytest.raises(MissingGroupError):
        particles.images()
    with pytest.raises(MissingGroupError):
        write_stacks(particles, tmp_path)


def test_stacks_without_source(tmp_path: Path) -> None:
    stack = np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4)
    particles = ParticleSet.create(
        [ColumnGroup.create("image", {}, RAW_MICROGRAPH)], arrays={"image": stack}
    )
    stacked = write_stacks(particles, tmp_path)

    assert stacked.image["path"].tolist() == [str(tmp_path / "particles.mrcs")] * 2
    assert stacked.images().dtype == np.float32
    np.testing.assert_array_equal(stacked.images(), stack)


# ---------------------------------------------------------------------------
# RELION export
# ---------------------------------------------------------------------------


def test_relion_write_exports_embedded_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # RELION paths are relative to the project directory
    particles = make_set(tmp_path, [10.0, 25, 30], [12.0, 20, 25], micrograph=[0, 1, 0])
    boxed = extract(particles, 8)

    with pytest.raises(SchemaError, match="pass stacks="):
        relion.write(boxed, tmp_path / "particles.star")

    relion.write(boxed, "particles.star", stacks="Extract")
    star = starfile.read("particles.star")
    assert star["particles"]["rlnImageName"].tolist() == [
        "000001@Extract/mic_a.mrcs",
        "000001@Extract/mic_b.mrcs",
        "000002@Extract/mic_a.mrcs",
    ]
    assert star["optics"]["rlnImageSize"].tolist() == [8]

    back = relion.read("particles.star", image=RAW_MICROGRAPH)
    np.testing.assert_array_equal(back.images(), boxed.images())
