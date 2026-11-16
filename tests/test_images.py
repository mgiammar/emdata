from __future__ import annotations

from pathlib import Path

import mrcfile
import numpy as np
import pytest
import starfile

from emdata import EMFile, OpticsGroup, ParticleSet, extract, write_stacks
from emdata.converters import relion
from emdata.errors import MissingGroupError, SchemaError
from emdata.images import RAW_MICROGRAPH, Padding
from emdata.metadata import Tristate
from emdata.micrographs import MicrographRef

PIXEL = 1.5
SHAPE = (40, 50)  # (height, width) of each synthetic micrograph


def write_micrograph(path: Path, offset: float = 0.0) -> np.ndarray:
    """Micrograph whose every pixel value is unique: 1000 * row + column."""
    rows, columns = np.indices(SHAPE)
    data = (1000.0 * rows + columns + offset).astype(np.float32)
    mrcfile.write(path, data, overwrite=True)
    return data


def make_set(
    tmp_path: Path,
    x: list[float],
    y: list[float],
    *,
    micrograph: list[int] | None = None,
    shift: tuple[list[float], list[float]] | None = None,
    refs: list[MicrographRef] | None = None,
    pixel_sizes: dict[str, float | None] | None = None,
) -> ParticleSet:
    """Particles on micrographs ``refs`` (default mic_a, mic_b in group "og")."""
    if refs is None:
        refs = []
        for i, name in enumerate(("mic_a", "mic_b")):
            write_micrograph(tmp_path / f"{name}.mrc", offset=0.5 * i)
            refs.append(MicrographRef(name=name, optics_group="og", path=f"{name}.mrc"))
    groups = [
        OpticsGroup(
            name=name,
            voltage=300.0,
            spherical_aberration=2.7,
            amplitude_contrast=0.07,
            pixel_size=size,
        )
        for name, size in (pixel_sizes or {"og": PIXEL}).items()
    ]
    n = len(x)
    particles = ParticleSet(
        ids=np.arange(n) + 10, micrographs=refs, optics_groups=groups
    )
    particles["source/micrograph"] = [refs[i].name for i in micrograph or [0] * n]
    particles["position"] = {"x": x, "y": y}
    if shift is not None:
        particles["shift"] = {"x": shift[0], "y": shift[1]}
    return particles


def centers(particles: ParticleSet) -> np.ndarray:
    pixel = particles.micrograph_pixel_sizes()
    x, y = particles["position/x"], particles["position/y"]
    if particles.has("shift"):
        x, y = x + particles["shift/x"] / pixel, y + particles["shift/y"] / pixel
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
    assert boxed.image.meta == RAW_MICROGRAPH
    assert boxed.image.meta.assumed


def test_image_columns_and_micrograph_shapes(tmp_path: Path) -> None:
    particles = make_set(tmp_path, [10.0, 25], [12.0, 20], micrograph=[0, 1])
    boxed = extract(particles, 16, root=tmp_path)

    assert boxed["image/size"].tolist() == [16, 16]
    assert boxed["image/pixel_size"].tolist() == [PIXEL, PIXEL]
    assert [r.shape for r in boxed.micrographs] == [SHAPE, SHAPE]
    assert all(r.height is None for r in particles.micrographs)  # input unchanged
    assert boxed.check() == []


def test_image_pixel_size_is_each_micrographs(tmp_path: Path) -> None:
    write_micrograph(tmp_path / "a.mrc")
    write_micrograph(tmp_path / "b.mrc")
    refs = [
        MicrographRef(name="a", optics_group="g1", path="a.mrc"),
        MicrographRef(name="b", optics_group="g2", path="b.mrc"),
    ]
    particles = make_set(
        tmp_path,
        [10.0, 20, 30],
        [10.0] * 3,
        micrograph=[0, 1, 0],
        refs=refs,
        pixel_sizes={"g1": 1.0, "g2": 2.0},
    )
    boxed = extract(particles, 8, root=tmp_path)
    assert boxed["image/pixel_size"].tolist() == [1.0, 2.0, 1.0]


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


def test_extraction_needs_micrograph_pixel_sizes(tmp_path: Path) -> None:
    unknown = make_set(tmp_path, [10.0], [12.0], pixel_sizes={"og": None})
    with pytest.raises(SchemaError, match="pixel size"):
        extract(unknown, 8, root=tmp_path)
    no_group = make_set(tmp_path, [10.0], [12.0])
    no_group.micrographs.update("mic_a", optics_group=None)
    with pytest.raises(SchemaError, match="pixel size"):
        extract(no_group, 8, root=tmp_path)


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
    refs = [MicrographRef(name="f", optics_group="og", path="f.mrc", y_flipped=True)]
    boxed = extract(make_set(tmp_path, [10.0], [5.0], refs=refs), 4, root=tmp_path)
    assert boxed.images()[0, 2, 2] == 1000.0 * (SHAPE[0] - 1 - 5) + 10


def test_micrograph_problems(tmp_path: Path) -> None:
    write_micrograph(tmp_path / "m.mrc")
    wrong = [
        MicrographRef(name="m", optics_group="og", height=10, width=10, path="m.mrc")
    ]
    with pytest.raises(SchemaError, match="but /micrographs says"):
        extract(make_set(tmp_path, [5.0], [5.0], refs=wrong), 4, root=tmp_path)

    no_path = [MicrographRef(name="m", optics_group="og")]
    with pytest.raises(SchemaError, match="has no path"):
        extract(make_set(tmp_path, [5.0], [5.0], refs=no_path), 4, root=tmp_path)


def test_relative_paths_resolve_against_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    particles = make_set(tmp_path, [10.0], [12.0])
    monkeypatch.chdir(tmp_path)
    assert extract(particles, 4).images()[0, 2, 2] == 12010.0


def test_stated_image_state_and_existing_stacks_are_replaced(tmp_path: Path) -> None:
    state = RAW_MICROGRAPH.model_copy(
        update={"dose_weighted": Tristate.TRUE, "assumed": False}
    )
    stacked = write_stacks(
        extract(make_set(tmp_path, [10.0], [12.0]), 4, root=tmp_path), tmp_path / "s"
    )
    boxed = extract(stacked, 6, root=tmp_path, image=state)

    assert "path" not in boxed.image
    assert boxed.images().shape == (1, 6, 6)
    assert boxed.image.meta == state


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
    assert stacked.image.meta == boxed.image.meta
    np.testing.assert_array_equal(stacked.images(), boxed.images())
    np.testing.assert_array_equal(stacked.images([3, 0]), boxed.images()[[3, 0]])

    with mrcfile.open(tmp_path / "stacks" / "mic_a.mrcs") as mrc:
        assert mrc.is_image_stack()
        assert mrc.voxel_size.x == pytest.approx(PIXEL)
    assert not list((tmp_path / "stacks").glob(".*"))  # no temporary files left


def test_single_image_stack_and_mixed_shapes(tmp_path: Path) -> None:
    mrcfile.write(tmp_path / "one.mrc", np.ones((4, 4), dtype=np.float32))
    mrcfile.write(tmp_path / "two.mrcs", np.zeros((2, 5, 5), dtype=np.float32))
    particles = ParticleSet(2)
    particles.set_group(
        "image", {"path": ["one.mrc", "two.mrcs"], "index": [0, 1]}, RAW_MICROGRAPH
    )

    assert particles.images([0], root=tmp_path).shape == (1, 4, 4)
    with pytest.raises(SchemaError, match="differ in shape"):
        particles.images(root=tmp_path)
    particles["image/index"] = [3, 1]
    with pytest.raises(SchemaError, match="out of range"):
        particles.images([0], root=tmp_path)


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
    particles = ParticleSet(2)
    particles.set_group(
        "image", {"pixel_size": [2.0] * 2, "size": [4] * 2}, RAW_MICROGRAPH
    )
    particles["arrays/image"] = stack
    stacked = write_stacks(particles, tmp_path)

    assert stacked.image["path"].tolist() == [str(tmp_path / "particles.mrcs")] * 2
    assert stacked.images().dtype == np.float32
    np.testing.assert_array_equal(stacked.images(), stack)
    with mrcfile.open(tmp_path / "particles.mrcs") as mrc:
        assert mrc.voxel_size.x == pytest.approx(2.0)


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
    assert back["image/pixel_size"].tolist() == [PIXEL] * 3
