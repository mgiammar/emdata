"""Particle images: read embedded or MRC-referenced images, extract boxes, write stacks.

Boxes follow the canonical image convention: ``(row, column)`` axes with the particle
at pixel ``N // 2``. Relative paths in ``image/path`` and ``/micrographs`` are resolved
against ``root`` (default: the working directory).
"""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any, Literal

import mrcfile
import numpy as np
import numpy.typing as npt

from emdata.columns import ColumnGroup
from emdata.conventions import ImageConvention
from emdata.conventions.vocabulary import (
    Contrast,
    CtfApplied,
    Normalization,
    Tristate,
)
from emdata.errors import MissingGroupError, SchemaError
from emdata.io import Rows, atomic_path, row_indices
from emdata.micrographs import MicrographRef
from emdata.particles import ParticleSet
from emdata.provenance import Operation

__all__ = ["Bounds", "Padding", "extract", "read_images", "write_stacks"]

Bounds = Literal["pad", "error"]
Padding = Literal["reflect", "symmetric", "edge", "mean", "constant"]

# Raw micrograph pixels. NOTE: extraction does not normalize; background
# normalization, whitening and other preprocessing may be added as options later.
RAW_MICROGRAPH = ImageConvention(
    contrast=Contrast.DARK_PARTICLES,
    normalization=Normalization.NONE,
    ctf_applied=CtfApplied.NONE,
    whitened=Tristate.FALSE,
    dose_weighted=Tristate.UNKNOWN,
)
_STACK = "particles"  # stack name for particles without a source micrograph


def read_images(
    particles: ParticleSet,
    rows: Rows | None = None,
    *,
    root: str | os.PathLike[str] | None = None,
) -> npt.NDArray[Any]:
    """Return particle images of shape ``(n, h, w)``; see :meth:`ParticleSet.images`."""
    index = row_indices(slice(None) if rows is None else rows, particles.n)

    if "image" in particles.arrays:
        return particles.arrays["image"].take(index).to_numpy()

    image = particles.image
    paths = image.columns["path"].take(index).to_numpy().astype(str)
    numbers = image.columns["index"].take(index).to_numpy()
    blocks: list[tuple[npt.NDArray[np.intp], npt.NDArray[Any]]] = []

    for path in np.unique(paths):
        here = np.flatnonzero(paths == path)
        with mrcfile.mmap(_resolve(path, root), mode="r") as mrc:
            data = mrc.data[np.newaxis] if mrc.data.ndim == 2 else mrc.data
            wanted = numbers[here]
            if wanted.min() < 0 or wanted.max() >= len(data):
                raise SchemaError(f"image index out of range for {path} ({len(data)})")
            blocks.append((here, np.array(data[wanted])))

    return _assemble(blocks, len(index))


def extract(
    particles: ParticleSet,
    box_size: int,
    *,
    root: str | os.PathLike[str] | None = None,
    bounds: Bounds = "pad",
    padding: Padding = "reflect",
    fill: float = 0.0,
    recenter: bool = False,
    image: ImageConvention | None = None,
) -> ParticleSet:
    """Cut a square box around each particle from its micrograph.

    Notes
    -----
    Each box is centered on the nearest pixel to the particle; the remainder is added to
    ``shift`` so that ``position + shift`` is unchanged. Optics groups get the
    micrograph pixel size and ``box_size``, and micrographs their shape. Boxes are
    embedded as ``arrays/image``.

    Parameters
    ----------
    particles
        Particle set with ``source``, ``position`` and micrograph paths.
    box_size
        Box edge in micrograph pixels.
    root
        Directory that relative micrograph paths are relative to.
    bounds
        How to handle edges of micrograph, ``"pad"`` the micrograph or ``"error"``.
    padding
        ``numpy.pad`` mode; ``"mean"`` pads with row and column means.
    fill
        Value for ``padding="constant"``.
    recenter
        Center boxes on ``position + shift`` rather than on ``position``.
    image
        State of the micrograph pixels, which boxes keep.
        Defaults to :data:`RAW_MICROGRAPH`.
    """
    particles.require("source", "position")
    if box_size < 1:
        raise ValueError("box_size must be positive")

    refs = MicrographRef.from_table(particles.table("micrographs"))
    sources = np.asarray(particles.source["micrograph"])
    pixel_sizes = np.array([r.pixel_size or math.nan for r in refs])[sources]
    position = {a: np.asarray(particles.position[a], dtype=np.float64) for a in "xy"}
    shift = {
        a: np.asarray(particles.shift[a], dtype=np.float64)
        if particles.has("shift")
        else np.zeros(particles.n)
        for a in "xy"
    }

    center = {a: position[a] + shift[a] / pixel_sizes for a in "xy"}
    target = center if recenter else position
    box_center = {a: np.floor(target[a] + 0.5) for a in "xy"}  # round half up
    residual = {a: position[a] - box_center[a] for a in "xy"}
    moved = (residual["x"] != 0) | (residual["y"] != 0)

    if np.any(moved & ~np.isfinite(pixel_sizes)):
        raise SchemaError(
            "extraction needs micrograph pixel sizes to keep subpixel positions; "
            "add them to /micrographs"
        )

    images, refs, n_padded = _cut_boxes(
        refs,
        sources,
        box_center,
        box_size,
        root=root,
        bounds=bounds,
        padding=padding,
        fill=fill,
    )

    groups = dict(particles.groups)
    tables = dict(particles.tables)
    groups["position"] = _with_columns(
        groups["position"], {"x": box_center["x"], "y": box_center["y"]}
    )
    if particles.has("shift") or moved.any():
        if not particles.has("optics"):
            raise SchemaError(
                "subpixel positions become a shift, which needs an optics group"
            )
        new_shift = {
            a: np.where(moved, shift[a] + residual[a] * pixel_sizes, shift[a])
            for a in "xy"
        }
        groups["shift"] = (
            _with_columns(groups["shift"], new_shift)
            if particles.has("shift")
            else ColumnGroup.create("shift", new_shift)
        )
    if particles.has("optics"):
        groups["optics"], tables["optics"] = _extracted_optics(
            particles, pixel_sizes, box_size
        )

    assumed = image is None
    groups["image"] = ColumnGroup.create("image", {}, image or RAW_MICROGRAPH)
    tables["micrographs"] = MicrographRef.to_table(refs)
    arrays = {k: v for k, v in particles.arrays.items() if k != "image"}
    operation = Operation(
        name="extract",
        parameters={
            "box_size": box_size,
            "bounds": bounds,
            "padding": padding,
            "n_padded": n_padded,
            "recenter": recenter,
            "image_state_assumed": assumed,
        },
    )

    return ParticleSet.create(
        groups.values(),
        ids=particles.ids,
        arrays={**{k: v.values for k, v in arrays.items()}, "image": images},
        tables=tables.values(),
        provenance=particles.provenance.with_operation(operation),
    )


def write_stacks(
    particles: ParticleSet, directory: str | os.PathLike[str]
) -> ParticleSet:
    """Write embedded images as MRC stacks, one per micrograph.

    Notes
    -----
    Stacks are named ``<directory>/<micrograph name>.mrcs`` (``particles.mrcs`` for a
    set without ``source``). Returns the set referencing them through ``image/path``
    and ``image/index``, without ``arrays/image``.
    """
    if "image" not in particles.arrays:
        raise MissingGroupError("particle set has no embedded images to write")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    if particles.has("source"):
        names = [
            r.name for r in MicrographRef.from_table(particles.table("micrographs"))
        ]
        stacks = np.asarray(names, dtype=object)[particles.source["micrograph"]]
    else:
        stacks = np.full(particles.n, _STACK, dtype=object)

    pixel_sizes = (
        np.asarray(particles.table("optics")["pixel_size"])[particles.optics["group"]]
        if particles.has("optics")
        else np.full(particles.n, math.nan)
    )
    paths = np.empty(particles.n, dtype=object)
    numbers = np.empty(particles.n, dtype=np.int64)

    for stack in np.unique(stacks.astype(str)):
        here = np.flatnonzero(stacks == stack)
        path = directory / f"{stack}.mrcs"
        data = particles.images(here)
        if data.dtype not in (np.float16, np.float32):
            data = data.astype(np.float32)
        voxel = np.unique(pixel_sizes[here])

        with atomic_path(path) as temporary, mrcfile.new(temporary) as mrc:
            mrc.set_data(data)
            mrc.set_image_stack()
            if len(voxel) == 1 and np.isfinite(voxel[0]):
                mrc.voxel_size = float(voxel[0])

        paths[here] = str(path)
        numbers[here] = np.arange(len(here))

    convention = particles.image.convention if particles.has("image") else None
    groups = dict(particles.groups)
    groups["image"] = ColumnGroup.create(
        "image", {"path": paths, "index": numbers}, convention
    )
    operation = Operation(name="write_stacks", parameters={"directory": str(directory)})

    return dataclasses.replace(
        particles,
        groups=groups,
        arrays={k: v for k, v in particles.arrays.items() if k != "image"},
        provenance=particles.provenance.with_operation(operation),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve(path: str, root: str | os.PathLike[str] | None) -> Path:
    resolved = Path(path)
    return resolved if root is None or resolved.is_absolute() else Path(root) / path


def _assemble(
    blocks: list[tuple[npt.NDArray[np.intp], npt.NDArray[Any]]], n: int
) -> npt.NDArray[Any]:
    """Place per-file blocks of images at their rows of an ``(n, h, w)`` array."""
    if not blocks:
        return np.empty((0, 0, 0), dtype=np.float32)

    shapes = {b.shape[1:] for _, b in blocks}
    if len(shapes) > 1:
        raise SchemaError(f"images differ in shape: {sorted(shapes)}")

    out = np.empty((n, *shapes.pop()), dtype=np.result_type(*(b for _, b in blocks)))
    for rows, block in blocks:
        out[rows] = block
    return out


def _cut_boxes(
    refs: list[MicrographRef],
    sources: npt.NDArray[Any],
    box_center: dict[str, npt.NDArray[np.float64]],
    box_size: int,
    *,
    root: str | os.PathLike[str] | None,
    bounds: Bounds,
    padding: Padding,
    fill: float,
) -> tuple[npt.NDArray[Any], list[MicrographRef], int]:
    """Cut boxes from each micrograph; return them, filled-in refs and #padded."""
    top = box_center["y"].astype(np.int64) - box_size // 2
    left = box_center["x"].astype(np.int64) - box_size // 2
    blocks = []
    n_padded = 0
    refs = list(refs)

    for row in np.unique(sources):
        ref = refs[row]
        here = np.flatnonzero(sources == row)
        data = _read_micrograph(ref, root)
        h, w = data.shape
        refs[row] = ref.model_copy(update={"height": h, "width": w})
        t, lft = top[here], left[here]

        before = (max(0, -int(np.min(t))), max(0, -int(np.min(lft))))
        after = (
            max(0, int(np.max(t)) + box_size - h),
            max(0, int(np.max(lft)) + box_size - w),
        )
        if any(before) or any(after):
            outside = (t < 0) | (lft < 0) | (t + box_size > h) | (lft + box_size > w)
            if bounds == "error":
                raise SchemaError(
                    f"{int(outside.sum())} boxes cross the edge of micrograph "
                    f"{ref.name!r}; pass bounds='pad' to pad it"
                )
            n_padded += int(outside.sum())
            options = {"constant_values": fill} if padding == "constant" else {}
            data = np.pad(
                data,
                ((before[0], after[0]), (before[1], after[1])),
                mode=padding,
                **options,  # type: ignore[call-overload]
            )
            t, lft = t + before[0], lft + before[1]

        boxes = np.stack(
            [
                data[y : y + box_size, x : x + box_size]
                for y, x in zip(t, lft, strict=True)
            ]
        )
        if boxes.dtype.kind != "f":
            boxes = boxes.astype(np.float32)
        blocks.append((here, boxes))

    return _assemble(blocks, len(sources)), refs, n_padded


def _read_micrograph(
    ref: MicrographRef, root: str | os.PathLike[str] | None
) -> npt.NDArray[Any]:
    """Read a micrograph's pixels in the row order its positions refer to."""
    if ref.path is None:
        raise SchemaError(f"micrograph {ref.name!r} has no path")

    data: npt.NDArray[Any] = np.asarray(mrcfile.read(_resolve(ref.path, root)))
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise SchemaError(f"micrograph {ref.name!r} is not a 2D image: {data.shape}")
    if ref.height is not None and ref.width is not None and ref.shape != data.shape:
        raise SchemaError(
            f"micrograph {ref.name!r} is {data.shape}, but /micrographs says "
            f"{ref.shape}"
        )
    return data[::-1] if ref.y_flipped else data


def _with_columns(group: ColumnGroup, values: dict[str, Any]) -> ColumnGroup:
    """Replace some columns' values, keeping their metadata."""
    columns = dict(group.columns)
    for name, value in values.items():
        columns[name] = columns[name].with_values(np.asarray(value))
    return dataclasses.replace(group, columns=columns)


def _extracted_optics(
    particles: ParticleSet, pixel_sizes: npt.NDArray[np.float64], box_size: int
) -> tuple[ColumnGroup, ColumnGroup]:
    """Optics of the boxes: each group split by micrograph pixel size."""
    if not np.isfinite(pixel_sizes).all():
        raise SchemaError(
            "extraction needs micrograph pixel sizes to set the optics pixel size; "
            "add them to /micrographs"
        )

    old = particles.table("optics")
    groups = np.asarray(particles.optics["group"]).tolist()
    keys = list(zip(groups, pixel_sizes.tolist(), strict=True))
    unique = list(dict.fromkeys(keys))
    lookup = {key: i for i, key in enumerate(unique)}
    rows = np.asarray([k[0] for k in unique], dtype=np.intp)

    columns: dict[str, Any] = {
        name: column.values.take(rows, axis=0) for name, column in old.columns.items()
    }
    columns["pixel_size"] = np.asarray([k[1] for k in unique])
    columns["image_size"] = np.full(len(unique), box_size, dtype=np.int64)
    table = ColumnGroup.create("optics", columns, old.convention, table=True)
    group = _with_columns(
        particles.optics, {"group": np.asarray([lookup[k] for k in keys])}
    )
    return group, table
