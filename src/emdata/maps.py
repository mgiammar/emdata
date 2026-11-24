"""Micrograph maps: per-pixel fields computed on one micrograph.

Each :class:`MicrographMaps` is self-contained: it names its micrograph with a
:class:`~emdata.micrographs.MicrographRef`, carries that micrograph's
:class:`~emdata.micrographs.OpticsGroup` (and so its pixel size), and needs no particle
set. A file holds
any number of them under ``/maps/<micrograph name>``. Storing the micrograph image
itself is optional: it is a field like any other, on a grid with scale 1.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from typing import Any, Literal, Self

import h5py
import numpy as np
import numpy.typing as npt
import pydantic
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt
from scipy.ndimage import binary_dilation, maximum_filter
from scipy.spatial import cKDTree

from emdata.errors import SchemaError
from emdata.io import atomic_h5, read_attrs, write_attrs, write_column
from emdata.metadata import PickScore, ScoreKind
from emdata.micrographs import MicrographRef, OpticsGroup
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance
from emdata.spec import write_root_attrs

__all__ = [
    "Field",
    "FieldMeta",
    "FieldRole",
    "FieldSet",
    "Grid",
    "MicrographMaps",
    "support_around",
    "support_from_mask",
]

_STR = h5py.string_dtype(encoding="utf-8")
_OPTICS = "optics."  # prefix of the optics group's attributes on a maps entry
# Default storage of integer arrays (labels, indices): they compress well, floats not.
_INTEGER_OPTIONS: Mapping[str, Any] = {
    "compression": "gzip",
    "compression_opts": 1,
    "shuffle": True,
}


class Grid(BaseModel):
    """Mapping 2D coordinates onto a micrograph image, with scale and translation.

    Array index ``i`` (row or column) is at micrograph pixel
    ``i * scale + translation``, with pixel indices at pixel centers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: tuple[PositiveInt, PositiveInt]
    scale: tuple[PositiveFloat, PositiveFloat] = (1.0, 1.0)
    translation: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def valid_correlation(
        cls, micrograph: MicrographRef, template_shape: tuple[int, int]
    ) -> Grid:
        """Grid of a valid-mode cross-correlation; indices land on template centers."""
        (height, width), (h, w) = micrograph.shape, template_shape
        return cls(
            shape=(height - h + 1, width - w + 1),
            translation=(h // 2, w // 2),
        )

    @classmethod
    def binned(cls, micrograph: MicrographRef, factor: int) -> Grid:
        """Grid of a micrograph binned by ``factor``; indices land on bin centers."""
        (height, width), center = micrograph.shape, (factor - 1) / 2
        return cls(
            shape=(height // factor, width // factor),
            scale=(factor, factor),
            translation=(center, center),
        )

    def to_micrograph(
        self, rows: npt.ArrayLike, cols: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Micrograph pixel coordinates ``(y, x)`` of array indices."""
        y = np.asarray(rows, dtype=np.float64) * self.scale[0] + self.translation[0]
        x = np.asarray(cols, dtype=np.float64) * self.scale[1] + self.translation[1]
        return y, x

    def to_attrs(self) -> dict[str, Any]:
        """Attributes of a fieldset group that describe its grid."""
        return {
            "grid_shape": list(self.shape),
            "grid_scale": list(self.scale),
            "grid_translation": list(self.translation),
        }

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> Grid:
        """Parse the attributes written by :meth:`to_attrs`."""
        return cls(
            shape=attrs["grid_shape"],
            scale=attrs["grid_scale"],
            translation=attrs["grid_translation"],
        )


class FieldRole(StrEnum):
    """What a field's values are."""

    SCALAR = "scalar"
    LABEL = "label"
    INDEX = "index"


class FieldMeta(BaseModel):
    """Metadata of a field, written as attributes of its dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: FieldRole = FieldRole.SCALAR
    units: str = "dimensionless"
    description: str | None = None
    fill: float | None = None  # For sparse data, what empty cells get filled with
    score_kind: ScoreKind | None = None
    higher_is_better: bool | None = None
    class_names: tuple[str, ...] | None = None

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.role is FieldRole.LABEL) != (self.class_names is not None):
            raise ValueError("label fields, and only label fields, need class_names")
        if (self.score_kind is None) != (self.higher_is_better is None):
            raise ValueError("score_kind and higher_is_better go together")
        return self


@dataclass(frozen=True, eq=False)
class Field:
    """A field's data, in memory or a lazily read HDF5 dataset, with its metadata."""

    data: npt.NDArray[Any] | h5py.Dataset
    meta: FieldMeta = field(default_factory=FieldMeta)

    def __post_init__(self) -> None:
        integer = np.dtype(self.data.dtype).kind in "iu"
        if self.meta.role is not FieldRole.SCALAR and not integer:
            raise SchemaError(f"{self.meta.role} fields must hold integers")

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        return tuple(self.data.shape)

    @cached_property
    def values(self) -> npt.NDArray[Any]:
        """All values, read and cached on first access."""
        return np.asarray(self.data[()])

    def read(self, region: Any) -> npt.NDArray[Any]:
        """Read a region (e.g. ``np.s_[0:64, 0:64]``) without loading the rest."""
        return np.asarray(self.data[region])


@dataclass(frozen=True, eq=False)
class FieldSet:
    """Fields on one grid: dense (grid-shaped) or sparse (values at ``index``)."""

    grid: Grid
    fields: Mapping[str, Field]
    index: npt.NDArray[np.integer[Any]] | h5py.Dataset | None = None
    producer: str | None = None

    def __post_init__(self) -> None:
        expected: tuple[int, ...]
        if self.index is None:
            expected = self.grid.shape
        else:
            if (
                len(self.index.shape) != 1
                or np.dtype(self.index.dtype).kind not in "iu"
            ):
                raise SchemaError("sparse index must be 1D integers")
            expected = (self.index.shape[0],)
            if isinstance(self.index, np.ndarray) and self.index.size:
                size = self.grid.shape[0] * self.grid.shape[1]
                if int(np.min(self.index)) < 0 or int(np.max(self.index)) >= size:
                    raise SchemaError("sparse index lies outside the grid")
        for name, f in self.fields.items():
            if f.shape != expected:
                raise SchemaError(
                    f"field {name!r} has shape {f.shape}, expected {expected}"
                )

    @property
    def support(self) -> Literal["dense", "sparse"]:
        """Whether fields cover the whole grid or only ``index``."""
        return "dense" if self.index is None else "sparse"

    def dense(self, name: str) -> npt.NDArray[Any]:
        """Return a field as a grid-shaped array; unsampled positions hold ``fill``."""
        f = self.fields[name]
        if self.index is None:
            return f.values
        fill = f.meta.fill
        if fill is None:
            if np.dtype(f.data.dtype).kind != "f":
                raise SchemaError(f"sparse field {name!r} needs a fill value")
            fill = math.nan
        out = np.full(self.grid.shape, fill, dtype=f.data.dtype)
        out.flat[np.asarray(self.index[()])] = f.values
        return out

    def fill(self, name: str) -> Any:
        """Value of field ``name`` where a sparse fieldset has no sample."""
        f = self.fields[name]
        if f.meta.fill is not None:
            return f.meta.fill
        if np.dtype(f.data.dtype).kind != "f":
            raise SchemaError(f"sparse field {name!r} needs a fill value")
        return math.nan

    @cached_property
    def _sorted_index(
        self,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.intp] | None]:
        assert self.index is not None
        index = np.asarray(self.index[()], dtype=np.int64)
        if index.size < 2 or bool(np.all(index[1:] > index[:-1])):
            return index, None
        order = np.argsort(index, kind="stable")
        return index[order], order

    def _locate(
        self, flat: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
        """Positions in ``index`` of grid indices ``flat``, and which are present."""
        index, order = self._sorted_index
        if index.size == 0:
            return np.zeros(flat.shape, np.intp), np.zeros(flat.shape, bool)
        position = np.clip(np.searchsorted(index, flat), 0, index.size - 1)
        found = index[position] == flat
        if order is not None:
            position = order[position]
        return position, found

    def sample(
        self, name: str, rows: npt.ArrayLike, cols: npt.ArrayLike
    ) -> npt.NDArray[Any]:
        """Values of field ``name`` at grid indices ``(rows, cols)``.

        Positions a sparse fieldset does not hold get the field's :meth:`fill`.
        """
        r = np.asarray(rows, dtype=np.int64)
        c = np.asarray(cols, dtype=np.int64)
        f = self.fields[name]
        if self.index is None:
            return np.asarray(f.values[r, c])
        flat = np.ravel_multi_index((r, c), self.grid.shape)
        position, found = self._locate(flat)
        out = np.full(flat.shape, self.fill(name), dtype=f.data.dtype)
        out[found] = f.values[position[found]]
        return out

    def read_region(self, name: str, rows: slice, cols: slice) -> npt.NDArray[Any]:
        """Read a rectangle of field ``name``, lazily when dense.

        Slices are clipped to the grid as numpy slicing is.
        """
        if self.index is None:
            return self.fields[name].read(np.s_[rows, cols])
        r = np.arange(*rows.indices(self.grid.shape[0]))
        c = np.arange(*cols.indices(self.grid.shape[1]))
        rr, cc = np.meshgrid(r, c, indexing="ij")
        return self.sample(name, rr, cc)

    def restrict(self, index: npt.ArrayLike) -> FieldSet:
        """Keep only grid indices ``index`` (dense -> sparse, or a smaller support).

        A sparse fieldset keeps the indices it holds of ``index``; the result's index
        is sorted.
        """
        wanted = np.unique(np.asarray(index, dtype=np.int64))
        if self.index is None:
            values = {n: f.values.reshape(-1)[wanted] for n, f in self.fields.items()}
            kept = wanted
        else:
            position, found = self._locate(wanted)
            kept, position = wanted[found], position[found]
            values = {n: f.values[position] for n, f in self.fields.items()}
        return FieldSet(
            self.grid,
            {n: Field(v, self.fields[n].meta) for n, v in values.items()},
            index=_index_array(kept, self.grid),
            producer=self.producer,
        )

    def write_into(
        self,
        parent: h5py.Group,
        name: str,
        dataset_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write as the subgroup ``name`` of ``parent``."""
        node = parent.create_group(name)
        attrs = {
            "support": self.support,
            "column-order": list(self.fields),
            **self.grid.to_attrs(),
        }
        if self.producer is not None:
            attrs["producer"] = self.producer
        write_attrs(node, attrs)
        if self.index is not None:
            _write_array(node, "index", self.index, dataset_options)
        for field_name, f in self.fields.items():
            _write_array(node, field_name, f.data, dataset_options)
            write_attrs(
                node[field_name], f.meta.model_dump(mode="json", exclude_none=True)
            )

    @classmethod
    def read_from(cls, node: h5py.Group) -> FieldSet:
        """Read a fieldset written by :meth:`write_into`; data stays lazy."""
        attrs = read_attrs(node)
        order = [str(c) for c in attrs.get("column-order", [])]  # type: ignore[union-attr]
        index = node.get("index")
        if (attrs.get("support") == "sparse") != (index is not None):
            raise SchemaError(f"support {attrs.get('support')!r} disagrees with index")
        fields = {
            f: Field(
                node[f],
                FieldMeta.model_validate(_known(FieldMeta, read_attrs(node[f]))),
            )
            for f in order
        }
        producer = attrs.get("producer")
        return cls(
            grid=Grid.from_attrs(attrs),
            fields=fields,
            index=index,
            producer=None if producer is None else str(producer),
        )


@dataclass(frozen=True, eq=False)
class MicrographMaps:
    """Fieldsets, scalars and provenance computed on one micrograph."""

    micrograph: MicrographRef
    optics: OpticsGroup
    fieldsets: Mapping[str, FieldSet] = field(default_factory=dict)
    scalars: Mapping[str, Any] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)
    arrays: Mapping[str, npt.NDArray[Any] | h5py.Dataset] = field(default_factory=dict)
    """Tables too large for scalars, e.g. the angles an INDEX field points into."""

    def __post_init__(self) -> None:
        name = self.micrograph.name
        if self.micrograph.height is None or self.micrograph.width is None:
            raise SchemaError(f"maps of micrograph {name!r} need its height and width")
        if self.optics.pixel_size is None:
            raise SchemaError(f"maps of micrograph {name!r} need its pixel size")
        if self.micrograph.optics_group != self.optics.name:
            raise SchemaError(
                f"micrograph {name!r} names optics group "
                f"{self.micrograph.optics_group!r}, not {self.optics.name!r}"
            )

    def fieldset_of(self, field_name: str, among: Iterable[str] | None = None) -> str:
        """Name of the first fieldset (of ``among``, default all) with a field.

        Raises
        ------
        KeyError
            If none holds it.
        """
        for name in self.fieldsets if among is None else among:
            if name in self.fieldsets and field_name in self.fieldsets[name].fields:
                return name
        raise KeyError(
            f"no fieldset of micrograph {self.micrograph.name!r} has {field_name!r}"
        )

    def windowed(
        self,
        rows: npt.ArrayLike,
        cols: npt.ArrayLike,
        half_extent: tuple[int, int],
        fieldsets: Iterable[str] | None = None,
    ) -> MicrographMaps:
        """Return the maps kept only in windows around grid points.

        Windows are those of :func:`support_around`.

        Parameters
        ----------
        rows, cols
            Window centers, as grid indices of every kept fieldset.
        half_extent
            Window half size ``(h, w)``; windows are ``2 * half_extent + 1``.
        fieldsets
            The fieldsets to keep (default all); scalars, arrays and provenance are
            kept as they are.
        """
        names = self.fieldsets if fieldsets is None else fieldsets
        kept = {}
        for name in names:
            fs = self.fieldsets[name]
            kept[name] = fs.restrict(support_around(fs.grid, rows, cols, half_extent))
        return replace(self, fieldsets=kept)

    # ------------------------------------------------------------------
    # Picking
    # ------------------------------------------------------------------

    def pick(
        self,
        fieldset: str,
        field_name: str,
        threshold: float,
        min_distance: float,
        mask: npt.ArrayLike | None = None,
    ) -> ParticleSet:
        """Pick peaks of a score field as a coordinates-only particle set.

        Parameters
        ----------
        fieldset, field_name
            The score field; its metadata must state ``score_kind``.
        threshold
            Minimum score (maximum, if lower scores are better) of a pick.
        min_distance
            Minimum distance between picks, in micrograph pixels.
        mask
            Optional boolean array on the field's grid; picks only where true.
        """
        fs = self.fieldsets[fieldset]
        meta = fs.fields[field_name].meta
        if meta.score_kind is None or meta.higher_is_better is None:
            raise SchemaError(f"field {field_name!r} has no score_kind to pick on")
        sign = 1.0 if meta.higher_is_better else -1.0
        scores = sign * fs.dense(field_name).astype(np.float64)
        scores[~np.isfinite(scores)] = -np.inf

        footprint = [2 * math.ceil(min_distance / s) + 1 for s in fs.grid.scale]
        peaks = (scores >= sign * threshold) & (
            scores == maximum_filter(scores, footprint)
        )
        if mask is not None:
            peaks &= np.asarray(mask, dtype=bool)
        rows, cols = np.nonzero(peaks)
        order = np.argsort(-scores[rows, cols], kind="stable")
        rows, cols = rows[order], cols[order]
        y, x = fs.grid.to_micrograph(rows, cols)

        # Greedy suppression: keep the best peak, drop peaks closer than min_distance.
        points = np.column_stack([y, x])
        tree = cKDTree(points)
        radius = np.nextafter(min_distance, 0)
        suppressed = np.zeros(len(points), dtype=bool)
        keep = []
        for i in range(len(points)):
            if not suppressed[i]:
                keep.append(i)
                suppressed[tree.query_ball_point(points[i], radius)] = True

        n = len(keep)
        score = PickScore(
            score_kind=meta.score_kind, higher_is_better=meta.higher_is_better
        )
        operation = Operation(
            name="maps.pick",
            parameters={
                "micrograph": self.micrograph.name,
                "fieldset": fieldset,
                "field": field_name,
                "threshold": threshold,
                "min_distance": min_distance,
                "masked": mask is not None,
            },
        )
        picks = ParticleSet(
            n,
            micrographs=[self.micrograph],
            optics_groups=[self.optics],
            provenance=self.provenance.with_operation(operation),
        )
        picks["source/micrograph"] = [self.micrograph.name] * n
        picks["position"] = {"x": x[keep], "y": y[keep]}
        picks.set_group("pick", {"score": sign * scores[rows, cols][keep]}, score)
        return picks

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        dataset_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write to a new emdata file atomically."""
        with atomic_h5(path) as file:
            write_root_attrs(file)
            self.write_into(file, dataset_options)

    def write_into(
        self, file: h5py.File, dataset_options: Mapping[str, Any] | None = None
    ) -> None:
        """Write as ``/maps/<micrograph name>`` into an open file."""
        entry = file.require_group("maps").create_group(self.micrograph.name)
        write_attrs(
            entry,
            {
                "kind": "micrograph_maps",
                **self.micrograph.model_dump(mode="json", exclude_none=True),
                **{
                    f"{_OPTICS}{k}": v
                    for k, v in self.optics.model_dump(exclude_none=True).items()
                    if k != "name"
                },
            },
        )
        fieldsets = entry.create_group("fieldsets")
        for name, fs in self.fieldsets.items():
            fs.write_into(fieldsets, name, dataset_options)
        write_attrs(entry.create_group("scalars"), self.scalars)
        if self.arrays:
            node = entry.create_group("arrays")
            for name, data in self.arrays.items():
                _write_array(node, name, data, dataset_options)
        entry.create_dataset(
            "provenance", data=self.provenance.model_dump_json(), dtype=_STR
        )

    @classmethod
    def read_from(cls, entry: h5py.Group) -> MicrographMaps:
        """Read a ``/maps/<name>`` entry; field data stays lazy."""
        micrograph, optics = _read_micrograph(entry)
        missing = [m for m in ("fieldsets", "scalars", "provenance") if m not in entry]
        if missing:
            raise SchemaError(f"{entry.name} is missing {missing}")
        fieldsets = {
            name: FieldSet.read_from(node) for name, node in entry["fieldsets"].items()
        }
        provenance = Provenance.model_validate_json(entry["provenance"].asstr()[()])
        scalars = read_attrs(entry["scalars"])
        arrays = dict(entry["arrays"].items()) if "arrays" in entry else {}
        return cls(micrograph, optics, fieldsets, scalars, provenance, arrays)


def read_maps(file: h5py.File) -> dict[str, MicrographMaps]:
    """Read every ``/maps`` entry of an open file, keyed by micrograph name."""
    if "maps" not in file:
        return {}
    return {
        name: MicrographMaps.read_from(entry) for name, entry in file["maps"].items()
    }


def write_maps(
    file: h5py.File,
    maps: Iterable[MicrographMaps],
    dataset_options: Mapping[str, Any] | None = None,
) -> None:
    """Write several entries into an open file."""
    for entry in maps:
        entry.write_into(file, dataset_options)


def _write_array(
    parent: h5py.Group,
    name: str,
    data: npt.NDArray[Any] | h5py.Dataset,
    dataset_options: Mapping[str, Any] | None,
) -> None:
    if isinstance(data, h5py.Dataset) and not dataset_options:
        parent.copy(data, name)
        return
    array = np.asarray(data[()])
    if dataset_options is None and array.dtype.kind in "biu" and array.size > 1:
        dataset_options = _INTEGER_OPTIONS
    write_column(parent, name, array, dataset_options=dataset_options)


def _index_array(
    flat: npt.NDArray[np.integer[Any]], grid: Grid
) -> npt.NDArray[np.integer[Any]]:
    """Flat grid indices in the narrowest integer type that holds the grid."""
    size = grid.shape[0] * grid.shape[1]
    if size <= np.iinfo(np.int32).max:
        return flat.astype(np.int32)
    return flat.astype(np.int64)


def support_from_mask(
    mask: npt.ArrayLike, *, dilate: int = 0, grid: Grid | None = None
) -> npt.NDArray[np.integer[Any]]:
    """Sorted flat grid indices where ``mask`` is true, grown by ``dilate`` pixels.

    Parameters
    ----------
    mask
        Boolean array of the grid's shape.
    dilate
        Grow the support by this many grid pixels in every direction (a square).
    grid
        The grid, to check the mask's shape; optional.
    """
    array = np.asarray(mask, dtype=bool)
    if grid is not None and array.shape != grid.shape:
        raise SchemaError(f"mask has shape {array.shape}, grid {grid.shape}")
    if dilate > 0 and array.any():
        array = binary_dilation(array, structure=np.ones((2 * dilate + 1,) * 2, bool))
    shape = (max(array.shape[0], 1), max(array.shape[1], 1))
    return _index_array(np.flatnonzero(array), Grid(shape=shape))


def support_around(
    grid: Grid,
    rows: npt.ArrayLike,
    cols: npt.ArrayLike,
    half_extent: tuple[int, int],
) -> npt.NDArray[np.integer[Any]]:
    """Sorted flat grid indices of windows ``2 * half_extent + 1`` around points.

    Windows are clipped to the grid; points are grid indices.
    """
    mask = np.zeros(grid.shape, dtype=bool)
    (h, w), (height, width) = half_extent, grid.shape
    for r, c in zip(
        np.asarray(rows, dtype=np.int64).ravel().tolist(),
        np.asarray(cols, dtype=np.int64).ravel().tolist(),
        strict=True,
    ):
        mask[
            max(r - h, 0) : min(r + h + 1, height),
            max(c - w, 0) : min(c + w + 1, width),
        ] = True
    return _index_array(np.flatnonzero(mask), grid)


def _read_micrograph(entry: h5py.Group) -> tuple[MicrographRef, OpticsGroup]:
    """Check that ``entry`` is a maps entry and read its micrograph and optics."""
    attrs = read_attrs(entry)
    if attrs.get("kind") != "micrograph_maps":
        raise SchemaError(f"{entry.name} is not a micrograph maps entry")
    micrograph = MicrographRef.model_validate(_known(MicrographRef, attrs))
    optics = {
        k.removeprefix(_OPTICS): v for k, v in attrs.items() if k.startswith(_OPTICS)
    }
    optics["name"] = micrograph.optics_group or ""
    return micrograph, OpticsGroup.model_validate(optics)


def _known(model: type[BaseModel], attrs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attrs.items() if k in model.model_fields}
