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
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import Any, Literal, Self

import h5py
import numpy as np
import numpy.typing as npt
import pydantic
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from emdata.errors import SchemaError
from emdata.io import atomic_h5, read_attrs, write_attrs, write_column
from emdata.metadata import Interpolation, PickScore, ScoreKind
from emdata.micrographs import MicrographRef, OpticsGroup
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance
from emdata.spec import write_root_attrs

__all__ = ["Field", "FieldMeta", "FieldRole", "FieldSet", "Grid", "MicrographMaps"]

_STR = h5py.string_dtype(encoding="utf-8")
_OPTICS = "optics."  # prefix of the optics group's attributes on a maps entry


class Grid(BaseModel):
    """Mapping 2D coordinates onto a micrograph image, with scale and translation.

    Array index ``i`` (row or column) is at micrograph pixel
    ``i * scale + translation``, with pixel indices at pixel centers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: tuple[PositiveInt, PositiveInt]
    scale: tuple[PositiveFloat, PositiveFloat] = (1.0, 1.0)
    translation: tuple[float, float] = (0.0, 0.0)
    interpolation: Interpolation = Interpolation.NEAREST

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
            "interpolation": self.interpolation.value,
        }

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> Grid:
        """Parse the attributes written by :meth:`to_attrs`."""
        return cls(
            shape=attrs["grid_shape"],
            scale=attrs["grid_scale"],
            translation=attrs["grid_translation"],
            interpolation=attrs["interpolation"],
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
        return cls(micrograph, optics, fieldsets, scalars, provenance)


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
    else:
        write_column(
            parent, name, np.asarray(data[()]), dataset_options=dataset_options
        )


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
