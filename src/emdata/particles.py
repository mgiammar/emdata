"""The particle set: ids, column groups, per-particle arrays and their tables."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, overload

import h5py
import numpy as np
import numpy.typing as npt

from emdata.columns import Column, ColumnGroup, check_meta, group_spec, make_column
from emdata.errors import MissingGroupError, Problem, SchemaError, describe
from emdata.io import (
    Categorical,
    ColumnValues,
    Rows,
    atomic_h5,
    concat_values,
    row_indices,
    to_list,
    write_attrs,
)
from emdata.metadata import Metadata
from emdata.micrographs import (
    MicrographRef,
    MicrographTable,
    OpticsGroup,
    OpticsGroupTable,
)
from emdata.provenance import Operation, Provenance
from emdata.schema import PARTICLE_ID, STANDARD_GROUPS
from emdata.spec import write_root_attrs

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["ParticleSet", "StackShape", "concat", "raise_problems"]

T = TypeVar("T", MicrographTable, OpticsGroupTable)

_ARRAYS = "arrays"
_RESERVED = frozenset({"id", _ARRAYS})


class _GroupAccessor:
    """Read-only attribute returning a standard group of a particle set."""

    def __init__(self, group: str) -> None:
        self.group = group

    @overload
    def __get__(self, obj: None, owner: type[Any]) -> Self: ...
    @overload
    def __get__(self, obj: ParticleSet, owner: type[Any]) -> ColumnGroup: ...
    def __get__(self, obj: ParticleSet | None, owner: type[Any]) -> Self | ColumnGroup:
        return self if obj is None else obj.group(self.group)


class StackShape(StrEnum):
    """What a particle set holds (plan section 2.2)."""

    COORDINATES = "coordinates"
    IMAGES = "images"
    BOTH = "both"
    NEITHER = "neither"


class _MetaView:
    """``particles.meta[group]``: get or set the metadata of a group."""

    def __init__(self, particles: ParticleSet) -> None:
        self._particles = particles

    def __getitem__(self, group: str) -> Metadata | None:
        return self._particles.group(group).meta

    def __setitem__(self, group: str, meta: Metadata) -> None:
        groups = self._particles.groups
        spec = group_spec(group)
        check_meta(group, spec, meta)
        old = groups.get(group, ColumnGroup(group, {}, None, spec))
        self._particles._put(dataclasses.replace(old, meta=meta))


class ParticleSet:
    """Particles with an ``id`` column, column groups and per-particle arrays.

    Parameters
    ----------
    n
        Number of particles, when ``ids`` is not given.
    ids
        Unique non-negative identifiers; default ``0 .. n-1``.
    micrographs, optics_groups
        Initial records of the tables.
    provenance
        Producer and history.
    """

    def __init__(
        self,
        n: int | None = None,
        *,
        ids: npt.ArrayLike | None = None,
        micrographs: Iterable[MicrographRef] = (),
        optics_groups: Iterable[OpticsGroup] = (),
        provenance: Provenance | None = None,
    ) -> None:
        if ids is None:
            if n is None:
                raise SchemaError("pass n or ids")
            ids = np.arange(n, dtype=np.uint64)
        values = PARTICLE_ID.coerce(ids)
        if n is not None and len(values) != n:
            raise SchemaError(f"{len(values)} ids for {n} particles")
        self._id = Column.from_values(
            values, PARTICLE_ID.units.value, PARTICLE_ID.description
        )
        self._groups: dict[str, ColumnGroup] = {}
        self._arrays: dict[str, Column] = {}
        self.micrographs = MicrographTable(micrographs)
        self.optics_groups = OpticsGroupTable(optics_groups)
        self.provenance = provenance or Provenance()

    @classmethod
    def _assemble(  # noqa: PLR0917 - internal constructor
        cls,
        id_: Column,
        groups: Mapping[str, ColumnGroup],
        arrays: Mapping[str, Column],
        micrographs: MicrographTable,
        optics_groups: OpticsGroupTable,
        provenance: Provenance,
    ) -> ParticleSet:
        """Build a set from parts without checking them."""
        out = cls.__new__(cls)
        out._id = id_
        out._groups = dict(groups)
        out._arrays = dict(arrays)
        out.micrographs = micrographs
        out.optics_groups = optics_groups
        out.provenance = provenance
        return out

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of particles."""
        return len(self._id)

    def __len__(self) -> int:
        return self.n

    @property
    def ids(self) -> npt.NDArray[np.uint64]:
        """Particle identifiers (read-only)."""
        return self._id.to_numpy()

    @property
    def groups(self) -> Mapping[str, ColumnGroup]:
        """Column groups by name (read-only view)."""
        return MappingProxyType(self._groups)

    @property
    def arrays(self) -> Mapping[str, Column]:
        """Per-particle arrays by name (read-only view); set ``ps["arrays/x"]``."""
        return MappingProxyType(self._arrays)

    @property
    def meta(self) -> _MetaView:
        """Metadata of groups: ``particles.meta["image"] = ImageState(...)``."""
        return _MetaView(self)

    @property
    def shape(self) -> StackShape:
        """Whether the set holds coordinates, images, both or neither."""
        coordinates = self.has("source", "position")
        images = self.has("image") or "image" in self._arrays
        if coordinates and images:
            return StackShape.BOTH
        if coordinates:
            return StackShape.COORDINATES
        return StackShape.IMAGES if images else StackShape.NEITHER

    def has(self, *groups: str) -> bool:
        """Whether every named group is present."""
        return all(g in self._groups for g in groups)

    def require(self, *groups: str) -> None:
        """Raise :class:`~emdata.errors.MissingGroupError` naming absent groups."""
        missing = [g for g in groups if g not in self._groups]
        if missing:
            present = ", ".join(self._groups) or "none"
            raise MissingGroupError(
                f"particle set lacks groups {missing} (present: {present})"
            )

    def group(self, name: str) -> ColumnGroup:
        """Return the named group; raise MissingGroupError if absent."""
        self.require(name)
        return self._groups[name]

    image = _GroupAccessor("image")
    source = _GroupAccessor("source")
    position = _GroupAccessor("position")
    shift = _GroupAccessor("shift")
    pose = _GroupAccessor("pose")
    ctf = _GroupAccessor("ctf")
    optics = _GroupAccessor("optics")
    split = _GroupAccessor("split")
    class_ = _GroupAccessor("class")
    pick = _GroupAccessor("pick")
    template_match = _GroupAccessor("template_match")
    template_refine = _GroupAccessor("template_refine")

    def __getitem__(self, key: str) -> Any:
        """Read by key.

        ``"group/column"`` and ``"arrays/name"`` give read-only values, ``"group"``
        the :class:`ColumnGroup` and ``"id"`` the ids.
        """
        if key == "id":
            return self.ids
        group, _, column = key.partition("/")
        if group == _ARRAYS:
            if column not in self._arrays:
                raise KeyError(f"particle set has no array {column!r}")
            return self._arrays[column].to_numpy()
        if not column:
            return self.group(group)
        return self.group(group)[column]

    def __setitem__(self, key: str, value: Any) -> None:
        """Set by key.

        ``"group/column"`` sets one column, ``"group"`` a whole group (from a mapping
        of columns or a :class:`ColumnGroup`) and ``"arrays/name"`` an array.
        """
        group, _, column = key.partition("/")
        if group in ("id", ""):
            raise SchemaError(f"cannot set {key!r}")
        if group == _ARRAYS:
            array = value if isinstance(value, Column) else Column.from_values(value)
            self._check_length(key, len(array))
            self._arrays[column] = array
        elif column:
            spec = group_spec(group)
            new = make_column(group, spec, column, value)
            self._check_length(key, len(new))
            old = self._groups.get(group, ColumnGroup(group, {}, None, spec))
            columns = {**old.columns, column: new}
            if spec is not None:
                columns = {c: columns[c] for c in spec.column_names if c in columns}
            self._put(dataclasses.replace(old, columns=columns))
        else:
            self.set_group(group, value)

    def set_group(
        self,
        name: str,
        columns: Mapping[str, Any] | ColumnGroup,
        meta: Metadata | None = None,
    ) -> None:
        """Replace a whole group; it keeps its metadata unless ``meta`` is given."""
        if isinstance(columns, ColumnGroup):
            if columns.name != name:
                raise SchemaError(f"group {columns.name!r} cannot be set as {name!r}")
            check_meta(name, columns.spec, meta)
            group = columns if meta is None else dataclasses.replace(columns, meta=meta)
        else:
            group = ColumnGroup.create(name, columns, meta)
        if group.n is not None:
            self._check_length(name, group.n)
        if group.meta is None and name in self._groups:
            group = dataclasses.replace(group, meta=self._groups[name].meta)
        self._put(group)

    def _put(self, group: ColumnGroup) -> None:
        """Add or replace a group, keeping groups in schema order."""
        new = group.name not in self._groups
        self._groups[group.name] = group
        if new:
            self._groups = dict(
                sorted(self._groups.items(), key=lambda item: _group_order(item[0]))
            )

    def __delitem__(self, key: str) -> None:
        group, _, column = key.partition("/")
        if group == _ARRAYS:
            del self._arrays[column]
        elif column:
            old = self.group(group)
            if column not in old.columns:
                raise KeyError(f"group {group!r} has no column {column!r}")
            columns = {c: v for c, v in old.columns.items() if c != column}
            self._groups[group] = dataclasses.replace(old, columns=columns)
        else:
            self.require(group)
            del self._groups[group]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        group, _, column = key.partition("/")
        if group == _ARRAYS:
            return column in self._arrays
        if group not in self._groups:
            return False
        return not column or column in self._groups[group].columns

    def _check_length(self, key: str, length: int) -> None:
        if length != self.n:
            raise SchemaError(f"{key!r} has {length} rows, expected {self.n}")

    def micrograph_pixel_sizes(self) -> npt.NDArray[np.float64]:
        """Return each particle's micrograph pixel size; NaN where unknown.

        A micrograph's pixel size is its optics group's.
        """
        return self._group_values("pixel_size")

    def optics_value(self, name: str) -> npt.NDArray[np.float64]:
        """Optics for each particle, and particle optics supersede micrograph optics.

        Parameters
        ----------
        name
            ``voltage``, ``spherical_aberration``, ``amplitude_contrast`` or
            ``pixel_size``.
        """
        if name == "name" or name not in OpticsGroup.model_fields:
            raise KeyError(f"{name!r} is not an optics value")

        values = self._group_values(name)

        if "optics" in self and name in self._groups["optics"].columns:
            own = self.optics[name]
            values = np.where(np.isnan(own), values, own)

        return values

    def centers(
        self, units: Literal["pixel", "angstrom"] = "pixel"
    ) -> npt.NDArray[np.float64]:
        """Return particle centers on their micrographs, ``position + shift``.

        Parameters
        ----------
        units
            Micrograph pixels or Angstrom; the micrograph pixel size converts
            between them, and centers are NaN where it is needed but unknown.

        Returns
        -------
        numpy.ndarray
            ``(n, 2)`` array of x and y.
        """
        self.require("position")
        position = np.stack([self.position["x"], self.position["y"]], axis=1)
        pixel_size = self.micrograph_pixel_sizes()[:, None]
        shift = (
            np.stack([self.shift["x"], self.shift["y"]], axis=1)
            if self.has("shift")
            else None
        )

        if units == "pixel":
            return position if shift is None else position + shift / pixel_size

        if units == "angstrom":
            return position * pixel_size + (0.0 if shift is None else shift)

        raise ValueError(f"units must be 'pixel' or 'angstrom', not {units!r}")

    def absolute_ctf(self) -> dict[str, npt.NDArray[np.float64]]:
        """Each particle's absolute CTF: its optics group's reference plus its offsets.

        Returns
        -------
        dict
            ``defocus_u``, ``defocus_v`` (Angstrom), ``astigmatism_angle``,
            ``phase_shift`` (degrees), ``b_factor`` (Angstrom^2) and ``scale``. A
            micrograph without a reference CTF contributes 0 defocus; an angle known
            from neither the particle nor its group is NaN; phase shift and B-factor
            default to 0 and scale to 1.
        """
        ctf = self.ctf
        reference_u = np.nan_to_num(self._group_values("defocus_u"))
        reference_v = np.nan_to_num(self._group_values("defocus_v"))
        offset = np.asarray(ctf["defocus_offset"], dtype=np.float64)
        astigmatism = (
            np.asarray(ctf["astigmatism_offset"], dtype=np.float64)
            if "astigmatism_offset" in ctf
            else np.zeros(self.n)
        )

        def own_or_group(column: str, default: float) -> npt.NDArray[np.float64]:
            values = self._group_values(column)
            if column in ctf:
                own = np.asarray(ctf[column], dtype=np.float64)
                values = np.where(np.isnan(own), values, own)
            return np.where(np.isnan(values), default, values)

        return {
            "defocus_u": reference_u + offset + astigmatism,
            "defocus_v": reference_v + offset,
            "astigmatism_angle": own_or_group("astigmatism_angle", np.nan),
            "phase_shift": own_or_group("phase_shift", 0.0),
            "b_factor": own_or_group("b_factor", 0.0),
            "scale": (
                np.asarray(ctf["scale"], dtype=np.float64)
                if "scale" in ctf
                else np.ones(self.n)
            ),
        }

    def _group_values(self, field: str) -> npt.NDArray[np.float64]:
        """Each particle's ``field`` from its micrograph's optics group, or NaN."""
        if not self.has("source"):
            return np.full(self.n, np.nan)

        names = self.source.columns["micrograph"].values

        if not isinstance(names, Categorical):
            names = Categorical.from_values(np.asarray(names).astype(str))

        per_name = []

        for name in names.categories:
            ref = self.micrographs.get(str(name))
            record = None if ref is None else self.optics_groups.get(ref.optics_group)
            value = None if record is None else getattr(record, field)
            per_name.append(np.nan if value is None else value)

        lookup = np.append(np.asarray(per_name, dtype=np.float64), np.nan)
        values: npt.NDArray[np.float64] = lookup[names.codes]  # -1 takes the NaN

        return values

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def select(self, rows: Rows) -> ParticleSet:
        """Particles selected by slice, indices or mask; lazy columns stay lazy."""
        index = row_indices(rows, self.n)
        operation = Operation(
            name="select", parameters={"n_in": self.n, "n_out": len(index)}
        )
        return ParticleSet._assemble(
            self._id.take(index),
            {k: g.take(index) for k, g in self._groups.items()},
            {k: a.take(index) for k, a in self._arrays.items()},
            self.micrographs.copy(),
            self.optics_groups.copy(),
            self.provenance.with_operation(operation),
        )

    def copy(self) -> ParticleSet:
        """Return a copy whose groups, arrays and tables change independently."""
        return ParticleSet._assemble(
            self._id,
            self._groups,
            self._arrays,
            self.micrographs.copy(),
            self.optics_groups.copy(),
            self.provenance,
        )

    def concat(self, *others: ParticleSet, renumber_ids: bool = False) -> ParticleSet:
        """Concatenate particle sets with the same groups, columns and metadata.

        Tables are merged by name: records of the same name must agree wherever both
        know a value. Arrays are loaded into memory. With ``renumber_ids``, ids
        become ``0 .. n-1``; otherwise they must not repeat.
        """
        sets = (self, *others)
        _check_compatible(sets)

        micrographs, optics_groups = self.micrographs.copy(), self.optics_groups.copy()
        for other in others:
            for ref in other.micrographs:
                micrographs.add(ref)
            for record in other.optics_groups:
                optics_groups.add(record)

        groups = {}
        for name, group in self._groups.items():
            columns = {
                c: column.with_values(
                    concat_values([s._groups[name].columns[c].values for s in sets])
                )
                for c, column in group.columns.items()
            }
            groups[name] = dataclasses.replace(group, columns=columns)

        ids = np.concatenate([s.ids for s in sets])
        if renumber_ids:
            ids = np.arange(len(ids), dtype=np.uint64)
        elif len(np.unique(ids)) != len(ids):
            raise SchemaError("particle ids are not unique across the sets")
        operation = Operation(name="concat", parameters={"n": [s.n for s in sets]})
        provenance = self.provenance.merged(*(s.provenance for s in others))
        return ParticleSet._assemble(
            self._id.with_values(ids),
            groups,
            {
                k: a.with_values(concat_values([s._arrays[k].values for s in sets]))
                for k, a in self._arrays.items()
            },
            micrographs,
            optics_groups,
            provenance.with_operation(operation),
        )

    def by_micrograph(self) -> Iterator[tuple[str, ParticleSet]]:
        """Yield ``(micrograph name, particles on it)`` for each micrograph present."""
        names = self.source["micrograph"].astype(str)
        order = np.argsort(names, kind="stable")
        unique, starts = np.unique(names[order], return_index=True)
        for name, chunk in zip(unique, np.split(order, starts[1:]), strict=True):
            yield str(name), self.select(chunk)

    def images(
        self, rows: Rows | None = None, *, root: str | os.PathLike[str] | None = None
    ) -> npt.NDArray[Any]:
        """Return particle images as an ``(n, h, w)`` array.

        Images come from ``arrays/image`` if embedded, else from the MRC stacks named
        by ``image/path`` and ``image/index``.

        Parameters
        ----------
        rows
            Slice, indices or mask of the particles; default all.
        root
            Directory that relative stack paths are relative to.
        """
        from emdata.images import read_images  # noqa: PLC0415 - circular import

        return read_images(self, rows, root=root)

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
        *,
        meta: Mapping[str, Metadata] | None = None,
        micrographs: pd.DataFrame | Iterable[MicrographRef] = (),
        optics_groups: pd.DataFrame | Iterable[OpticsGroup] = (),
    ) -> ParticleSet:
        """Build a set from ``group/column`` columns, inverting :meth:`to_dataframe`.

        Parameters
        ----------
        frame
            One row per particle; an ``id`` column gives the ids.
        meta
            Metadata of groups by name, which a data frame does not hold.
        micrographs, optics_groups
            Table records, or data frames from the tables' ``to_dataframe``.
        """
        out = cls(
            len(frame),
            ids=frame["id"].to_numpy() if "id" in frame else None,
            micrographs=_records(MicrographTable, micrographs),
            optics_groups=_records(OpticsGroupTable, optics_groups),
        )
        groups: dict[str, dict[str, Any]] = {}

        for key in frame.columns:
            if key == "id":
                continue
            group, slash, column = str(key).partition("/")
            if not slash:
                raise SchemaError(f"column {key!r} is not named group/column")
            groups.setdefault(group, {})[column] = _from_pandas(frame[key])

        unused = sorted(set(meta or {}) - set(groups))

        if unused:
            raise SchemaError(f"metadata given for groups {unused} without columns")

        for name, columns in groups.items():
            out.set_group(name, columns, (meta or {}).get(name))

        return out

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten groups into a pandas DataFrame with ``group/column`` names."""
        try:
            import pandas as pd  # noqa: PLC0415 - optional dependency
        except ImportError:  # pragma: no cover
            raise ImportError(
                "to_dataframe requires pandas: pip install emdata[pandas]"
            ) from None
        data: dict[str, Any] = {"id": self._id.values}
        for group in self._groups.values():
            for name, column in group.columns.items():
                data[f"{group.name}/{name}"] = _to_pandas(column.values)
        return pd.DataFrame(data)

    # ------------------------------------------------------------------
    # Checks and files
    # ------------------------------------------------------------------

    def _loaded(self) -> ParticleSet:
        """Return a copy with every column and array read into memory."""
        return ParticleSet._assemble(
            _load(self._id),
            {
                k: dataclasses.replace(
                    g, columns={c: _load(v) for c, v in g.columns.items()}
                )
                for k, g in self._groups.items()
            },
            {k: _load(a) for k, a in self._arrays.items()},
            self.micrographs.copy(),
            self.optics_groups.copy(),
            self.provenance,
        )

    def check(self) -> list[Problem]:
        """Every problem with the set as a whole; empty when it is valid."""
        from emdata.rules import problems  # noqa: PLC0415 - circular import

        return problems(self)

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        dataset_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Check the set, then write it to a new emdata file atomically.

        Parameters
        ----------
        path
            Destination; replaced only once fully written.
        dataset_options
            ``h5py.Group.create_dataset`` keyword arguments (compression, chunks).
        """
        raise_problems(self.check())
        with atomic_h5(path) as file:
            write_root_attrs(file)
            self.write_into(file, dataset_options)

    def write_into(
        self, file: h5py.File, dataset_options: Mapping[str, Any] | None = None
    ) -> None:
        """Write ``/particles``, the tables and ``/provenance`` into an open file."""
        node = file.create_group("particles")
        write_attrs(node, {"n": self.n})
        self._id.write(node, "id", dataset_options)

        for group in self._groups.values():
            group.write(node, dataset_options)

        if self._arrays:
            arrays = node.create_group(_ARRAYS)
            for name, array in self._arrays.items():
                array.write(arrays, name, dataset_options)

        for table in (self.micrographs, self.optics_groups):
            if len(table):
                table.write_into(file)

        file.create_dataset(
            "provenance",
            data=self.provenance.model_dump_json(),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    @classmethod
    def read_from(
        cls, file: h5py.File, problems: list[Problem] | None = None
    ) -> ParticleSet:
        """Read the particle set of an open file; columns stay lazy.

        Problems in what is read (metadata, table records, column lengths) raise, or
        with ``problems`` are recorded there. Rules about the whole set are not
        checked; see :meth:`check`.
        """
        if "particles" not in file:
            raise MissingGroupError(f"{file.filename} holds no particle set")
        found: list[Problem] = [] if problems is None else problems

        node = file["particles"]
        id_ = Column.from_node(node["id"])
        groups = {
            name: ColumnGroup.from_node(name, node[name], found)
            for name in sorted(set(node) - _RESERVED, key=_group_order)
        }
        arrays = (
            {name: Column.from_node(child) for name, child in node[_ARRAYS].items()}
            if _ARRAYS in node
            else {}
        )
        columns = {
            f"{name}/{c}": column
            for name, group in groups.items()
            for c, column in group.columns.items()
        }
        columns.update({f"{_ARRAYS}/{k}": v for k, v in arrays.items()})
        found.extend(
            Problem(f"{node.name}/{key}", f"has {len(c)} rows, expected {len(id_)}")
            for key, c in columns.items()
            if len(c) != len(id_)
        )

        micrographs = MicrographTable.read_from(file, found)
        optics_groups = OpticsGroupTable.read_from(file, found)
        provenance = Provenance()
        if "provenance" in file:
            try:
                provenance = Provenance.model_validate_json(
                    file["provenance"].asstr()[()]
                )
            except ValueError as error:
                found.append(Problem("/provenance", describe(error)))

        if problems is None:
            raise_problems(found)
        return cls._assemble(
            id_, groups, arrays, micrographs, optics_groups, provenance
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def concat(sets: Iterable[ParticleSet], *, renumber_ids: bool = False) -> ParticleSet:
    """Concatenate particle sets; see :meth:`ParticleSet.concat`."""
    items = list(sets)
    if not items:
        raise ValueError("no particle sets to concatenate")
    return items[0].concat(*items[1:], renumber_ids=renumber_ids)


def raise_problems(problems: list[Problem]) -> None:
    """Raise :class:`SchemaError` listing every problem, if there are any."""
    if problems:
        raise SchemaError("; ".join(map(str, problems)))


def _group_order(name: str) -> tuple[int, str]:
    """Sort key: standard groups in schema order, then other groups by name."""
    standard = list(STANDARD_GROUPS)
    return (
        (standard.index(name), "") if name in STANDARD_GROUPS else (len(standard), name)
    )


def _check_compatible(sets: tuple[ParticleSet, ...]) -> None:
    first = sets[0]
    for other in sets[1:]:
        if set(other.groups) != set(first.groups):
            raise SchemaError(
                f"groups differ: {list(first.groups)} vs {list(other.groups)}"
            )
        if set(other.arrays) != set(first.arrays):
            raise SchemaError("arrays differ between particle sets")
        for name, a in first.groups.items():
            b = other.groups[name]
            if set(a.columns) != set(b.columns):
                raise SchemaError(f"columns of {name!r} differ")
            if a.meta != b.meta:
                raise SchemaError(f"metadata of {a.name!r} differ")


def _load(column: Column) -> Column:
    """In memory, with no HDF5 node left (a lazy column keeps it after reading)."""
    return column.with_values(column.values)


def _records(table: type[T], records: Any) -> T:
    """Build a table from records or from a data frame of its rows."""
    if hasattr(records, "to_dict"):
        return table.from_dataframe(records)
    return table(records)


def _from_pandas(series: pd.Series) -> Any:
    """Column values from a pandas column; nullable columns become masked arrays."""
    import pandas as pd  # noqa: PLC0415 - optional dependency

    if isinstance(series.dtype, pd.CategoricalDtype):
        values = series.array
        return Categorical(
            np.asarray(values.codes), values.categories.to_numpy(), values.ordered
        )
    missing = series.isna().to_numpy()
    kind = series.dtype.kind
    if kind == "f":
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    if kind in "iub" and not isinstance(series.dtype, np.dtype):  # Int64, boolean
        data = series.to_numpy(dtype=series.dtype.type, na_value=0)
    elif kind == "O" and missing.any():  # strings with missing values
        data = series.to_numpy(dtype=object, na_value="")
    else:
        return series.to_numpy()
    return np.ma.MaskedArray(data, mask=missing) if missing.any() else data


def _to_pandas(values: ColumnValues) -> Any:
    import pandas as pd  # noqa: PLC0415 - optional dependency

    if isinstance(values, Categorical):
        return pd.Categorical.from_codes(
            values.codes, pd.Index(values.categories), values.ordered
        )
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        kind = values.dtype.kind
        if kind in "iu":
            return pd.arrays.IntegerArray(values.data, mask)
        if kind == "b":
            return pd.arrays.BooleanArray(values.data, mask)
        return pd.array(to_list(values), dtype="string")
    return values
