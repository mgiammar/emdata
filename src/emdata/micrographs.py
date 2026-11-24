"""Micrographs and optics groups with named key records for relationships."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar

import h5py
import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from emdata.errors import Problem, SchemaError, describe
from emdata.io import read_attrs, read_column, to_list, write_attrs, write_column
from emdata.metadata import ChecksumAlgorithm, MicrographsMeta
from emdata.schema import MICROGRAPHS, OPTICS_GROUPS, TableSpec

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["MicrographRef", "MicrographTable", "OpticsGroup", "OpticsGroupTable"]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)

    def agrees(self, other: Self) -> bool:
        """Whether both describe the same thing: equal wherever both know a value."""
        return all(
            a == b
            for a, b in zip(self._known(), other._known(), strict=True)
            if a is not None and b is not None
        )

    def merged(self, other: Self) -> Self:
        """Return this record with the values only ``other`` knows filled in."""
        update = {
            k: v
            for k, v in other.model_dump().items()
            if v is not None and getattr(self, k) is None
        }
        return self.model_copy(update=update)

    def _known(self) -> tuple[Any, ...]:
        return tuple(self.model_dump().values())


class MicrographRef(_Record):
    """One micrograph: a row of ``/micrographs``, or the micrograph of a maps entry."""

    name: str = Field(pattern=r"^[^/]+$")
    optics_group: str | None = None
    path: str | None = None
    height: PositiveInt | None = None
    width: PositiveInt | None = None
    checksum: str | None = None
    checksum_algorithm: ChecksumAlgorithm = ChecksumAlgorithm.NONE
    y_flipped: bool = False

    @field_validator("name")
    @classmethod
    def _valid_group_name(cls, name: str) -> str:
        if name in (".", ".."):
            raise ValueError("micrograph name cannot be '.' or '..'")
        return name

    @model_validator(mode="before")
    @classmethod
    def _algorithm_needs_checksum(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.get("checksum") is None:
            values = {**values, "checksum_algorithm": ChecksumAlgorithm.NONE}
        return values

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``; raises ``ValueError`` if unknown."""
        if self.height is None or self.width is None:
            raise ValueError(f"the shape of micrograph {self.name!r} is unknown")
        return self.height, self.width

    def _known(self) -> tuple[Any, ...]:
        # The path is not compared, so moved files still match; checksums only
        # compare under the same algorithm.
        checksum = (self.checksum_algorithm, self.checksum) if self.checksum else None
        return (self.name, self.optics_group, self.height, self.width, checksum)

    def merged(self, other: Self) -> Self:  # noqa: D102 - as _Record
        out = super().merged(other)
        if self.checksum is None and other.checksum is not None:
            out = out.model_copy(
                update={"checksum_algorithm": other.checksum_algorithm}
            )
        return out

    def matches(self, other: MicrographRef) -> bool:
        """Whether both refer to the same micrograph."""
        return self.y_flipped == other.y_flipped and self.agrees(other)


class OpticsGroup(_Record):
    """One optics group: microscope, pixel size and reference CTF of its micrographs.

    The reference CTF (``defocus_u`` ... ``b_factor``) is optional. Producers that
    fit one CTF per micrograph (2DTM: Leopard-EM, Panther-EM) write one group per
    micrograph with its CTF here, and particles store only offsets from it in their
    ``ctf`` group. Without a reference, the particle offsets are absolute values
    (the reference defocus is 0).
    """

    voltage: PositiveFloat | None = None
    spherical_aberration: float | None = None
    amplitude_contrast: float | None = Field(default=None, ge=0, le=1)
    pixel_size: PositiveFloat | None = None
    defocus_u: float | None = None
    defocus_v: float | None = None
    astigmatism_angle: float | None = None
    phase_shift: float | None = None
    b_factor: float | None = None

    @model_validator(mode="after")
    def _defocus_pair(self) -> Self:
        if (self.defocus_u is None) != (self.defocus_v is None):
            raise ValueError("defocus_u and defocus_v go together")
        if self.defocus_u is not None and self.astigmatism_angle is None:
            raise ValueError("a reference defocus needs its astigmatism_angle")
        return self

    @property
    def has_reference_ctf(self) -> bool:
        """Whether the group carries a reference defocus."""
        return self.defocus_u is not None


R = TypeVar("R", MicrographRef, OpticsGroup)


class _Table(Generic[R]):
    """Records keyed by unique name."""

    spec: ClassVar[TableSpec]
    record: ClassVar[type[_Record]]

    def __init__(self, records: Iterable[R] = ()) -> None:
        self._rows: dict[str, R] = {}
        for record in records:
            self.add(record)

    def add(self, record: R, *, replace: bool = False) -> None:
        """Add a record, merging it with a present one of the same name.

        Raises
        ------
        SchemaError
            If a record of that name disagrees, unless ``replace``.
        """
        old = self._rows.get(record.name)
        if old is not None and not replace:
            if not self._same(old, record):
                raise SchemaError(
                    f"{self.spec.name} {record.name!r} differs: {old!r} vs {record!r}"
                )
            record = old.merged(record)
        self._rows[record.name] = record

    def update(self, name: str, **values: Any) -> None:
        """Change fields of the record called ``name`` (not its name)."""
        if "name" in values:
            raise SchemaError("rename by removing and adding the record")
        record = self.record.model_validate({**self[name].model_dump(), **values})
        self._rows[name] = record  # type: ignore[assignment]

    def remove(self, name: str) -> None:
        """Remove the record called ``name``."""
        del self._rows[name]

    def __getitem__(self, name: str) -> R:
        try:
            return self._rows[name]
        except KeyError:
            raise KeyError(f"/{self.spec.name} has no {name!r}") from None

    def get(self, name: str | None, default: R | None = None) -> R | None:
        """Return the record called ``name``, or ``default``."""
        return default if name is None else self._rows.get(name, default)

    def __contains__(self, name: object) -> bool:
        return name in self._rows

    def __iter__(self) -> Iterator[R]:
        return iter(self._rows.values())

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self._rows)})"

    @property
    def names(self) -> list[str]:
        """Names, in insertion order."""
        return list(self._rows)

    def copy(self) -> Self:
        """Return a copy; records are immutable and shared."""
        out = type(self)()
        out._rows = dict(self._rows)
        return out

    def to_dataframe(self) -> pd.DataFrame:
        """One row per record."""
        import pandas as pd  # noqa: PLC0415 - optional dependency

        return pd.DataFrame([r.model_dump(mode="json") for r in self])

    @classmethod
    def from_dataframe(cls, frame: pd.DataFrame) -> Self:
        """Build a table from one row per record; missing values become ``None``."""
        rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
        return cls(cls.record.model_validate(row) for row in rows)  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def write_into(self, file: h5py.File) -> None:
        """Write as the root table ``/<name>``."""
        node = file.create_group(self.spec.name)
        attrs: dict[str, Any] = {"column-order": list(self.spec.column_names)}
        attrs.update(self._meta_attrs())
        write_attrs(node, attrs)
        for spec in self.spec.columns:
            values = [getattr(r, spec.name) for r in self]
            write_column(
                node,
                spec.name,
                self._column_values(spec.name, values),
                attrs={"units": spec.units.value, "description": spec.description},
            )

    @classmethod
    def read_from(cls, file: h5py.File, problems: list[Problem] | None = None) -> Self:
        """Read ``/<name>`` if present; record its problems, or raise without a list."""
        table = cls()
        node = file.get(cls.spec.name)
        if node is None:
            return table
        where = node.name
        try:
            columns = {c: to_list(read_column(node[c])) for c in node}
            extra = cls._extra_fields(read_attrs(node))
            names = columns.get("name", [])
            duplicates = sorted(n for n, k in Counter(names).items() if k > 1)
            if duplicates:
                raise SchemaError(f"names {duplicates} are not unique")
            for i in range(len(names)):
                values = {
                    c: _known(v[i])
                    for c, v in columns.items()
                    if c in cls.record.model_fields
                }
                table.add(cls.record.model_validate({**values, **extra}))  # type: ignore[arg-type]
        except (SchemaError, ValidationError, KeyError, ValueError) as error:
            if problems is None:
                raise
            problems.append(Problem(where, describe(error)))
        return table

    @staticmethod
    def _column_values(name: str, values: list[Any]) -> Any:
        return values

    @staticmethod
    def _same(old: R, new: R) -> bool:
        return old.agrees(new)

    def _meta_attrs(self) -> dict[str, Any]:
        return {}

    @classmethod
    def _extra_fields(cls, attrs: dict[str, Any]) -> dict[str, Any]:
        return {}


class MicrographTable(_Table[MicrographRef]):
    """The ``/micrographs`` table, keyed by micrograph name."""

    spec = MICROGRAPHS
    record = MicrographRef

    @staticmethod
    def _same(old: MicrographRef, new: MicrographRef) -> bool:
        return old.matches(new)

    def _meta_attrs(self) -> dict[str, Any]:
        algorithms = {r.checksum_algorithm for r in self if r.checksum}
        algorithm = algorithms.pop() if algorithms else ChecksumAlgorithm.NONE
        return MicrographsMeta(checksum_algorithm=algorithm).to_attrs()

    @classmethod
    def _extra_fields(cls, attrs: dict[str, Any]) -> dict[str, Any]:
        meta = MicrographsMeta.from_attrs(attrs)
        return {"checksum_algorithm": meta.checksum_algorithm}

    @staticmethod
    def _column_values(name: str, values: list[Any]) -> Any:
        if name == "y_flipped":
            return np.asarray(values, dtype=bool)
        if name == "name":
            return np.asarray(values, dtype=object)
        fill = 0 if name in ("height", "width") else ""
        return np.ma.MaskedArray(
            np.array([fill if v is None else v for v in values]),
            mask=[v is None for v in values],
        )


class OpticsGroupTable(_Table[OpticsGroup]):
    """The ``/optics_groups`` table, keyed by optics-group name."""

    spec = OPTICS_GROUPS
    record = OpticsGroup

    @staticmethod
    def _column_values(name: str, values: list[Any]) -> Any:
        if name == "name":
            return np.asarray(values, dtype=object)
        # Floats have no nullable encoding; NaN marks an unknown value.
        return np.asarray([math.nan if v is None else v for v in values], dtype=float)


def _known(value: Any) -> Any:
    """``None`` for missing and NaN values."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
