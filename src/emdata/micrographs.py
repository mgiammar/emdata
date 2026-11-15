"""Micrograph references: how particles and maps identify their micrograph."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
)

from emdata.columns import ColumnGroup
from emdata.conventions import MicrographsConvention
from emdata.conventions.vocabulary import ChecksumAlgorithm
from emdata.io import to_list

__all__ = ["MicrographRef"]


class MicrographRef(BaseModel):
    """One micrograph: a row of ``/micrographs``, or the reference of a maps entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[^/]+$")
    height: PositiveInt | None = None  # NOTE: is None if unknown
    width: PositiveInt | None = None  # NOTE: is None if unknown
    pixel_size: PositiveFloat | None = None
    path: str | None = None
    checksum: str | None = None
    checksum_algorithm: ChecksumAlgorithm = ChecksumAlgorithm.NONE
    y_flipped: bool = False

    @field_validator("name")
    @classmethod
    def _valid_group_name(cls, name: str) -> str:
        if name in (".", ".."):
            raise ValueError("micrograph name cannot be '.' or '..'")
        return name

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``; raises ``ValueError`` if unknown."""
        if self.height is None or self.width is None:
            raise ValueError(f"the shape of micrograph {self.name!r} is unknown")
        return self.height, self.width

    @property
    def is_complete(self) -> bool:
        """Whether the shape and pixel size are known."""
        return None not in (self.height, self.width, self.pixel_size)

    def matches(self, other: MicrographRef) -> bool:
        """Whether both refer to the same micrograph."""
        if (self.name, self.y_flipped) != (other.name, other.y_flipped):
            return False

        pairs: list[tuple[object, object]] = [
            (self.height, other.height),
            (self.width, other.width),
            (self.pixel_size, other.pixel_size),
        ]

        if self.checksum_algorithm == other.checksum_algorithm:
            pairs.append((self.checksum, other.checksum))

        return all(a == b for a, b in pairs if a is not None and b is not None)

    @staticmethod
    def to_table(refs: Sequence[MicrographRef]) -> ColumnGroup:
        """Build a ``/micrographs`` table; all refs must share a checksum algorithm."""
        algorithms = {r.checksum_algorithm for r in refs}
        if len(algorithms) > 1:
            raise ValueError(
                f"micrographs use different checksum algorithms {algorithms}"
            )
        names = [r.name for r in refs]
        if len(set(names)) != len(names):
            raise ValueError("micrograph names must be unique")

        def nullable(values: list[Any], fill: Any) -> np.ma.MaskedArray[Any, Any]:
            return np.ma.MaskedArray(
                np.array([fill if v is None else v for v in values]),
                mask=[v is None for v in values],
            )

        return ColumnGroup.create(
            "micrographs",
            {
                "name": names,
                "path": nullable([r.path for r in refs], ""),
                "height": nullable([r.height for r in refs], 0),
                "width": nullable([r.width for r in refs], 0),
                # Floats have no nullable encoding; NaN marks an unknown pixel size.
                "pixel_size": [
                    math.nan if r.pixel_size is None else r.pixel_size for r in refs
                ],
                "checksum": nullable([r.checksum for r in refs], ""),
                "y_flipped": [r.y_flipped for r in refs],
            },
            MicrographsConvention(
                checksum_algorithm=algorithms.pop() if refs else ChecksumAlgorithm.NONE
            ),
            table=True,
        )

    @classmethod
    def from_table(cls, table: ColumnGroup) -> list[MicrographRef]:
        """Read every row of a ``/micrographs`` table."""
        assert isinstance(table.convention, MicrographsConvention)
        columns = {
            name: to_list(column.values) for name, column in table.columns.items()
        }
        fields = set(cls.model_fields) & set(columns)

        def known(value: Any) -> bool:
            return value is not None and not (
                isinstance(value, float) and math.isnan(value)
            )

        return [
            cls(
                checksum_algorithm=table.convention.checksum_algorithm,
                **{f: columns[f][i] for f in fields if known(columns[f][i])},
            )
            for i in range(table.n or 0)
        ]
