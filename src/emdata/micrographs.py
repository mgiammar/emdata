"""Micrograph references: how particles and maps identify their micrograph."""

from __future__ import annotations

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
    height: PositiveInt
    width: PositiveInt
    pixel_size: PositiveFloat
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

    def matches(self, other: MicrographRef) -> bool:
        """Whether both refer to the same micrograph."""
        same = (
            self.name,
            self.height,
            self.width,
            self.pixel_size,
            self.y_flipped,
        ) == (
            other.name,
            other.height,
            other.width,
            other.pixel_size,
            other.y_flipped,
        )
        comparable = (
            self.checksum is not None
            and other.checksum is not None
            and self.checksum_algorithm == other.checksum_algorithm
        )
        return same and (not comparable or self.checksum == other.checksum)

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

        def nullable(values: list[str | None]) -> np.ma.MaskedArray[Any, Any]:
            return np.ma.MaskedArray(
                np.array([v or "" for v in values], dtype=object),
                mask=[v is None for v in values],
            )

        return ColumnGroup.create(
            "micrographs",
            {
                "name": names,
                "path": nullable([r.path for r in refs]),
                "height": [r.height for r in refs],
                "width": [r.width for r in refs],
                "pixel_size": [r.pixel_size for r in refs],
                "checksum": nullable([r.checksum for r in refs]),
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
        return [
            cls(
                checksum_algorithm=table.convention.checksum_algorithm,
                **{f: columns[f][i] for f in fields if columns[f][i] is not None},
            )
            for i in range(table.n or 0)
        ]
