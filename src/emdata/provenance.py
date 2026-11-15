"""Provenance: who produced a dataset, from what, and what was done to it since."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from emdata.spec import package_version

__all__ = ["Operation", "Provenance", "SourceFile"]


class _Frozen(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True
    )


class SourceFile(_Frozen):
    """A file the dataset was derived from."""

    path: str = Field(min_length=1)
    role: str | None = None  # Type of file coming from which program
    checksum: str | None = None  # as "<algorithm>:<hex digest>"


class Operation(_Frozen):
    """One step in a dataset's history (conversion, selection, picking, ...)."""

    name: str = Field(min_length=1)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    writer: str = "emdata"
    writer_version: str = Field(default_factory=package_version)


class Provenance(_Frozen):
    """Producer, configuration, source files and history of a dataset."""

    producer: str | None = None  # Original program which produced the data
    producer_version: str | None = None
    config: dict[str, JsonValue] = Field(default_factory=dict)
    sources: tuple[SourceFile, ...] = ()
    history: tuple[Operation, ...] = ()

    def with_operation(self, operation: Operation) -> Self:
        """Return a copy with ``operation`` appended to the history."""
        return self.model_copy(update={"history": (*self.history, operation)})

    def merged(self, *others: Provenance) -> Self:
        """Combine provenance of concatenated datasets."""
        everyone: tuple[Provenance, ...] = (self, *others)
        same_producer = len({(p.producer, p.producer_version) for p in everyone}) == 1
        same_config = all(p.config == self.config for p in everyone)
        return self.model_copy(
            update={
                "producer": self.producer if same_producer else None,
                "producer_version": self.producer_version if same_producer else None,
                "config": self.config if same_config else {},
                "sources": tuple(s for p in everyone for s in p.sources),
                "history": tuple(h for p in everyone for h in p.history),
            }
        )
