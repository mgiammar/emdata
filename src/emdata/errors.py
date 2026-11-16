"""Exception hierarchy for emdata."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "EmdataError",
    "MissingGroupError",
    "Problem",
    "SchemaError",
    "SpecVersionError",
    "describe",
]


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a particle set or file, at its HDF5 path."""

    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


class EmdataError(Exception):
    """Base class for every error raised by emdata."""


class SpecVersionError(EmdataError):
    """A file was written under a specification this version cannot read."""


class SchemaError(EmdataError, ValueError):
    """Data does not match the schema of its group or table."""


class MissingGroupError(EmdataError, KeyError):
    """A consumer required a column group that the particle set does not have."""

    def __str__(self) -> str:
        # KeyError quotes its argument; show the message as written.
        return str(self.args[0]) if self.args else ""


def describe(error: Exception) -> str:
    """Render an exception (including pydantic validation errors) as one line."""
    errors = getattr(error, "errors", None)
    if callable(errors):  # pydantic.ValidationError
        parts = []
        for e in errors():
            loc = ".".join(map(str, e["loc"]))
            msg = e["msg"].removeprefix("Value error, ")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts)
    if isinstance(error, KeyError) and error.args:
        return str(error.args[0])
    return str(error)
