"""Exception hierarchy for emdata."""

from __future__ import annotations

__all__ = [
    "ConventionError",
    "EmdataError",
    "MissingGroupError",
    "SchemaError",
    "SpecVersionError",
]


class EmdataError(Exception):
    """Base class for every error raised by emdata."""


class SpecVersionError(EmdataError):
    """A file was written under a specification this version cannot read."""


class ConventionError(EmdataError, ValueError):
    """A convention descriptor is missing, unknown or not canonical where required."""


class SchemaError(EmdataError, ValueError):
    """Data does not match the schema of its group or table."""


class MissingGroupError(EmdataError, KeyError):
    """A consumer required a column group that the particle set does not have."""

    def __str__(self) -> str:
        # KeyError quotes its argument; show the message as written.
        return str(self.args[0]) if self.args else ""
