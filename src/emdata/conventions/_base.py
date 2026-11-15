"""Base class for convention descriptors.

Fields declared with :func:`canonical` default to the value standard groups must
hold. Required fields without a canonical value must always be stated.
Descriptors are stored as one HDF5 attribute per field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

from emdata.errors import ConventionError

__all__ = ["AttrValue", "Convention", "canonical"]

AttrValue = str | int | float | bool | list[str] | list[int] | list[float]

_CANONICAL_KEY = "canonical"


def canonical(default: Any, description: str) -> Any:
    """Declare a descriptor field whose default is its canonical value.

    Parameters
    ----------
    default
        The canonical value. Standard groups must hold exactly this value.
    description
        What the descriptor settles; used for documentation and error messages.

    Returns
    -------
    Any
        A pydantic ``FieldInfo``, typed as ``Any`` so it can be used as a default.
    """
    return Field(
        default=default,
        description=description,
        json_schema_extra={_CANONICAL_KEY: True},
    )


class Convention(BaseModel):
    """Descriptor for one kind of quantity (i.e., one group in a dataset)."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True,
        use_attribute_docstrings=True,
    )

    convention: str

    # Populated by __pydantic_init_subclass__ for every concrete subclass.
    _canonical_fields: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Record which fields carry a canonical value."""
        super().__pydantic_init_subclass__(**kwargs)
        cls._canonical_fields = frozenset(
            name
            for name, info in cls.model_fields.items()
            if isinstance(info.json_schema_extra, dict)
            and info.json_schema_extra.get(_CANONICAL_KEY) is True
        )

    # ------------------------------------------------------------------
    # Canonical form
    # ------------------------------------------------------------------

    @classmethod
    def canonical_fields(cls) -> frozenset[str]:
        """Names of the fields that have a canonical value."""
        return cls._canonical_fields

    @classmethod
    def canonical_values(cls) -> dict[str, Any]:
        """Canonical value of every canonical field."""
        return {name: cls.model_fields[name].default for name in cls._canonical_fields}

    @classmethod
    def declared_fields(cls) -> frozenset[str]:
        """Names of fields that must be stated because they have no canonical value."""
        return frozenset(
            name
            for name, info in cls.model_fields.items()
            if name not in cls._canonical_fields and info.is_required()
        )

    def deviations(self) -> dict[str, tuple[Any, Any]]:
        """Canonical fields whose value is not canonical.

        Returns
        -------
        dict
            ``{name: (value, canonical value)}`` for each deviating field.
        """
        out: dict[str, tuple[Any, Any]] = {}
        for name, expected in self.canonical_values().items():
            value = getattr(self, name)
            if value != expected:
                out[name] = (value, expected)
        return out

    def is_canonical(self) -> bool:
        """Whether every canonical field holds its canonical value."""
        return not self.deviations()

    def require_canonical(self, where: str = "") -> None:
        """Raise :class:`~emdata.errors.ConventionError` if not canonical.

        Parameters
        ----------
        where
            Location used in the error message, e.g. ``"/particles/shift"``.
        """
        deviations = self.deviations()
        if deviations:
            location = f" at {where}" if where else ""
            details = "; ".join(
                f"{name} = {_show(value)!r} (canonical: {_show(expected)!r})"
                for name, (value, expected) in sorted(deviations.items())
            )
            raise ConventionError(
                f"{self.convention} convention{location} is not canonical: {details}"
            )

    # ------------------------------------------------------------------
    # Attribute (de)serialization
    # ------------------------------------------------------------------

    def to_attrs(self) -> dict[str, AttrValue]:
        """Serialize to flat attribute values."""
        return self.model_dump(mode="json", exclude_none=True)

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> Self:
        """Parse descriptor attributes, ignoring attributes that are not descriptors.

        Parameters
        ----------
        attrs
            Attribute mapping of an HDF5 group or dataset, already converted to
            plain Python values.
        """
        found = attrs.get("convention")
        expected = cls.model_fields["convention"].default

        if found is not None and found != expected:
            raise ConventionError(
                f"attributes describe a {found!r} convention, not {expected!r}"
            )

        known = {k: v for k, v in attrs.items() if k in cls.model_fields}

        return cls.model_validate(known)


def _show(value: Any) -> Any:
    """Render enum members by value in messages."""
    return getattr(value, "value", value)
