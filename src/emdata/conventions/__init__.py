"""Convention descriptors for each group and dataset type."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from emdata.conventions import vocabulary
from emdata.conventions._base import AttrValue, Convention, canonical
from emdata.conventions.models import (
    ClassConvention,
    CTFConvention,
    GridConvention,
    ImageConvention,
    MicrographsConvention,
    OpticsConvention,
    PickConvention,
    PoseConvention,
    PositionConvention,
    ShiftConvention,
    SplitConvention,
    TemplateMatchConvention,
)
from emdata.errors import ConventionError

__all__ = [
    "CONVENTIONS",
    "AttrValue",
    "CTFConvention",
    "ClassConvention",
    "Convention",
    "GridConvention",
    "ImageConvention",
    "MicrographsConvention",
    "OpticsConvention",
    "PickConvention",
    "PoseConvention",
    "PositionConvention",
    "ShiftConvention",
    "SplitConvention",
    "TemplateMatchConvention",
    "canonical",
    "parse_convention",
    "vocabulary",
]

CONVENTIONS: Mapping[str, type[Convention]] = MappingProxyType(
    {
        model.model_fields["convention"].default: model
        for model in (
            PositionConvention,
            ShiftConvention,
            PoseConvention,
            CTFConvention,
            OpticsConvention,
            ImageConvention,
            SplitConvention,
            ClassConvention,
            PickConvention,
            TemplateMatchConvention,
            MicrographsConvention,
            GridConvention,
        )
    }
)


def parse_convention(attrs: Mapping[str, Any]) -> Convention:
    """Build the descriptor model named by an attribute mapping.

    Parameters
    ----------
    attrs
        Attributes of an HDF5 group or dataset as plain Python values. Must
        contain a ``convention`` key; other non-descriptor keys are ignored.

    Returns
    -------
    Convention
        The parsed convention.

    Raises
    ------
    ConventionError
        If ``convention`` is missing or names no known descriptor model.
    """
    name = attrs.get("convention")
    if name is None:
        raise ConventionError("attributes carry no 'convention' descriptor")
    try:
        model = CONVENTIONS[name]
    except KeyError:
        known = ", ".join(sorted(CONVENTIONS))
        raise ConventionError(f"unknown convention {name!r}; known: {known}") from None
    return model.from_attrs(attrs)
