"""2D template matching: the standard result fields and particles from them.

A template-matching search (Leopard-EM, Panther-EM, cisTEM) writes, per micrograph, a
:class:`~emdata.maps.MicrographMaps` with the fieldset ``template_match`` on the
valid-correlation grid (:meth:`~emdata.maps.Grid.valid_correlation`). Its fields are
:data:`TEMPLATE_MATCH_FIELDS`; ``score``, ``mean`` and ``std`` are in unit-variance
correlation units (``spec.CONVENTIONS["template_match"]``).

The maps are dense by default. With a :class:`SparseSpec`, the fields listed in
``keep_dense`` stay dense in ``template_match`` and the others are kept only near
detections, in the sparse fieldset ``template_match.sparse``; readers look a field
up in either (:meth:`MicrographMaps.fieldset_of`, :func:`field_values`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from emdata.errors import SchemaError
from emdata.maps import Field, FieldMeta, FieldSet, Grid, MicrographMaps
from emdata.metadata import ScoreKind, TemplateMatchScore
from emdata.particles import ParticleSet
from emdata.provenance import Operation

__all__ = [
    "FIELDSET",
    "LARGE_STD",
    "SPARSE_FIELDSET",
    "TEMPLATE_MATCH_FIELDS",
    "SparseSpec",
    "field_values",
    "particles_from_maps",
    "template_match_fieldsets",
]

FIELDSET: Final = "template_match"
SPARSE_FIELDSET: Final = "template_match.sparse"
LARGE_STD: Final = 1e10
"""``std`` where nothing was searched or stored: such positions score z = 0."""

TEMPLATE_MATCH_FIELDS: Final[Mapping[str, FieldMeta]] = {
    "score": FieldMeta(
        score_kind=ScoreKind.MIP,
        higher_is_better=True,
        description="Maximum correlation over the search, unit-variance units.",
        fill=0.0,
    ),
    "z_score": FieldMeta(
        score_kind=ScoreKind.Z_SCORE,
        higher_is_better=True,
        description="(score - mean) / std.",
        fill=0.0,
    ),
    "mean": FieldMeta(
        description="Mean correlation over the search, unit-variance units.", fill=0.0
    ),
    "std": FieldMeta(
        description="Standard deviation of the correlation over the search.",
        fill=LARGE_STD,
    ),
    "phi": FieldMeta(units="degree", description="ZYZ Euler angle of the best match."),
    "theta": FieldMeta(
        units="degree", description="ZYZ Euler angle of the best match."
    ),
    "psi": FieldMeta(units="degree", description="ZYZ Euler angle of the best match."),
    "defocus_offset": FieldMeta(
        units="angstrom",
        description="Defocus offset of the best match from the micrograph's.",
    ),
    "n_correlations": FieldMeta(
        description="Number of correlations searched at the position.", fill=0
    ),
}
"""Standard fields of ``template_match`` with their metadata (``n_correlations`` is
optional)."""

_REQUIRED: Final = tuple(f for f in TEMPLATE_MATCH_FIELDS if f != "n_correlations")
_SCORE: Final = TemplateMatchScore(score_kind=ScoreKind.MIP, higher_is_better=True)


@dataclass(frozen=True)
class SparseSpec:
    """Which positions keep the full result: near likely detections.

    Positions with ``z_score >= z_threshold - z_margin``, grown by ``dilate`` grid
    pixels. Fields in ``keep_dense`` stay dense everywhere.
    """

    z_threshold: float
    z_margin: float = 1.0
    dilate: int = 0
    keep_dense: tuple[str, ...] = ("score", "z_score")

    def support(
        self, z_score: npt.ArrayLike, grid: Grid
    ) -> npt.NDArray[np.integer[Any]]:
        """Flat grid indices to keep, from the dense z-score map."""
        from emdata.maps import support_from_mask

        z = np.asarray(z_score, dtype=np.float64)
        keep = np.isfinite(z) & (z >= self.z_threshold - self.z_margin)
        return support_from_mask(keep, dilate=self.dilate, grid=grid)


def template_match_fieldsets(
    grid: Grid,
    fields: Mapping[str, npt.ArrayLike],
    *,
    sparse: SparseSpec | None = None,
    producer: str | None = None,
    meta: Mapping[str, FieldMeta] | None = None,
) -> dict[str, FieldSet]:
    """Build the standard fieldsets of a dense search result on ``grid``.

    Parameters
    ----------
    grid
        The valid-correlation grid.
    fields
        Dense ``grid``-shaped arrays: every field of :data:`TEMPLATE_MATCH_FIELDS`
        but the optional ``n_correlations``, in unit-variance correlation units.
    sparse
        Keep the fields not in ``sparse.keep_dense`` only on its support.
    producer
        Program that computed the fields.
    meta
        Metadata replacing the standard metadata of some fields.

    Returns
    -------
    dict
        ``{"template_match": ...}``, plus ``"template_match.sparse"`` when sparse.
    """
    missing = [f for f in _REQUIRED if f not in fields]
    unknown = sorted(set(fields) - set(TEMPLATE_MATCH_FIELDS))
    if missing or unknown:
        raise SchemaError(
            f"template_match fields: missing {missing}, not standard {unknown}"
        )
    metadata = {**TEMPLATE_MATCH_FIELDS, **(meta or {})}
    arrays = {name: np.asarray(values) for name, values in fields.items()}
    dense_names = list(arrays) if sparse is None else list(sparse.keep_dense)
    unknown_dense = sorted(set(dense_names) - set(arrays))
    if unknown_dense:
        raise SchemaError(f"keep_dense names unknown fields {unknown_dense}")

    def fieldset(names: list[str]) -> FieldSet:
        return FieldSet(
            grid,
            {n: Field(arrays[n], metadata[n]) for n in names},
            producer=producer,
        )

    out = {FIELDSET: fieldset(dense_names)}
    if sparse is not None:
        rest = [n for n in arrays if n not in sparse.keep_dense]
        if rest:
            support = sparse.support(arrays["z_score"], grid)
            out[SPARSE_FIELDSET] = fieldset(rest).restrict(support)
    return out


def field_values(
    maps: MicrographMaps, name: str, rows: npt.ArrayLike, cols: npt.ArrayLike
) -> npt.NDArray[Any]:
    """Sample a template-matching field at grid indices, dense or sparse."""
    fieldset = maps.fieldset_of(name, (FIELDSET, SPARSE_FIELDSET))
    return maps.fieldsets[fieldset].sample(name, rows, cols)


def particles_from_maps(
    maps: MicrographMaps, rows: npt.ArrayLike, cols: npt.ArrayLike
) -> ParticleSet:
    """Particles detected at grid indices ``(rows, cols)`` of the template-match maps.

    Each particle gets ``source``, ``position`` (the micrograph pixel of its grid
    index), ``template_match`` (the fields there), ``pose`` (its detection angles)
    and ``ctf`` (its ``defocus_offset`` from the micrograph's optics group, which
    holds the reference CTF).
    """
    rows = np.asarray(rows, dtype=np.int64).ravel()
    cols = np.asarray(cols, dtype=np.int64).ravel()
    grid = maps.fieldsets[FIELDSET].grid
    values = {
        name: field_values(maps, name, rows, cols)
        for name in TEMPLATE_MATCH_FIELDS
        if name in _REQUIRED or _has(maps, name)
    }
    n = len(rows)
    y, x = grid.to_micrograph(rows, cols)
    particles = ParticleSet(
        n,
        micrographs=[maps.micrograph],
        optics_groups=[maps.optics],
        provenance=maps.provenance.with_operation(
            Operation(
                name="template_match.particles_from_maps",
                parameters={"micrograph": maps.micrograph.name, "n": n},
            )
        ),
    )
    particles["source/micrograph"] = [maps.micrograph.name] * n
    particles["position"] = {"x": x, "y": y}
    particles.set_group(
        "template_match",
        dict(values),
        _SCORE,
    )
    particles["pose"] = {a: values[a] for a in ("phi", "theta", "psi")}
    particles["ctf"] = {"defocus_offset": values["defocus_offset"]}
    return particles


def _has(maps: MicrographMaps, name: str) -> bool:
    try:
        maps.fieldset_of(name, (FIELDSET, SPARSE_FIELDSET))
    except KeyError:
        return False
    return True
