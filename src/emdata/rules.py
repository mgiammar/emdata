"""Validation rules for particle sets and their micrograph maps."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from emdata.errors import Problem
from emdata.io import Categorical

if TYPE_CHECKING:
    from emdata.maps import MicrographMaps
    from emdata.particles import ParticleSet

__all__ = ["maps_problems", "problems"]

_OPTICS = ("voltage", "spherical_aberration", "amplitude_contrast")


def problems(particles: ParticleSet) -> list[Problem]:
    """Every problem with a particle set as a whole; empty when it is valid."""
    return [
        *_group_problems(particles),
        *_image_problems(particles),
        *_id_problems(particles),
        *_table_problems(particles),
        *_reference_problems(particles),
    ]


def maps_problems(
    maps: Iterable[MicrographMaps], particles: ParticleSet | None = None
) -> list[Problem]:
    """Check that maps written beside a particle set agree with its tables."""
    if particles is None:
        return []

    found = []

    for entry in maps:
        where = f"/maps/{entry.micrograph.name}"
        name = entry.micrograph.name

        if name in particles.micrographs and not particles.micrographs[name].matches(
            entry.micrograph
        ):
            found.append(
                Problem(where, f"micrograph disagrees with /micrographs {name!r}")
            )
        group = entry.optics.name

        if group in particles.optics_groups and not particles.optics_groups[
            group
        ].agrees(entry.optics):
            found.append(
                Problem(where, f"optics disagree with /optics_groups {group!r}")
            )
    return found


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _group_problems(particles: ParticleSet) -> Iterable[Problem]:
    """Check required columns, metadata and group dependencies."""
    for name, group in particles.groups.items():
        spec, where = group.spec, f"/particles/{name}"

        if spec is None:
            continue

        missing = [c for c in spec.required_columns if c not in group.columns]

        if missing:
            yield Problem(where, f"missing required columns {missing}")

        if spec.meta is not None and group.meta is None:
            yield Problem(where, f"needs its {spec.meta.__name__}")

        for needed in spec.requires_groups:
            if needed not in particles.groups:
                yield Problem(where, f"requires group {needed!r}")


def _image_problems(particles: ParticleSet) -> Iterable[Problem]:
    """Images are in stacks (path and index) or embedded, and match their size."""
    embedded = particles.arrays.get("image")
    if not particles.has("image"):
        if embedded is not None:
            yield Problem(
                "/particles/arrays/image",
                "embedded images need an image group (pixel size, size and state)",
            )
        return

    image = particles.image
    has_path, has_index = "path" in image.columns, "index" in image.columns

    if has_path != has_index:
        yield Problem("/particles/image", "needs both path and index, or neither")
    elif not has_path and embedded is None:
        yield Problem("/particles/image", "without path and index needs arrays/image")

    if embedded is not None and "size" in image.columns:
        shape = embedded.shape[1:]

        if len(shape) != 2 or shape[0] != shape[1]:
            yield Problem(
                "/particles/arrays/image", f"must hold square images, not {shape}"
            )
        elif np.any(image["size"] != shape[0]):
            yield Problem(
                "/particles/image/size", f"differs from the images' {shape[0]}"
            )


def _id_problems(particles: ParticleSet) -> Iterable[Problem]:
    duplicates = particles.n - len(np.unique(particles.ids))
    if duplicates:
        yield Problem("/particles/id", f"{duplicates} duplicate ids")


def _table_problems(particles: ParticleSet) -> Iterable[Problem]:
    """No two micrograph names for one file; one checksum algorithm."""
    refs = list(particles.micrographs)
    for label, key in (
        ("path", lambda r: r.path),
        (
            "checksum",
            lambda r: (r.checksum_algorithm, r.checksum) if r.checksum else None,
        ),
    ):
        counts = Counter(key(r) for r in refs if key(r) is not None)
        shared = sorted(
            r.name for r in refs if key(r) is not None and counts[key(r)] > 1
        )
        if shared:
            yield Problem("/micrographs", f"micrographs {shared} share a {label}")
    algorithms = {r.checksum_algorithm for r in refs if r.checksum}
    if len(algorithms) > 1:
        yield Problem(
            "/micrographs", f"different checksum algorithms {sorted(algorithms)}"
        )


def _reference_problems(particles: ParticleSet) -> Iterable[Problem]:
    """Names resolve, and particles with a CTF reach a complete optics group."""
    for ref in particles.micrographs:
        group = ref.optics_group

        if group is not None and group not in particles.optics_groups:
            yield Problem(
                "/micrographs", f"optics group {group!r} of {ref.name!r} is not defined"
            )

    if not particles.has("source"):
        return

    names = _used_names(particles.source.columns["micrograph"].values)
    unknown = sorted(n for n in names if n not in particles.micrographs)

    if unknown:
        yield Problem(
            "/particles/source/micrograph",
            f"micrographs {unknown} are not in /micrographs",
        )

    if not particles.has("ctf"):
        return

    no_optics = []

    for name in sorted(names - set(unknown)):
        group = particles.micrographs[name].optics_group
        record = particles.optics_groups.get(group)
        if record is None or any(getattr(record, f) is None for f in _OPTICS):
            no_optics.append(name)

    if no_optics:
        yield Problem(
            "/particles/ctf",
            f"micrographs {no_optics[:5]}{'...' if len(no_optics) > 5 else ''} have no "
            "optics group with voltage, spherical aberration and amplitude contrast",
        )

    angles = particles.absolute_ctf()["astigmatism_angle"]
    if np.isnan(angles).any():
        yield Problem(
            "/particles/ctf",
            f"{int(np.isnan(angles).sum())} particles have no astigmatism_angle, "
            "neither their own nor from their optics group's reference CTF",
        )


def _used_names(values: object) -> set[str]:
    if isinstance(values, Categorical):
        used = np.unique(values.codes[values.codes >= 0])
        return {str(values.categories[i]) for i in used}
    return {str(v) for v in np.unique(np.asarray(values).astype(str))}
