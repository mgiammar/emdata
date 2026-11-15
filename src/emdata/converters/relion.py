"""RELION 5 particle STAR files (``data_optics`` + ``data_particles``), via starfile.

Columns map to standard groups as below; every other column is kept under its RELION
name in ``ext.relion`` (particle block) or ``ext.relion_optics`` (optics block, one
value per particle), so reading and writing a file returns the same columns.

========================================  ======================================
RELION                                    emdata
========================================  ======================================
rlnImageName ``000123@stack.mrcs``        image/index (0-based), image/path
rlnMicrographName                         source/micrograph, ``/micrographs``
rlnCoordinateX, Y                         position/x, y
rlnAngleRot, Tilt, Psi                    pose/phi, theta, psi
rlnOriginXAngst, YAngst                   shift/x, y (sign flipped)
rlnDefocusU, V, Angle, rlnPhaseShift,     ctf/defocus_u, defocus_v,
rlnCtfBfactor, rlnCtfScalefactor          astigmatism_angle, phase_shift, ...
rlnOpticsGroup                            optics/group (row of ``/optics``)
rlnRandomSubset                           split/half_set (0-based)
rlnClassNumber                            class/label (0-based)
rlnAutopickFigureOfMerit                  pick/score
========================================  ======================================
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import starfile

from emdata.columns import ColumnGroup
from emdata.conventions import (
    ClassConvention,
    Convention,
    ImageConvention,
    PickConvention,
    ShiftConvention,
    SplitConvention,
)
from emdata.conventions.vocabulary import (
    Contrast,
    CtfApplied,
    IndexBase,
    Normalization,
    ScoreKind,
    ShiftSign,
    Tristate,
)
from emdata.convert import from_canonical, to_canonical
from emdata.errors import SchemaError
from emdata.io import Categorical, atomic_path
from emdata.micrographs import MicrographRef
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.schema import STANDARD_GROUPS

__all__ = ["read", "write"]

# Standard group -> {emdata column: RELION column}.
_GROUPS: Final = {
    "position": {"x": "rlnCoordinateX", "y": "rlnCoordinateY"},
    "pose": {"phi": "rlnAngleRot", "theta": "rlnAngleTilt", "psi": "rlnAnglePsi"},
    "shift": {"x": "rlnOriginXAngst", "y": "rlnOriginYAngst"},
    "ctf": {
        "defocus_u": "rlnDefocusU",
        "defocus_v": "rlnDefocusV",
        "astigmatism_angle": "rlnDefocusAngle",
        "phase_shift": "rlnPhaseShift",
        "b_factor": "rlnCtfBfactor",
        "scale": "rlnCtfScalefactor",
    },
    "split": {"half_set": "rlnRandomSubset"},
    "class": {"label": "rlnClassNumber"},
    "pick": {"score": "rlnAutopickFigureOfMerit"},
}
_OPTICS: Final = {
    "voltage": "rlnVoltage",
    "spherical_aberration": "rlnSphericalAberration",
    "amplitude_contrast": "rlnAmplitudeContrast",
    "pixel_size": "rlnImagePixelSize",
    "image_size": "rlnImageSize",
}
# RELION's conventions, where they differ from the canonical ones.
_PRESET: Final[Mapping[str, Convention]] = {
    "shift": ShiftConvention(sign=ShiftSign.CENTER_IS_POSITION_MINUS_SHIFT),
    "split": SplitConvention(index_base=IndexBase.ONE),
    "class": ClassConvention(index_base=IndexBase.ONE),
    "pick": PickConvention(score_kind=ScoreKind.FIGURE_OF_MERIT, higher_is_better=True),
}

# RELION's default background circle is 75% of the box.
_BACKGROUND_FRACTION: Final = 0.75


def read(
    path: str | os.PathLike[str],
    *,
    image: ImageConvention | None = None,
    micrographs: Iterable[MicrographRef] = (),
) -> ParticleSet:
    """Read a RELION 5 particle STAR file.

    Parameters
    ----------
    path
        STAR file with ``data_optics`` and ``data_particles`` blocks.
    image
        State of the particle images, which RELION does not record. By default,
        RELION's usual extraction output: dark particles, background normalized
        within 75% of the box, CTF premultiplied as ``rlnCtfDataAreCtfPremultiplied``
        says, not whitened, dose weighting unknown.
    micrographs
        Known micrographs, matched by name (file stem), to fill in the shape and
        pixel size that particle files do not record.
    """
    assumed = image is None
    blocks = starfile.read(path, always_dict=True)

    if not {"optics", "particles"} <= set(blocks):
        raise SchemaError(
            f"{path} is not a RELION 5 particle file: it needs data_optics and "
            "data_particles blocks"
        )

    optics_df, particles_df = blocks["optics"], blocks["particles"]

    if "rlnOpticsGroup" not in particles_df or "rlnOpticsGroup" not in optics_df:
        raise SchemaError(f"{path} does not assign particles to optics groups")

    star = {c: particles_df[c].to_numpy() for c in particles_df.columns}
    used = {"rlnOpticsGroup", "rlnImageName", "rlnMicrographName"}

    groups, tables = [], []
    for name, mapping in _GROUPS.items():
        present = {c: star[r] for c, r in mapping.items() if r in star}
        required = STANDARD_GROUPS[name].required_columns

        if not set(required) <= set(present) or (
            name == "position" and "rlnMicrographName" not in star
        ):
            continue

        used.update(mapping[c] for c in present)
        convention = None

        if name in _PRESET:
            present, convention = to_canonical(present, _PRESET[name])

        groups.append(ColumnGroup.create(name, present, convention))

    rows = _optics_rows(optics_df, star["rlnOpticsGroup"])
    groups.append(ColumnGroup.create("optics", {"group": rows}))
    tables.append(_optics_table(optics_df))
    optics_extra = [c for c in optics_df.columns if c not in used | {*_OPTICS.values()}]

    if optics_extra:
        groups.append(
            ColumnGroup.create(
                "ext.relion_optics",
                {c: _compact(optics_df[c].to_numpy()[rows]) for c in optics_extra},
            )
        )

    if "rlnImageName" in star:
        if image is None:
            image = _default_image(optics_df)
        preset = image.model_copy(update={"index_base": IndexBase.ONE})
        index, stacks = zip(
            *(str(s).split("@", 1) for s in star["rlnImageName"]), strict=True
        )
        columns, convention = to_canonical(
            {"index": np.asarray(index, dtype=np.int64), "path": np.asarray(stacks)},
            preset,
        )
        groups.append(ColumnGroup.create("image", columns, convention))

    if "rlnMicrographName" in star:
        source, table = _micrographs(star["rlnMicrographName"], micrographs)
        groups.append(ColumnGroup.create("source", {"micrograph": source}))
        tables.append(table)

    extra = {c: v for c, v in star.items() if c not in used}
    if extra:
        groups.append(ColumnGroup.create("ext.relion", extra))

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    provenance = Provenance(
        producer="relion",
        sources=(
            SourceFile(
                path=str(path), role="relion_particles", checksum=f"sha256:{digest}"
            ),
        ),
    ).with_operation(
        Operation(
            name="relion.read",
            parameters={"path": str(path), "image_state_assumed": assumed},
        )
    )
    return ParticleSet.create(groups, tables=tables, provenance=provenance)


def write(particles: ParticleSet, path: str | os.PathLike[str]) -> None:
    """Write a RELION 5 particle STAR file atomically."""
    particles.require("optics")
    columns: dict[str, Any] = {}

    if particles.has("image"):
        image = particles.image

        # NOTE: could support automatic export of embedded images to .mrcs stacks...
        if "path" not in image:
            raise SchemaError("RELION needs image stacks on disk, not embedded images")

        assert isinstance(image.convention, ImageConvention)

        preset = image.convention.model_copy(update={"index_base": IndexBase.ONE})
        index = from_canonical({"index": image["index"]}, preset)["index"]
        columns["rlnImageName"] = [
            f"{i:06d}@{p}" for i, p in zip(index, image["path"], strict=True)
        ]

    if particles.has("source"):
        refs = MicrographRef.from_table(particles.table("micrographs"))
        names = np.asarray([r.path or r.name for r in refs], dtype=object)
        columns["rlnMicrographName"] = names[particles.source["micrograph"]]

    for name, mapping in _GROUPS.items():
        if particles.has(name):
            group = particles.group(name)
            values = {c: group[c] for c in mapping if c in group}
            if name in _PRESET:
                values = from_canonical(values, _PRESET[name])
            columns.update({mapping[c]: v for c, v in values.items()})

    groups = particles.optics["group"]
    used, first, rows = np.unique(groups, return_index=True, return_inverse=True)
    columns["rlnOpticsGroup"] = rows + 1
    optics = _optics_block(particles, used, first)

    if particles.has("ext.relion"):
        extension = particles.group("ext.relion")
        columns.update({c: extension[c] for c in extension.columns})

    blocks = {"optics": optics, "particles": pd.DataFrame(columns)}
    with atomic_path(path) as temporary:
        starfile.write(blocks, temporary, float_format=_float_format)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _optics_rows(optics: pd.DataFrame, groups: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Row of the optics block for each particle's rlnOpticsGroup number."""
    lookup = {int(g): i for i, g in enumerate(optics["rlnOpticsGroup"])}
    try:
        return np.asarray([lookup[int(g)] for g in groups], dtype=np.int64)
    except KeyError as error:
        raise SchemaError(
            f"rlnOpticsGroup {error.args[0]} is not in data_optics"
        ) from None


def _optics_table(optics: pd.DataFrame) -> ColumnGroup:
    values = {c: optics[r].to_numpy() for c, r in _OPTICS.items() if r in optics}
    return ColumnGroup.create("optics", values, table=True)


def _optics_block(
    particles: ParticleSet, used: npt.NDArray[Any], first: npt.NDArray[Any]
) -> pd.DataFrame:
    """Build data_optics for the optics rows ``used``; ``first`` particle of each."""
    table = particles.table("optics")
    block: dict[str, Any] = {"rlnOpticsGroup": np.arange(1, len(used) + 1)}

    for column, relion in _OPTICS.items():
        if column in table:
            values = table[column][used]
            if not np.ma.is_masked(values):
                block[relion] = np.ma.getdata(values)

    if particles.has("ext.relion_optics"):
        extension = particles.group("ext.relion_optics")
        block.update({c: extension[c][first] for c in extension.columns})

    block.setdefault(
        "rlnOpticsGroupName", [f"opticsGroup{i}" for i in block["rlnOpticsGroup"]]
    )
    block.setdefault("rlnImageDimensionality", np.full(len(used), 2))

    if particles.has("image"):
        image = particles.image.convention
        assert isinstance(image, ImageConvention)
        premultiplied = int(image.ctf_applied is CtfApplied.MULTIPLIED)
        block.setdefault(
            "rlnCtfDataAreCtfPremultiplied", np.full(len(used), premultiplied)
        )
    return pd.DataFrame(block)


def _float_format(value: float) -> str:
    """Shortest exact representation that still reads back as a float (100.0)."""
    return repr(float(value))


def _default_image(optics: pd.DataFrame) -> ImageConvention:
    sizes = set(optics["rlnImageSize"].tolist()) if "rlnImageSize" in optics else set()
    premultiplied = set(optics.get("rlnCtfDataAreCtfPremultiplied", pd.Series([0])))
    if len(sizes) != 1 or len(premultiplied) != 1:
        raise SchemaError(
            "optics groups differ in image size or CTF premultiplication; "
            "pass image= to state the image convention"
        )
    return ImageConvention(
        contrast=Contrast.DARK_PARTICLES,
        normalization=Normalization.BACKGROUND_MEAN0_STD1,
        normalization_diameter=_BACKGROUND_FRACTION * sizes.pop(),
        ctf_applied=CtfApplied.MULTIPLIED if premultiplied.pop() else CtfApplied.NONE,
        whitened=Tristate.FALSE,
        dose_weighted=Tristate.UNKNOWN,
    )


def _micrographs(
    paths: npt.NDArray[Any], known: Iterable[MicrographRef]
) -> tuple[npt.NDArray[Any], ColumnGroup]:
    """Source rows and the micrographs table; names are file stems."""
    by_name = {r.name: r for r in known}
    unique, rows = np.unique(paths.astype(str), return_inverse=True)
    names = [PurePosixPath(p).stem for p in unique]

    if len(set(names)) != len(names):
        raise SchemaError("different micrograph paths share a file stem")

    refs = []

    for name, path in zip(names, unique.tolist(), strict=True):
        ref = by_name.get(name, MicrographRef(name=name))
        refs.append(ref.model_copy(update={"path": ref.path or path}))

    return rows, MicrographRef.to_table(refs)


def _compact(values: npt.NDArray[Any]) -> Any:
    """Store repeated strings as categoricals."""
    return Categorical.from_values(values) if values.dtype.kind in "OUT" else values
