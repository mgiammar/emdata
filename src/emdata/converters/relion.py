"""RELION 5 STAR files, via starfile.

- Particle files (``data_optics`` + ``data_particles``): :func:`read`, :func:`write`.
- Picks: a coordinate index (``autopick.star``, ``manualpick.star``) listing one
  coordinate file per micrograph: :func:`read_coordinates`, :func:`write_coordinates`.
- Micrograph files (``corrected_micrographs.star``, ``micrographs_ctf.star``):
  :func:`read_micrographs`; ``micrographs_ctf.star`` also gives picks their CTF.

Columns map to standard groups as below; every other column is kept under its RELION
name in ``ext.relion`` (particle block) or ``ext.relion_optics`` (optics block, one
value per particle), so reading and writing a file returns the same columns. A group
is not mapped when one of its columns holds RELION's ``-999`` (unset), or class or
half-set numbers below 1 (e.g. ``rlnClassNumber = 0`` from LoG picking).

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
from emdata.images import write_stacks
from emdata.io import Categorical, atomic_path
from emdata.micrographs import MicrographRef
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.schema import STANDARD_GROUPS

__all__ = ["read", "read_coordinates", "read_micrographs", "write", "write_coordinates"]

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
# Optics of micrograph files, where the pixel size is the micrograph's.
_MICROGRAPH_OPTICS: Final = {
    **{k: v for k, v in _OPTICS.items() if k not in ("pixel_size", "image_size")},
    "pixel_size": "rlnMicrographPixelSize",
}
# Columns of a coordinate file besides ext.relion.
_COORDINATES: Final = (
    "rlnCoordinateX",
    "rlnCoordinateY",
    "rlnAutopickFigureOfMerit",
    "rlnClassNumber",
)
_INDEX_FILE: Final = "coordinates.star"
_UNSET: Final = -999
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
        pixel size that particle files do not record; see :func:`read_micrographs`.
    """
    assumed = image is None
    optics, particles = _blocks(path, "optics", "particles")
    star = _columns(particles)

    if "rlnOpticsGroup" not in star:
        raise SchemaError(f"{path} does not assign particles to optics groups")

    if "rlnImageName" in star and image is None:
        image = _default_image(optics)

    provenance = _provenance(
        "relion.read",
        {path: "relion_particles"},
        image_state_assumed=assumed,
    )
    return _particle_set(
        star,
        optics,
        optics_columns=_OPTICS,
        image=image,
        micrographs=micrographs,
        provenance=provenance,
    )


def read_micrographs(path: str | os.PathLike[str]) -> list[MicrographRef]:
    """Read the micrographs of a RELION micrograph STAR file, with their pixel size.

    Parameters
    ----------
    path
        STAR file with ``data_optics`` and ``data_micrographs`` blocks, e.g.
        ``corrected_micrographs.star`` or ``micrographs_ctf.star``.
    """
    optics, micrographs = _blocks(path, "optics", "micrographs")
    rows = _optics_rows(optics, micrographs["rlnOpticsGroup"].to_numpy())
    paths = micrographs["rlnMicrographName"].astype(str).tolist()
    pixel = optics.get("rlnMicrographPixelSize")
    sizes = [None] * len(paths) if pixel is None else pixel.to_numpy()[rows]

    return [
        MicrographRef(name=name, path=p, pixel_size=size)
        for name, p, size in zip(_stems(paths), paths, sizes, strict=True)
    ]


def read_coordinates(
    index: str | os.PathLike[str],
    *,
    ctf: str | os.PathLike[str] | None = None,
    micrographs: Iterable[MicrographRef] = (),
    project_dir: str | os.PathLike[str] = ".",
) -> ParticleSet:
    """Read RELION picks: a coordinate index and the coordinate files it lists.

    Parameters
    ----------
    index
        STAR file with a ``data_coordinate_files`` block (``rlnMicrographName``,
        ``rlnMicrographCoordinates``), e.g. ``AutoPick/job004/autopick.star``.
    ctf
        ``micrographs_ctf.star``. Each particle then gets its micrograph's CTF and
        optics group, as RELION's Extract does, and micrographs their pixel size.
        The optics pixel size is then the micrograph's, since picks have no images.
    micrographs
        Known micrographs, matched by name; they take precedence over ``ctf``.
    project_dir
        RELION project directory, which the paths in ``index`` are relative to.
    """
    (files,) = _blocks(index, "coordinate_files")
    frames = []

    for micrograph, coordinates in zip(
        files["rlnMicrographName"], files["rlnMicrographCoordinates"], strict=True
    ):
        (frame,) = starfile.read(
            Path(project_dir) / coordinates, always_dict=True
        ).values()
        frames.append(frame.assign(rlnMicrographName=micrograph))

    star = _columns(pd.concat(frames, ignore_index=True))
    known = {r.name: r for r in micrographs}
    sources = {index: "relion_coordinates"}
    optics = None

    if ctf is not None:
        optics, table = _blocks(ctf, "optics", "micrographs")
        names = _stems(table["rlnMicrographName"].astype(str).tolist())
        lookup = {name: i for i, name in enumerate(names)}
        try:
            rows = [lookup[n] for n in _stems(star["rlnMicrographName"].tolist())]
        except KeyError as error:
            raise SchemaError(f"micrograph {error.args[0]!r} is not in {ctf}") from None
        for column in (*_GROUPS["ctf"].values(), "rlnOpticsGroup"):
            if column in table:
                star[column] = table[column].to_numpy()[rows]
        known = {r.name: r for r in read_micrographs(ctf)} | known
        sources[ctf] = "relion_micrographs_ctf"

    provenance = _provenance("relion.read_coordinates", sources)
    return _particle_set(
        star,
        optics,
        optics_columns=_MICROGRAPH_OPTICS,
        image=None,
        micrographs=known.values(),
        provenance=provenance,
    )


def write(
    particles: ParticleSet,
    path: str | os.PathLike[str],
    *,
    stacks: str | os.PathLike[str] | None = None,
) -> None:
    """Write a RELION 5 particle STAR file atomically.

    Parameters
    ----------
    particles
        The particle set; needs ``optics``.
    path
        The STAR file.
    stacks
        Directory to write embedded images to as MRC stacks, one per micrograph
        (see :func:`emdata.images.write_stacks`). Needed for embedded images, which
        RELION cannot read.
    """
    particles.require("optics")

    if stacks is not None:
        particles = write_stacks(particles, stacks)

    columns = _particle_columns(particles)

    groups = particles.optics["group"]
    used, first, rows = np.unique(groups, return_index=True, return_inverse=True)
    columns["rlnOpticsGroup"] = rows + 1
    optics = _optics_block(particles, used, first)

    blocks = {"optics": optics, "particles": pd.DataFrame(columns)}
    _write_star(blocks, path)


def write_coordinates(
    particles: ParticleSet, directory: str | os.PathLike[str]
) -> Path:
    """Write picks as RELION coordinate files plus an index, for RELION's Extract.

    Each micrograph's particles go to ``<directory>/<micrograph name>.star``, with
    the position, pick score, class and ``ext.relion`` columns. The index,
    ``<directory>/coordinates.star``, lists them; pass ``directory`` relative to the
    RELION project directory, since RELION resolves the index's paths from there.

    Returns
    -------
    Path
        The index file.
    """
    particles.require("source", "position")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    columns = _particle_columns(particles)
    extension = (
        set(particles.group("ext.relion").columns)
        if particles.has("ext.relion")
        else set()
    )
    keep = [c for c in columns if c in _COORDINATES or c in extension]
    frame = pd.DataFrame({c: columns[c] for c in keep})

    refs = MicrographRef.from_table(particles.table("micrographs"))
    sources = particles.source["micrograph"]
    entries = []

    for row in np.unique(sources):
        ref = refs[row]
        path = directory / f"{ref.name}.star"
        _write_star(frame[sources == row], path)
        entries.append(
            {
                "rlnMicrographName": ref.path or ref.name,
                "rlnMicrographCoordinates": str(path),
            }
        )

    index = directory / _INDEX_FILE
    _write_star({"coordinate_files": pd.DataFrame(entries)}, index)
    return index


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _blocks(path: str | os.PathLike[str], *names: str) -> list[pd.DataFrame]:
    """Read the named data blocks of a STAR file, in order."""
    blocks = starfile.read(path, always_dict=True)
    missing = [f"data_{n}" for n in names if n not in blocks]

    if missing:
        raise SchemaError(f"{path} has no {', '.join(missing)} block")

    return [blocks[n] for n in names]


def _columns(frame: pd.DataFrame) -> dict[str, npt.NDArray[Any]]:
    return {c: frame[c].to_numpy() for c in frame.columns}


def _write_star(
    data: pd.DataFrame | dict[str, pd.DataFrame], path: str | os.PathLike[str]
) -> None:
    with atomic_path(path) as temporary:
        starfile.write(data, temporary, float_format=_float_format)


def _particle_set(
    star: dict[str, npt.NDArray[Any]],
    optics: pd.DataFrame | None,
    *,
    optics_columns: Mapping[str, str],
    image: ImageConvention | None,
    micrographs: Iterable[MicrographRef],
    provenance: Provenance,
) -> ParticleSet:
    """Build a particle set from RELION columns, one entry per particle."""
    used = {"rlnOpticsGroup", "rlnImageName", "rlnMicrographName"}
    groups = _standard_groups(star, used)
    tables = []

    if optics is not None:
        rows = _optics_rows(optics, star["rlnOpticsGroup"])
        groups.append(ColumnGroup.create("optics", {"group": rows}))
        tables.append(_optics_table(optics, optics_columns))
        extra = [
            c
            for c in optics.columns
            if c != "rlnOpticsGroup" and c not in optics_columns.values()
        ]

        if extra:
            groups.append(
                ColumnGroup.create(
                    "ext.relion_optics",
                    {c: _compact(optics[c].to_numpy()[rows]) for c in extra},
                )
            )

    if "rlnImageName" in star:
        assert image is not None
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

    extra_columns = {c: v for c, v in star.items() if c not in used}

    if extra_columns:
        groups.append(ColumnGroup.create("ext.relion", extra_columns))

    return ParticleSet.create(groups, tables=tables, provenance=provenance)


def _standard_groups(
    star: Mapping[str, npt.NDArray[Any]], used: set[str]
) -> list[ColumnGroup]:
    """Build each standard group whose columns are present and set; add them to used."""
    groups = []

    for name, mapping in _GROUPS.items():
        present = {c: star[r] for c, r in mapping.items() if r in star}
        required = STANDARD_GROUPS[name].required_columns

        if not set(required) <= set(present) or (
            name == "position" and "rlnMicrographName" not in star
        ):
            continue

        if any(np.any(v == _UNSET) for v in present.values()):
            continue

        convention = None

        if name in _PRESET:
            present, convention = to_canonical(present, _PRESET[name])

        if name in ("split", "class") and any(np.any(v < 0) for v in present.values()):
            continue

        used.update(mapping[c] for c in present)
        groups.append(ColumnGroup.create(name, present, convention))

    return groups


def _particle_columns(particles: ParticleSet) -> dict[str, Any]:
    """RELION particle columns of every group but optics."""
    columns: dict[str, Any] = {}

    if particles.has("image"):
        image = particles.image

        if "path" not in image:
            raise SchemaError(
                "RELION needs image stacks on disk; pass stacks= to write the "
                "embedded images"
            )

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

    if particles.has("ext.relion"):
        extension = particles.group("ext.relion")
        columns.update({c: extension[c] for c in extension.columns})

    return columns


def _provenance(
    operation: str,
    sources: Mapping[str | os.PathLike[str], str],
    **parameters: bool,
) -> Provenance:
    """Provenance of a read: the source files with checksums, and the operation."""
    files = tuple(
        SourceFile(
            path=str(path),
            role=role,
            checksum=f"sha256:{hashlib.sha256(Path(path).read_bytes()).hexdigest()}",
        )
        for path, role in sources.items()
    )
    paths = {role: str(path) for path, role in sources.items()}
    return Provenance(producer="relion", sources=files).with_operation(
        Operation(name=operation, parameters={**paths, **parameters})
    )


def _optics_rows(optics: pd.DataFrame, groups: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Row of the optics block for each particle's rlnOpticsGroup number."""
    lookup = {int(g): i for i, g in enumerate(optics["rlnOpticsGroup"])}
    try:
        return np.asarray([lookup[int(g)] for g in groups], dtype=np.int64)
    except KeyError as error:
        raise SchemaError(
            f"rlnOpticsGroup {error.args[0]} is not in data_optics"
        ) from None


def _optics_table(optics: pd.DataFrame, columns: Mapping[str, str]) -> ColumnGroup:
    values: dict[str, Any] = {
        c: optics[r].to_numpy() for c, r in columns.items() if r in optics
    }
    # Micrograph optics describe no particle images.
    values.setdefault("image_size", np.ma.masked_all(len(optics), dtype=np.int64))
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
    names = _stems(unique.tolist())
    refs = []

    for name, path in zip(names, unique.tolist(), strict=True):
        ref = by_name.get(name, MicrographRef(name=name))
        refs.append(ref.model_copy(update={"path": ref.path or path}))

    return rows, MicrographRef.to_table(refs)


def _stems(paths: list[str]) -> list[str]:
    """Micrograph names: file stems, which must be unique among distinct paths."""
    stems = [PurePosixPath(p).stem for p in paths]
    distinct = dict(zip(paths, stems, strict=True))

    if len(set(distinct.values())) != len(distinct):
        raise SchemaError("different micrograph paths share a file stem")

    return stems


def _compact(values: npt.NDArray[Any]) -> Any:
    """Store repeated strings as categoricals."""
    return Categorical.from_values(values) if values.dtype.kind in "OUT" else values
