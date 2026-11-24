"""RELION 5 STAR files, via starfile.

- Particle files (``data_optics`` + ``data_particles``): :func:`read`, :func:`write`.
- Picks: a coordinate index (``autopick.star``, ``manualpick.star``) listing one
  coordinate file per micrograph: :func:`read_coordinates`, :func:`write_coordinates`.
- Micrograph files (``corrected_micrographs.star``, ``micrographs_ctf.star``):
  :func:`read_micrographs`. Passed as ``micrographs=`` to the readers, they give
  micrographs their pixel size and picks their CTF.

Columns map to standard groups as below; every other column is kept under its RELION
name in ``ext.relion`` (particle block) or ``ext.relion_optics`` (optics block, one
value per particle), so reading and writing a file returns the same columns. A group
is not mapped when one of its columns holds RELION's ``-999`` (unset), or class or
half-set numbers below 1 (e.g. ``rlnClassNumber = 0`` from LoG picking).

========================================  ======================================
RELION                                    emdata
========================================  ======================================
rlnImageName ``000123@stack.mrcs``        image/index (0-based), image/path
rlnImagePixelSize, rlnImageSize           image/pixel_size, size
rlnMicrographName                         source/micrograph, ``/micrographs``
rlnCoordinateX, Y                         position/x, y
rlnAngleRot, Tilt, Psi                    pose/phi, theta, psi
rlnOriginXAngst, YAngst                   shift/x, y (sign flipped)
rlnDefocusU, V, Angle, rlnPhaseShift,     ctf/defocus_offset = V,
rlnCtfBfactor, rlnCtfScalefactor          astigmatism_offset = U - V,
                                          astigmatism_angle, phase_shift, ...
rlnOpticsGroupName, rlnVoltage,           the micrograph's ``/optics_groups`` row
rlnSphericalAberration,
rlnAmplitudeContrast
rlnMicrographPixelSize (micrograph file)  its pixel size
rlnRandomSubset                           split/half_set (0-based)
rlnClassNumber                            class/label (0-based)
rlnAutopickFigureOfMerit                  pick/score
========================================  ======================================

Particle files do not record the micrograph pixel size
(``rlnMicrographOriginalPixelSize`` is the movie's, kept in ``ext.relion_optics``);
pass the micrograph file to know it.
RELION's optics groups have no reference CTF, so the ctf offsets read are absolute
values; writing uses each particle's absolute CTF (:meth:`ParticleSet.absolute_ctf`).
A particle set without micrograph names gets one name-only micrograph per image stack.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import starfile
from pydantic import JsonValue

from emdata.errors import SchemaError
from emdata.images import write_stacks
from emdata.io import Categorical, atomic_path
from emdata.metadata import (
    Contrast,
    CtfApplied,
    ImageState,
    Normalization,
    PickScore,
    ScoreKind,
    Tristate,
)
from emdata.micrographs import MicrographRef, OpticsGroup
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.schema import STANDARD_GROUPS

__all__ = ["read", "read_coordinates", "read_micrographs", "write", "write_coordinates"]

PathLike = str | os.PathLike[str]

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
# Optics group fields; the pixel size comes from micrograph files only.
_OPTICS: Final = {
    "voltage": "rlnVoltage",
    "spherical_aberration": "rlnSphericalAberration",
    "amplitude_contrast": "rlnAmplitudeContrast",
}
# Columns a group needs in the STAR file, where they differ from the group's own.
_RELION_REQUIRED: Final = {"ctf": ("defocus_u", "defocus_v", "astigmatism_angle")}
_IMAGE_OPTICS: Final = {"pixel_size": "rlnImagePixelSize", "size": "rlnImageSize"}
_GROUP_NAME: Final = "rlnOpticsGroupName"
# Columns of a coordinate file besides ext.relion.
_COORDINATES: Final = (
    "rlnCoordinateX",
    "rlnCoordinateY",
    "rlnAutopickFigureOfMerit",
    "rlnClassNumber",
)
_INDEX_FILE: Final = "coordinates.star"
_UNSET: Final = -999
# RELION value -> emdata value, for every mapped column of the group, and back.
# RELION's origin is subtracted (center = coordinate - origin); its labels are 1-based.
_FROM_RELION: Final[Mapping[str, Callable[[Any], Any]]] = {
    "shift": np.negative,
    "split": lambda v: v - 1,
    "class": lambda v: v - 1,
}
_TO_RELION: Final[Mapping[str, Callable[[Any], Any]]] = {
    "shift": np.negative,
    "split": lambda v: v + 1,
    "class": lambda v: v + 1,
}
_PICK_SCORE: Final = PickScore(
    score_kind=ScoreKind.FIGURE_OF_MERIT, higher_is_better=True
)

# RELION's default background circle is 75% of the box.
_BACKGROUND_FRACTION: Final = 0.75


def read(
    path: PathLike,
    *,
    image: ImageState | None = None,
    micrographs: PathLike | None = None,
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
        says, not whitened, dose weighting unknown; recorded as assumed.
    micrographs
        A micrograph STAR file (see :func:`read_micrographs`), for the micrographs'
        pixel sizes and full paths, which particle files do not record.
    """
    optics, block = _blocks(path, "optics", "particles")
    star = _columns(block)
    if "rlnOpticsGroup" not in star:
        raise SchemaError(f"{path} does not assign particles to optics groups")

    sources: dict[PathLike, str] = {path: "relion_particles"}
    if micrographs is not None:
        sources[micrographs] = "relion_micrographs"
    particles = ParticleSet(len(block), provenance=_provenance("relion.read", sources))
    rows = _optics_rows(optics, star["rlnOpticsGroup"])
    names = _group_names(optics)
    for record in _optics_groups(optics, _OPTICS):
        particles.optics_groups.add(record)

    used = {"rlnOpticsGroup", "rlnImageName", "rlnMicrographName"}
    if "rlnImageName" in star:
        index, stacks = zip(
            *(str(s).split("@", 1) for s in star["rlnImageName"]), strict=True
        )
        columns: dict[str, Any] = {
            "index": np.asarray(index, dtype=np.int64) - 1,  # RELION's is 1-based
            "path": np.asarray(stacks),
        }
        columns.update(
            {
                c: optics[r].to_numpy()[rows]
                for c, r in _IMAGE_OPTICS.items()
                if r in optics
            }
        )
        particles.set_group("image", columns, image or _default_image(optics))

    micrograph_names = star.get("rlnMicrographName")
    if micrograph_names is None and "rlnImageName" in star:
        micrograph_names = particles.image["path"]  # name-only micrographs
        _set_source(particles, micrograph_names, names[rows], paths=False)
    elif micrograph_names is not None:
        _set_source(particles, micrograph_names, names[rows])

    _set_standard(particles, star, used)
    extra = [
        c
        for c in optics.columns
        if c not in ("rlnOpticsGroup", _GROUP_NAME)
        and c not in _OPTICS.values()
        and c not in _IMAGE_OPTICS.values()
    ]
    if extra:
        particles["ext.relion_optics"] = {
            c: _compact(optics[c].to_numpy()[rows]) for c in extra
        }
    _set_extension(particles, star, used)

    if micrographs is not None:
        _add_micrograph_files(particles, micrographs)
    return particles


def read_micrographs(path: PathLike) -> tuple[list[MicrographRef], list[OpticsGroup]]:
    """Read the micrographs and optics groups of a RELION micrograph STAR file.

    Parameters
    ----------
    path
        STAR file with ``data_optics`` and ``data_micrographs`` blocks, e.g.
        ``corrected_micrographs.star`` or ``micrographs_ctf.star``. The optics
        groups' pixel size is ``rlnMicrographPixelSize``.
    """
    optics, table = _blocks(path, "optics", "micrographs")
    groups = _optics_groups(optics, {**_OPTICS, "pixel_size": "rlnMicrographPixelSize"})
    group_of = _group_names(optics)[_optics_rows(optics, table["rlnOpticsGroup"])]
    paths = table["rlnMicrographName"].astype(str).tolist()
    refs = [
        MicrographRef(name=name, path=p, optics_group=group)
        for name, p, group in zip(_stems(paths), paths, group_of, strict=True)
    ]
    return refs, groups


def read_coordinates(
    index: PathLike,
    *,
    micrographs: PathLike | None = None,
    root: PathLike | None = None,
) -> ParticleSet:
    """Read RELION picks: a coordinate index and the coordinate files it lists.

    Parameters
    ----------
    index
        STAR file with a ``data_coordinate_files`` block (``rlnMicrographName``,
        ``rlnMicrographCoordinates``), e.g. ``AutoPick/job004/autopick.star``.
    micrographs
        A micrograph STAR file, for the micrographs' optics groups and pixel sizes.
        From ``micrographs_ctf.star``, each particle also gets its micrograph's CTF,
        as RELION's Extract does.
    root
        RELION project directory, which the paths in ``index`` are relative to;
        default the working directory.
    """
    (files,) = _blocks(index, "coordinate_files")
    frames = []
    for micrograph, coordinates in zip(
        files["rlnMicrographName"], files["rlnMicrographCoordinates"], strict=True
    ):
        (frame,) = starfile.read(
            Path(root or ".") / coordinates, always_dict=True
        ).values()
        frames.append(frame.assign(rlnMicrographName=micrograph))
    star = _columns(pd.concat(frames, ignore_index=True))

    sources: dict[PathLike, str] = {index: "relion_coordinates"}
    if micrographs is not None:
        sources[micrographs] = "relion_micrographs"
    particles = ParticleSet(
        len(star["rlnMicrographName"]),
        provenance=_provenance("relion.read_coordinates", sources),
    )
    groups: npt.NDArray[Any] = np.full(particles.n, None, dtype=object)

    if micrographs is not None:
        _, table = _blocks(micrographs, "optics", "micrographs")
        refs, records = read_micrographs(micrographs)
        lookup = {ref.name: i for i, ref in enumerate(refs)}
        try:
            rows = [lookup[n] for n in _stems(star["rlnMicrographName"].tolist())]
        except KeyError as error:
            raise SchemaError(
                f"micrograph {error.args[0]!r} is not in {micrographs}"
            ) from None
        for column in _GROUPS["ctf"].values():
            if column in table:
                star[column] = table[column].to_numpy()[rows]
        groups = np.asarray([refs[i].optics_group for i in rows], dtype=object)
        for record in records:
            particles.optics_groups.add(record)

    used = {"rlnMicrographName"}
    _set_source(particles, star["rlnMicrographName"], groups)
    _set_standard(particles, star, used)
    _set_extension(particles, star, used)
    return particles


def write(
    particles: ParticleSet,
    path: PathLike,
    *,
    stacks: PathLike | None = None,
) -> None:
    """Write a RELION 5 particle STAR file atomically.

    Parameters
    ----------
    particles
        The particle set; every micrograph needs an optics group.
    path
        The STAR file.
    stacks
        Directory to write embedded images to as MRC stacks, one per micrograph
        (see :func:`emdata.images.write_stacks`). Needed for embedded images, which
        RELION cannot read.
    """
    particles.require("source")
    if particles.has("optics"):
        raise SchemaError(
            "RELION has no per-particle optics; remove the optics group "
            f"({list(particles.optics.columns)}) to write"
        )
    if stacks is not None:
        particles = write_stacks(particles, stacks)

    groups = np.asarray(
        [
            particles.micrographs[str(n)].optics_group
            for n in particles["source/micrograph"]
        ],
        dtype=object,
    )
    if any(g is None for g in groups):
        raise SchemaError("every micrograph needs an optics group for RELION")
    used = [g for g in particles.optics_groups.names if g in set(groups)]
    number = {name: i + 1 for i, name in enumerate(used)}

    columns = _particle_columns(particles)
    columns["rlnOpticsGroup"] = np.asarray([number[g] for g in groups])
    optics = _optics_block(particles, used, groups)
    _write_star({"optics": optics, "particles": pd.DataFrame(columns)}, path)


def write_coordinates(particles: ParticleSet, directory: PathLike) -> Path:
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

    names = particles["source/micrograph"].astype(str)
    entries = []
    for name in dict.fromkeys(names):
        ref = particles.micrographs[name]
        path = directory / f"{name}.star"
        _write_star(frame[names == name], path)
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
# Reading helpers
# ---------------------------------------------------------------------------


def _blocks(path: PathLike, *names: str) -> list[pd.DataFrame]:
    """Read the named data blocks of a STAR file, in order."""
    blocks = starfile.read(path, always_dict=True)
    missing = [f"data_{n}" for n in names if n not in blocks]
    if missing:
        raise SchemaError(f"{path} has no {', '.join(missing)} block")
    return [blocks[n] for n in names]


def _columns(frame: pd.DataFrame) -> dict[str, npt.NDArray[Any]]:
    return {c: frame[c].to_numpy() for c in frame.columns}


def _group_names(optics: pd.DataFrame) -> npt.NDArray[np.object_]:
    """Name of each optics block row: rlnOpticsGroupName, else opticsGroup<n>."""
    if _GROUP_NAME in optics:
        return optics[_GROUP_NAME].astype(str).to_numpy(dtype=object)
    numbers = optics["rlnOpticsGroup"].astype(int)
    return np.asarray([f"opticsGroup{n}" for n in numbers], dtype=object)


def _optics_rows(optics: pd.DataFrame, groups: Any) -> npt.NDArray[np.intp]:
    """Row of the optics block for each rlnOpticsGroup number."""
    lookup = {int(g): i for i, g in enumerate(optics["rlnOpticsGroup"])}
    try:
        return np.asarray([lookup[int(g)] for g in groups], dtype=np.intp)
    except KeyError as error:
        raise SchemaError(
            f"rlnOpticsGroup {error.args[0]} is not in data_optics"
        ) from None


def _optics_groups(
    optics: pd.DataFrame, fields: Mapping[str, str]
) -> list[OpticsGroup]:
    names = _group_names(optics)
    return [
        OpticsGroup(
            name=names[i],
            **{f: float(optics[r].iloc[i]) for f, r in fields.items() if r in optics},
        )
        for i in range(len(optics))
    ]


def _set_source(
    particles: ParticleSet,
    files: npt.NDArray[Any],
    groups: npt.NDArray[Any],
    *,
    paths: bool = True,
) -> None:
    """Set source/micrograph (file stems) and add each micrograph with its group."""
    unique, rows = np.unique(np.asarray(files).astype(str), return_inverse=True)
    names = np.asarray(_stems(unique.tolist()), dtype=object)
    for i, (name, path) in enumerate(zip(names, unique.tolist(), strict=True)):
        group = set(groups[rows == i].tolist())
        if len(group) > 1:
            raise SchemaError(
                f"particles of micrograph {name!r} differ in optics group"
            )
        particles.micrographs.add(
            MicrographRef(
                name=name, path=path if paths else None, optics_group=group.pop()
            )
        )
    particles["source/micrograph"] = names[rows]


def _set_standard(
    particles: ParticleSet, star: Mapping[str, npt.NDArray[Any]], used: set[str]
) -> None:
    """Set each standard group whose columns are present and set; add them to used."""
    for name, mapping in _GROUPS.items():
        present = {c: star[r] for c, r in mapping.items() if r in star}
        required = _RELION_REQUIRED.get(name, STANDARD_GROUPS[name].required_columns)
        if not set(required) <= set(present) or (
            name == "position" and "rlnMicrographName" not in star
        ):
            continue
        if any(np.any(v == _UNSET) for v in present.values()):
            continue
        if name in _FROM_RELION:
            present = {c: _FROM_RELION[name](v) for c, v in present.items()}
        if name in ("split", "class") and any(np.any(v < 0) for v in present.values()):
            continue
        used.update(mapping[c] for c in present)
        if name == "ctf":
            present = _ctf_offsets(present)
        particles.set_group(name, present, _PICK_SCORE if name == "pick" else None)


def _ctf_offsets(absolute: dict[str, Any]) -> dict[str, Any]:
    """RELION's absolute U and V as offsets from a zero reference.

    ``U - V`` is exact for defoci within a factor of two of each other (Sterbenz), so
    ``V + (U - V)`` gives back ``U`` bit for bit.
    """
    u = np.asarray(absolute.pop("defocus_u"), dtype=np.float64)
    v = np.asarray(absolute.pop("defocus_v"), dtype=np.float64)
    return {"defocus_offset": v, "astigmatism_offset": u - v, **absolute}


def _set_extension(
    particles: ParticleSet, star: Mapping[str, npt.NDArray[Any]], used: set[str]
) -> None:
    extra = {c: v for c, v in star.items() if c not in used}
    if extra:
        particles["ext.relion"] = extra


def _add_micrograph_files(particles: ParticleSet, path: PathLike) -> None:
    """Fill in full paths and, through the optics groups, the micrograph pixel sizes."""
    refs, records = read_micrographs(path)
    by_name = {ref.name: ref for ref in refs}
    pixel = {record.name: record.pixel_size for record in records}
    sizes: dict[str, set[float | None]] = {}
    for ref in particles.micrographs:
        known = by_name.get(ref.name)
        if known is None:
            continue
        particles.micrographs.update(ref.name, path=known.path)
        if ref.optics_group is not None:
            size = pixel.get(known.optics_group or "")
            sizes.setdefault(ref.optics_group, set()).add(size)
    for group, values in sizes.items():
        if len(values) > 1:
            raise SchemaError(
                f"micrographs of optics group {group!r} differ in pixel size {values}"
            )
        particles.optics_groups.update(group, pixel_size=values.pop())


def _provenance(operation: str, sources: Mapping[PathLike, str]) -> Provenance:
    """Provenance of a read: the source files with checksums, and the operation."""
    files = tuple(
        SourceFile(
            path=str(path),
            role=role,
            checksum=f"sha256:{hashlib.sha256(Path(path).read_bytes()).hexdigest()}",
        )
        for path, role in sources.items()
    )
    paths: dict[str, JsonValue] = {role: str(path) for path, role in sources.items()}
    return Provenance(producer="relion", sources=files).with_operation(
        Operation(name=operation, parameters=paths)
    )


def _default_image(optics: pd.DataFrame) -> ImageState:
    sizes = set(optics["rlnImageSize"].tolist()) if "rlnImageSize" in optics else set()
    premultiplied = set(optics.get("rlnCtfDataAreCtfPremultiplied", pd.Series([0])))
    if len(sizes) != 1 or len(premultiplied) != 1:
        raise SchemaError(
            "optics groups differ in image size or CTF premultiplication; "
            "pass image= to state the image state"
        )
    return ImageState(
        contrast=Contrast.DARK_PARTICLES,
        normalization=Normalization.BACKGROUND_MEAN0_STD1,
        normalization_diameter=_BACKGROUND_FRACTION * sizes.pop(),
        ctf_applied=CtfApplied.MULTIPLIED if premultiplied.pop() else CtfApplied.NONE,
        whitened=Tristate.FALSE,
        dose_weighted=Tristate.UNKNOWN,
        assumed=True,
    )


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


# ---------------------------------------------------------------------------
# Writing helpers
# ---------------------------------------------------------------------------


def _write_star(data: pd.DataFrame | dict[str, pd.DataFrame], path: PathLike) -> None:
    with atomic_path(path) as temporary:
        starfile.write(data, temporary, float_format=_float_format)


def _float_format(value: float) -> str:
    """Shortest exact representation that still reads back as a float (100.0)."""
    return repr(float(value))


def _particle_columns(particles: ParticleSet) -> dict[str, Any]:
    """RELION particle columns of every group but the optics group number."""
    columns: dict[str, Any] = {}

    if particles.has("image"):
        image = particles.image
        if "path" not in image:
            raise SchemaError(
                "RELION needs image stacks on disk; pass stacks= to write the "
                "embedded images"
            )
        index = image["index"] + 1
        columns["rlnImageName"] = [
            f"{i:06d}@{p}" for i, p in zip(index, image["path"], strict=True)
        ]

    if particles.has("source"):
        refs = [particles.micrographs[str(n)] for n in particles["source/micrograph"]]
        if all(ref.path is not None for ref in refs):  # not name-only micrographs
            columns["rlnMicrographName"] = np.asarray(
                [r.path for r in refs], dtype=object
            )

    for name, mapping in _GROUPS.items():
        if name == "ctf":
            if particles.has("ctf"):
                columns.update(_ctf_columns(particles))
            continue
        if particles.has(name):
            group = particles.group(name)
            values = {c: group[c] for c in mapping if c in group}
            if name in _TO_RELION:
                values = {c: _TO_RELION[name](v) for c, v in values.items()}
            columns.update({mapping[c]: v for c, v in values.items()})

    if particles.has("ext.relion"):
        extension = particles.group("ext.relion")
        columns.update({c: extension[c] for c in extension.columns})

    return columns


def _ctf_columns(particles: ParticleSet) -> dict[str, Any]:
    """RELION's absolute CTF columns, from each particle's reference plus offsets."""
    absolute = particles.absolute_ctf()
    if np.isnan(absolute["astigmatism_angle"]).any():
        raise SchemaError("RELION needs every particle's astigmatism angle")
    ctf = particles.ctf
    groups = list(particles.optics_groups)
    columns = {
        _GROUPS["ctf"][c]: absolute[c]
        for c in ("defocus_u", "defocus_v", "astigmatism_angle")
    }
    for column in ("phase_shift", "b_factor"):
        if column in ctf or any(getattr(g, column) is not None for g in groups):
            columns[_GROUPS["ctf"][column]] = absolute[column]
    if "scale" in ctf:
        columns[_GROUPS["ctf"]["scale"]] = absolute["scale"]
    return columns


def _optics_block(
    particles: ParticleSet, used: list[str], groups: npt.NDArray[Any]
) -> pd.DataFrame:
    """Build data_optics for the optics groups ``used``, in order."""
    first = [int(np.flatnonzero(groups == name)[0]) for name in used]
    block: dict[str, Any] = {
        _GROUP_NAME: used,
        "rlnOpticsGroup": np.arange(1, len(used) + 1),
    }
    records = [particles.optics_groups[name] for name in used]
    for field, relion in _OPTICS.items():
        values = [getattr(r, field) for r in records]
        if all(v is not None for v in values):
            block[relion] = values

    if particles.has("image"):
        image = particles.image
        for column, relion in _IMAGE_OPTICS.items():
            if column not in image:
                continue
            values = []
            for name in used:
                distinct = np.unique(image[column][groups == name])
                if len(distinct) > 1:
                    raise SchemaError(
                        f"images of optics group {name!r} differ in {column}; "
                        "RELION needs one per group"
                    )
                values.append(distinct[0])
            block[relion] = values

    if particles.has("ext.relion_optics"):
        extension = particles.group("ext.relion_optics")
        block.update({c: extension[c][first] for c in extension.columns})

    block.setdefault("rlnImageDimensionality", np.full(len(used), 2))
    if particles.has("image"):
        state = particles.image.meta
        assert isinstance(state, ImageState)
        premultiplied = int(state.ctf_applied is CtfApplied.MULTIPLIED)
        block.setdefault(
            "rlnCtfDataAreCtfPremultiplied", np.full(len(used), premultiplied)
        )
    return pd.DataFrame(block)
