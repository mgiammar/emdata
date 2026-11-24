"""Leopard-EM (v1.3) particle stacks and match-template results.

Particle stacks are CSV files (optionally compressed) or HDF5 files
(``ParticleStackHDF5``, format versions 1 and 2); :func:`read` and :func:`write` choose
by file suffix. Match-template results (one HDF5 file, or eight MRC maps) become
:class:`~emdata.maps.MicrographMaps` through :func:`read_match_template`.
:func:`from_dataframe` and :func:`to_dataframe` map a Leopard-EM particle table in
memory, for code that still works with one.

Leopard-EM reads and writes emdata natively from the emdata integration on; this
module imports files written by earlier versions.

Leopard-EM conventions, from its v1.3.1 source and its torch dependencies:

- ``pos_x``, ``pos_y`` index the valid cross-correlation grid: the top-left corner of
  the template. The particle center is ``pos + template // 2``.
- Euler angles are ZYZ intrinsic in degrees, built with ``roma.euler_to_rotmat`` and
  applied by ``torch-fourier-slice`` as RELION's are: emdata's angles.
- ``defocus_u`` lies along ``astigmatism_angle``, measured from +x toward +y
  (torch-ctf 0.6.0's code; its docstring says otherwise). Leopard-EM <= 1.3.1 uses
  ``|defocus_u - defocus_v|``, so its CTF puts the larger defocus along the angle
  when ``defocus_u < defocus_v``; values are converted as written.
- The CTF sign is not stored, only its parameters. torch-ctf >= 0.7 (teamtomo #173),
  which Leopard-EM uses from the contrast-inversion change on, returns the CTF of
  dark-particle images (``-amplitude_contrast`` at zero frequency), the negative of
  RELION's ``getCTF``; the same parameters describe both.
- ``correlation_variance`` holds a standard deviation, despite its name.
  TODO: Correct this in Leopard-EM v1.4 and later.

Mapping (standard groups hold the current estimate, ``template_match`` the detection):

==========================================  ========================================
Leopard-EM                                  emdata
==========================================  ========================================
micrograph_path, pixel_size                 source/micrograph, ``/micrographs``
pos_x, pos_y (template corner)              position/x, y (particle center)
refined_pos_x, y                            shift/x, y = (refined - pos) * pixel_size
refined_phi, theta, psi (else phi, ...)     pose/phi, theta, psi
refined_relative_defocus                    ctf/defocus_offset
(else relative_defocus)
defocus_u, defocus_v, astigmatism_angle,    the micrograph's optics group (one per
phase_shift, ctf_B_factor, voltage,         micrograph, named after it): reference
spherical_aberration,                       CTF and microscope
amplitude_contrast_ratio, pixel_size
mip, scaled_mip, correlation_mean,          template_match/score, z_score, mean, std,
correlation_variance, total_correlations,   n_correlations, phi, theta, psi,
phi, theta, psi, relative_defocus           defocus_offset
image_stack (HDF5 stacks)                   arrays/image, image
==========================================  ========================================

``pos_*_img``, ``pos_*_img_angstrom`` and their ``refined_`` forms are derived from
the above and regenerated on write. ``refined_mip`` and ``refined_scaled_mip`` fill
``template_refine``. Every other column (``particle_id``, paths, Zernike
coefficients, ...) is kept in ``ext.leopard_em``. The file attributes of HDF5 stacks
(box sizes, pre-processing flags, versions) are kept in the provenance ``config``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

import h5py
import mrcfile
import numpy as np
import numpy.typing as npt
import pandas as pd

from emdata.columns import Column, ColumnGroup
from emdata.errors import SchemaError
from emdata.io import Categorical, atomic_h5, atomic_path, read_attrs
from emdata.maps import Field, FieldSet, Grid, MicrographMaps
from emdata.metadata import (
    Contrast,
    CtfApplied,
    ImageState,
    Normalization,
    ScoreKind,
    TemplateMatchScore,
    Tristate,
)
from emdata.micrographs import MicrographRef, OpticsGroup
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.spec import package_version
from emdata.template_match import FIELDSET, TEMPLATE_MATCH_FIELDS

__all__ = [
    "LEOPARD_TO_FIELD",
    "from_dataframe",
    "read",
    "read_match_template",
    "to_dataframe",
    "write",
]

_HDF5_SUFFIXES: Final = (".h5", ".hdf5")
_COMPRESSION: Final[dict[str, Literal["gzip", "bz2", "xz", "zstd"]]] = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".xz": "xz",
    ".zst": "zstd",
}
_STACK_FORMAT_VERSION: Final = 2

# template_match column: Leopard-EM column.
_DETECTION: Final = {
    "score": "mip",
    "z_score": "scaled_mip",
    "mean": "correlation_mean",
    "std": "correlation_variance",
    "n_correlations": "total_correlations",
    "phi": "phi",
    "theta": "theta",
    "psi": "psi",
    "defocus_offset": "relative_defocus",
}
_OPTICS: Final = {
    "voltage": "voltage",
    "spherical_aberration": "spherical_aberration",
    "amplitude_contrast": "amplitude_contrast_ratio",
    "pixel_size": "pixel_size",
}
# The micrograph's reference CTF (optics group field: Leopard-EM column).
_REFERENCE_CTF: Final = {
    "defocus_u": "defocus_u",
    "defocus_v": "defocus_v",
    "astigmatism_angle": "astigmatism_angle",
    "phase_shift": "phase_shift",
    "b_factor": "ctf_B_factor",
}
# template_refine column: Leopard-EM column.
_REFINED: Final = {"score": "refined_mip", "z_score": "refined_scaled_mip"}
_ANGLES: Final = ("phi", "theta", "psi")
# Derived position columns, regenerated on write.
_DERIVED: Final = tuple(
    f"{prefix}pos_{axis}{suffix}"
    for prefix in ("", "refined_")
    for suffix in ("_img", "_img_angstrom")
    for axis in ("x", "y")
)
# Columns read into standard groups and optics groups.
_MAPPED: Final = {
    *_DETECTION.values(),
    *_OPTICS.values(),
    *_REFERENCE_CTF.values(),
    *_REFINED.values(),
    *_DERIVED,
    "micrograph_path",
    "pos_x",
    "pos_y",
    "refined_pos_x",
    "refined_pos_y",
    "refined_phi",
    "refined_theta",
    "refined_psi",
    "refined_relative_defocus",
    "refined_pixel_size",
}
# Leopard-EM's column order for refined stacks; other columns follow.
_COLUMN_ORDER: Final = (
    "particle_id",
    "particle_index",
    "mip",
    "scaled_mip",
    "refined_mip",
    "refined_scaled_mip",
    "correlation_mean",
    "correlation_variance",
    "total_correlations",
    "pos_x",
    "pos_y",
    "pos_x_img",
    "pos_y_img",
    "pos_x_img_angstrom",
    "pos_y_img_angstrom",
    "refined_pos_x",
    "refined_pos_y",
    "refined_pos_x_img",
    "refined_pos_y_img",
    "refined_pos_x_img_angstrom",
    "refined_pos_y_img_angstrom",
    "phi",
    "theta",
    "psi",
    "refined_phi",
    "refined_theta",
    "refined_psi",
    "relative_defocus",
    "refined_relative_defocus",
    "defocus_u",
    "defocus_v",
    "astigmatism_angle",
    "pixel_size",
    "refined_pixel_size",
    "voltage",
    "spherical_aberration",
    "amplitude_contrast_ratio",
    "phase_shift",
    "ctf_B_factor",
)
_TEMPLATE_MATCH: Final = TemplateMatchScore(
    score_kind=ScoreKind.MIP,
    higher_is_better=True,
)
_FLAGS: Final = (
    "global_whitening_applied",
    "local_whitening_applied",
    "global_normalization_applied",
    "local_normalization_applied",
)

# Match-template result tensors: (field name, metadata).
_TENSORS: Final = {
    tensor: (name, TEMPLATE_MATCH_FIELDS[name])
    for tensor, name in (
        ("mip", "score"),
        ("scaled_mip", "z_score"),
        ("correlation_average", "mean"),
        ("correlation_variance", "std"),
        ("orientation_phi", "phi"),
        ("orientation_theta", "theta"),
        ("orientation_psi", "psi"),
        ("relative_defocus", "defocus_offset"),
    )
}
_RESULT_ATTRS: Final = ("total_projections", "total_orientations", "total_defocus")
LEOPARD_TO_FIELD: Final = {name: field for name, (field, _) in _TENSORS.items()}
"""Leopard-EM result tensor name: emdata ``template_match`` field name."""


# ---------------------------------------------------------------------------
# Particle stacks
# ---------------------------------------------------------------------------


def read(
    path: str | os.PathLike[str],
    *,
    template_shape: tuple[int, int] | None = None,
    root: str | os.PathLike[str] | None = None,
) -> ParticleSet:
    """Read a Leopard-EM particle stack (CSV, or HDF5 by its ``.h5`` suffix).

    Parameters
    ----------
    path
        The particle table.
    template_shape
        Template size ``(h, w)`` in pixels, to find particle centers. Defaults to
        the HDF5 stack's ``original_template_size``, else the header of the single
        ``template_path`` MRC file if it exists. Checked against ``pos_*_img``.
    root
        Directory that a relative ``template_path`` is relative to.
    """
    path = Path(path)
    config: dict[str, Any] = {}
    images = None

    if path.suffix.lower() in _HDF5_SUFFIXES:
        frame, config, images = _read_stack_hdf5(path)
    else:
        # round_trip: pandas' default float parser can be off by an ulp.
        frame = pd.read_csv(path, float_precision="round_trip")
        if frame.columns[0].startswith("Unnamed: "):
            frame = frame.drop(columns=frame.columns[0])  # older versions' row index

    provenance = Provenance(
        producer="leopard_em",
        producer_version=config.get("leopard_em_version"),
        config=config,
        sources=(SourceFile(path=str(path), role="leopard_em_particle_stack"),),
    ).with_operation(Operation(name="leopard_em.read", parameters={"path": str(path)}))
    return from_dataframe(
        frame,
        template_shape=template_shape,
        config=config,
        images=images,
        provenance=provenance,
        root=root,
    )


def from_dataframe(
    frame: pd.DataFrame,
    *,
    template_shape: tuple[int, int] | None = None,
    config: Mapping[str, Any] | None = None,
    images: npt.NDArray[Any] | None = None,
    provenance: Provenance | None = None,
    root: str | os.PathLike[str] | None = None,
) -> ParticleSet:
    """Build a particle set from a Leopard-EM particle table.

    Parameters
    ----------
    frame
        The table, with Leopard-EM's match-template columns at least.
    template_shape
        Template size ``(h, w)`` in pixels; see :func:`read`.
    config
        Stack attributes (box sizes, pre-processing flags), kept in the provenance.
    images
        ``(n, box, box)`` particle images, stored as ``arrays/image``.
    provenance
        Provenance of the set; its config is replaced by ``config``.
    root
        Directory that a relative ``template_path`` is relative to.
    """
    config = dict(config or {})
    star = {c: _values(frame[c]) for c in frame.columns}
    template = _template_shape(template_shape, config, star, root)
    config["original_template_size"] = list(template)
    particles = ParticleSet(len(frame))

    _set_source(particles, star)
    groups = [
        *_position_groups(star, template),
        _pose(star),
        ColumnGroup.create(
            "template_match",
            {c: star[r] for c, r in _DETECTION.items() if r in star},
            _TEMPLATE_MATCH,
        ),
        _ctf(star),
    ]
    mapped = set(_MAPPED)
    refined = {c: star[r] for c, r in _REFINED.items() if r in star}
    if len(refined) == len(_REFINED) and not any(
        np.isnan(np.asarray(v, dtype=float)).all() for v in refined.values()
    ):
        groups.append(ColumnGroup.create("template_refine", refined, _TEMPLATE_MATCH))
    else:  # unset refined scores stay in the extension
        mapped -= set(_REFINED.values())
    for group in groups:
        particles.set_group(group.name, group)
    if "refined_pixel_size" in star:
        particles["optics/pixel_size"] = star["refined_pixel_size"]

    if images is not None:
        box = list(images.shape[1:])
        config["extracted_box_size"] = box
        _check_box_center(box, template)
        if box[0] != box[1]:
            raise SchemaError(f"boxes must be square, not {box}")
        image = {"pixel_size": star["pixel_size"], "size": np.full(len(frame), box[0])}
        particles.set_group("image", image, _image_state(config))
        particles["arrays/image"] = images

    extension = {c: _compact(v) for c, v in star.items() if c not in mapped}
    if extension:
        particles["ext.leopard_em"] = extension
    particles.provenance = (provenance or Provenance(producer="leopard_em")).model_copy(
        update={"config": config}
    )
    return particles


def to_dataframe(
    particles: ParticleSet, *, template_shape: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Build the Leopard-EM particle table of a set (the columns :func:`write` writes).

    Parameters
    ----------
    particles
        A set with ``source``, ``position``, ``ctf`` and ``template_match``.
    template_shape
        Template size ``(h, w)``; defaults to the recorded ``original_template_size``.
    """
    particles.require("source", "position", "ctf", "template_match")
    return _frame(particles, _recorded_template(particles, template_shape))


def _recorded_template(
    particles: ParticleSet, template_shape: tuple[int, int] | None
) -> tuple[int, int]:
    recorded = particles.provenance.config.get("original_template_size")
    if template_shape is None and recorded is not None:
        h, w = np.asarray(recorded, dtype=np.int64).tolist()
        template_shape = (h, w)
    if template_shape is None:
        raise SchemaError("pass template_shape: the set does not record it")
    return template_shape


def write(
    particles: ParticleSet,
    path: str | os.PathLike[str],
    *,
    template_shape: tuple[int, int] | None = None,
) -> None:
    """Write a Leopard-EM particle stack atomically (CSV, or HDF5 by suffix).

    Parameters
    ----------
    particles : ParticleSet
        The particle set, with the required groups and columns.
    path: str | os.PathLike[str]
        The output file path where suffix determines which format to write.
    template_shape : tuple[int, int] | None
        Template size ``(h, w)`` in pixels, to find particle centers. Defaults to the
        HDF5 stack's ``original_template_size`` if it exists.
    """
    path = Path(path)
    config: dict[str, Any] = dict(particles.provenance.config)
    template_shape = _recorded_template(particles, template_shape)
    frame = to_dataframe(particles, template_shape=template_shape)

    if path.suffix.lower() not in _HDF5_SUFFIXES:
        with atomic_path(path) as temporary:
            # The temporary name hides the suffix, so name the compression.
            method = _COMPRESSION.get(path.suffix.lower())
            frame.to_csv(temporary, index=False, compression=method)
        return

    images = particles.arrays.get("image")
    config["original_template_size"] = list(template_shape)

    if images is not None:
        config["extracted_box_size"] = list(images.shape[1:])

    config.setdefault("extracted_box_size", config["original_template_size"])

    if "particle_id" not in frame:
        frame.insert(0, "particle_id", _particle_ids(frame["micrograph_path"]))

    with atomic_h5(path) as file:
        _write_stack_hdf5(file, frame, config, images)


# ---------------------------------------------------------------------------
# Match-template results
# ---------------------------------------------------------------------------


def read_match_template(
    result: str | os.PathLike[str] | Mapping[str, str | os.PathLike[str]],
    micrograph: MicrographRef,
    optics: OpticsGroup,
    template_shape: tuple[int, int],
) -> MicrographMaps:
    """Read a match-template result as micrograph maps on the valid grid.

    Parameters
    ----------
    result
        The ``MatchTemplateResultHDF5`` file, or the MRC maps of a
        ``MatchTemplateResultMRC`` keyed by tensor name (``mip``, ``scaled_mip``,
        ``correlation_average``, ``correlation_variance``, ``orientation_phi``,
        ``orientation_theta``, ``orientation_psi``, ``relative_defocus``).
    micrograph, optics
        The searched micrograph, with its shape, and its optics group, with the
        pixel size; result files record neither.
    template_shape
        Template size ``(h, w)`` in pixels.
    """
    grid = Grid.valid_correlation(micrograph, template_shape)
    scalars: dict[str, Any] = {}
    version = None

    if isinstance(result, Mapping):
        tensors = {name: mrcfile.read(p) for name, p in result.items()}
        sources = tuple(
            SourceFile(path=str(p), role=f"leopard_em_{name}")
            for name, p in result.items()
        )
    else:
        with h5py.File(result, "r") as file:
            attrs = read_attrs(file)
            tensors = {name: file["tensors"][name][()] for name in file["tensors"]}
        scalars = {k: attrs[k] for k in _RESULT_ATTRS if k in attrs}
        version = str(attrs.get("leopard_em_version", "")) or None
        sources = (SourceFile(path=str(result), role="leopard_em_match_template"),)

    unknown = sorted(set(tensors) - set(_TENSORS))

    if unknown:
        raise SchemaError(f"unknown match-template tensors {unknown}")

    fields = {}

    for name, data in tensors.items():
        valid = data
        if data.shape == micrograph.shape:  # uncropped results (before v1.3)
            valid = data[: grid.shape[0], : grid.shape[1]]
        field_name, meta = _TENSORS[name]
        fields[field_name] = Field(np.asarray(valid), meta)

    provenance = Provenance(
        producer="leopard_em", producer_version=version, sources=sources
    ).with_operation(Operation(name="leopard_em.read_match_template"))

    return MicrographMaps(
        micrograph,
        optics,
        {FIELDSET: FieldSet(grid, fields, producer="leopard_em")},
        scalars=scalars,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# Reading helpers
# ---------------------------------------------------------------------------


def _values(series: pd.Series) -> npt.NDArray[Any]:
    """Column values; missing entries of text columns become None."""
    if series.dtype.kind in "biuf":
        return series.to_numpy()
    values = series.astype(object).to_numpy(copy=True)
    values[pd.isna(values)] = None
    return values


def _template_shape(
    given: tuple[int, int] | None,
    config: Mapping[str, Any],
    star: Mapping[str, npt.NDArray[Any]],
    root: str | os.PathLike[str] | None,
) -> tuple[int, int]:
    shape = given or config.get("original_template_size")

    if shape is None and "template_path" in star:
        paths = {Path(root or ".") / str(p) for p in star["template_path"].tolist()}
        if len(paths) == 1 and (template := paths.pop()).is_file():
            with mrcfile.open(template, header_only=True) as mrc:
                shape = (int(mrc.header.ny), int(mrc.header.nx))

    if shape is None:
        raise SchemaError("pass template_shape: the template size is not recorded")

    h, w = int(shape[0]), int(shape[1])

    for axis, size in (("y", h), ("x", w)):
        if f"pos_{axis}_img" in star:
            offset = star[f"pos_{axis}_img"] - star[f"pos_{axis}"]
            if not np.all(offset == size // 2):
                raise SchemaError(
                    f"pos_{axis}_img - pos_{axis} is not template_shape // 2 = "
                    f"{size // 2}; wrong template_shape?"
                )
    return h, w


def _position_groups(
    star: Mapping[str, npt.NDArray[Any]], template: tuple[int, int]
) -> list[ColumnGroup]:
    # pos_x, pos_y mark the template's top-left corner; its center is at + size // 2.
    h, w = template
    center = {"x": star["pos_x"] + w // 2, "y": star["pos_y"] + h // 2}
    groups = [ColumnGroup.create("position", center)]

    if "refined_pos_x" in star:
        pixel = star["pixel_size"]
        shift = {
            axis: (star[f"refined_pos_{axis}"] - star[f"pos_{axis}"]) * pixel
            for axis in ("x", "y")
        }
        groups.append(ColumnGroup.create("shift", shift))
    return groups


def _pose(star: Mapping[str, npt.NDArray[Any]]) -> ColumnGroup:
    refined = all(f"refined_{a}" in star for a in _ANGLES)
    prefix = "refined_" if refined else ""
    return ColumnGroup.create("pose", {a: star[prefix + a] for a in _ANGLES})


def _ctf(star: Mapping[str, npt.NDArray[Any]]) -> ColumnGroup:
    """Each particle's defocus offset from its micrograph's (refined, else detected)."""
    offset = star.get("refined_relative_defocus", star["relative_defocus"])
    return ColumnGroup.create("ctf", {"defocus_offset": offset})


def _set_source(particles: ParticleSet, star: Mapping[str, npt.NDArray[Any]]) -> None:
    """Micrographs by file stem, each with an optics group of its own CTF and optics."""
    paths, mic_rows = np.unique(
        star["micrograph_path"].astype(str), return_inverse=True
    )
    mic_rows = mic_rows.ravel()
    stems = [PurePosixPath(p).stem for p in paths]
    if len(set(stems)) != len(stems):
        raise SchemaError("different micrograph paths share a file stem")
    fields = {**_OPTICS, **_REFERENCE_CTF}
    for i, (stem, path) in enumerate(zip(stems, paths.tolist(), strict=True)):
        rows = mic_rows == i
        values: dict[str, float] = {}
        for field, column in fields.items():
            if column not in star:
                continue
            distinct = np.unique(np.asarray(star[column][rows], dtype=np.float64))
            if len(distinct) != 1:
                raise SchemaError(
                    f"micrograph {stem!r} has several values of {column}: "
                    f"{distinct.tolist()[:5]}"
                )
            values[field] = float(distinct[0])
        particles.optics_groups.add(OpticsGroup(name=stem, **values))
        particles.micrographs.add(
            MicrographRef(name=stem, path=path, optics_group=stem)
        )
    particles["source/micrograph"] = np.asarray(stems, dtype=object)[mic_rows]


def _image_state(config: Mapping[str, Any]) -> ImageState:
    """State of stored particle images, from the stack's pre-processing flags."""
    if config.get("local_normalization_applied"):
        normalization = Normalization.WHOLE_IMAGE
    elif config.get("global_normalization_applied"):
        normalization = Normalization.UNKNOWN  # normalized with micrograph statistics
    else:
        normalization = Normalization.NONE

    whitened = any(config.get(f) for f in _FLAGS if "whitening" in f)
    return ImageState(
        contrast=Contrast.DARK_PARTICLES,
        normalization=normalization,
        ctf_applied=CtfApplied.NONE,
        whitened=Tristate.TRUE if whitened else Tristate.FALSE,
        dose_weighted=Tristate.UNKNOWN,
    )


def _check_box_center(box: list[int], template: tuple[int, int]) -> None:
    """Check that the particle center is the box's center pixel, N // 2."""
    for size, h in zip(box, template, strict=True):
        if h // 2 + (size - h) // 2 != size // 2:
            raise SchemaError(
                f"box {box} and template {template} put the particle center off "
                "the box center pixel N // 2"
            )


def _read_stack_hdf5(
    path: Path,
) -> tuple[pd.DataFrame, dict[str, Any], npt.NDArray[Any] | None]:
    """Particle table, root attributes and image stack of a ParticleStackHDF5 file."""
    with h5py.File(path, "r") as file:
        config = read_attrs(file)
        group = file["particles"]
        order = [str(c) for c in read_attrs(group)["columns"]]  # type: ignore[union-attr]
        data = {}

        for column in order:
            raw = group[column][()]
            if raw.dtype.kind in "OSU":
                text = [v.decode() if isinstance(v, bytes) else str(v) for v in raw]
                raw = np.asarray([v if v != "" else None for v in text], dtype=object)
            data[column] = raw

        images = file["image_stack"][()] if "image_stack" in file else None

    for key in ("format_version", "writer_version", "image_stack_stored"):
        config.pop(key, None)
    config.pop("local_stats_stored", None)  # local statistic maps are not read
    return pd.DataFrame(data, columns=order), config, images


def _compact(values: npt.NDArray[Any]) -> Any:
    """Store text columns as categoricals (repeated paths, JSON cells)."""
    if values.dtype.kind in "biuf":
        return values
    return Categorical.from_values(values.tolist())


# ---------------------------------------------------------------------------
# Writing helpers
# ---------------------------------------------------------------------------


def _frame(particles: ParticleSet, template: tuple[int, int]) -> pd.DataFrame:
    """Build the Leopard-EM particle table of a set."""
    columns: dict[str, Any] = {}
    extension = (
        particles.group("ext.leopard_em") if particles.has("ext.leopard_em") else None
    )

    refs = [particles.micrographs[str(n)] for n in particles["source/micrograph"]]
    columns["micrograph_path"] = np.asarray([r.path or r.name for r in refs])
    columns.update(_optics_columns(particles, refs))
    pixel = columns["pixel_size"]

    detection = particles.template_match
    columns.update({r: detection[c] for c, r in _DETECTION.items() if c in detection})

    half = {"y": template[0] // 2, "x": template[1] // 2}
    for axis in ("x", "y"):
        columns[f"pos_{axis}"] = _integral(particles.position[axis] - half[axis])
        columns[f"pos_{axis}_img"] = columns[f"pos_{axis}"] + half[axis]
        columns[f"pos_{axis}_img_angstrom"] = columns[f"pos_{axis}_img"] * pixel

    # The micrograph's CTF is the particle's absolute CTF less its defocus offset
    # (its optics group's reference, with any per-particle astigmatism).
    offset = np.asarray(particles.ctf["defocus_offset"], dtype=np.float64)
    absolute = particles.absolute_ctf()
    if np.isnan(absolute["astigmatism_angle"]).any():
        raise SchemaError("Leopard-EM needs every particle's astigmatism angle")
    columns["defocus_u"] = absolute["defocus_u"] - offset
    columns["defocus_v"] = absolute["defocus_v"] - offset
    columns["astigmatism_angle"] = absolute["astigmatism_angle"]
    columns["phase_shift"] = absolute["phase_shift"]
    columns["ctf_B_factor"] = absolute["b_factor"]

    if particles.has("shift"):
        shift = particles.shift
        for axis in ("x", "y"):
            pixels = _integral(shift[axis] / pixel)
            columns[f"refined_pos_{axis}"] = columns[f"pos_{axis}"] + pixels
            columns[f"refined_pos_{axis}_img"] = columns[f"pos_{axis}_img"] + pixels
            columns[f"refined_pos_{axis}_img_angstrom"] = (
                columns[f"pos_{axis}_img_angstrom"] + pixels * pixel
            )
        for angle in _ANGLES:
            columns[f"refined_{angle}"] = particles.pose[angle]
        columns["refined_relative_defocus"] = offset
    elif "defocus_offset" not in detection:
        columns["relative_defocus"] = offset

    if particles.has("template_refine"):
        refined = particles.template_refine
        columns.update({r: refined[c] for c, r in _REFINED.items()})

    if extension is not None:
        for column in extension.columns:
            columns.setdefault(column, extension[column])

    order: list[str] = [c for c in _COLUMN_ORDER if c in columns]
    order += [c for c in columns if c not in order]
    return pd.DataFrame({c: columns[c] for c in order})


def _optics_columns(
    particles: ParticleSet, refs: list[MicrographRef]
) -> dict[str, Any]:
    """Each particle's optics, from its micrograph's group and per-particle optics."""
    columns: dict[str, Any] = {}
    groups = [particles.optics_groups.get(r.optics_group) for r in refs]
    for field, leopard in _OPTICS.items():
        values = [None if g is None else getattr(g, field) for g in groups]
        if any(v is None for v in values):
            raise SchemaError(f"every micrograph's optics group needs its {field}")
        columns[leopard] = np.asarray(values, dtype=np.float64)
    if "optics/pixel_size" in particles:
        columns["refined_pixel_size"] = particles["optics/pixel_size"]
    return columns


def _integral(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Pixel positions as integers when they are whole numbers, as Leopard-EM's are."""
    rounded = np.rint(values)
    if np.allclose(values, rounded, rtol=0, atol=1e-6):
        return rounded.astype(np.int64)
    return values


def _particle_ids(paths: pd.Series) -> list[str]:
    """Leopard-EM's particle ids, ``{micrograph stem}_{index within it:05d}``."""
    counts: dict[str, int] = {}
    ids = []

    for path in paths:
        stem = PurePosixPath(str(path)).stem
        ids.append(f"{stem}_{counts.get(stem, 0):05d}")
        counts[stem] = counts.get(stem, 0) + 1

    return ids


def _write_stack_hdf5(
    file: h5py.File,
    frame: pd.DataFrame,
    config: Mapping[str, Any],
    images: Column | None,
) -> None:
    """Write a ParticleStackHDF5 file, format version 2."""
    file.attrs["format_version"] = _STACK_FORMAT_VERSION
    file.attrs["writer_version"] = f"emdata {package_version()}"
    file.attrs["leopard_em_version"] = str(config.get("leopard_em_version", "unknown"))

    for key in ("extracted_box_size", "original_template_size"):
        file.attrs[key] = [int(v) for v in config[key]]

    for flag in _FLAGS:
        file.attrs[flag] = bool(config.get(flag, False))

    group = file.create_group("particles")
    group.attrs["columns"] = [str(c) for c in frame.columns]

    for column in frame.columns:
        series = frame[column]
        if series.dtype.kind in "biuf":
            dataset = group.create_dataset(column, data=series.to_numpy())
            dataset.attrs["encoding"] = "numeric"
        else:
            text = ["" if v is None or pd.isna(v) else str(v) for v in series]
            dataset = group.create_dataset(column, data=text, dtype=h5py.string_dtype())
            dataset.attrs["encoding"] = "str"

    if images is not None:
        file.create_dataset("image_stack", data=images.to_numpy().astype(np.float32))

    file.attrs["image_stack_stored"] = images is not None
    file.attrs["local_stats_stored"] = False
