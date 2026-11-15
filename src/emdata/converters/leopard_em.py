"""Leopard-EM (v1.3) particle stacks and match-template results.

Particle stacks are CSV files (optionally compressed) or HDF5 files
(``ParticleStackHDF5``, format versions 1 and 2); :func:`read` and :func:`write` choose
by file suffix. Match-template results (one HDF5 file, or eight MRC maps) become
:class:`~emdata.maps.MicrographMaps` through :func:`read_match_template`.

Leopard-EM is expected to read and write emdata natively from v1.4 or v1.5; this
module bridges files written by earlier versions.

Leopard-EM conventions, from its v1.3.1 source and its torch dependencies:

- ``pos_x``, ``pos_y`` index the valid cross-correlation grid: the top-left corner of
  the template. The particle center is ``pos + template // 2``.
- Euler angles are ZYZ intrinsic in degrees, built with ``roma.euler_to_rotmat`` and
  applied by ``torch-fourier-slice`` as RELION's are: the canonical angles.
- ``defocus_u`` lies along ``astigmatism_angle``, measured from +x toward +y
  (torch-ctf 0.6.0's code; its docstring says otherwise). Leopard-EM <= 1.3.1 uses
  ``|defocus_u - defocus_v|``, so its CTF puts the larger defocus along the angle
  when ``defocus_u < defocus_v``; values are converted as written.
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
defocus_u, v + refined_relative_defocus     ctf/defocus_u, defocus_v
(else relative_defocus); astigmatism_angle, astigmatism_angle, phase_shift,
phase_shift, ctf_B_factor                   b_factor
voltage, spherical_aberration,              optics/group, ``/optics``
amplitude_contrast_ratio, pixel_size
mip, scaled_mip, correlation_mean,          template_match/score, z_score, mean, std,
correlation_variance, total_correlations,   n_correlations, phi, theta, psi,
phi, theta, psi, relative_defocus           defocus_offset
image_stack (HDF5 stacks)                   arrays/image, image
==========================================  ========================================

``pos_*_img``, ``pos_*_img_angstrom`` and their ``refined_`` forms are derived from
the above and regenerated on write. Every other column (``particle_id``, paths,
``refined_mip``, Zernike coefficients, the micrograph's ``defocus_u`` and
``defocus_v``, ...) is kept in ``ext.leopard_em``. The file attributes of HDF5 stacks
(box sizes, pre-processing flags, versions) are kept in the provenance ``config``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

import h5py
import mrcfile
import numpy as np
import numpy.typing as npt
import pandas as pd

from emdata.columns import Column, ColumnGroup
from emdata.conventions import (
    ImageConvention,
    PositionConvention,
    TemplateMatchConvention,
)
from emdata.conventions.vocabulary import (
    Anchor,
    Contrast,
    CorrelationUnits,
    CtfApplied,
    Normalization,
    ScoreKind,
    Tristate,
    ZScoreForm,
)
from emdata.convert import from_canonical, to_canonical
from emdata.errors import SchemaError
from emdata.io import Categorical, atomic_h5, atomic_path, read_attrs
from emdata.maps import Field, FieldMeta, FieldSet, Grid, MicrographMaps
from emdata.micrographs import MicrographRef
from emdata.particles import ParticleSet
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.spec import package_version

__all__ = ["read", "read_match_template", "write"]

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
_ANGLES: Final = ("phi", "theta", "psi")
# Derived position columns, regenerated on write.
_DERIVED: Final = tuple(
    f"{prefix}pos_{axis}{suffix}"
    for prefix in ("", "refined_")
    for suffix in ("_img", "_img_angstrom")
    for axis in ("x", "y")
)
# Columns read into standard groups (the micrograph defocus stays in ext.leopard_em).
_MAPPED: Final = {
    *_DETECTION.values(),
    *_OPTICS.values(),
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
    "astigmatism_angle",
    "phase_shift",
    "ctf_B_factor",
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
_TEMPLATE_MATCH: Final = TemplateMatchConvention(
    score_kind=ScoreKind.MIP,
    higher_is_better=True,
    z_score_form=ZScoreForm.PER_PIXEL,
    correlation_units=CorrelationUnits.PRODUCER,
)
_FLAGS: Final = (
    "global_whitening_applied",
    "local_whitening_applied",
    "global_normalization_applied",
    "local_normalization_applied",
)

# Match-template result tensors: (field name, metadata).
_TENSORS: Final = {
    "mip": (
        "score",
        FieldMeta(score_kind=ScoreKind.MIP, higher_is_better=True),
    ),
    "scaled_mip": (
        "z_score",
        FieldMeta(score_kind=ScoreKind.Z_SCORE, higher_is_better=True),
    ),
    "correlation_average": ("mean", FieldMeta()),
    "correlation_variance": (
        "std",
        FieldMeta(description="Standard deviation of the correlation."),
    ),
    "orientation_phi": ("phi", FieldMeta(units="degree")),
    "orientation_theta": ("theta", FieldMeta(units="degree")),
    "orientation_psi": ("psi", FieldMeta(units="degree")),
    "relative_defocus": ("defocus_offset", FieldMeta(units="angstrom")),
}
_RESULT_ATTRS: Final = ("total_projections", "total_orientations", "total_defocus")


# ---------------------------------------------------------------------------
# Particle stacks
# ---------------------------------------------------------------------------


def read(
    path: str | os.PathLike[str],
    *,
    template_shape: tuple[int, int] | None = None,
    micrographs: Iterable[MicrographRef] = (),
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
    micrographs
        Known micrographs, matched by name (file stem), to fill in their shape.
    """
    path = Path(path)
    config: dict[str, Any] = {}
    images = None

    if path.suffix.lower() in _HDF5_SUFFIXES:
        frame, config, images = _read_stack_hdf5(path)
    else:
        frame = pd.read_csv(path)
        if frame.columns[0].startswith("Unnamed: "):
            frame = frame.drop(columns=frame.columns[0])  # older versions' row index

    star = {c: _values(frame[c]) for c in frame.columns}
    template = _template_shape(template_shape, config, star)
    config["original_template_size"] = list(template)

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
    optics_rows, optics_table = _optics(star)
    groups.append(ColumnGroup.create("optics", {"group": optics_rows}))
    rows, micrograph_table = _micrographs(star, micrographs)
    groups.append(ColumnGroup.create("source", {"micrograph": rows}))

    arrays = {}

    if images is not None:
        groups.append(ColumnGroup.create("image", {}, _image_convention(config)))
        arrays["image"] = images
        config["extracted_box_size"] = list(images.shape[1:])
        _check_box_center(config["extracted_box_size"], template)

    extension = {c: _compact(v) for c, v in star.items() if c not in _MAPPED}

    if extension:
        groups.append(ColumnGroup.create("ext.leopard_em", extension))

    provenance = Provenance(
        producer="leopard_em",
        producer_version=config.get("leopard_em_version"),
        config=config,
        sources=(SourceFile(path=str(path), role="leopard_em_particle_stack"),),
    ).with_operation(Operation(name="leopard_em.read", parameters={"path": str(path)}))

    return ParticleSet.create(
        groups,
        arrays=arrays,
        tables=[optics_table, micrograph_table],
        provenance=provenance,
    )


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
    particles.require("source", "position", "ctf", "optics", "template_match")
    path = Path(path)
    config: dict[str, Any] = dict(particles.provenance.config)
    recorded = config.get("original_template_size")

    if template_shape is None and recorded is not None:
        h, w = np.asarray(recorded, dtype=np.int64).tolist()
        template_shape = (h, w)

    if template_shape is None:
        raise SchemaError("pass template_shape: the set does not record it")

    frame = _frame(particles, template_shape)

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
        assert isinstance(particles.image.convention, ImageConvention)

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
    micrograph
        The searched micrograph, with its shape and pixel size; result files do not
        record it.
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
        {"match_template": FieldSet(grid, fields, producer="leopard_em")},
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
) -> tuple[int, int]:
    shape = given or config.get("original_template_size")

    if shape is None and "template_path" in star:
        paths = set(star["template_path"].tolist())
        if len(paths) == 1 and Path(str(*paths)).is_file():
            with mrcfile.open(str(*paths), header_only=True) as mrc:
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
    corner = PositionConvention(anchor=Anchor.TEMPLATE_CORNER, anchor_box_size=template)
    columns, convention = to_canonical({"x": star["pos_x"], "y": star["pos_y"]}, corner)
    groups = [ColumnGroup.create("position", columns, convention)]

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
    offset = star.get("refined_relative_defocus", star["relative_defocus"])
    columns = {
        "defocus_u": star["defocus_u"] + offset,
        "defocus_v": star["defocus_v"] + offset,
        "astigmatism_angle": star["astigmatism_angle"],
    }
    for column, leopard in (
        ("phase_shift", "phase_shift"),
        ("b_factor", "ctf_B_factor"),
    ):
        if leopard in star:
            columns[column] = star[leopard]
    return ColumnGroup.create("ctf", columns)


def _optics(
    star: Mapping[str, npt.NDArray[Any]],
) -> tuple[npt.NDArray[Any], ColumnGroup]:
    """One optics group per distinct combination of the optics columns."""
    values = np.column_stack([star[c] for c in _OPTICS.values()]).astype(np.float64)
    unique, rows = np.unique(values, axis=0, return_inverse=True)
    table = {c: unique[:, i] for i, c in enumerate(_OPTICS)}
    table["image_size"] = np.ma.masked_all(len(unique), dtype=np.int64)
    return rows.ravel(), ColumnGroup.create("optics", table, table=True)


def _micrographs(
    star: Mapping[str, npt.NDArray[Any]], known: Iterable[MicrographRef]
) -> tuple[npt.NDArray[Any], ColumnGroup]:
    by_name = {r.name: r for r in known}
    paths, rows = np.unique(star["micrograph_path"].astype(str), return_inverse=True)
    names = [PurePosixPath(p).stem for p in paths]

    if len(set(names)) != len(names):
        raise SchemaError("different micrograph paths share a file stem")

    refs = []

    for i, (name, path) in enumerate(zip(names, paths.tolist(), strict=True)):
        sizes = set(star["pixel_size"][rows == i].tolist())
        if len(sizes) != 1:
            raise SchemaError(f"micrograph {name!r} has several pixel sizes {sizes}")
        ref = by_name.get(name, MicrographRef(name=name))
        update = {"path": ref.path or path, "pixel_size": ref.pixel_size or sizes.pop()}
        refs.append(ref.model_copy(update=update))

    return rows, MicrographRef.to_table(refs)


def _image_convention(config: Mapping[str, Any]) -> ImageConvention:
    """State of stored particle images, from the stack's pre-processing flags."""
    if config.get("local_normalization_applied"):
        normalization = Normalization.WHOLE_IMAGE
    elif config.get("global_normalization_applied"):
        normalization = Normalization.UNKNOWN  # normalized with micrograph statistics
    else:
        normalization = Normalization.NONE

    whitened = any(config.get(f) for f in _FLAGS if "whitening" in f)
    return ImageConvention(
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

    refs = MicrographRef.from_table(particles.table("micrographs"))
    names = np.asarray([r.path or r.name for r in refs], dtype=object)
    columns["micrograph_path"] = names[particles.source["micrograph"]]

    optics = particles.table("optics")
    rows = particles.optics["group"]
    for column, leopard in _OPTICS.items():
        columns[leopard] = optics[column][rows]
    pixel = columns["pixel_size"]

    detection = particles.template_match
    columns.update({r: detection[c] for c, r in _DETECTION.items() if c in detection})

    corner = PositionConvention(anchor=Anchor.TEMPLATE_CORNER, anchor_box_size=template)
    position = from_canonical(
        {"x": particles.position["x"], "y": particles.position["y"]}, corner
    )
    half = {"y": template[0] // 2, "x": template[1] // 2}
    for axis in ("x", "y"):
        columns[f"pos_{axis}"] = _integral(position[axis])
        columns[f"pos_{axis}_img"] = columns[f"pos_{axis}"] + half[axis]
        columns[f"pos_{axis}_img_angstrom"] = columns[f"pos_{axis}_img"] * pixel

    # The micrograph's CTF; ctf holds it plus each particle's offset.
    ctf = particles.ctf
    if extension is not None and {"defocus_u", "defocus_v"} <= set(extension.columns):
        micrograph_u, micrograph_v = extension["defocus_u"], extension["defocus_v"]
    else:
        micrograph_u, micrograph_v = ctf["defocus_u"], ctf["defocus_v"]
    columns["defocus_u"], columns["defocus_v"] = micrograph_u, micrograph_v
    columns["astigmatism_angle"] = ctf["astigmatism_angle"]
    for column, leopard in (
        ("phase_shift", "phase_shift"),
        ("b_factor", "ctf_B_factor"),
    ):
        if column in ctf:
            columns[leopard] = ctf[column]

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
        columns["refined_relative_defocus"] = ctf["defocus_u"] - micrograph_u
    elif "defocus_offset" not in detection:
        columns["relative_defocus"] = ctf["defocus_u"] - micrograph_u

    if extension is not None:
        for column in extension.columns:
            columns.setdefault(column, extension[column])

    order: list[str] = [c for c in _COLUMN_ORDER if c in columns]
    order += [c for c in columns if c not in order]
    return pd.DataFrame({c: columns[c] for c in order})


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
