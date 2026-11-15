from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
from pydantic import ValidationError

from emdata import ImageState, MicrographsMeta, PickScore, TemplateMatchScore
from emdata.io import read_attrs, write_attrs
from emdata.metadata import (
    ChecksumAlgorithm,
    Contrast,
    CorrelationUnits,
    CtfApplied,
    Metadata,
    Normalization,
    ScoreKind,
    Tristate,
    ZScoreForm,
)
from emdata.spec import CONVENTIONS, write_root_attrs

STATE = ImageState(
    contrast=Contrast.DARK_PARTICLES,
    normalization=Normalization.BACKGROUND_MEAN0_STD1,
    normalization_diameter=120.0,
    ctf_applied=CtfApplied.NONE,
    whitened=Tristate.FALSE,
    dose_weighted=Tristate.UNKNOWN,
)
EXAMPLES: list[Metadata] = [
    STATE,
    PickScore(score_kind=ScoreKind.NCC, higher_is_better=True),
    TemplateMatchScore(
        score_kind=ScoreKind.MIP,
        higher_is_better=True,
        z_score_form=ZScoreForm.PER_PIXEL,
        correlation_units=CorrelationUnits.PRODUCER,
    ),
    MicrographsMeta(checksum_algorithm=ChecksumAlgorithm.SHA256),
]


@pytest.mark.parametrize("meta", EXAMPLES, ids=lambda m: type(m).__name__)
def test_attrs_round_trip_through_hdf5(meta: Metadata, tmp_path: Path) -> None:
    with h5py.File(tmp_path / "m.h5", "w") as file:
        write_attrs(file, {**meta.to_attrs(), "column-order": ["a"]})
    with h5py.File(tmp_path / "m.h5", "r") as file:
        assert type(meta).from_attrs(read_attrs(file)) == meta  # other attrs ignored


def test_image_state_must_be_stated() -> None:
    with pytest.raises(ValidationError, match="contrast"):
        ImageState(  # type: ignore[call-arg]
            normalization=Normalization.NONE,
            ctf_applied=CtfApplied.NONE,
            whitened=Tristate.FALSE,
            dose_weighted=Tristate.FALSE,
        )
    assert STATE.assumed is False


def test_background_normalization_requires_diameter() -> None:
    fields = STATE.model_dump(exclude={"normalization_diameter"})
    with pytest.raises(ValidationError, match="requires normalization_diameter"):
        ImageState(**fields)
    with pytest.raises(ValidationError, match="only meaningful"):
        ImageState(
            **{**fields, "normalization": Normalization.NONE},
            normalization_diameter=10.0,
        )


def test_models_are_frozen_and_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        STATE.contrast = Contrast.BRIGHT_PARTICLES  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        PickScore(score_kind=ScoreKind.NCC, higher_is_better=True, sign=1)  # type: ignore[call-arg]


def test_from_attrs_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError, match="score_kind"):
        PickScore.from_attrs({"score_kind": "nonsense", "higher_is_better": True})


def test_micrographs_meta_defaults_to_no_checksum() -> None:
    assert MicrographsMeta().checksum_algorithm is ChecksumAlgorithm.NONE


def test_files_carry_the_conventions(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "f.h5", "w") as file:
        write_root_attrs(file)
    with h5py.File(tmp_path / "f.h5", "r") as file:
        stored = json.loads(str(file.attrs["conventions"]))
    assert stored == CONVENTIONS
    assert {"position", "shift", "pose", "ctf"} <= set(stored)
