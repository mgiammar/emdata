"""One file per case of plan section 5.2, read by a consumer needing those groups."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import emdata
from emdata import MicrographRef, OpticsGroup, ParticleSet, StackShape
from emdata import metadata as m
from emdata.errors import MissingGroupError
from emdata.schema import STANDARD_GROUPS
from emdata.validate import validate

N = 4
OPTICS = OpticsGroup(
    name="og1",
    voltage=300.0,
    spherical_aberration=2.7,
    amplitude_contrast=0.07,
    pixel_size=1.0,
)
IMAGE = m.ImageState(
    contrast=m.Contrast.DARK_PARTICLES,
    normalization=m.Normalization.NONE,
    ctf_applied=m.CtfApplied.NONE,
    whitened=m.Tristate.FALSE,
    dose_weighted=m.Tristate.TRUE,
)
NCC = m.PickScore(score_kind=m.ScoreKind.NCC, higher_is_better=True)
TM = m.TemplateMatchScore(score_kind=m.ScoreKind.SNR, higher_is_better=True)


def on_micrographs(optics: OpticsGroup = OPTICS) -> ParticleSet:
    """Particles on two micrographs with paths and shapes."""
    particles = ParticleSet(
        N,
        micrographs=[
            MicrographRef(
                name=f"mic_{i}",
                optics_group=optics.name,
                path=f"mics/mic_{i}.mrc",
                height=512,
                width=512,
            )
            for i in (1, 2)
        ],
        optics_groups=[optics],
    )
    particles["source/micrograph"] = ["mic_1", "mic_1", "mic_2", "mic_2"]
    particles["position"] = {"x": [100.0, 200, 300, 400], "y": [50.0, 60, 70, 80]}
    return particles


def in_stacks() -> ParticleSet:
    """Particles in two MRC stacks, with name-only micrographs named by stack."""
    particles = ParticleSet(
        N,
        micrographs=[MicrographRef(name=n, optics_group="og1") for n in ("s1", "s2")],
        optics_groups=[OPTICS],
    )
    particles["source/micrograph"] = ["s1", "s1", "s2", "s2"]
    particles.set_group(
        "image",
        {
            "path": ["s1.mrcs", "s1.mrcs", "s2.mrcs", "s2.mrcs"],
            "index": [0, 1, 0, 1],
            "pixel_size": [1.0] * N,
            "size": [64] * N,
        },
        IMAGE,
    )
    return particles


def ctf(particles: ParticleSet) -> None:
    particles["ctf"] = {
        "defocus_offset": [1.1e4] * N,
        "astigmatism_offset": [1e3] * N,
        "astigmatism_angle": [30.0] * N,
    }


def pose(particles: ParticleSet) -> None:
    particles["pose"] = {
        "phi": [0.0, 10, 20, 30],
        "theta": [90.0] * N,
        "psi": [5.0] * N,
    }


def blob_picks() -> ParticleSet:
    particles = on_micrographs(OpticsGroup(name="og1", pixel_size=1.0))
    particles.set_group("pick", {"score": [0.9, 0.8, 0.7, 0.6]}, NCC)
    return particles


def tm_picks() -> ParticleSet:
    particles = on_micrographs()
    particles.set_group(
        "template_match",
        {
            "score": [9.0, 8, 7, 6],
            "z_score": [9.5, 8.5, 7.5, 6.5],
            "mean": [0.0] * N,
            "std": [1.0] * N,
            "phi": [0.0, 10, 20, 30],
            "theta": [90.0] * N,
            "psi": [5.0] * N,
        },
        TM,
    )
    pose(particles)
    ctf(particles)
    return particles


def spa_stack() -> ParticleSet:
    particles = in_stacks()
    ctf(particles)
    particles["shift"] = {"x": [0.5, -0.5, 0, 1], "y": [0.0] * N}
    pose(particles)
    return particles


def local_shifts() -> ParticleSet:
    particles = in_stacks()
    particles["shift"] = {"x": [0.5, -0.5, 0, 1], "y": [0.25] * N}
    return particles


def extracted_and_refined() -> ParticleSet:
    particles = tm_picks()
    particles.set_group("pick", {"score": [0.9, 0.8, 0.7, 0.6]}, NCC)
    particles.set_group("image", {"pixel_size": [1.0] * N, "size": [16] * N}, IMAGE)
    particles["arrays/image"] = np.zeros((N, 16, 16), dtype=np.float32)
    particles["shift"] = {"x": [0.5, -0.5, 0, 1], "y": [0.0] * N}
    particles["optics/pixel_size"] = [1.01, np.nan, 0.99, np.nan]
    particles["split/half_set"] = [0, 1, 0, 1]
    particles["class/label"] = [0, 0, 1, 1]
    particles.set_group(
        "template_refine",
        {"score": [9.5, 8, 7.2, 6], "z_score": [10.0, 8.6, 7.8, 6.4]},
        TM,
    )
    return particles


# Section 5.2: case, builder, groups present, shape.
CASES: list[tuple[str, Callable[[], ParticleSet], set[str], StackShape]] = [
    (
        "blob picks",
        blob_picks,
        {"source", "position", "pick"},
        StackShape.COORDINATES,
    ),
    (
        "2DTM picks",
        tm_picks,
        {"source", "position", "template_match", "pose", "ctf"},
        StackShape.COORDINATES,
    ),
    (
        "SPA stack with no micrographs",
        spa_stack,
        {"source", "image", "ctf", "shift", "pose"},
        StackShape.IMAGES,
    ),
    (
        "local shifts only",
        local_shifts,
        {"source", "image", "shift"},
        StackShape.IMAGES,
    ),
    (
        "extracted and refined",
        extracted_and_refined,
        set(STANDARD_GROUPS),
        StackShape.BOTH,
    ),
]


@pytest.mark.parametrize(
    ("build", "groups", "shape"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_shape_file_serves_its_consumer(
    build: Callable[[], ParticleSet],
    groups: set[str],
    shape: StackShape,
    tmp_path: Path,
) -> None:
    path = tmp_path / "particles.h5"
    build().write(path)
    assert validate(path).issues == ()

    particles = emdata.read(path)
    particles.require(*groups)  # the consumer
    assert set(particles.groups) == groups
    assert particles.shape is shape
    assert particles.check() == []


def test_consumer_names_what_is_missing() -> None:
    with pytest.raises(MissingGroupError, match=r"\['image', 'ctf'\]"):
        blob_picks().require("source", "image", "ctf")


def test_name_only_micrographs_carry_optics() -> None:
    particles = spa_stack()
    assert [r.path for r in particles.micrographs] == [None, None]
    np.testing.assert_array_equal(particles.optics_value("voltage"), [300.0] * N)


def test_ctf_needs_complete_optics() -> None:
    particles = blob_picks()
    ctf(particles)
    assert [p.where for p in particles.check()] == ["/particles/ctf"]
