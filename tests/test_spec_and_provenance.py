from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pydantic
import pytest

import emdata
from emdata.errors import SpecVersionError
from emdata.io import read_attrs, to_python, write_attrs
from emdata.provenance import Operation, Provenance, SourceFile
from emdata.spec import SPEC_VERSION, RootAttrs, SpecVersion, check_readable

# ---------------------------------------------------------------------------
# Specification version
# ---------------------------------------------------------------------------


def test_package_exports_versions() -> None:
    assert emdata.SPEC_VERSION == (0, 1, 0)
    assert emdata.__version__ != "unknown"


def test_spec_version_parse_and_order() -> None:
    assert SpecVersion.parse("1.2.3") == SpecVersion(1, 2, 3)
    assert str(SpecVersion(1, 2, 3)) == "1.2.3"
    assert SpecVersion.parse("0.10.0") > SpecVersion.parse("0.9.9")


@pytest.mark.parametrize("text", ["1.2", "1.2.3.4", "01.2.3", "v1.2.3", ""])
def test_malformed_versions(text: str) -> None:
    with pytest.raises(SpecVersionError, match="malformed"):
        SpecVersion.parse(text)


def test_newer_minor_is_readable_newer_major_is_not() -> None:
    reader = SpecVersion(1, 0, 0)
    assert check_readable("1.7.2", reader=reader) == SpecVersion(1, 7, 2)
    assert check_readable("0.3.0", reader=reader) == SpecVersion(0, 3, 0)
    with pytest.raises(SpecVersionError, match="upgrade emdata"):
        check_readable("2.0.0", reader=reader)


def test_before_1_0_newer_minor_is_breaking() -> None:
    reader = SpecVersion(0, 1, 0)
    assert check_readable("0.1.7", reader=reader) == SpecVersion(0, 1, 7)
    assert check_readable("0.0.3", reader=reader) == SpecVersion(0, 0, 3)
    with pytest.raises(SpecVersionError, match=r"supports only 0\.1\.x"):
        check_readable("0.2.0", reader=reader)
    with pytest.raises(SpecVersionError, match="upgrade emdata"):
        check_readable("1.0.0", reader=reader)


def test_root_attrs_defaults() -> None:
    root = RootAttrs()
    assert root.spec == "emdata"
    assert root.version == SPEC_VERSION
    assert root.writer == "emdata"


def test_root_attrs_validation() -> None:
    with pytest.raises(pydantic.ValidationError):
        RootAttrs(spec="anndata")  # type: ignore[arg-type]
    with pytest.raises(pydantic.ValidationError, match="malformed"):
        RootAttrs(spec_version="1.0")


def test_root_attrs_round_trip(tmp_path: Path) -> None:
    root = RootAttrs(writer="panther_em", writer_version="0.4.0")
    with h5py.File(tmp_path / "r.h5", "w") as f:
        write_attrs(f, root.model_dump())
    with h5py.File(tmp_path / "r.h5", "r") as f:
        assert RootAttrs.model_validate(read_attrs(f)) == root


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_operations_are_appended_without_mutation() -> None:
    base = Provenance(producer="relion", producer_version="5.0")
    step = Operation(name="convert.relion.read", parameters={"path": "run_data.star"})
    after = base.with_operation(step)
    assert base.history == ()
    assert after.history == (step,)
    assert step.timestamp.tzinfo is not None


def test_naive_timestamps_are_rejected() -> None:
    with pytest.raises(pydantic.ValidationError):
        Operation(name="x", timestamp=datetime(2026, 11, 14))


def test_merge_keeps_agreeing_producer() -> None:
    a = Provenance(producer="leopard_em", sources=(SourceFile(path="a.h5"),))
    b = Provenance(producer="leopard_em", sources=(SourceFile(path="b.h5"),))
    merged = a.merged(b)
    assert merged.producer == "leopard_em"
    assert [s.path for s in merged.sources] == ["a.h5", "b.h5"]


def test_merge_drops_disagreeing_producer_and_config() -> None:
    a = Provenance(producer="relion", config={"angpix": 1.0})
    b = Provenance(producer="cryosparc", config={"angpix": 1.0})
    merged = a.merged(b)
    assert merged.producer is None
    assert merged.config == {"angpix": 1.0}
    c = Provenance(producer="relion", config={"angpix": 2.0})
    assert a.merged(c).config == {}


def test_provenance_json_round_trip() -> None:
    prov = Provenance(
        producer="warp",
        config={"angpix_coords": 0.834, "nested": {"a": [1, 2]}},
        sources=(SourceFile(path="goodparticles.star", role="warp_particles_star"),),
        history=(
            Operation(
                name="select",
                parameters={"rows": 10},
                timestamp=datetime(2026, 11, 14, tzinfo=UTC),
            ),
        ),
    )
    assert Provenance.model_validate_json(prov.model_dump_json()) == prov


# ---------------------------------------------------------------------------
# Attribute helpers
# ---------------------------------------------------------------------------


def test_attribute_round_trip(tmp_path: Path) -> None:
    values = {
        "s": "first_pixel_center",
        "unicode": "Å",
        "i": 3,
        "f": 1.25,
        "b": True,
        "strs": ["phi", "theta", "psi"],
        "ints": [512, 512],
        "floats": [0.5, 1.0],
    }
    with h5py.File(tmp_path / "a.h5", "w") as f:
        write_attrs(f, values)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        read = read_attrs(f)
    assert read == values
    assert type(read["b"]) is bool
    assert type(read["i"]) is int


def test_bytes_written_by_other_tools_are_decoded(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.attrs["fixed"] = np.bytes_(b"angstrom")
        f.attrs["fixed_list"] = np.array([b"a", b"bc"])
    with h5py.File(tmp_path / "a.h5", "r") as f:
        assert read_attrs(f) == {"fixed": "angstrom", "fixed_list": ["a", "bc"]}


def test_to_python_scalars() -> None:
    assert to_python(np.float32(1.5)) == 1.5
    assert to_python(np.array(7)) == 7


def test_empty_lists_are_string_arrays(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "a.h5", "w") as f:
        write_attrs(f, {"x": []})
        assert read_attrs(f) == {"x": []}


def test_mixed_lists_are_rejected(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "a.h5", "w") as f, pytest.raises(TypeError):
        write_attrs(f, {"x": ["a", 1]})
