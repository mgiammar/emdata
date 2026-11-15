from __future__ import annotations

from pathlib import Path

import h5py
import pytest

from emdata.io import atomic_h5


def test_file_appears_complete(tmp_path: Path) -> None:
    target = tmp_path / "out.h5"
    with atomic_h5(target) as f:
        f.create_dataset("x", data=[1, 2, 3])
        assert not target.exists()
    with h5py.File(target, "r") as f:
        assert list(f["x"][()]) == [1, 2, 3]
    assert list(tmp_path.iterdir()) == [target]


def test_failure_leaves_existing_file_untouched(tmp_path: Path) -> None:
    target = tmp_path / "out.h5"
    with atomic_h5(target) as f:
        f.attrs["version"] = 1

    def fail() -> None:
        with atomic_h5(target) as f:
            f.attrs["version"] = 2
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail()
    with h5py.File(target, "r") as f:
        assert f.attrs["version"] == 1
    assert list(tmp_path.iterdir()) == [target]


def test_overwrites_on_success(tmp_path: Path) -> None:
    target = tmp_path / "out.h5"
    for version in (1, 2):
        with atomic_h5(target) as f:
            f.attrs["version"] = version
    with h5py.File(target, "r") as f:
        assert f.attrs["version"] == 2


def test_kwargs_are_passed_to_h5py(tmp_path: Path) -> None:
    with atomic_h5(tmp_path / "out.h5", userblock_size=512) as f:
        assert f.userblock_size == 512
