"""Atomic creation of files."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py

__all__ = ["atomic_h5", "atomic_path"]


@contextmanager
def atomic_path(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Yield a temporary path whose file appears at ``path`` only once fully written."""
    target = Path(path)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_h5(path: str | os.PathLike[str], **kwargs: Any) -> Iterator[h5py.File]:
    """Create an HDF5 file atomically; see :func:`atomic_path`.

    Parameters
    ----------
    path
        Destination file.
    **kwargs
        Passed to ``h5py.File`` (e.g. ``libver``, ``track_order``).
    """
    with atomic_path(path) as temporary, h5py.File(temporary, "w", **kwargs) as file:
        yield file
