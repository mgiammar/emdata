"""Atomic creation of HDF5 files."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py

__all__ = ["atomic_h5"]


@contextmanager
def atomic_h5(path: str | os.PathLike[str], **kwargs: Any) -> Iterator[h5py.File]:
    """Create an HDF5 file that appears at ``path`` only once fully written.

    The file is written to a temporary name in the same directory and renamed over
    ``path`` on success. On an exception the temporary file is removed and any
    existing file at ``path`` is left untouched.

    Parameters
    ----------
    path
        Destination file.
    **kwargs
        Passed to ``h5py.File`` (e.g. ``libver``, ``track_order``).
    """
    target = Path(path)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with h5py.File(temporary, "w", **kwargs) as file:
            yield file
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
