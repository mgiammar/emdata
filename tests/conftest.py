from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest

DOWNLOADS = Path(__file__).parent / ".downloads"

Download = Callable[[str, str, str], Path]


@pytest.fixture(scope="session")
def download() -> Download:
    """Download a pinned file once into tests/.downloads; skip the test if offline."""

    def fetch(url: str, name: str, sha256: str) -> Path:
        target = DOWNLOADS / name
        if not target.exists():
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read()
            except OSError as error:
                pytest.skip(f"cannot download {url}: {error}")
            DOWNLOADS.mkdir(exist_ok=True)
            target.write_bytes(data)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
            target.unlink()
            pytest.fail(f"{url} does not match its checksum")
        return target

    return fetch
