"""Pytest configuration: isolate every test from the real .cache/.

An autouse fixture redirects DB_PATH and CHROMA_DIR to a per-test tmp_path,
resets the config() cache and the Chroma collection singleton so no test ever
touches .cache/tapal.db or .cache/chroma.
"""

from __future__ import annotations

import os

import pytest

import tapal.config
import tapal.index


@pytest.fixture(autouse=True)
def isolate_db(tmp_path):
    os.environ["DB_PATH"] = str(tmp_path / "tapal.db")
    os.environ["CHROMA_DIR"] = str(tmp_path / "chroma")
    tapal.config.config.cache_clear()
    tapal.index._collection = None
    yield


_CACHE_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "tapal.db")


def _cache_db_mtime():
    try:
        return os.path.getmtime(_CACHE_DB)
    except OSError:
        return None


_ORIGINAL_CACHE_MTIME = _cache_db_mtime()


def test_guard_cache_db_not_modified():
    """Guard: the real .cache/tapal.db must not be touched by the test run."""
    assert _cache_db_mtime() == _ORIGINAL_CACHE_MTIME, (
        f"{_CACHE_DB} was modified during the test run; tests must use tmp_path"
    )
