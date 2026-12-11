"""Shared fixtures: point the data loaders at a synthetic OULAD in a temp folder."""
import pytest

from src import data, features
from tests.synthetic import make_tables, write_tables


@pytest.fixture
def oulad(tmp_path, monkeypatch):
    """Write the synthetic tables and redirect src.data and src.features to them.

    Returns a function ``build(tables=None, cutoff=0.5, **kw)``: it writes the given
    tables (default: a fresh synthetic set) to a new folder and builds features
    from them, uncached, so each call sees exactly the tables it was given.
    """
    counter = {"n": 0}

    def build(tables=None, cutoff=0.5, **kw):
        counter["n"] += 1
        raw = tmp_path / f"raw{counter['n']}"
        proc = tmp_path / f"proc{counter['n']}"
        proc.mkdir()
        write_tables(tables if tables is not None else make_tables(), raw)
        monkeypatch.setattr(data, "RAW_DIR", raw)
        monkeypatch.setattr(data, "PROCESSED_DIR", proc)
        monkeypatch.setattr(features, "PROCESSED_DIR", proc)
        return features.build_features(cutoff, use_cache=False, **kw)

    return build


@pytest.fixture
def tables():
    return make_tables()
