"""Shared fixtures. All data here is SYNTHETIC and used for testing code paths only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.features import build_features, chronological_split  # noqa: E402
from src.data.preprocess import preprocess  # noqa: E402
from src.data.synthetic import make_synthetic_sample  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return make_synthetic_sample(n_stores=4, n_products=6, n_days=97, seed=11)


@pytest.fixture(scope="session")
def prep(raw):
    return preprocess(raw)


@pytest.fixture(scope="session")
def feats(prep):
    return build_features(prep.daily)


@pytest.fixture(scope="session")
def splits(feats):
    return chronological_split(feats)[0]
