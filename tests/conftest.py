"""Shared fixtures load the shipped data and frozen evaluation once."""

from pathlib import Path

import numpy as np
import pytest

from cardiolens.ml import load_dataset, load_report, load_test_predictions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def report():
    return load_report()


@pytest.fixture(scope="session")
def predictions():
    return load_test_predictions()


@pytest.fixture(scope="session")
def splits():
    with np.load(ROOT / "artifacts" / "split_indices.npz") as saved:
        return {key: saved[key].copy() for key in saved.files}

