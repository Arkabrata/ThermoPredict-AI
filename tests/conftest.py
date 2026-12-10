"""Shared fixtures. The tests need the artefacts built by scripts/train_final_models.py.

Only the validation split is read here (to check scores); the test split never is.
"""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from thermopredict import FEATURES
from thermopredict.api import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
MODELS = ["linear", "xgboost", "network_ensemble"]
GOOD = {"AT": 14.96, "V": 41.76, "AP": 1024.07, "RH": 73.17}


def pytest_sessionstart(session):
    if not (ARTIFACTS / "metadata.json").exists():
        pytest.exit("artifacts/ is empty: run  python scripts/train_final_models.py  first", 1)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:          # runs start-up (loads the models) once per session
        yield c


@pytest.fixture(scope="session")
def val():
    df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "val.csv")
    return df[list(FEATURES)].to_numpy(), df["PE"].to_numpy()
