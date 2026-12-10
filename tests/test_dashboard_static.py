"""Prediction T6: the dashboard contains no data; every number it shows comes from the API.

Scans the dashboard's hand-written source (frontend/src, except the generated API
types) for any data value the API serves: training ranges, row counts, every
score in metadata.json and the leaderboard. A number copied into the dashboard
would be a second source of truth that could silently disagree with the API.
"""

import json
import re

import pytest

from conftest import ARTIFACTS, PROJECT_ROOT

SRC = PROJECT_ROOT / "frontend" / "src"
SOURCES = sorted(p for p in SRC.rglob("*") if p.suffix in (".ts", ".tsx", ".css", ".json")
                 and "generated" not in p.parts)


def data_values():
    """Every number the API serves from data: ranges, row counts, scores."""
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    board = json.loads((PROJECT_ROOT / "src" / "thermopredict" / "leaderboard.json").read_text())
    values = {meta["training_data"]["rows"], board["validation_rows"],
              board["baseline"]["val_rmse"], board["baseline"]["val_mae"]}
    for r in meta["training_range"].values():
        values |= {r["min"], r["max"]}
    for m in meta["models"].values():
        values |= {m["cv_rmse"], *m["validation"].values()}
    for m in board["models"]:
        values |= {v for k, v in m.items() if k.startswith(("cv_", "val_")) and v is not None}
    return {float(v) for v in values}


def test_sources_found():
    names = {p.name for p in SOURCES}
    assert {"App.tsx", "api.ts", "PredictionPanel.tsx", "SweepChart.tsx", "Leaderboard.tsx"} <= names


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_data_values_in_dashboard_source(path):
    text = path.read_text()
    code = re.sub(r"#[0-9a-fA-F]{3,8}\b", "", text)          # colour hex codes aren't numbers
    found = {float(t) for t in re.findall(r"(?<![\w.#-])\d+\.\d+|(?<![\w.#-])\d{3,}", code)}
    leaked = sorted(found & data_values())
    assert not leaked, f"{path.name} contains data values {leaked}; they must come from the API"


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_data_files_referenced(path):
    text = path.read_text()
    for needle in (".csv", "data/raw", "data/processed", "metadata.json"):
        assert needle not in text, f"{path.name} mentions {needle}"


def test_check_can_fail():
    """The scan finds a data value when one is present (positive control)."""
    values = data_values()
    assert 37.11 in values and 3.085 in values and 6698.0 in values
    sample = "const maxAT = 37.11; const best = 3.085"
    found = {float(t) for t in re.findall(r"(?<![\w.#-])\d+\.\d+|(?<![\w.#-])\d{3,}", sample)}
    assert found & values == {37.11, 3.085}
