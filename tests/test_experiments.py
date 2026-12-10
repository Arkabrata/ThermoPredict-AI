"""GET /experiments: the leaderboard must say exactly what the documentation says.

The leaderboard ships as src/thermopredict/leaderboard.json. These tests tie it to
its sources so the two cannot drift apart: the Phase 4 leaderboard table in
docs/research_notes.md, the baseline in docs/experiment_log.md (E01), the
experiment-log headings, and the served models' own metadata.
"""

import re

import pytest

from conftest import PROJECT_ROOT
from thermopredict.api import STATE

NOTES = PROJECT_ROOT / "docs" / "research_notes.md"
LOG = PROJECT_ROOT / "docs" / "experiment_log.md"


def number(cell):
    cell = cell.strip().strip("*").strip()
    return None if cell in ("—", "-", "") else float(cell)


def documented_leaderboard():
    """{model name: (cv, val_rmse, val_mae, val_r2)} from the Phase 4 table in the research notes."""
    text = NOTES.read_text()
    section = text.split("### Cross-validated leaderboard at the end of Phase 4", 1)[1]
    table = section.split("\n\n", 2)[1]                     # the table follows one blank line
    rows = {}
    for line in table.splitlines()[2:]:                     # skip header and separator
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows[cells[0].strip("*").strip()] = tuple(number(c) for c in cells[1:5])
    return rows


@pytest.fixture(scope="module")
def board(client):
    r = client.get("/experiments")
    assert r.status_code == 200
    return r.json()


def test_sorted_best_first(board):
    cv = [m["cv_rmse"] for m in board["models"]]
    assert cv == sorted(cv) and board["models"][0]["name"] == "XGBoost"


def test_matches_research_notes_table_exactly(board):
    documented = documented_leaderboard()
    served = {m["name"]: (m["cv_rmse"], m["val_rmse"], m["val_mae"], m["val_r2"]) for m in board["models"]}
    assert served == documented


def test_baseline_matches_experiment_log(board):
    m = re.search(r"\| val \| ([\d.]+) \| ([\d.]+) \|", LOG.read_text())
    assert (board["baseline"]["val_rmse"], board["baseline"]["val_mae"]) == (float(m[1]), float(m[2]))


def test_every_experiment_id_exists_in_log(board):
    headings = set(re.findall(r"^## (E\d\d) —", LOG.read_text(), flags=re.M))
    for m in board["models"] + [board["baseline"]]:
        for eid in m["experiment"].split(", "):
            assert eid in headings, f"{m['name']}: {eid} is not an experiment-log entry"


def test_served_models_agree_with_their_metadata(board):
    served = {m["served_as"]: m for m in board["models"] if m["served_as"]}
    assert set(served) == set(STATE["models"])
    for name, m in served.items():
        meta = STATE["meta"]["models"][name]
        assert m["cv_rmse"] == meta["cv_rmse"]
        assert m["val_rmse"] == round(meta["validation"]["rmse"], 3)
        assert m["val_mae"] == round(meta["validation"]["mae"], 3)


def test_declares_test_set_unused(board):
    assert board["test_set_used"] is False
