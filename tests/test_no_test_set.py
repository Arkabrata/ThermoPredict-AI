"""Prediction S6: the API never reads the test set (or any data file).

Three independent checks, since no single test can prove a negative:
  1. static   – the package source never mentions a data file or a data reader;
  2. dynamic  – an audit hook records every file Python opens while the API starts
                and serves every endpoint; nothing under data/ may appear;
  3. isolated – a copy of the package and artifacts/ in an empty folder (no data/
                at all) still serves every endpoint, with identical predictions.
The dynamic and isolated checks run in a fresh subprocess (python -I, so the
repository's own paths are not importable unless added on purpose).

Limitation: audit hooks see files opened through Python, not files opened
directly by compiled libraries (XGBoost loads its model file in C++). Check 3
covers that gap: there is no data file to open at all.
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from conftest import ARTIFACTS, GOOD, MODELS, PROJECT_ROOT

PACKAGE = PROJECT_ROOT / "src" / "thermopredict"

# Run in the subprocess: start the API, call every endpoint, report what was opened.
PROBE = r"""
import json, sys
src, good, models = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
opened = []
sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if ev == "open" and isinstance(args[0], (str, bytes)) else None)
sys.path.insert(0, src)
from fastapi.testclient import TestClient
import thermopredict, thermopredict.api as api
out = {"package": thermopredict.__file__, "artifacts": str(api.ARTIFACTS), "status": [], "pe": {}}
with TestClient(api.app) as c:
    out["status"].append(c.get("/health").status_code)
    out["status"].append(c.get("/models").status_code)
    out["status"].append(c.get("/experiments").status_code)
    for m in models:
        r = c.post("/predict", json={**good, "model": m}); out["status"].append(r.status_code)
        out["pe"][m] = r.json()["PE_MW"]
        r = c.post("/predict/batch", json={"rows": [good, {**good, "AT": 45.0}], "model": m})
        out["status"].append(r.status_code)
out["opened"] = sorted(set(opened))
print(json.dumps(out))
"""


def run_probe(src_dir, cwd, env_artifacts=None):
    env = {"PATH": "/usr/bin:/bin"}
    if env_artifacts:
        env["THERMOPREDICT_ARTIFACTS"] = str(env_artifacts)
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", PROBE, str(src_dir),
                        json.dumps(GOOD), json.dumps(MODELS)],
                       cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------ 1. static

def test_package_source_never_mentions_data_files():
    forbidden = ("test.csv", "val.csv", "train.csv", "data/", "processed", "read_csv",
                 "pandas", "ucimlrepo")
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text()
        hits = [w for w in forbidden if w in text]
        assert not hits, f"{path.name} mentions {hits}"


# ------------------------------------------------------------ 2. dynamic

def test_api_opens_no_data_file_while_serving():
    out = run_probe(PROJECT_ROOT / "src", cwd=PROJECT_ROOT)
    assert all(s == 200 for s in out["status"])
    data_dir = str((PROJECT_ROOT / "data").resolve())
    touched = [p for p in out["opened"] if str(Path(p).resolve()).startswith(data_dir)]
    assert touched == [], f"the API opened data files: {touched}"
    # the hook works: it saw the artefacts that Python itself opens
    names = {Path(p).name for p in out["opened"]}
    assert {"metadata.json", "linear.json", "network_ensemble.npz"} <= names


# ------------------------------------------------------------ 3. isolated

def test_api_serves_from_a_folder_with_no_data(tmp_path):
    shutil.copytree(PACKAGE, tmp_path / "src" / "thermopredict",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ARTIFACTS, tmp_path / "artifacts")
    assert not (tmp_path / "data").exists()

    out = run_probe(tmp_path / "src", cwd=tmp_path)
    assert Path(out["package"]).resolve().is_relative_to(tmp_path.resolve())   # the copy, not the repo
    assert Path(out["artifacts"]).resolve().is_relative_to(tmp_path.resolve())
    assert all(s == 200 for s in out["status"])

    reference = run_probe(PROJECT_ROOT / "src", cwd=PROJECT_ROOT)
    assert out["pe"] == reference["pe"]                                        # identical predictions


# ------------------------------------------------------------ provenance

def test_artefacts_were_trained_on_the_training_split():
    """metadata.json fingerprints the file the models were fitted on: it must be train.csv
    (hash and row count). test.csv is not opened, even to hash it."""
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    train = PROJECT_ROOT / "data" / "processed" / "train.csv"
    assert meta["training_data"]["file"] == "data/processed/train.csv"
    assert meta["training_data"]["sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
    assert meta["training_data"]["rows"] == 6698
