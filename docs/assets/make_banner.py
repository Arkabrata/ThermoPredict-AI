"""Build the README banner (and GitHub social preview) from real model output.

    python docs/assets/make_banner.py

Sweeps ambient temperature across and beyond its training range with the three
served models (others at their training medians), writes the curves to
banner_data.json, and renders banner.typ with Typst to banner.png (1280 x 640).
Needs the conda environment, data/processed/train.csv and Typst 0.15+.
"""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from thermopredict import serving  # noqa: E402

FEATURES = ["AT", "V", "AP", "RH"]
AT_FROM, AT_TO, N = -5.0, 45.0, 151


def main():
    models, meta = serving.load_all(PROJECT_ROOT / "artifacts")
    median = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")[FEATURES].median()
    at = np.linspace(AT_FROM, AT_TO, N)
    X = np.tile(median.to_numpy(), (N, 1))
    X[:, 0] = at
    data = {
        "at": at.round(3).tolist(),
        "train": meta["training_range"]["AT"],
        "pe_range": meta["training_range"]["PE"],
        "curves": {name: models[name].predict(X).round(3).tolist()
                   for name in ("linear", "xgboost", "network_ensemble")},
    }
    (HERE / "banner_data.json").write_text(json.dumps(data))
    subprocess.run(["typst", "compile", "--format", "png", "--ppi", "144",
                    str(HERE / "banner.typ"), str(HERE / "banner.png")], check=True)
    print(f"wrote {(HERE / 'banner.png').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
