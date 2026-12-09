"""Step 5.3 — What the served models do outside the training range (prediction S2).

Sweep one input at a time across its whole physical limit (the API's accepted
range), holding the other three at their training medians, and record each
served model's prediction. Then:

  1. Prediction S2: beyond the training min / max, does XGBoost go exactly flat
     while the linear model and the network average keep changing?
  2. The API's out-of-range flag: checked with real requests, and counted on
     the validation rows (how often would a realistic input be flagged?).

Uses the saved models (artifacts/, via the serving code) and the training data
only for the medians and the figure's rug. Validation rows only for the count;
the test set is not touched.

Run from anywhere (a few seconds):
    python scripts/extrapolation.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from fastapi.testclient import TestClient  # noqa: E402

from thermopredict import FEATURES as _FEATURES, serving  # noqa: E402
from thermopredict.api import PredictRequest, app, out_of_range  # noqa: E402

FEATURES = list(_FEATURES)
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS = ["linear", "xgboost", "network_ensemble"]
LABELS = {"linear": "Linear", "xgboost": "XGBoost", "network_ensemble": "Network average"}
COLORS = {"linear": "#4C72B0", "xgboost": "#DD8452", "network_ensemble": "#55A868"}
N_GRID = 2001


def physical_limits(feature):
    """The API's accepted range for a feature, read from the request schema."""
    lo = hi = None
    for m in PredictRequest.model_fields[feature].metadata:
        lo = getattr(m, "ge", None) if getattr(m, "ge", None) is not None else lo
        lo = getattr(m, "gt", None) if getattr(m, "gt", None) is not None else lo
        hi = getattr(m, "le", None) if getattr(m, "le", None) is not None else hi
    if lo == 0 and feature == "V":       # V > 0 is a strict bound: start just above it
        lo = 0.01
    return lo, hi


def spread(p):
    return float(p.max() - p.min()) if len(p) else float("nan")


def main():
    train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
    val = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "val.csv")
    models, meta = serving.load_all(PROJECT_ROOT / "artifacts")
    rng = meta["training_range"]
    median = train[FEATURES].median()

    print("Step 5.3 — Outside the training range (prediction S2)")
    print("=" * 78)
    print("Others held at training medians: "
          + ", ".join(f"{f} {median[f]:g}" for f in FEATURES))
    print()

    # ------------------------------------------------- 1. sweeps
    print("1. Prediction S2: one input swept over its physical limit")
    print("   spread = max − min of the prediction over all grid points beyond the training edge (MW)")
    print(f"   {'input':6s}{'side':7s}{'beyond':>22s}" + "".join(f"{LABELS[n]:>17s}" for n in MODELS))
    sweeps = {}
    for f in FEATURES:
        lo, hi = physical_limits(f)
        grid = np.linspace(lo, hi, N_GRID)
        grid = np.unique(np.concatenate([grid, [rng[f]["min"], rng[f]["max"]]]))
        X = np.tile(median.to_numpy(), (len(grid), 1))
        X[:, FEATURES.index(f)] = grid
        preds = {n: models[n].predict(X) for n in MODELS}
        sweeps[f] = (grid, preds)
        for side, mask, span in (("below", grid <= rng[f]["min"], f"{lo:g} to {rng[f]['min']:g}"),
                                 ("above", grid >= rng[f]["max"], f"{rng[f]['max']:g} to {hi:g}")):
            cells = "".join(f"{spread(preds[n][mask]):17.3f}" for n in MODELS)
            print(f"   {f:6s}{side:7s}{span:>22s}{cells}")
    print()
    print("   XGBoost exactly constant beyond each edge (every grid point equal)?")
    for f in FEATURES:
        grid, preds = sweeps[f]
        p = preds["xgboost"]
        below = np.all(p[grid <= rng[f]["min"]] == p[grid == rng[f]["min"]][0])
        above = np.all(p[grid >= rng[f]["max"]] == p[grid == rng[f]["max"]][0])
        print(f"   {f:3s} below: {str(below):5s}  above: {str(above):5s}")
    print()

    # ------------------------------------------------- 2. the API flag
    print("2. The out-of-range flag, through the API")
    row = {f: float(val.iloc[0][f]) for f in FEATURES}
    requests = [
        ("validation row 0", row),
        ("AT = 37.11 (training max)", {**row, "AT": rng["AT"]["max"]}),
        ("AT = 37.12", {**row, "AT": 37.12}),
        ("AT = 45, RH = 15", {**row, "AT": 45.0, "RH": 15.0}),
        ("AT = 1 (below min)", {**row, "AT": 1.0}),
    ]
    with TestClient(app) as client:
        for label, body in requests:
            r = client.post("/predict", json=body).json()
            flagged = ", ".join(f"{o['feature']} {o['value']:g} not in [{o['training_min']:g}, "
                                f"{o['training_max']:g}]" for o in r["out_of_range"]) or "—"
            print(f"   {label:28s}in range: {str(r['in_training_range']):5s}  {flagged}")
    flags = [out_of_range({f: float(v) for f, v in zip(FEATURES, x)}, rng)
             for x in val[FEATURES].to_numpy()]
    n_flag = sum(bool(fl) for fl in flags)
    which = pd.Series([o["feature"] for fl in flags for o in fl]).value_counts().to_dict()
    print(f"   validation rows flagged: {n_flag} of {len(val)} ({100 * n_flag / len(val):.2f}%)"
          f"; by input: {which or 'none'}")
    for fl, (_, v) in zip(flags, val.iterrows()):
        if fl:
            print("     " + ", ".join(f"{o['feature']} = {o['value']:g}" for o in fl)
                  + f"   (actual PE {v['PE']:.2f})")

    # ------------------------------------------------- figure 21
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    units = meta["units"]
    for ax, f in zip(axes.flat, FEATURES):
        grid, preds = sweeps[f]
        width = rng[f]["max"] - rng[f]["min"]
        lo, hi = physical_limits(f)
        show = (grid >= max(lo, rng[f]["min"] - 0.6 * width)) & (grid <= min(hi, rng[f]["max"] + 0.6 * width))
        ax.axvspan(rng[f]["min"], rng[f]["max"], color="0.92", zorder=0, label="training range")
        for n in MODELS:
            ax.plot(grid[show], preds[n][show], color=COLORS[n], lw=1.8, label=LABELS[n])
        y0, y1 = ax.get_ylim()
        for k, pe in enumerate((rng["PE"]["min"], rng["PE"]["max"])):
            if y0 < pe < y1:                 # only where visible, so the y-axis isn't stretched
                ax.axhline(pe, color="0.4", ls="--", lw=0.9,
                           label="PE range in training" if k == 0 else None)
        ax.plot(train[f], np.full(len(train), y0), "|", color="0.3", alpha=0.05, ms=8)
        ax.set_ylim(y0, y1)
        ax.set_xlabel(f"{f} ({units[f]})")
        ax.set_ylabel("predicted PE (MW)")
        ax.set_title(f"Sweeping {f}; others at training medians")
    axes[0, 0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Fig. 21 — Outside the training range (grey): XGBoost is exactly flat, the linear model "
                 "keeps its slope,\nthe network average bends towards flat as its tanh units saturate "
                 "(ticks: training values)", fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "21_extrapolation.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
