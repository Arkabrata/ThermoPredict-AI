"""Step 5.1 — Train the models the API will serve, save them, and check the round trip.

Models (all fitted on the TRAINING set only, with settings chosen earlier):
  linear            four-input least squares, normal equation        (E03)
  xgboost           depth 6, eta 0.03, subsample 0.8, 2,306 rounds    (E14)
  network_ensemble  average of five 64 x 64 tanh networks, Adam 0.003,
                    500 epochs, seeds 42, 1, 2, 3, 4                  (E19)

Writes to artifacts/: linear.json, xgboost.json, network_ensemble.npz, metadata.json.
Then reloads them with src/thermopredict/serving.py (independent of this
research code) and checks prediction S1: the reloaded models must reproduce the
in-memory predictions on the validation rows. The test set is not touched.

Run from anywhere (about 1 minute):
    python scripts/train_final_models.py
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from kernel_methods import XGB_PARAMS, XGB_ROUNDS
from linear_regression import fit_normal_equation, predict
from neural_network import forward, init_params
from optimisers import Adam, scale_fold, train_minibatch
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from thermopredict import serving  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
HIDDEN = [64, 64]
ALPHA = 0.003
EPOCHS = 500
SEEDS = [42, 1, 2, 3, 4]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    ARTIFACTS.mkdir(exist_ok=True)

    print("Step 5.1 — Train, save and reload the served models")
    print("=" * 72)
    print(f"Training rows {len(y)}; validation rows {len(y_va)} (used only to check)")
    print()

    # ------------------------------------------------- 1. train (research code)
    start = time.perf_counter()
    theta = fit_normal_equation(X, y)
    mem = {"linear": predict(X_va, theta)}
    serving.save_linear(serving.LinearModel(theta[0], theta[1:]), ARTIFACTS / "linear.json")

    bst = xgb.train(XGB_PARAMS, xgb.DMatrix(X, label=y), XGB_ROUNDS)
    mem["xgboost"] = bst.predict(xgb.DMatrix(X_va)).astype(float)
    bst.save_model(str(ARTIFACTS / "xgboost.json"))

    X_tr, t_tr, (X_va_s,), y_mu, y_sd = scale_fold(X, y, X_va)
    x_mu, x_sd = X.mean(axis=0), X.std(axis=0)        # what scale_fold used
    nets, each = [], []
    for s in SEEDS:
        params, _, _ = train_minibatch(init_params([4, *HIDDEN, 1], s), Adam(ALPHA),
                                       X_tr, t_tr, EPOCHS, seed=s)
        nets.append(params)
        each.append(forward(params, X_va_s)[0] * y_sd + y_mu)
    mem["network_ensemble"] = np.mean(each, axis=0)
    serving.save_network_ensemble(serving.NetworkEnsemble(x_mu, x_sd, y_mu, y_sd, nets),
                                  ARTIFACTS / "network_ensemble.npz")
    print(f"1. Trained and saved 3 models ({time.perf_counter() - start:.0f} s)")
    for f in ("linear.json", "xgboost.json", "network_ensemble.npz"):
        print(f"   {f:24s}{(ARTIFACTS / f).stat().st_size / 1024:9.1f} KB")
    print()

    # ------------------------------------------------- 2. metadata
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "features": FEATURES,
        "target": TARGET,
        "units": {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%", "PE": "MW"},
        "training_data": {"file": "data/processed/train.csv", "rows": int(len(y)),
                          "sha256": sha256(PROCESSED / "train.csv")},
        "training_range": {c: {"min": float(train[c].min()), "max": float(train[c].max())}
                           for c in FEATURES + [TARGET]},
        "libraries": {"python": sys.version.split()[0], "numpy": np.__version__,
                      "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__},
        "models": {
            "linear": {"description": "Linear regression on the four inputs (normal equation)",
                       "settings": {}, "experiment": "E03", "cv_rmse": 4.536},
            "xgboost": {"description": "XGBoost gradient-boosted trees",
                        "settings": {**{k: v for k, v in XGB_PARAMS.items()}, "rounds": XGB_ROUNDS},
                        "experiment": "E14", "cv_rmse": 3.085},
            "network_ensemble": {"description": "Average of five 64 × 64 tanh networks (NumPy, from scratch)",
                                 "settings": {"hidden": HIDDEN, "optimiser": "Adam", "alpha": ALPHA,
                                              "batch": 64, "epochs": EPOCHS, "seeds": SEEDS},
                                 "experiment": "E19", "cv_rmse": 3.678},
        },
    }

    # ------------------------------------------------- 3. reload (serving code) and check S1
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    start = time.perf_counter()
    models, _ = serving.load_all(ARTIFACTS)
    load_secs = time.perf_counter() - start
    print(f"2. Reloaded with src/thermopredict/serving.py in {load_secs:.2f} s")
    print()
    print("3. Prediction S1: reloaded vs in-memory predictions on the validation rows")
    print(f"   {'model':18s}{'max |diff| (MW)':>17s}{'identical':>11s}{'val RMSE':>10s}{'val MAE':>9s}{'val R²':>8s}")
    for name, model in models.items():
        p = model.predict(X_va)
        diff = np.max(np.abs(p - mem[name]))
        meta["models"][name]["validation"] = {"rmse": round(rmse(y_va, p), 4),
                                              "mae": round(mae(y_va, p), 4),
                                              "r2": round(r2(y_va, p), 4)}
        print(f"   {name:18s}{diff:17.1e}{str(bool(np.array_equal(p, mem[name]))):>11s}"
              f"{rmse(y_va, p):10.3f}{mae(y_va, p):9.3f}{r2(y_va, p):8.4f}")
    each_loaded = models["network_ensemble"].predict_each(X_va)
    print(f"   network members: max |diff| {np.max(np.abs(each_loaded - np.array(each))):.1e} MW")
    print("   (logged: linear 4.739 [E03], XGBoost 3.422 [E14], network average 3.953 [E19])")
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nMetadata written to {(ARTIFACTS / 'metadata.json').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
