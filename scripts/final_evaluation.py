"""Step 7.1 — The single final evaluation on the test set (predictions U1–U6).

Every model on the Phase 4 leaderboard, plus the mean baseline, with the settings
chosen in Phases 2–4 and fitted on the TRAINING set only. Nothing is tuned here.
  - The three served models (linear, XGBoost, network average) are the saved
    artefacts in artifacts/, i.e. exactly what the API serves.
  - The others are refitted with their logged settings.

Two modes:
  python scripts/final_evaluation.py --set val    dry run: every model must reproduce its
                                                  logged validation RMSE (to 0.001 MW), or
                                                  the script stops.
  python scripts/final_evaluation.py --set test   THE test evaluation. Refuses to run if
                                                  reports/final_test_results.json exists, so
                                                  it cannot be repeated by accident.

Uncertainty: 95% bootstrap intervals for RMSE (2,000 resamples of the evaluation
rows, seed 42), and paired bootstrap differences between models ranked next to
each other (same resamples for both models).
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from cross_validation import fit_poly, predict_poly
from kernel_methods import KernelRidgeScratch
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from fastapi.testclient import TestClient  # noqa: E402

from thermopredict import serving  # noqa: E402
from thermopredict.api import app, out_of_range  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "reports" / "final_test_results.json"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
SEED = 42
N_BOOT = 2000
BIG_MISS = -25.0          # U4: actual − predicted below this, MW


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_all(X, y):
    """{leaderboard name: predict(X) -> MW}, fitted on the training rows (X, y)."""
    served, _ = serving.load_all(PROJECT_ROOT / "artifacts")
    poly = fit_poly(X, y, 5)
    rf = RandomForestRegressor(n_estimators=300, max_features=2, min_samples_leaf=1,
                               oob_score=True, random_state=SEED, n_jobs=-1).fit(X, y)
    krr = KernelRidgeScratch().fit(X, y, 1.0, 0.1)
    svr = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=100, gamma=1.0, epsilon=1.0,
                                              cache_size=2000)).fit(X, y)
    mean = float(y.mean())
    return {
        "Mean baseline": lambda Z: np.full(len(Z), mean),
        "Linear, 4 inputs": served["linear"].predict,
        "Polynomial, degree 5": lambda Z: predict_poly(poly, Z, 5),
        "SVR (RBF)": svr.predict,
        "Kernel ridge (RBF)": krr.predict,
        "Network, 64 × 64 tanh, average of 5": served["network_ensemble"].predict,
        "Random Forest": rf.predict,
        "XGBoost": served["xgboost"].predict,
    }, served


def bootstrap_rmse(y, preds, n=N_BOOT, seed=SEED):
    """RMSE on each of n resamples of the rows; the same resamples for every model."""
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n, len(y)))
    return {name: np.sqrt(np.mean((y[idx] - p[idx]) ** 2, axis=1)) for name, p in preds.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["val", "test"], required=True)
    which = parser.parse_args().set
    if which == "test" and RESULTS.exists():
        sys.exit(f"{RESULTS.relative_to(PROJECT_ROOT)} exists: the test set has already been "
                 "evaluated. It is used once.")

    train = pd.read_csv(PROCESSED / "train.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    board = json.loads((PROJECT_ROOT / "src" / "thermopredict" / "leaderboard.json").read_text())
    logged_val = {m["name"]: m["val_rmse"] for m in board["models"]}
    logged_val["Mean baseline"] = board["baseline"]["val_rmse"]

    print(f"Step 7.1 — Final evaluation on the {'TEST' if which == 'test' else 'validation'} set")
    print("=" * 96)
    start = time.perf_counter()
    models, served = fit_all(X, y)
    print(f"Fitted / loaded {len(models)} models on {len(y)} training rows "
          f"({time.perf_counter() - start:.0f} s)")

    path = PROCESSED / f"{which}.csv"
    ev = pd.read_csv(path)
    Xe, ye = ev[FEATURES].to_numpy(), ev[TARGET].to_numpy()
    print(f"Evaluation file: {path.relative_to(PROJECT_ROOT)}, {len(ye)} rows, sha256 {sha256(path)[:16]}…")
    print()

    preds = {name: np.asarray(f(Xe), dtype=float) for name, f in models.items()}
    # Single network (leaderboard row): the mean RMSE of the ensemble's five members.
    members = served["network_ensemble"].predict_each(Xe)
    member_rmse = [rmse(ye, p) for p in members]

    boot = bootstrap_rmse(ye, preds)
    rows = []
    for name, p in preds.items():
        resid = ye - p
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({"name": name, "rmse": rmse(ye, p), "mae": mae(ye, p), "r2": r2(ye, p),
                     "rmse_ci95": [float(lo), float(hi)], "worst_miss": float(resid.min()),
                     "misses_over_25": int((resid < BIG_MISS).sum()), "logged_val_rmse": logged_val.get(name)})
    rows.sort(key=lambda r: r["rmse"])

    print(f"{'model':38s}{'RMSE':>8}{'95% CI':>17}{'MAE':>8}{'R²':>8}{'worst miss':>12}{'misses >25':>12}"
          + (f"{'logged val':>12}" if which == "val" else ""))
    for r in rows:
        print(f"{r['name']:38s}{r['rmse']:8.3f}{f'{r['rmse_ci95'][0]:.2f}–{r['rmse_ci95'][1]:.2f}':>17}"
              f"{r['mae']:8.3f}{r['r2']:8.4f}{r['worst_miss']:12.2f}{r['misses_over_25']:12d}"
              + (f"{r['logged_val_rmse']:12.3f}" if which == "val" else ""))
    print(f"{'Network, single (mean of the 5 members)':38s}{np.mean(member_rmse):8.3f}"
          f"   members {', '.join(f'{v:.3f}' for v in member_rmse)}")

    print("\nRanking, with paired bootstrap differences between neighbours (RMSE lower − next, MW):")
    for a, b in zip(rows, rows[1:]):
        d = boot[a["name"]] - boot[b["name"]]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  {a['name']:38s} vs {b['name']:38s} {a['rmse'] - b['rmse']:+.3f}  "
              f"95% CI {lo:+.3f} to {hi:+.3f}  {'(overlaps 0)' if hi > 0 else ''}")

    # U5: out-of-range flag;  U6: served models through the API equal the serving code
    flags = [out_of_range(dict(zip(FEATURES, map(float, x))), json.loads(
        (PROJECT_ROOT / "artifacts" / "metadata.json").read_text())["training_range"]) for x in Xe]
    flagged = [(i, fl) for i, fl in enumerate(flags) if fl]
    print(f"\nRows outside the training range: {len(flagged)}"
          + "".join(f"\n  row_id {int(ev.iloc[i]['row_id'])}: "
                    + ", ".join(f"{o['feature']} = {o['value']:g}" for o in fl) for i, fl in flagged))
    api_equal = {}
    with TestClient(app) as client:
        rows_json = [dict(zip(FEATURES, map(float, x))) for x in Xe]
        for served_name, board_name in [("linear", "Linear, 4 inputs"), ("xgboost", "XGBoost"),
                                        ("network_ensemble", "Network, 64 × 64 tanh, average of 5")]:
            r = client.post("/predict/batch", json={"rows": rows_json, "model": served_name}).json()
            api = np.array([q["PE_MW"] for q in r["predictions"]])
            direct = served[served_name].predict(np.ascontiguousarray(Xe))
            api_equal[served_name] = bool(np.array_equal(api, direct))
    print(f"API /predict/batch identical to the serving code: {api_equal}")

    if which == "val":
        bad = [r for r in rows if r["logged_val_rmse"] is not None
               and abs(r["rmse"] - r["logged_val_rmse"]) > 0.0005 + 1e-9]
        single_ok = abs(np.mean(member_rmse) - logged_val["Network, 64 × 64 tanh, single (5-seed mean)"]) <= 0.0005
        print(f"\nDry run: {len(rows) - len(bad)} of {len(rows)} models reproduce their logged validation "
              f"RMSE; single network {'reproduces' if single_ok else 'DOES NOT reproduce'} 4.183.")
        if bad or not single_ok:
            sys.exit("Dry run FAILED: " + ", ".join(r["name"] for r in bad))
        return

    RESULTS.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_file": {"path": "data/processed/test.csv", "rows": int(len(ye)), "sha256": sha256(path)},
        "train_file": {"path": "data/processed/train.csv", "rows": int(len(y)),
                       "sha256": sha256(PROCESSED / "train.csv")},
        "bootstrap": {"resamples": N_BOOT, "seed": SEED},
        "models": rows,
        "network_single_members_rmse": member_rmse,
        "rows_outside_training_range": [{"row_id": int(ev.iloc[i]["row_id"]), "out_of_range": fl} for i, fl in flagged],
        "api_batch_identical": api_equal,
    }, indent=2, ensure_ascii=False))
    print(f"\nResults written to {RESULTS.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
