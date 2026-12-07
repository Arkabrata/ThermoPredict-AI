"""Step 3.3 — Bagging from scratch, then Random Forest tuned by cross-validation.

  1. Bagging by hand: bootstrap samples + deep trees + averaging, with the
     out-of-bag (OOB) error computed from scratch as trees are added.
  2. Compare with sklearn.ensemble.RandomForestRegressor (OOB score).
  3. Tune max_features and min_samples_leaf by 5-fold CV (same folds as E11).
  4. Score the chosen forest on validation; feature importance; the
     three cold-weather hours (Q2, Q3, Q4, Q5).

The test set is not touched. Theory: docs/mathematical_foundations.md, section 8.

Run from anywhere (about 2-3 minutes):
    python scripts/random_forest.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor

from cross_validation import fit_poly, kfold_indices, predict_poly
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
K = 5
SEED = 42
N_TREES = 300
COLD_HOURS = [7664, 3383, 7398]  # largest misses of the linear model (Step 2.4)


# --------------------------------------------- bagging, from scratch

def bagging_with_oob(X, y, n_trees, max_features=None, seed=SEED):
    """Grow n_trees deep trees on bootstrap samples; track OOB RMSE as trees are added."""
    rng = np.random.default_rng(seed)
    n = len(y)
    oob_sum = np.zeros(n)
    oob_count = np.zeros(n)
    trees, oob_curve = [], []
    for b in range(n_trees):
        idx = rng.integers(0, n, size=n)                  # bootstrap sample
        oob = np.ones(n, dtype=bool)
        oob[idx] = False                                  # rows this tree never saw
        tree = DecisionTreeRegressor(max_features=max_features,
                                     random_state=int(rng.integers(1 << 31)))
        tree.fit(X[idx], y[idx])
        trees.append(tree)
        oob_sum[oob] += tree.predict(X[oob])
        oob_count[oob] += 1
        seen = oob_count > 0
        oob_curve.append(rmse(y[seen], oob_sum[seen] / oob_count[seen]))
    return trees, np.array(oob_curve), oob_count


def predict_bag(trees, X):
    return np.mean([t.predict(X) for t in trees], axis=0)


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y_tr))
    cv_splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(K)]

    print("Step 3.3 — Bagging and Random Forest")
    print("=" * 76)

    # -------------------------------------- 1. bagging from scratch
    t0 = time.time()
    trees, oob_curve, oob_count = bagging_with_oob(X_tr, y_tr, N_TREES)
    print(f"Bagging from scratch: {N_TREES} fully grown trees, {time.time() - t0:.1f} s")
    print(f"  share of rows left out of each bootstrap (expected 1/e = 0.368): "
          f"{np.mean(oob_count) / N_TREES:.3f}")
    print(f"  OOB RMSE after   1 tree : {oob_curve[0]:.3f}")
    for b in [10, 50, 100, 300]:
        print(f"  OOB RMSE after {b:>3} trees: {oob_curve[b - 1]:.3f}")
    single = DecisionTreeRegressor(random_state=0).fit(X_tr, y_tr)
    print(f"  val RMSE: one deep tree {rmse(y_va, single.predict(X_va)):.3f}  ->  "
          f"bag of {N_TREES} {rmse(y_va, predict_bag(trees, X_va)):.3f}")
    sk_bag = RandomForestRegressor(n_estimators=N_TREES, max_features=None, oob_score=True,
                                   random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
    sk_oob = rmse(y_tr, sk_bag.oob_prediction_)
    print(f"  scikit-learn bagging (max_features = all): OOB RMSE {sk_oob:.3f}, "
          f"val RMSE {rmse(y_va, sk_bag.predict(X_va)):.3f}")
    print()

    # Tree-to-tree correlation (rho in the variance formula), on validation.
    P = np.array([t.predict(X_va) for t in trees[:100]])
    err = P - y_va
    rho_bag = np.corrcoef(err)[np.triu_indices(100, 1)].mean()
    rf4 = [t for t in RandomForestRegressor(n_estimators=100, max_features=2, random_state=SEED,
                                            n_jobs=-1).fit(X_tr, y_tr).estimators_]
    err2 = np.array([t.predict(X_va) for t in rf4]) - y_va
    rho_rf2 = np.corrcoef(err2)[np.triu_indices(100, 1)].mean()
    print("Average correlation between trees' errors on validation (rho):")
    print(f"  bagging (all 4 features per split): {rho_bag:.3f}")
    print(f"  random forest (2 features per split): {rho_rf2:.3f}")
    print()

    # ------------------------------- 2. tune by 5-fold CV (same folds)
    print(f"Random Forest tuning by {K}-fold CV ({N_TREES} trees each):")
    print(f"  {'max_features':>12}{'min_leaf':>10}{'CV RMSE':>10}{'CV SE':>8}{'time':>8}")
    rows = []
    for mf in [1, 2, 3, 4]:
        for ml in [1, 2, 5, 10]:
            t0 = time.time()
            rf = RandomForestRegressor(n_estimators=N_TREES, max_features=mf, min_samples_leaf=ml,
                                       random_state=SEED, n_jobs=-1)
            cv = -cross_val_score(rf, X_tr, y_tr, cv=cv_splits, scoring="neg_root_mean_squared_error")
            rows.append({"max_features": mf, "min_leaf": ml, "cv_mean": cv.mean(),
                         "cv_se": cv.std(ddof=1) / np.sqrt(K), "cv": cv})
            print(f"  {mf:>12}{ml:>10}{cv.mean():>10.3f}{cv.std(ddof=1) / np.sqrt(K):>8.3f}"
                  f"{time.time() - t0:>7.1f}s")
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["cv_mean"].idxmin()]
    mf_b, ml_b = int(best["max_features"]), int(best["min_leaf"])
    print(f"  Best: max_features = {mf_b}, min_samples_leaf = {ml_b}  "
          f"(CV RMSE {best['cv_mean']:.3f} ± {best['cv_se']:.3f})")
    print()

    # --------------------------------- 3. final forest vs polynomial
    rf = RandomForestRegressor(n_estimators=N_TREES, max_features=mf_b, min_samples_leaf=ml_b,
                               oob_score=True, random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
    yhat_tr, yhat_va = rf.predict(X_tr), rf.predict(X_va)

    poly_cv = []
    for fit_idx, test_idx in cv_splits:
        m = fit_poly(X_tr[fit_idx], y_tr[fit_idx], 5)
        poly_cv.append(rmse(y_tr[test_idx], predict_poly(m, X_tr[test_idx], 5)))
    poly_cv = np.array(poly_cv)
    poly = fit_poly(X_tr, y_tr, 5)
    yhat_poly_tr, yhat_poly_va = predict_poly(poly, X_tr, 5), predict_poly(poly, X_va, 5)
    delta = best["cv"] - poly_cv

    print("Q2/Q3 — chosen Random Forest vs degree-5 polynomial")
    print(f"  {'':<22}{'train RMSE':>11}{'OOB RMSE':>10}{'CV RMSE':>9}{'val RMSE':>10}"
          f"{'val MAE':>9}{'val R2':>9}")
    print(f"  {'Random Forest':<22}{rmse(y_tr, yhat_tr):>11.3f}{rmse(y_tr, rf.oob_prediction_):>10.3f}"
          f"{best['cv_mean']:>9.3f}{rmse(y_va, yhat_va):>10.3f}{mae(y_va, yhat_va):>9.3f}"
          f"{r2(y_va, yhat_va):>9.4f}")
    print(f"  {'polynomial, degree 5':<22}{rmse(y_tr, yhat_poly_tr):>11.3f}{'—':>10}"
          f"{poly_cv.mean():>9.3f}{rmse(y_va, yhat_poly_va):>10.3f}{mae(y_va, yhat_poly_va):>9.3f}"
          f"{r2(y_va, yhat_poly_va):>9.4f}")
    print(f"  Paired CV difference (forest - poly): {delta.mean():+.3f} MW, "
          f"SE {delta.std(ddof=1) / np.sqrt(K):.3f}, forest better on {int(np.sum(delta < 0))} of {K} folds")
    print()

    # ---------------------------------------- 4. feature importance
    perm = permutation_importance(rf, X_va, y_va, n_repeats=10, random_state=SEED,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    print("Q5 — feature importance")
    print(f"  {'':>3}{'impurity (train)':>18}{'permutation: val RMSE increase (MW)':>38}")
    for j in np.argsort(-rf.feature_importances_):
        print(f"  {FEATURES[j]:>3}{rf.feature_importances_[j]:>17.1%}"
              f"{perm.importances_mean[j]:>26.2f} ± {perm.importances_std[j]:.2f}")
    print()

    # ------------------------------------------ 5. the cold hours (Q4)
    print("Q4 — the three cold-weather hours (validation set)")
    print(f"  {'row_id':>7}{'AT':>7}{'actual':>9}{'forest':>9}{'error':>9}{'poly':>9}{'error':>9}")
    for rid in COLD_HOURS:
        i = int(np.where(val["row_id"].to_numpy() == rid)[0][0])
        print(f"  {rid:>7}{X_va[i, 0]:>7.2f}{y_va[i]:>9.2f}{yhat_va[i]:>9.2f}{y_va[i] - yhat_va[i]:>+9.2f}"
              f"{yhat_poly_va[i]:>9.2f}{y_va[i] - yhat_poly_va[i]:>+9.2f}")
    mask = ~val["row_id"].isin(COLD_HOURS).to_numpy()
    print(f"  val RMSE without these 3 hours: forest {rmse(y_va[mask], yhat_va[mask]):.3f}, "
          f"poly {rmse(y_va[mask], yhat_poly_va[mask]):.3f}")
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    ax = axes[0]
    ax.plot(np.arange(1, N_TREES + 1), oob_curve, color="#C44E52", linewidth=2,
            label="bagging (from scratch), OOB")
    ax.axhline(poly_cv.mean(), color="#55A868", linestyle="--", label="polynomial d = 5 (CV)")
    ax.axhline(best["cv_mean"], color="#4C72B0", linestyle=":", label="tuned Random Forest (CV)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title("Averaging trees: error falls, then levels off")
    ax.legend()

    ax = axes[1]
    colours = {1: "#8172B3", 2: "#4C72B0", 5: "#55A868", 10: "#C44E52"}
    for ml in [1, 2, 5, 10]:
        sub = tab[tab["min_leaf"] == ml]
        ax.errorbar(sub["max_features"], sub["cv_mean"], yerr=sub["cv_se"], marker="o", capsize=4,
                    linewidth=2, color=colours[ml], label=f"min_samples_leaf = {ml}")
    ax.axhline(poly_cv.mean(), color="#55A868", linestyle="--", linewidth=1)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("max_features (4 = plain bagging)")
    ax.set_ylabel("5-fold CV RMSE (MW)")
    ax.set_title("Random Forest tuning")
    ax.legend(fontsize=9)

    ax = axes[2]
    x = np.arange(4)
    ax.bar(x - 0.2, rf.feature_importances_, width=0.4, color="#4C72B0", label="impurity share (train)")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, perm.importances_mean, width=0.4, yerr=perm.importances_std, color="#C44E52",
            label="permutation: val RMSE increase")
    ax.set_xticks(x, FEATURES)
    ax.set_ylabel("Impurity share (blue)")
    ax2.set_ylabel("RMSE increase when shuffled, MW (red)")
    ax.set_title("Feature importance, tuned forest")

    fig.suptitle("Bagging and Random Forest (CV on training set; test set untouched)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "13_random_forest.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
