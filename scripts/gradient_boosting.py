"""Step 3.4 — Gradient boosting from scratch, checked against scikit-learn; XGBoost tuned by CV.

  1. Gradient boosting by hand: F <- F + eta * tree(residuals).
  2. Check against sklearn.ensemble.GradientBoostingRegressor.
  3. Learning curves: effect of the learning rate and of too many trees.
  4. XGBoost: tune depth / learning rate / subsampling with xgboost.cv on
     the same 5 folds as E11, early stopping on the number of trees.
  5. Score the chosen model on validation; compare with Random Forest (Q2-Q5).

The test set is not touched. Theory: docs/mathematical_foundations.md, section 9.

Run from anywhere (about 2-4 minutes):
    python scripts/gradient_boosting.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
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
COLD_HOURS = [7664, 3383, 7398]


# -------------------------------------- gradient boosting, from scratch

def boost(X, y, n_trees, eta, depth, X_eval=None, y_eval=None):
    """Least-squares gradient boosting. Returns (F0, trees) and eval curves."""
    F0 = y.mean()
    F = np.full(len(y), F0)
    F_eval = None if X_eval is None else np.full(len(X_eval), F0)
    trees, train_curve, eval_curve = [], [], []
    for _ in range(n_trees):
        residual = y - F                                   # = negative gradient
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, residual)
        F += eta * tree.predict(X)
        trees.append(tree)
        train_curve.append(rmse(y, F))
        if X_eval is not None:
            F_eval += eta * tree.predict(X_eval)
            eval_curve.append(rmse(y_eval, F_eval))
    return (F0, trees), np.array(train_curve), np.array(eval_curve)


def predict_boost(model, X, eta):
    F0, trees = model
    return F0 + eta * np.sum([t.predict(X) for t in trees], axis=0)


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y_tr))
    cv_splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(K)]

    print("Step 3.4 — Gradient boosting and XGBoost")
    print("=" * 76)

    # ------------------------------------ 1. from scratch vs sklearn
    print("From-scratch boosting vs scikit-learn GradientBoostingRegressor (fit on train):")
    print(f"  {'trees':>6}{'eta':>6}{'depth':>7}{'ours val RMSE':>15}{'sklearn val RMSE':>18}{'max |pred diff|':>17}")
    for n, eta, d in [(50, 0.1, 3), (200, 0.1, 3), (200, 0.3, 4)]:
        model, _, _ = boost(X_tr, y_tr, n, eta, d)
        ours = predict_boost(model, X_va, eta)
        sk = GradientBoostingRegressor(n_estimators=n, learning_rate=eta, max_depth=d,
                                       random_state=0).fit(X_tr, y_tr)
        theirs = sk.predict(X_va)
        print(f"  {n:>6}{eta:>6}{d:>7}{rmse(y_va, ours):>15.4f}{rmse(y_va, theirs):>18.4f}"
              f"{np.max(np.abs(ours - theirs)):>17.1e}")
    print()

    # ------------------------- 2. learning curves on one held-out fold
    fit_idx, hold_idx = cv_splits[0]
    print("Learning curves (fit on folds 2-5, scored on fold 1), depth-4 trees:")
    curves = {}
    for eta in [1.0, 0.3, 0.1]:
        n = 1500
        _, tr_c, ev_c = boost(X_tr[fit_idx], y_tr[fit_idx], n, eta, 4, X_tr[hold_idx], y_tr[hold_idx])
        curves[eta] = (tr_c, ev_c)
        b = int(np.argmin(ev_c))
        print(f"  eta = {eta:<4} best held-out RMSE {ev_c[b]:.3f} at {b + 1:>4} trees; "
              f"after {n} trees: train {tr_c[-1]:.3f}, held-out {ev_c[-1]:.3f}")
    print()

    # ------------------------------------------ 3. XGBoost tuned by CV
    dtrain = xgb.DMatrix(X_tr, label=y_tr, feature_names=FEATURES)
    xgb_folds = [(a, b) for a, b in cv_splits]
    print("XGBoost tuning with xgboost.cv (same 5 folds, early stopping after 200 rounds without gain):")
    print(f"  {'depth':>5}{'eta':>6}{'subsample':>10}{'best rounds':>12}{'CV RMSE':>9}{'CV SD':>7}{'time':>7}")
    grid = []
    for depth in [3, 4, 6, 8]:
        for eta in [0.03, 0.1]:
            for sub in [0.8, 1.0]:
                params = {"max_depth": depth, "eta": eta, "subsample": sub, "objective": "reg:squarederror",
                          "eval_metric": "rmse", "seed": SEED, "tree_method": "hist", "nthread": -1}
                t0 = time.time()
                res = xgb.cv(params, dtrain, num_boost_round=5000, folds=xgb_folds,
                             early_stopping_rounds=200, seed=SEED)
                best_round = len(res)
                mean, sd = res["test-rmse-mean"].iloc[-1], res["test-rmse-std"].iloc[-1]
                grid.append({"depth": depth, "eta": eta, "subsample": sub, "rounds": best_round,
                             "cv_mean": mean, "cv_sd": sd, "params": params})
                print(f"  {depth:>5}{eta:>6}{sub:>10}{best_round:>12}{mean:>9.3f}{sd:>7.3f}"
                      f"{time.time() - t0:>6.1f}s")
    gtab = pd.DataFrame(grid)
    best = gtab.loc[gtab["cv_mean"].idxmin()]
    print(f"  Best: depth {int(best['depth'])}, eta {best['eta']}, subsample {best['subsample']}, "
          f"{int(best['rounds'])} rounds (CV RMSE {best['cv_mean']:.3f})")
    print("  (xgboost.cv picks the number of rounds on the same folds it reports, so this CV")
    print("   figure is slightly optimistic; per-fold scores below use that fixed round count.)")
    print()

    # Per-fold scores with the chosen settings, for paired comparison.
    params, rounds = best["params"], int(best["rounds"])
    xgb_cv, rf_cv, poly_cv = [], [], []
    for a, b in cv_splits:
        bst = xgb.train(params, xgb.DMatrix(X_tr[a], label=y_tr[a], feature_names=FEATURES), rounds)
        xgb_cv.append(rmse(y_tr[b], bst.predict(xgb.DMatrix(X_tr[b], feature_names=FEATURES))))
        rf = RandomForestRegressor(n_estimators=300, max_features=2, random_state=SEED, n_jobs=-1)
        rf_cv.append(rmse(y_tr[b], rf.fit(X_tr[a], y_tr[a]).predict(X_tr[b])))
        m = fit_poly(X_tr[a], y_tr[a], 5)
        poly_cv.append(rmse(y_tr[b], predict_poly(m, X_tr[b], 5)))
    xgb_cv, rf_cv, poly_cv = map(np.array, (xgb_cv, rf_cv, poly_cv))

    # ------------------------------------ 4. final models on validation
    bst = xgb.train(params, dtrain, rounds)
    dval = xgb.DMatrix(X_va, feature_names=FEATURES)
    yhat_tr = bst.predict(xgb.DMatrix(X_tr, feature_names=FEATURES))
    yhat_va = bst.predict(dval)
    rf = RandomForestRegressor(n_estimators=300, max_features=2, random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
    yhat_rf = rf.predict(X_va)

    print("Q2/Q3 — XGBoost vs Random Forest vs polynomial")
    print(f"  {'':<22}{'train RMSE':>11}{'CV RMSE':>9}{'val RMSE':>10}{'val MAE':>9}{'val R2':>9}")
    for name, cvs, ytr_hat, yva_hat in [
        ("XGBoost", xgb_cv, yhat_tr, yhat_va),
        ("Random Forest", rf_cv, rf.predict(X_tr), yhat_rf),
    ]:
        print(f"  {name:<22}{rmse(y_tr, ytr_hat):>11.3f}{cvs.mean():>9.3f}{rmse(y_va, yva_hat):>10.3f}"
              f"{mae(y_va, yva_hat):>9.3f}{r2(y_va, yva_hat):>9.4f}")
    print(f"  {'polynomial, degree 5':<22}{'':>11}{poly_cv.mean():>9.3f}")
    for other, cvs in [("Random Forest", rf_cv), ("polynomial d5", poly_cv)]:
        d = xgb_cv - cvs
        print(f"  Paired CV difference (XGBoost - {other}): {d.mean():+.3f} MW, "
              f"SE {d.std(ddof=1) / np.sqrt(K):.3f}, XGBoost better on {int(np.sum(d < 0))} of {K} folds")
    print()

    # --------------------------------------------- 5. importance, cold hours
    gain = bst.get_score(importance_type="total_gain")
    total = sum(gain.values())
    perm = permutation_importance(
        xgb.XGBRegressor(n_estimators=rounds, max_depth=int(best["depth"]), learning_rate=best["eta"],
                         subsample=best["subsample"], random_state=SEED, tree_method="hist").fit(X_tr, y_tr),
        X_va, y_va, n_repeats=10, random_state=SEED, scoring="neg_root_mean_squared_error")
    print("Q5 — feature importance (XGBoost)")
    print(f"  {'':>3}{'total gain share':>18}{'permutation: val RMSE increase (MW)':>38}")
    for j in np.argsort(-perm.importances_mean):
        f = FEATURES[j]
        print(f"  {f:>3}{gain.get(f, 0) / total:>17.1%}{perm.importances_mean[j]:>26.2f} ± {perm.importances_std[j]:.2f}")
    print()

    print("Q4 — the three cold-weather hours (validation set)")
    print(f"  {'row_id':>7}{'AT':>7}{'actual':>9}{'XGBoost':>9}{'error':>9}{'RF':>9}{'error':>9}")
    for rid in COLD_HOURS:
        i = int(np.where(val["row_id"].to_numpy() == rid)[0][0])
        print(f"  {rid:>7}{X_va[i, 0]:>7.2f}{y_va[i]:>9.2f}{yhat_va[i]:>9.2f}{y_va[i] - yhat_va[i]:>+9.2f}"
              f"{yhat_rf[i]:>9.2f}{y_va[i] - yhat_rf[i]:>+9.2f}")
    mask = ~val["row_id"].isin(COLD_HOURS).to_numpy()
    print(f"  val RMSE without these 3 hours: XGBoost {rmse(y_va[mask], yhat_va[mask]):.3f}, "
          f"RF {rmse(y_va[mask], yhat_rf[mask]):.3f}")
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    ax = axes[0]
    colours = {1.0: "#C44E52", 0.3: "#4C72B0", 0.1: "#55A868"}
    for eta, (tr_c, ev_c) in curves.items():
        x = np.arange(1, len(tr_c) + 1)
        ax.plot(x, ev_c, color=colours[eta], linewidth=2, label=f"η = {eta}, held-out fold")
        ax.plot(x, tr_c, color=colours[eta], linewidth=1, linestyle=":", label=f"η = {eta}, training")
    ax.set_xscale("log")
    ax.set_ylim(0, 8)
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title("Boosting from scratch (depth-4 trees): learning rate")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    for depth, c in zip([3, 4, 6, 8], ["#8172B3", "#4C72B0", "#55A868", "#C44E52"]):
        sub = gtab[(gtab["depth"] == depth)]
        labels = [f"η={e}, s={s}" for e, s in zip(sub["eta"], sub["subsample"])]
        ax.plot(labels, sub["cv_mean"], "o-", color=c, linewidth=2, label=f"max_depth = {depth}")
    ax.set_ylabel("5-fold CV RMSE (MW)")
    ax.set_title("XGBoost tuning (rounds chosen by early stopping)")
    ax.legend(fontsize=9)
    ax.tick_params(axis="x", rotation=20)

    ax = axes[2]
    board = [("Linear", 4.536), ("Single tree", 4.210), ("Polynomial d5", poly_cv.mean()),
             ("Random Forest", rf_cv.mean()), ("XGBoost", xgb_cv.mean())]
    names, vals = zip(*board)
    bars = ax.barh(names, vals, color=["#BBBBBB", "#BBBBBB", "#55A868", "#4C72B0", "#C44E52"])
    for bar, v in zip(bars, vals):
        ax.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center")
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("5-fold CV RMSE (MW), same folds for every model")
    ax.set_title("Cross-validated leaderboard")

    fig.suptitle("Gradient boosting (CV on training set; test set untouched)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "14_gradient_boosting.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
