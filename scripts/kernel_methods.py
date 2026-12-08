"""Step 3.5 — Kernel ridge regression from scratch, and Support Vector Regression.

  1. RBF kernel ridge from scratch: alpha = (K + lambda I)^-1 (y - mean),
     checked against sklearn.kernel_ridge.KernelRidge.
  2. Tune kernel ridge (gamma, lambda) and SVR (C, gamma, epsilon) by 5-fold CV
     on the training set (same folds as E11). Inputs standardised per fold.
  3. Compare on validation with the polynomial (Q6) and XGBoost.

The test set is not touched. Theory: docs/mathematical_foundations.md, section 10.

Run from anywhere (several minutes):
    python scripts/kernel_methods.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.linalg import cho_factor, cho_solve
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from cross_validation import fit_poly, kfold_indices, predict_poly
from gradient_descent import fit_standardiser, standardise
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
K = 5
SEED = 42
COLD_HOURS = [7664, 3383, 7398]
XGB_PARAMS = {"max_depth": 6, "eta": 0.03, "subsample": 0.8, "objective": "reg:squarederror",
              "seed": SEED, "tree_method": "hist"}
XGB_ROUNDS = 2306  # chosen in E14


# ------------------------------------------ kernel ridge, from scratch

def rbf_kernel(A, B, gamma):
    """exp(-gamma * ||a - b||^2) for every pair of rows, via ||a||^2 + ||b||^2 - 2 a.b"""
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class KernelRidgeScratch:
    def fit(self, X, y, gamma, lam):
        self.mu, self.sigma = fit_standardiser(X)
        self.Z = standardise(X, self.mu, self.sigma)
        self.gamma, self.y_mean = gamma, y.mean()
        Kmat = rbf_kernel(self.Z, self.Z, gamma)
        Kmat[np.diag_indices_from(Kmat)] += lam
        self.alpha = cho_solve(cho_factor(Kmat, lower=True), y - self.y_mean)  # K+lam*I is positive definite
        return self

    def predict(self, X):
        Kx = rbf_kernel(standardise(X, self.mu, self.sigma), self.Z, self.gamma)
        return self.y_mean + Kx @ self.alpha


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y_tr))
    cv_splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(K)]

    print("Step 3.5 — Kernel ridge regression and SVR")
    print("=" * 76)

    # ----------------------------- 1. from scratch vs scikit-learn
    g0, l0 = 0.5, 0.1
    t0 = time.time()
    ours = KernelRidgeScratch().fit(X_tr, y_tr, g0, l0)
    p_ours = ours.predict(X_va)
    t_ours = time.time() - t0
    mu, sigma = fit_standardiser(X_tr)
    sk = KernelRidge(kernel="rbf", gamma=g0, alpha=l0).fit(standardise(X_tr, mu, sigma), y_tr - y_tr.mean())
    p_sk = y_tr.mean() + sk.predict(standardise(X_va, mu, sigma))
    print(f"Kernel ridge (gamma = {g0}, lambda = {l0}), {len(y_tr)} x {len(y_tr)} kernel matrix:")
    print(f"  ours: val RMSE {rmse(y_va, p_ours):.4f} ({t_ours:.1f} s)   "
          f"scikit-learn: {rmse(y_va, p_sk):.4f}   max |pred diff| {np.max(np.abs(p_ours - p_sk)):.1e}")
    print()

    # ------------------------------ 2. kernel ridge, CV over (gamma, lambda)
    gammas_k = [0.1, 0.3, 1.0, 3.0]
    lams = [1e-3, 1e-2, 1e-1, 1.0]
    krr = {}
    t0 = time.time()
    for g in gammas_k:
        for lam in lams:
            krr[(g, lam)] = np.array([
                rmse(y_tr[b], KernelRidgeScratch().fit(X_tr[a], y_tr[a], g, lam).predict(X_tr[b]))
                for a, b in cv_splits])
    print(f"Kernel ridge (from scratch), 5-fold CV RMSE  [{time.time() - t0:.0f} s]")
    print(f"  {'gamma \\ lambda':>15}" + "".join(f"{lam:>9g}" for lam in lams))
    for g in gammas_k:
        print(f"  {g:>15g}" + "".join(f"{krr[(g, lam)].mean():>9.3f}" for lam in lams))
    kg, kl = min(krr, key=lambda k: krr[k].mean())
    print(f"  Best: gamma = {kg}, lambda = {kl}  (CV RMSE {krr[(kg, kl)].mean():.3f})")
    print()

    # ------------------------------------- 3. SVR, CV over (C, gamma)
    def svr_cv(C, gamma, eps):
        pipe = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C, gamma=gamma, epsilon=eps,
                                                   cache_size=2000))
        return -cross_val_score(pipe, X_tr, y_tr, cv=cv_splits, scoring="neg_root_mean_squared_error",
                                n_jobs=K)

    Cs = [10, 100, 1000]
    gammas_s = [0.1, 0.3, 1.0]
    svr = {}
    t0 = time.time()
    for C in Cs:
        for g in gammas_s:
            svr[(C, g)] = svr_cv(C, g, 1.0)
    print(f"SVR (epsilon = 1.0 MW), 5-fold CV RMSE  [{time.time() - t0:.0f} s]")
    print(f"  {'C \\ gamma':>10}" + "".join(f"{g:>9g}" for g in gammas_s))
    for C in Cs:
        print(f"  {C:>10}" + "".join(f"{svr[(C, g)].mean():>9.3f}" for g in gammas_s))
    sC, sg = min(svr, key=lambda k: svr[k].mean())
    print(f"  Best: C = {sC}, gamma = {sg}  (CV RMSE {svr[(sC, sg)].mean():.3f})")
    print()

    epsilons = [0.25, 0.5, 1.0, 2.0, 4.0]
    eps_rows = []
    print(f"SVR epsilon sweep (C = {sC}, gamma = {sg}):")
    print(f"  {'epsilon':>8}{'CV RMSE':>9}{'support vectors (full train)':>31}")
    for e in epsilons:
        cv = svr[(sC, sg)] if e == 1.0 else svr_cv(sC, sg, e)
        model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=sC, gamma=sg, epsilon=e,
                                                    cache_size=2000)).fit(X_tr, y_tr)
        n_sv = len(model[-1].support_)
        eps_rows.append((e, cv, n_sv))
        print(f"  {e:>8}{cv.mean():>9.3f}{n_sv:>17} ({n_sv / len(y_tr):.0%})")
    se, s_cv, _ = min(eps_rows, key=lambda t: t[1].mean())
    print(f"  Best epsilon: {se}  (CV RMSE {s_cv.mean():.3f})")
    print()

    # ---------------------------------- 4. compare on CV folds and validation
    poly_cv, xgb_cv = [], []
    for a, b in cv_splits:
        m = fit_poly(X_tr[a], y_tr[a], 5)
        poly_cv.append(rmse(y_tr[b], predict_poly(m, X_tr[b], 5)))
        bst = xgb.train(XGB_PARAMS, xgb.DMatrix(X_tr[a], label=y_tr[a]), XGB_ROUNDS)
        xgb_cv.append(rmse(y_tr[b], bst.predict(xgb.DMatrix(X_tr[b]))))
    poly_cv, xgb_cv = np.array(poly_cv), np.array(xgb_cv)

    krr_final = KernelRidgeScratch().fit(X_tr, y_tr, kg, kl)
    svr_final = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=sC, gamma=sg, epsilon=se,
                                                    cache_size=2000)).fit(X_tr, y_tr)
    poly_final = fit_poly(X_tr, y_tr, 5)
    bst = xgb.train(XGB_PARAMS, xgb.DMatrix(X_tr, label=y_tr), XGB_ROUNDS)
    preds = {
        "Kernel ridge (RBF)": (krr[(kg, kl)], krr_final.predict(X_tr), krr_final.predict(X_va)),
        "SVR (RBF)": (s_cv, svr_final.predict(X_tr), svr_final.predict(X_va)),
        "Polynomial, degree 5": (poly_cv, predict_poly(poly_final, X_tr, 5), predict_poly(poly_final, X_va, 5)),
        "XGBoost": (xgb_cv, bst.predict(xgb.DMatrix(X_tr)), bst.predict(xgb.DMatrix(X_va))),
    }
    print("Comparison")
    print(f"  {'':<22}{'train RMSE':>11}{'CV RMSE':>9}{'val RMSE':>10}{'val MAE':>9}{'val R2':>9}")
    for name, (cvs, ptr, pva) in preds.items():
        print(f"  {name:<22}{rmse(y_tr, ptr):>11.3f}{cvs.mean():>9.3f}{rmse(y_va, pva):>10.3f}"
              f"{mae(y_va, pva):>9.3f}{r2(y_va, pva):>9.4f}")
    for name in ["Kernel ridge (RBF)", "SVR (RBF)"]:
        for other in ["Polynomial, degree 5", "XGBoost"]:
            d = preds[name][0] - preds[other][0]
            print(f"  Paired CV: {name} - {other}: {d.mean():+.3f} MW (SE {d.std(ddof=1) / np.sqrt(K):.3f}), "
                  f"better on {int(np.sum(d < 0))} of {K} folds")
    print()

    print("Cold-weather hours (validation)")
    print(f"  {'row_id':>7}{'actual':>9}" + "".join(f"{n.split(' (')[0][:12]:>14}" for n in preds))
    for rid in COLD_HOURS:
        i = int(np.where(val["row_id"].to_numpy() == rid)[0][0])
        print(f"  {rid:>7}{y_va[i]:>9.2f}" + "".join(f"{y_va[i] - p[2][i]:>+14.2f}" for p in preds.values()))
    mask = ~val["row_id"].isin(COLD_HOURS).to_numpy()
    print("  val RMSE without them: " + ", ".join(
        f"{n.split(' (')[0]} {rmse(y_va[mask], p[2][mask]):.3f}" for n, p in preds.items()))
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    ax = axes[0]
    grid = np.array([[krr[(g, lam)].mean() for lam in lams] for g in gammas_k])
    im = ax.imshow(grid, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(lams)), [f"{lam:g}" for lam in lams])
    ax.set_yticks(range(len(gammas_k)), [f"{g:g}" for g in gammas_k])
    for i in range(len(gammas_k)):
        for j in range(len(lams)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    color="white" if grid[i, j] > np.median(grid) else "black")
    ax.set_xlabel("λ (regularisation)")
    ax.set_ylabel("γ (kernel reach: larger = more local)")
    ax.set_title("Kernel ridge (from scratch): 5-fold CV RMSE")
    fig.colorbar(im, ax=ax, label="MW")

    ax = axes[1]
    for C, c in zip(Cs, ["#8172B3", "#4C72B0", "#C44E52"]):
        ax.plot(gammas_s, [svr[(C, g)].mean() for g in gammas_s], "o-", color=c, linewidth=2, label=f"C = {C}")
    ax.axhline(poly_cv.mean(), color="#55A868", linestyle="--", label="polynomial d = 5")
    ax.axhline(xgb_cv.mean(), color="#C44E52", linestyle=":", label="XGBoost")
    ax.set_xscale("log")
    ax.set_xlabel("γ (log scale)")
    ax.set_ylabel("5-fold CV RMSE (MW)")
    ax.set_title("SVR (ε = 1 MW)")
    ax.legend(fontsize=9)

    ax = axes[2]
    es = [r[0] for r in eps_rows]
    ax.plot(es, [r[1].mean() for r in eps_rows], "o-", color="#C44E52", linewidth=2, label="CV RMSE")
    ax.set_xscale("log")
    ax.set_xticks(es, [f"{e:g}" for e in es])
    ax.minorticks_off()
    ax.set_xlabel("ε, width of the no-penalty tube (MW, log scale)")
    ax.set_ylabel("5-fold CV RMSE (MW)", color="#C44E52")
    ax2 = ax.twinx()
    ax2.plot(es, [r[2] / len(y_tr) * 100 for r in eps_rows], "s--", color="#4C72B0", linewidth=2)
    ax2.set_ylabel("Support vectors (% of training rows)", color="#4C72B0")
    ax.set_title(f"SVR ε sweep (C = {sC}, γ = {sg})")

    fig.suptitle("Kernel methods (CV on training set; test set untouched)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "15_kernel_methods.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
