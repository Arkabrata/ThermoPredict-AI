"""Step 2.8 — Lasso regression (L1) by coordinate descent, written from scratch.

    J = (1/2n) ||y - X theta||^2 + lambda * sum |w_j|
    w_j <- S(rho_j, lambda) = sign(rho_j) * max(|rho_j| - lambda, 0)

Experiments (fitted on TRAIN, compared on VALIDATION; test untouched):
  E09  four-input linear model: Lasso path, order features enter
  E10  degree-5 polynomial (125 features): which terms does the data need?

Theory: docs/mathematical_foundations.md, section 5.

Run from anywhere:
    python scripts/lasso_regression.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradient_descent import fit_standardiser, standardise
from linear_regression import add_bias_column
from polynomial_regression import polynomial_features
from split_data import rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"


# --------------------------------------------------------------- lasso

def soft_threshold(a, lam):
    return np.sign(a) * max(abs(a) - lam, 0.0)


def lasso_cd(Z, y, lam, w0=None, tol=1e-7, max_sweeps=5000):
    """Coordinate descent for standardised Z (each column: mean 0, mean square 1).

    Returns (bias, weights, sweeps used). The bias is the mean of y.
    """
    n, p = Z.shape
    b = y.mean()
    w = np.zeros(p) if w0 is None else w0.copy()
    r = (y - b) - Z @ w
    for sweep in range(1, max_sweeps + 1):
        max_change = 0.0
        for j in range(p):
            zj = Z[:, j]
            rho = zj @ r / n + w[j]
            new = soft_threshold(rho, lam)
            if new != w[j]:
                r -= zj * (new - w[j])
                max_change = max(max_change, abs(new - w[j]))
                w[j] = new
        if max_change < tol:
            break
    return b, w, sweep


def kkt_violation(Z, y, b, w, lam):
    """Largest violation of the Lasso optimality conditions (maths doc §5.5)."""
    n = len(y)
    g = Z.T @ (y - b - Z @ w) / n
    active = w != 0
    v_active = np.abs(g[active] - lam * np.sign(w[active])) if active.any() else np.array([0.0])
    v_zero = np.maximum(np.abs(g[~active]) - lam, 0) if (~active).any() else np.array([0.0])
    return max(v_active.max(), v_zero.max())


def lasso_path(Z, y, n_lambdas=40, ratio=1e-4):
    """Solve from lambda_max down to ratio*lambda_max with warm starts."""
    n = len(y)
    lam_max = np.max(np.abs(Z.T @ (y - y.mean()) / n))
    lambdas = lam_max * np.logspace(0, np.log10(ratio), n_lambdas)
    w = np.zeros(Z.shape[1])
    results = []
    for lam in lambdas:
        b, w, sweeps = lasso_cd(Z, y, lam, w0=w)
        results.append((lam, b, w.copy(), sweeps))
    return lam_max, results


def predict(Z, b, w):
    return b + Z @ w


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    mu, sigma = fit_standardiser(X_tr)
    Z_tr, Z_va = standardise(X_tr, mu, sigma), standardise(X_va, mu, sigma)

    print("Step 2.8 — Lasso regression (coordinate descent)")
    print("=" * 72)

    # ============================================ E09: four-input linear
    lam_max, path4 = lasso_path(Z_tr, y_tr)
    print(f"E09 — four-input linear model.  lambda_max = {lam_max:.4f}")
    print(f"  (the covariance of z_AT with PE on train is {Z_tr[:, 0] @ (y_tr - y_tr.mean()) / len(y_tr):+.4f})")
    print()

    entered = {}
    for lam, b, w, _ in path4:
        for j, f in enumerate(FEATURES):
            if w[j] != 0 and f not in entered:
                entered[f] = lam
    print("Order features enter the model as lambda decreases:")
    for f, lam in sorted(entered.items(), key=lambda kv: -kv[1]):
        print(f"  {f:>2} enters at lambda = {lam:.4f}")
    print()

    print(f"  {'lambda':>10}{'nonzero':>9}{'val RMSE':>10}" + "".join(f"{'w_' + f:>9}" for f in FEATURES)
          + f"{'KKT viol.':>11}{'sweeps':>8}")
    for i in [0, 5, 10, 15, 20, 25, 30, 39]:
        lam, b, w, sweeps = path4[i]
        print(f"  {lam:>10.4f}{np.count_nonzero(w):>9}{rmse(y_va, predict(Z_va, b, w)):>10.4f}"
              + "".join(f"{x:>9.3f}" for x in w)
              + f"{kkt_violation(Z_tr, y_tr, b, w, lam):>11.1e}{sweeps:>8}")
    ols = np.linalg.lstsq(add_bias_column(Z_tr), y_tr, rcond=None)[0]
    print(f"  least squares (lambda = 0) for comparison:              "
          + "".join(f"{x:>9.3f}" for x in ols[1:]))
    print()

    # ====================================== E10: degree-5 polynomial
    P_tr, labels = polynomial_features(Z_tr, FEATURES, 5)
    P_va, _ = polynomial_features(Z_va, FEATURES, 5)
    pm, ps = fit_standardiser(P_tr)
    P_tr, P_va = standardise(P_tr, pm, ps), standardise(P_va, pm, ps)

    t0 = time.time()
    lam_max5, path5 = lasso_path(P_tr, y_tr, n_lambdas=40, ratio=1e-4)
    elapsed = time.time() - t0

    rows = []
    for lam, b, w, sweeps in path5:
        rows.append({"lambda": lam, "nonzero": int(np.count_nonzero(w)),
                     "train_rmse": rmse(y_tr, predict(P_tr, b, w)),
                     "val_rmse": rmse(y_va, predict(P_va, b, w)),
                     "kkt": kkt_violation(P_tr, y_tr, b, w, lam), "sweeps": sweeps})
    table = pd.DataFrame(rows)

    print(f"E10 — degree-5 polynomial, {P_tr.shape[1]} features.  lambda_max = {lam_max5:.4f}  "
          f"(path solved in {elapsed:.1f} s)")
    print(f"  {'lambda':>10}{'nonzero':>9}{'train RMSE':>12}{'val RMSE':>10}{'KKT viol.':>11}{'sweeps':>8}")
    for i in range(0, 40, 3):
        r = table.iloc[i]
        print(f"  {r['lambda']:>10.5f}{int(r['nonzero']):>9}{r['train_rmse']:>12.3f}"
              f"{r['val_rmse']:>10.3f}{r['kkt']:>11.1e}{int(r['sweeps']):>8}")
    print(f"  max KKT violation over the whole path: {table['kkt'].max():.1e}")
    print()

    best_i = int(table["val_rmse"].idxmin())
    best = table.iloc[best_i]
    # Sparsest model whose validation RMSE is within 1 % of the best.
    ok = table[table["val_rmse"] <= best["val_rmse"] * 1.01]
    sparse_i = int(ok["nonzero"].idxmin())
    sparse = table.iloc[sparse_i]
    print(f"  Best validation RMSE:  {best['val_rmse']:.3f} MW with {int(best['nonzero'])} of 125 terms "
          f"(lambda = {best['lambda']:.5f})")
    print(f"  Sparsest within 1 %:   {sparse['val_rmse']:.3f} MW with {int(sparse['nonzero'])} terms "
          f"(lambda = {sparse['lambda']:.5f})")
    print()

    _, b_s, w_s, _ = path5[sparse_i]
    sel = pd.Series(w_s, index=labels)
    sel = sel[sel != 0]
    print(f"  Terms kept in the sparse model ({len(sel)}), weight in MW per 1 std of the term:")
    for nme, v in sel.reindex(sel.abs().sort_values(ascending=False).index).items():
        print(f"    {nme:<14}{v:>+9.3f}")
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    colours = ["#C44E52", "#4C72B0", "#55A868", "#8172B3"]

    ax = axes[0]
    lams = np.array([p[0] for p in path4])
    W = np.array([p[2] for p in path4])
    for j, f in enumerate(FEATURES):
        ax.plot(lams, W[:, j], color=colours[j], linewidth=2, label=f)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("λ (log scale, decreasing →)")
    ax.set_ylabel("Weight (MW per 1 std)")
    ax.set_title("Lasso path, four-input model: features enter one by one")
    ax.legend()

    ax = axes[1]
    ax.plot(table["lambda"], table["val_rmse"], color="#C44E52", linewidth=2, label="validation RMSE")
    ax.plot(table["lambda"], table["train_rmse"], color="#4C72B0", linewidth=2, label="train RMSE")
    ax.axvline(best["lambda"], color="#C44E52", linestyle="--", linewidth=1, label="best validation")
    ax.axvline(sparse["lambda"], color="grey", linestyle=":", linewidth=1.5, label="sparsest within 1 %")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(4.0, 6.0)
    ax.set_xlabel("λ (log scale, decreasing →)")
    ax.set_ylabel("RMSE (MW)")
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    ax2.plot(table["lambda"], table["nonzero"], color="#55A868", linewidth=2, linestyle="-.")
    ax2.set_ylabel("Number of non-zero terms (green)", color="#55A868")
    ax.set_title("Lasso on the degree-5 polynomial (125 candidate terms)")

    fig.suptitle("Lasso regression by coordinate descent (fitted on train, scored on validation)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "09_lasso_regression.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
