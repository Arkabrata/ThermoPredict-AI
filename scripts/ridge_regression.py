"""Step 2.7 — Ridge regression (L2 regularisation) from scratch, plus a bootstrap.

    theta_ridge = (X^T X + n*lambda*D)^(-1) X^T y,   D = diag(0, 1, ..., 1)

Experiments (fitted on TRAIN, compared on VALIDATION; test untouched):
  E07  four-input linear model: bootstrap stability of the weights (P6),
       VIF, and the Ridge coefficient path
  E08  Ridge on polynomial models (d = 1, 2, 3, 5, 6): lambda sweep

Theory: docs/mathematical_foundations.md, section 4.

Run from anywhere:
    python scripts/ridge_regression.py
"""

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
SEED = 42
N_BOOT = 1000
LAMBDAS = np.logspace(-7, 1, 33)


# --------------------------------------------------------------- ridge

def fit_ridge(X, y, lam):
    """Solve (X^T X + n*lam*D) theta = X^T y. The bias is not penalised."""
    Xb = add_bias_column(X)
    n, k = Xb.shape
    D = np.eye(k)
    D[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + n * lam * D, Xb.T @ y)


def predict(X, theta):
    return add_bias_column(X) @ theta


def vif(Z):
    """VIF_j = 1 / (1 - R^2_j), regressing column j on all the others."""
    out = []
    for j in range(Z.shape[1]):
        others = np.delete(Z, j, axis=1)
        theta = np.linalg.lstsq(add_bias_column(others), Z[:, j], rcond=None)[0]
        resid = Z[:, j] - add_bias_column(others) @ theta
        r2_j = 1 - resid.var() / Z[:, j].var()
        out.append(1 / (1 - r2_j))
    return np.array(out)


def bootstrap_weights(Z, y, lam, n_boot=N_BOOT, seed=SEED):
    """Refit on n_boot resamples (rows drawn with replacement)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((n_boot, Z.shape[1]))
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        out[i] = fit_ridge(Z[idx], y[idx], lam)[1:]
    return out


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    mu, sigma = fit_standardiser(X_tr)
    Z_tr, Z_va = standardise(X_tr, mu, sigma), standardise(X_va, mu, sigma)

    print("Step 2.7 — Ridge regression")
    print("=" * 72)

    # ============================================ E07: four-input linear
    print("E07 — four-input linear model (standardised inputs)")
    print()
    v = vif(Z_tr)
    print("Variance inflation factors (training set):")
    for f, val_ in zip(FEATURES, v):
        print(f"  {f:>2}: VIF = {val_:5.2f}   sqrt(VIF) = {np.sqrt(val_):4.2f}")
    print()

    boot_ols = bootstrap_weights(Z_tr, y_tr, lam=0.0)
    theta_ols = fit_ridge(Z_tr, y_tr, 0.0)
    print(f"Bootstrap of least-squares weights ({N_BOOT} resamples, seed {SEED}), MW per 1 std:")
    print(f"  {'':>3}{'estimate':>10}{'boot std':>10}{'95% interval':>22}{'std/sqrt(VIF)':>15}")
    for j, f in enumerate(FEATURES):
        lo, hi = np.percentile(boot_ols[:, j], [2.5, 97.5])
        sd = boot_ols[:, j].std()
        print(f"  {f:>3}{theta_ols[j + 1]:>10.3f}{sd:>10.4f}"
              f"{'[' + f'{lo:.3f}, {hi:.3f}' + ']':>22}{sd / np.sqrt(v[j]):>15.4f}")
    print(f"  bootstrap correlation of w_AT with w_V: "
          f"{np.corrcoef(boot_ols[:, 0], boot_ols[:, 1])[0, 1]:+.3f}")
    print()

    print("Ridge on the four-input model:")
    print(f"  {'lambda':>10}{'val RMSE':>10}" + "".join(f"{'b_' + f:>9}" for f in FEATURES))
    path = []
    for lam in LAMBDAS:
        th = fit_ridge(Z_tr, y_tr, lam)
        path.append(th[1:])
    path = np.array(path)
    for lam in [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        th = fit_ridge(Z_tr, y_tr, lam)
        print(f"  {lam:>10.0e}{rmse(y_va, predict(Z_va, th)):>10.4f}"
              + "".join(f"{t:>9.3f}" for t in th[1:]))
    print()

    lam_demo = 1e-1
    boot_ridge = bootstrap_weights(Z_tr, y_tr, lam=lam_demo)
    print(f"Bootstrap std, least squares vs Ridge (lambda = {lam_demo:g}):")
    for j, f in enumerate(FEATURES):
        print(f"  {f:>3}: {boot_ols[:, j].std():.4f} -> {boot_ridge[:, j].std():.4f}   "
              f"(mean weight {boot_ols[:, j].mean():+.3f} -> {boot_ridge[:, j].mean():+.3f})")
    print()

    # ===================================== E08: Ridge on polynomial models
    print("E08 — Ridge on polynomial models (expanded features re-standardised)")
    print(f"  {'d':>2}{'params':>8}{'OLS val RMSE':>14}{'best lambda':>13}"
          f"{'Ridge val RMSE':>16}{'train RMSE':>12}")
    curves = {}
    for d in [1, 2, 3, 5, 6]:
        P_tr, _ = polynomial_features(Z_tr, FEATURES, d)
        P_va, _ = polynomial_features(Z_va, FEATURES, d)
        pm, ps = fit_standardiser(P_tr)
        P_tr, P_va = standardise(P_tr, pm, ps), standardise(P_va, pm, ps)
        ols = np.linalg.lstsq(add_bias_column(P_tr), y_tr, rcond=None)[0]
        ols_val = rmse(y_va, predict(P_va, ols))
        vals = [rmse(y_va, predict(P_va, fit_ridge(P_tr, y_tr, lam))) for lam in LAMBDAS]
        curves[d] = (vals, ols_val)
        k = int(np.argmin(vals))
        best = fit_ridge(P_tr, y_tr, LAMBDAS[k])
        print(f"  {d:>2}{P_tr.shape[1] + 1:>8}{ols_val:>14.3f}{LAMBDAS[k]:>13.1e}"
              f"{vals[k]:>16.3f}{rmse(y_tr, predict(P_tr, best)):>12.3f}")
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    colours = ["#C44E52", "#4C72B0", "#55A868", "#8172B3"]

    ax = axes[0]
    ax.boxplot([boot_ols[:, j] - boot_ols[:, j].mean() for j in range(4)],
               tick_labels=[f"{f}\nVIF {v[j]:.1f}" for j, f in enumerate(FEATURES)],
               showfliers=False)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Weight − its bootstrap mean (MW per 1 std)")
    ax.set_title(f"Spread of least-squares weights over {N_BOOT} bootstrap fits")

    ax = axes[1]
    for j, f in enumerate(FEATURES):
        ax.plot(LAMBDAS, path[:, j], color=colours[j], linewidth=2, label=f)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("λ (log scale)")
    ax.set_ylabel("Weight (MW per 1 std)")
    ax.set_title("Ridge coefficient path, four-input model")
    ax.legend()

    ax = axes[2]
    for (d, (vals, ols_val)), c in zip(curves.items(), ["#999999"] + colours):
        ax.plot(LAMBDAS, vals, color=c, linewidth=2, label=f"degree {d}")
    ax.set_xscale("log")
    ax.set_ylim(4.1, 5.2)
    ax.set_xlabel("λ (log scale)")
    ax.set_ylabel("Validation RMSE (MW)")
    ax.set_title("Ridge on polynomial models")
    ax.legend()

    fig.suptitle("Ridge regression (fitted on train, scored on validation)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "08_ridge_regression.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
