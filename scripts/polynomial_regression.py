"""Step 2.6 — Polynomial regression, built from scratch.

Polynomial features are extra columns (squares, products) added to X.
The model stays linear in theta, so least squares still gives the exact fit.

Experiments (all fitted on TRAIN, scored on VALIDATION; test untouched):
  E05  four inputs + AT^2          targeted fix for the U-shaped residuals
  E06  full polynomial, degrees 1..6   choose the degree on validation

Theory: docs/mathematical_foundations.md, section 3.

Run from anywhere:
    python scripts/polynomial_regression.py
"""

from itertools import combinations_with_replacement
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradient_descent import fit_standardiser, standardise
from linear_regression import add_bias_column
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
AT_BANDS = [0, 8, 12, 16, 20, 24, 28, 32, 40]


# ------------------------------------------------- polynomial features

def polynomial_features(Z, names, degree):
    """All products of the input columns with total power 1..degree.

    For degree 2 and inputs (a, b): a, b, a^2, a*b, b^2.
    combinations_with_replacement picks which columns to multiply, e.g.
    (0, 0) -> a*a, (0, 1) -> a*b.
    """
    columns, labels = [], []
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(Z.shape[1]), d):
            columns.append(np.prod(Z[:, combo], axis=1))
            labels.append("·".join(names[i] for i in combo))
    return np.column_stack(columns), labels


def fit_lstsq(X, y):
    """Least squares via SVD (np.linalg.lstsq). See maths doc §3.5."""
    theta, *_ = np.linalg.lstsq(add_bias_column(X), y, rcond=None)
    return theta


def predict(X, theta):
    return add_bias_column(X) @ theta


def scores(y, y_hat):
    return rmse(y, y_hat), mae(y, y_hat), r2(y, y_hat)


def band_residuals(at, resid):
    bands = pd.cut(at, bins=AT_BANDS)
    return pd.Series(resid).groupby(bands, observed=True).mean()


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()

    mu, sigma = fit_standardiser(X_tr)
    Z_tr, Z_va = standardise(X_tr, mu, sigma), standardise(X_va, mu, sigma)

    # ------------------------------------------------------------ E03 again
    theta_lin = fit_lstsq(Z_tr, y_tr)
    resid_lin = y_va - predict(Z_va, theta_lin)

    # ---------------------------------------------- E05: add AT^2 only
    at_idx = FEATURES.index("AT")
    add_sq = lambda Z: np.column_stack([Z, Z[:, at_idx] ** 2])
    theta_sq = fit_lstsq(add_sq(Z_tr), y_tr)
    resid_sq = y_va - predict(add_sq(Z_va), theta_sq)

    print("Step 2.6 — Polynomial regression")
    print("=" * 70)
    print("Correlation of z_AT with z_AT^2 (train): "
          f"{np.corrcoef(Z_tr[:, at_idx], Z_tr[:, at_idx] ** 2)[0, 1]:+.3f}   "
          f"raw AT with AT^2: {np.corrcoef(X_tr[:, at_idx], X_tr[:, at_idx] ** 2)[0, 1]:+.3f}")
    print()
    print("E05 — four inputs + AT^2 (standardised inputs)")
    names_sq = ["z_AT", "z_V", "z_AP", "z_RH", "z_AT^2"]
    print("  b      " f"{theta_sq[0]:>10.4f}")
    for nme, t in zip(names_sq, theta_sq[1:]):
        print(f"  {nme:<7}{t:>10.4f}")
    print()
    print(f"  {'model':<26}{'set':<6}{'RMSE':>8}{'MAE':>8}{'R2':>9}")
    for label, th, f in [("E03 linear", theta_lin, lambda Z: Z), ("E05 linear + AT^2", theta_sq, add_sq)]:
        for set_name, Z, y in [("train", Z_tr, y_tr), ("val", Z_va, y_va)]:
            r_, m_, q_ = scores(y, predict(f(Z), th))
            print(f"  {label:<26}{set_name:<6}{r_:>8.3f}{m_:>8.3f}{q_:>9.4f}")
    print()

    print("  Mean validation residual by AT band (the U shape from Step 2.4):")
    b_lin, b_sq = band_residuals(val["AT"], resid_lin), band_residuals(val["AT"], resid_sq)
    print(f"    {'AT band':<12}{'E03 linear':>12}{'E05 +AT^2':>12}")
    for band in b_lin.index:
        print(f"    {str(band):<12}{b_lin[band]:>+12.2f}{b_sq[band]:>+12.2f}")
    print()

    # ------------------------------------- E06: full polynomial sweep
    print("E06 — full polynomial of degree d (all powers and interactions)")
    print(f"  {'d':>2}{'features':>10}{'params':>8}{'cond(X)':>12}"
          f"{'train RMSE':>12}{'val RMSE':>10}{'val MAE':>9}{'val R2':>9}")
    sweep = []
    for d in range(1, 7):
        P_tr, labels = polynomial_features(Z_tr, FEATURES, d)
        P_va, _ = polynomial_features(Z_va, FEATURES, d)
        assert P_tr.shape[1] == comb(len(FEATURES) + d, d) - 1
        theta = fit_lstsq(P_tr, y_tr)
        tr = scores(y_tr, predict(P_tr, theta))
        va = scores(y_va, predict(P_va, theta))
        cond = np.linalg.cond(add_bias_column(P_tr))
        sweep.append({"degree": d, "features": P_tr.shape[1], "train_rmse": tr[0],
                      "val_rmse": va[0], "val_mae": va[1], "val_r2": va[2],
                      "theta": theta, "labels": labels})
        print(f"  {d:>2}{P_tr.shape[1]:>10}{len(theta):>8}{cond:>12.2e}"
              f"{tr[0]:>12.3f}{va[0]:>10.3f}{va[1]:>9.3f}{va[2]:>9.4f}")
    best = min(sweep, key=lambda s: s["val_rmse"])
    print(f"  Lowest validation RMSE: degree {best['degree']} ({best['val_rmse']:.3f} MW)")
    print()

    deg2 = sweep[1]
    print("Degree-2 coefficients (standardised inputs, MW), largest first:")
    coef = pd.Series(deg2["theta"][1:], index=deg2["labels"])
    for nme, v in coef.reindex(coef.abs().sort_values(ascending=False).index).items():
        print(f"  {nme:<8}{v:>+9.3f}")
    print()

    # ------------------------------------------------------------ figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ax = axes[0]
    mids = [(b.left + b.right) / 2 for b in b_lin.index]
    ax.axhline(0, color="black", linewidth=1)
    ax.plot(mids, b_lin.values, "o-", color="#C44E52", linewidth=2, label="E03 linear")
    ax.plot(mids, b_sq.values, "o-", color="#55A868", linewidth=2, label="E05 linear + AT²")
    ax.set_xlabel("Ambient temperature AT (°C), band midpoint")
    ax.set_ylabel("Mean validation residual (MW)")
    ax.set_title("Adding AT² flattens the U-shaped residuals")
    ax.legend()

    ax = axes[1]
    deg = [s["degree"] for s in sweep]
    ax.plot(deg, [s["train_rmse"] for s in sweep], "o-", color="#4C72B0", linewidth=2, label="train")
    ax.plot(deg, [s["val_rmse"] for s in sweep], "o-", color="#C44E52", linewidth=2, label="validation")
    ax.axvline(best["degree"], color="grey", linestyle="--", label=f"best on validation (d = {best['degree']})")
    for s in sweep:
        ax.annotate(f"{s['features']} feat.", (s["degree"], s["val_rmse"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Polynomial degree d")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title("Training vs validation error as the model gets more flexible")
    ax.legend()

    fig.suptitle("Polynomial regression (fitted on train, scored on validation)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "07_polynomial_regression.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
