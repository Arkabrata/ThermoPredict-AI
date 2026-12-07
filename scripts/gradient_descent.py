"""Step 2.5 — Linear regression by batch gradient descent, written from scratch.

    theta <- theta - alpha * grad J,    grad J = -(2/n) X^T (y - X theta)

Compares:
  - gradient descent on STANDARDISED inputs, at several learning rates
  - gradient descent on RAW inputs (to show why standardising matters)
  - the exact normal-equation answer from Step 2.3 (E03)

Fitted on the training set only. The test set is not touched.
Theory: docs/mathematical_foundations.md, section 2.

Run from anywhere:
    python scripts/gradient_descent.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from linear_regression import add_bias_column, fit_normal_equation, predict
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"


# ------------------------------------------------------- standardisation

def fit_standardiser(X_train):
    """Learn mean and std of each column from the TRAINING set only."""
    return X_train.mean(axis=0), X_train.std(axis=0)


def standardise(X, mu, sigma):
    return (X - mu) / sigma


def to_original_units(beta, mu, sigma):
    """Convert weights learned on standardised inputs back to raw units.

    w_j = beta_j / sigma_j,   b = beta_0 - sum_j beta_j * mu_j / sigma_j
    """
    w = beta[1:] / sigma
    b = beta[0] - np.sum(beta[1:] * mu / sigma)
    return np.concatenate([[b], w])


# ------------------------------------------------------ gradient descent

def mse(Xb, y, theta):
    r = y - Xb @ theta
    return float(np.mean(r ** 2))


def gradient(Xb, y, theta):
    n = len(y)
    return -(2 / n) * Xb.T @ (y - Xb @ theta)


def gradient_descent(X, y, alpha, max_iter=10_000, tol=1e-8):
    """Batch gradient descent from theta = 0.

    Returns theta, the MSE at every iteration, and the iteration it stopped at.
    Stops early if the gradient norm drops below tol, or if the loss blows up.
    """
    Xb = add_bias_column(X)
    theta = np.zeros(Xb.shape[1])
    history = [mse(Xb, y, theta)]
    for k in range(1, max_iter + 1):
        g = gradient(Xb, y, theta)
        theta = theta - alpha * g
        history.append(mse(Xb, y, theta))
        if not np.isfinite(history[-1]) or history[-1] > 1e12:
            return theta, np.array(history), k          # diverged
        if np.linalg.norm(g) < tol:
            return theta, np.array(history), k          # converged
    return theta, np.array(history), max_iter


def curvature(X):
    """Eigenvalues of the Hessian H = (2/n) X^T X (with bias column)."""
    Xb = add_bias_column(X)
    eig = np.linalg.eigvalsh((2 / len(Xb)) * Xb.T @ Xb)
    return eig.min(), eig.max()


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_train, y_train = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_val, y_val = val[FEATURES].to_numpy(), val[TARGET].to_numpy()

    theta_exact = fit_normal_equation(X_train, y_train)
    mse_min = mse(add_bias_column(X_train), y_train, theta_exact)

    mu, sigma = fit_standardiser(X_train)
    Z_train = standardise(X_train, mu, sigma)
    Z_val = standardise(X_val, mu, sigma)

    # --------------------------------------------- 1. shape of the bowl
    print("Step 2.5 — Gradient descent")
    print("=" * 66)
    print("Standardiser (learned from training set):")
    for f, m, s in zip(FEATURES, mu, sigma):
        print(f"  {f:>2}: mean {m:9.3f}   std {s:7.3f}")
    print()
    print("Curvature of the loss bowl  (H = (2/n) X^T X)")
    print(f"  {'inputs':<14}{'lambda_min':>14}{'lambda_max':>14}{'kappa':>14}{'alpha_max':>12}")
    bowls = {}
    for name, X in [("raw", X_train), ("standardised", Z_train)]:
        lo, hi = curvature(X)
        bowls[name] = (lo, hi)
        print(f"  {name:<14}{lo:>14.3e}{hi:>14.3e}{hi / lo:>14.3e}{2 / hi:>12.3e}")
    print("  (alpha_max = 2 / lambda_max: any larger step diverges)")
    print()

    # ------------------------------ 2. standardised GD at several alphas
    lo_s, hi_s = bowls["standardised"]
    alphas = [0.01, 0.1, round(1 / hi_s, 3), round(2.05 / hi_s, 3)]
    runs = {}
    print("Gradient descent on standardised inputs (start: theta = 0)")
    print(f"  {'alpha':>8}{'iterations':>12}{'final MSE':>14}{'status':>12}")
    for a in alphas:
        theta, hist, k = gradient_descent(Z_train, y_train, a)
        status = "diverged" if hist[-1] > 1e6 else ("converged" if k < 10_000 else "max iter")
        runs[a] = (theta, hist, k, status)
        final = f"{hist[-1]:.6f}" if hist[-1] < 1e6 else f"{hist[-1]:.2e}"
        print(f"  {a:>8}{k:>12}{final:>14}{status:>12}")
    print(f"  exact minimum MSE (normal equation): {mse_min:.6f}")
    print()

    # Use the best-behaved converged run.
    best_alpha = round(1 / hi_s, 3)
    beta, hist_best, k_best, _ = runs[best_alpha]
    theta_gd = to_original_units(beta, mu, sigma)

    print(f"Learned on standardised inputs (alpha = {best_alpha}, {k_best} iterations):")
    print(f"  {'':<4}{'beta (per 1 std)':>18}{'-> w (raw units)':>18}{'normal eq.':>14}{'|diff|':>11}")
    names = ["b"] + FEATURES
    for i, nme in enumerate(names):
        print(f"  {nme:<4}{beta[i]:>18.4f}{theta_gd[i]:>18.4f}{theta_exact[i]:>14.4f}"
              f"{abs(theta_gd[i] - theta_exact[i]):>11.2e}")
    print()

    y_hat_val = predict(Z_val, beta)
    print(f"Validation: RMSE {rmse(y_val, y_hat_val):.3f}  MAE {mae(y_val, y_hat_val):.3f}  "
          f"R2 {r2(y_val, y_hat_val):.4f}   (E03: RMSE 4.739)")
    print()

    # ------------------------------------------- 3. raw (unscaled) GD
    lo_r, hi_r = bowls["raw"]
    alpha_raw = 1 / hi_r
    theta_raw, hist_raw, k_raw = gradient_descent(X_train, y_train, alpha_raw, max_iter=10_000)
    print(f"Gradient descent on RAW inputs (alpha = 1/lambda_max = {alpha_raw:.2e}, {k_raw} iterations):")
    print(f"  final MSE {hist_raw[-1]:.3f}  (minimum {mse_min:.3f})   "
          f"val RMSE {rmse(y_val, predict(X_val, theta_raw)):.3f}")
    print(f"  theta: {np.round(theta_raw, 4)}")
    print(f"  exact: {np.round(theta_exact, 4)}")
    steps_needed = np.log(1e-6) / np.log(1 - alpha_raw * lo_r)
    print(f"  rough steps to shrink the slowest error direction by 1e6: {steps_needed:.1e}")
    print()

    # -------------------------------------------------------- 4. figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ax = axes[0]
    colours = ["#8172B3", "#4C72B0", "#55A868", "#C44E52"]
    for (a, (_, hist, k, status)), c in zip(runs.items(), colours):
        gap = np.maximum(hist - mse_min, 1e-12)
        ax.plot(np.arange(len(gap)), gap, color=c, linewidth=2,
                label=f"α = {a}  ({status}, {k} it.)")
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(left=0)
    ax.set_ylim(1e-12, 1e8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE − minimum MSE  (log scale)")
    ax.set_title("Standardised inputs: effect of learning rate")
    ax.legend(fontsize=9)

    ax = axes[1]
    s_hist = runs[best_alpha][1]
    ax.plot(np.maximum(s_hist - mse_min, 1e-12), color="#55A868", linewidth=2,
            label=f"standardised, α = {best_alpha}")
    ax.plot(np.maximum(hist_raw - mse_min, 1e-12), color="#C44E52", linewidth=2,
            label=f"raw inputs, α = {alpha_raw:.1e}")
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(left=0)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE − minimum MSE  (log scale)")
    ax.set_title("Same algorithm, raw vs standardised inputs")
    ax.legend(fontsize=9)

    fig.suptitle("Batch gradient descent on the four-input linear model (training set)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "06_gradient_descent_loss.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
