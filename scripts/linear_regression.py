"""Step 2.3 — Linear regression from scratch with the normal equation.

    theta* = (X^T X)^(-1) X^T y        (derived in docs/mathematical_foundations.md)

Fitted on the TRAINING set only; scored on train and validation.
The test set is not touched.

Run from anywhere:
    python scripts/linear_regression.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from split_data import mae, r2, rmse  # same metric code as the baseline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
TARGET = "PE"


# ------------------------------------------------------------ the model

def add_bias_column(X):
    """Prepend a column of 1s so the bias b becomes theta[0]."""
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def fit_normal_equation(X, y):
    """Solve (X^T X) theta = X^T y for theta.

    np.linalg.solve solves the linear system directly. It is faster and
    more accurate than computing the inverse with np.linalg.inv and then
    multiplying.
    """
    Xb = add_bias_column(X)
    XtX = Xb.T @ Xb   # (p+1, p+1)
    Xty = Xb.T @ y    # (p+1,)
    return np.linalg.solve(XtX, Xty)


def predict(X, theta):
    return add_bias_column(X) @ theta


# ---------------------------------------------------------- experiment

def run(name, features, train, val):
    X_train, y_train = train[features].to_numpy(), train[TARGET].to_numpy()
    X_val, y_val = val[features].to_numpy(), val[TARGET].to_numpy()

    theta = fit_normal_equation(X_train, y_train)

    print("=" * 64)
    print(f"{name}: PE ~ {' + '.join(features)}")
    print("=" * 64)
    print(f"Shapes: X_train {X_train.shape} -> with bias {add_bias_column(X_train).shape}, "
          f"theta {theta.shape}")
    print()

    print("Learned parameters (from training set):")
    print(f"  {'b (bias)':<10} {theta[0]:>12.4f}")
    for f, w in zip(features, theta[1:]):
        print(f"  {'w_' + f:<10} {w:>12.4f}   MW per unit of {f}")
    print()

    # Check 1: an independent solver must give the same answer.
    theta_lstsq, *_ = np.linalg.lstsq(add_bias_column(X_train), y_train, rcond=None)
    print(f"Check vs np.linalg.lstsq: max |difference| = {np.max(np.abs(theta - theta_lstsq)):.2e}")

    # Check 2: residuals are orthogonal to every column of X (training set).
    resid = y_train - predict(X_train, theta)
    ortho = add_bias_column(X_train).T @ resid
    print(f"Check X^T r = 0: residual mean = {resid.mean():.2e}, "
          f"max |X^T r| = {np.max(np.abs(ortho)):.2e}")
    print()

    print(f"{'set':<6}{'RMSE':>9}{'MAE':>9}{'R2':>9}")
    results = {}
    for set_name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
        y_hat = predict(X, theta)
        results[set_name] = (rmse(y, y_hat), mae(y, y_hat), r2(y, y_hat))
        print(f"{set_name:<6}{results[set_name][0]:>9.3f}{results[set_name][1]:>9.3f}"
              f"{results[set_name][2]:>9.4f}")
    print()
    return theta, results


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")

    run("E02 — AT only", ["AT"], train, val)
    run("E03 — All four inputs", ["AT", "V", "AP", "RH"], train, val)


if __name__ == "__main__":
    main()
