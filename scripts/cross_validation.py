"""Step 3.1 — k-fold cross-validation, written from scratch, checked against scikit-learn.

Question (prediction Q7): are polynomial degrees 3-6 really different, or
were the small Phase 2 differences just noise from one validation split?

Uses the TRAINING set only (6,698 rows), 5 folds, seed 42.
Validation and test sets are not touched.
Theory: docs/mathematical_foundations.md, section 6.

Run from anywhere:
    python scripts/cross_validation.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from gradient_descent import fit_standardiser, standardise
from linear_regression import add_bias_column
from polynomial_regression import polynomial_features
from split_data import rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
K = 5
SEED = 42


# ------------------------------------------------------- k-fold, by hand

def kfold_indices(n, k=K, seed=SEED):
    """Shuffle 0..n-1 and cut into k nearly equal folds."""
    order = np.random.default_rng(seed).permutation(n)
    return np.array_split(order, k)


def fit_poly(X, y, degree):
    """Standardise (on THIS data only), expand, least squares."""
    mu, sigma = fit_standardiser(X)
    P, _ = polynomial_features(standardise(X, mu, sigma), FEATURES, degree)
    theta = np.linalg.lstsq(add_bias_column(P), y, rcond=None)[0]
    return mu, sigma, theta


def predict_poly(model, X, degree):
    mu, sigma, theta = model
    P, _ = polynomial_features(standardise(X, mu, sigma), FEATURES, degree)
    return add_bias_column(P) @ theta


def cross_val_rmse(X, y, degree, folds):
    """Return the RMSE on each held-out fold."""
    scores = []
    for i, test_idx in enumerate(folds):
        fit_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        model = fit_poly(X[fit_idx], y[fit_idx], degree)
        scores.append(rmse(y[test_idx], predict_poly(model, X[test_idx], degree)))
    return np.array(scores)


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    folds = kfold_indices(len(y))

    print(f"Step 3.1 — {K}-fold cross-validation on the training set (n = {len(y)}, seed {SEED})")
    print("=" * 76)
    print("Fold sizes:", [len(f) for f in folds])
    print()

    # ------------------------------------------------- 1. degree sweep
    degrees = range(1, 7)
    cv = {d: cross_val_rmse(X, y, d, folds) for d in degrees}

    print("RMSE on each held-out fold (MW):")
    print(f"  {'d':>2}" + "".join(f"{'fold ' + str(i + 1):>9}" for i in range(K))
          + f"{'mean':>9}{'SD':>8}{'SE':>8}")
    for d in degrees:
        s = cv[d]
        print(f"  {d:>2}" + "".join(f"{v:>9.3f}" for v in s)
              + f"{s.mean():>9.3f}{s.std(ddof=1):>8.3f}{s.std(ddof=1) / np.sqrt(K):>8.3f}")
    print()

    # ------------------------------------- 2. paired comparison vs d = 3
    print("Paired comparison against degree 3 (delta = RMSE_d - RMSE_3, same folds):")
    print(f"  {'d':>2}{'mean delta':>12}{'SE delta':>10}{'|mean|/SE':>11}{'folds better':>14}")
    for d in degrees:
        if d == 3:
            continue
        delta = cv[d] - cv[3]
        se = delta.std(ddof=1) / np.sqrt(K)
        better = int(np.sum(delta < 0))
        print(f"  {d:>2}{delta.mean():>+12.4f}{se:>10.4f}{abs(delta.mean()) / se:>11.1f}"
              f"{str(better) + ' of ' + str(K):>14}")
    print()

    # ------------------------------------------- 3. one-standard-error rule
    best_d = min(degrees, key=lambda d: cv[d].mean())
    best_mean = cv[best_d].mean()
    best_se = cv[best_d].std(ddof=1) / np.sqrt(K)
    simplest = min(d for d in degrees if cv[d].mean() <= best_mean + best_se)
    print(f"Lowest mean CV RMSE: degree {best_d} ({best_mean:.3f} ± {best_se:.3f} SE)")
    print(f"One-standard-error rule: simplest degree with mean <= {best_mean + best_se:.3f} "
          f"is degree {simplest} ({cv[simplest].mean():.3f})")
    print()

    # --------------------------------------- 4. check against scikit-learn
    print("Check against scikit-learn (same folds, same pipeline):")
    sk_folds = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i])
                for i in range(K)]
    for d in degrees:
        pipe = make_pipeline(StandardScaler(),
                             PolynomialFeatures(degree=d, include_bias=False),
                             LinearRegression())
        sk = -cross_val_score(pipe, X, y, cv=sk_folds, scoring="neg_root_mean_squared_error")
        print(f"  d = {d}: ours {cv[d].mean():.6f}   scikit-learn {sk.mean():.6f}   "
              f"max |fold diff| {np.max(np.abs(sk - cv[d])):.1e}")
    kf = KFold(n_splits=K, shuffle=True, random_state=SEED)
    print(f"  (scikit-learn's own KFold uses a different shuffle; fold sizes "
          f"{[len(t) for _, t in kf.split(X)]})")
    print()

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ax = axes[0]
    for i in range(K):
        ax.plot(list(degrees), [cv[d][i] for d in degrees], color="#BBBBBB", linewidth=1,
                marker="o", markersize=3, label="individual folds" if i == 0 else None)
    means = [cv[d].mean() for d in degrees]
    ses = [cv[d].std(ddof=1) / np.sqrt(K) for d in degrees]
    ax.errorbar(list(degrees), means, yerr=ses, color="#C44E52", linewidth=2.5, capsize=5,
                marker="o", label="mean ± 1 SE")
    ax.axhline(best_mean + best_se, color="grey", linestyle=":", label="best + 1 SE")
    ax.set_xlabel("Polynomial degree")
    ax.set_ylabel("Held-out RMSE (MW)")
    ax.set_title(f"{K}-fold cross-validation: each grey line is one fold")
    ax.legend()

    ax = axes[1]
    others = [d for d in degrees if d != 3]
    for d in others:
        delta = cv[d] - cv[3]
        ax.scatter([d] * K, delta, color="#4C72B0", alpha=0.6, s=25)
        se = delta.std(ddof=1) / np.sqrt(K)
        ax.errorbar(d, delta.mean(), yerr=2 * se, color="#C44E52", capsize=6, marker="D",
                    markersize=7, linewidth=2)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(others)
    ax.set_xlabel("Polynomial degree d")
    ax.set_ylabel("RMSE(d) − RMSE(3) on the same fold (MW)")
    ax.set_title("Paired differences vs degree 3 (dots = folds, red = mean ± 2 SE)")

    fig.suptitle("Choosing the polynomial degree with cross-validation (training set only)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "10_cv_polynomial_degree.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
