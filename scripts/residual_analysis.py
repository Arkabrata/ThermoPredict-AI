"""Step 2.4 — Residual analysis of the four-input linear model (E03).

A residual is  r = actual - predicted.
If the model has captured everything a model can, the residuals look like
pure noise: centred on 0 everywhere, with no pattern against any input.
Any pattern is information the model has missed.

Residuals are studied on the VALIDATION set (data the model never saw).
The test set is not touched.

Run from anywhere:
    python scripts/residual_analysis.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda import LABELS, binned_trend
from linear_regression import fit_normal_equation, predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")

    theta = fit_normal_equation(train[FEATURES].to_numpy(), train[TARGET].to_numpy())
    val = val.assign(pred=predict(val[FEATURES].to_numpy(), theta))
    val = val.assign(resid=val[TARGET] - val["pred"])
    r = val["resid"]

    # ------------------------------------------------------------ 1. summary
    print("Step 2.4 — Residuals of E03 on the validation set (n = %d)" % len(val))
    print("-" * 64)
    print(f"mean     {r.mean():+8.3f} MW   (ideal: about 0)")
    print(f"std      {r.std():8.3f} MW")
    print(f"skew     {r.skew():+8.3f}      (0 = symmetric)")
    print(f"kurtosis {r.kurt():+8.3f}      (0 = normal-shaped tails; > 0 = heavier tails)")
    for k in (5, 10, 15):
        print(f"|error| <= {k:>2} MW: {np.mean(np.abs(r) <= k):6.1%} of hours")
    print()

    # --------------------------------------------- 2. P7: curvature in AT
    print("Mean residual by temperature band (P7: does a straight line miss a curve?)")
    bands = pd.cut(val["AT"], bins=[0, 8, 12, 16, 20, 24, 28, 32, 40])
    by_band = val.groupby(bands, observed=True)["resid"].agg(["size", "mean", "std"])
    print(f"  {'AT band (°C)':<14}{'hours':>7}{'mean resid':>12}{'std':>8}")
    for band, row in by_band.iterrows():
        print(f"  {str(band):<14}{int(row['size']):>7}{row['mean']:>+12.2f}{row['std']:>8.2f}")
    print()

    # ------------------------------------- 3. Is the error size constant?
    print("Residual spread by predicted output (constant spread = homoscedastic)")
    pbands = pd.qcut(val["pred"], q=5)
    by_pred = val.groupby(pbands, observed=True)["resid"].agg(["size", "mean", "std"])
    print(f"  {'predicted PE (MW)':<20}{'hours':>7}{'mean resid':>12}{'std':>8}")
    for band, row in by_pred.iterrows():
        label = f"{band.left:.0f}–{band.right:.0f}"
        print(f"  {label:<20}{int(row['size']):>7}{row['mean']:>+12.2f}{row['std']:>8.2f}")
    print()

    # ----------------------------------------------- 4. the worst misses
    print("Five largest errors:")
    worst = val.reindex(r.abs().sort_values(ascending=False).index).head(5)
    print(worst[["row_id"] + FEATURES + [TARGET, "pred", "resid"]].round(2).to_string(index=False))
    print()

    # ------------------------------------------------------------ figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    axes = axes.flatten()

    panels = [("pred", "Predicted PE (MW)")] + [(f, LABELS[f]) for f in FEATURES]
    for ax, (col, label) in zip(axes, panels):
        ax.scatter(val[col], r, s=5, alpha=0.3, color="#4C72B0")
        ax.axhline(0, color="black", linewidth=1)
        trend = binned_trend(val[col], r, n_bins=15)
        ax.plot(trend["x_mid"], trend["y_mean"], color="#C44E52", linewidth=2.5,
                label="average residual per bin")
        ax.set_xlabel(label)
        ax.set_ylabel("Residual = actual − predicted (MW)")
        ax.set_title(f"Residual vs {col if col != 'pred' else 'predicted PE'}")
        ax.legend(loc="lower left", fontsize=9)

    ax = axes[-1]
    ax.hist(r, bins=40, color="#4C72B0", edgecolor="white", density=True, label="residuals")
    xs = np.linspace(r.min(), r.max(), 200)
    normal = np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi))
    ax.plot(xs, normal, color="#C44E52", linewidth=2, label="normal curve, same mean/std")
    ax.set_xlabel("Residual (MW)")
    ax.set_ylabel("Density")
    ax.set_title(f"Residual distribution (skew {r.skew():+.2f}, kurtosis {r.kurt():+.2f})")
    ax.legend(fontsize=9)

    fig.suptitle("E03 linear model — residual analysis on validation set (n = 1,435)", fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "05_residuals_linear_E03.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
