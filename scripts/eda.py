"""Phase 1 — Exploratory data analysis of the raw CCPP dataset.

Each step of Phase 1 adds one function here. Figures are saved to
reports/figures/ so they can go into the final technical report.

Run from anywhere:
    python scripts/eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "ccpp.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

LABELS = {
    "AT": "Ambient temperature AT (°C)",
    "V": "Exhaust vacuum V (cm Hg)",
    "AP": "Ambient pressure AP (mbar)",
    "RH": "Relative humidity RH (%)",
    "PE": "Net electrical output PE (MW)",
}


def step_1_1_distributions(df):
    """Step 1.1 — What values does each variable take, and how often?"""
    print("Step 1.1 — Distributions")
    print("-" * 60)

    # Skewness measures asymmetry: 0 = symmetric, > 0 = long tail to the
    # right, < 0 = long tail to the left. Roughly |skew| < 0.5 is "fairly
    # symmetric".
    stats = pd.DataFrame({
        "mean": df.mean(),
        "median": df.median(),
        "std": df.std(),
        "skew": df.skew(),
    }).round(2)
    print(stats)
    print()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, df.columns):
        # bins=50: split the range into 50 equal-width bars.
        ax.hist(df[col], bins=50, color="#4C72B0", edgecolor="white")
        ax.axvline(df[col].mean(), color="#C44E52", linestyle="--", label="mean")
        ax.axvline(df[col].median(), color="#55A868", linestyle="-", label="median")
        ax.set_title(f"{col}  (skew = {df[col].skew():.2f})")
        ax.set_xlabel(LABELS[col])
        ax.set_ylabel("Number of hours")
        ax.legend()

    axes[-1].axis("off")  # 5 variables in a 2x3 grid -> hide the 6th panel
    fig.suptitle("Distribution of each variable (n = 9,568 hourly readings)", fontsize=14)
    fig.tight_layout()

    out = FIG_DIR / "01_distributions.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


def binned_trend(x, y, n_bins=30):
    """Average y inside equal-width bins of x.

    This shows the *shape* of the relationship (straight? curved?) without
    fitting any model. Bins with fewer than 20 points are skipped because
    their averages are too noisy to trust.
    """
    bins = pd.cut(x, bins=n_bins)
    grouped = pd.DataFrame({"x": x, "y": y}).groupby(bins, observed=True)
    summary = grouped.agg(x_mid=("x", "mean"), y_mean=("y", "mean"), n=("y", "size"))
    return summary[summary["n"] >= 20]


def step_1_2_scatter_vs_target(df):
    """Step 1.2 — How does PE change as each input changes?"""
    print()
    print("Step 1.2 — Each input vs PE")
    print("-" * 60)

    features = ["AT", "V", "AP", "RH"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    for ax, col in zip(axes.flatten(), features):
        # alpha=0.15 makes points see-through, so dense regions look darker.
        ax.scatter(df[col], df["PE"], s=4, alpha=0.15, color="#4C72B0")

        trend = binned_trend(df[col], df["PE"])
        ax.plot(trend["x_mid"], trend["y_mean"], color="#C44E52", linewidth=2.5,
                label="average PE per bin")

        # Rough slope: change in average PE across the input's middle 90 %.
        lo, hi = df[col].quantile([0.05, 0.95])
        pe_lo = df.loc[df[col] <= lo, "PE"].mean()
        pe_hi = df.loc[df[col] >= hi, "PE"].mean()
        print(f"{col:>2}: lowest 5 % of {col} -> mean PE {pe_lo:6.1f} MW | "
              f"highest 5 % -> {pe_hi:6.1f} MW | difference {pe_hi - pe_lo:+6.1f} MW")

        ax.set_xlabel(LABELS[col])
        ax.set_ylabel(LABELS["PE"])
        ax.set_title(f"{col} vs PE")
        ax.legend(loc="upper right")

    fig.suptitle("Each input against net electrical output (n = 9,568)", fontsize=14)
    fig.tight_layout()

    out = FIG_DIR / "02_scatter_vs_PE.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


def pearson_r(x, y):
    """Pearson correlation written out from its definition.

        r = sum((x - x_mean) * (y - y_mean))
            / sqrt( sum((x - x_mean)^2) * sum((y - y_mean)^2) )

    i.e. covariance divided by the product of the two spreads, so r is
    unit-free and always between -1 and +1.
    """
    dx = x - x.mean()
    dy = y - y.mean()
    return (dx * dy).sum() / ((dx ** 2).sum() * (dy ** 2).sum()) ** 0.5


def step_1_3_correlation(df):
    """Step 1.3 — How strongly does each pair of variables move together?"""
    print()
    print("Step 1.3 — Correlation matrix (Pearson r)")
    print("-" * 60)

    corr = df.corr(method="pearson")
    print(corr.round(3))
    print()

    # Check pandas against our own formula for one pair.
    manual = pearson_r(df["AT"], df["PE"])
    print(f"Check: r(AT, PE) by hand = {manual:.6f}, pandas = {corr.loc['AT', 'PE']:.6f}")
    print()

    # r^2 = share of PE's variance a straight line on that one input explains.
    print("Each input on its own vs PE:")
    for col in ["AT", "V", "AP", "RH"]:
        r = corr.loc[col, "PE"]
        print(f"  {col:>2}: r = {r:+.3f}   r^2 = {r ** 2:.3f}  "
              f"({r ** 2:.0%} of PE variance explained by a straight line on {col} alone)")
    print()

    print("Input-to-input correlations (possible confounding):")
    feats = ["AT", "V", "AP", "RH"]
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            print(f"  {a:>2} vs {b:<2}: r = {corr.loc[a, b]:+.3f}")

    fig, ax = plt.subplots(figsize=(7, 6))
    # Diverging colour map centred on 0: blue = negative, red = positive.
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.6 else "black", fontsize=11)
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Correlation matrix (n = 9,568)")
    fig.tight_layout()

    out = FIG_DIR / "03_correlation_matrix.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print()
    print("Saved:", out.relative_to(PROJECT_ROOT))


def line_slope(x, y):
    """Slope of the best straight line y = a*x + c (least squares).

    Closed form for one input: slope = cov(x, y) / var(x).
    """
    dx = x - x.mean()
    return (dx * (y - y.mean())).sum() / (dx ** 2).sum()


def remove_at(series, at):
    """Subtract the part of `series` that a straight line on AT can predict.

    What is left (the residual) is the variation AT cannot account for.
    """
    slope = line_slope(at, series)
    intercept = series.mean() - slope * at.mean()
    return series - (slope * at + intercept)


def step_1_4_control_for_temperature(df):
    """Step 1.4 — Does RH still matter once temperature is held (roughly) fixed?"""
    print()
    print("Step 1.4 — RH vs PE with temperature held fixed")
    print("-" * 60)

    # Method A: narrow temperature bands. Inside one band AT barely changes,
    # so any RH-PE trend there cannot be AT showing through.
    band_edges = list(range(4, 36, 4))  # 4-8, 8-12, ..., 32-36 °C
    df = df.assign(AT_band=pd.cut(df["AT"], bins=band_edges))

    print("Method A — slope of PE vs RH inside each 4 °C temperature band")
    print(f"  {'AT band (°C)':<14}{'hours':>7}{'r(RH, PE)':>12}{'MW per +10 % RH':>18}")
    rows = []
    for band, g in df.groupby("AT_band", observed=True):
        if len(g) < 100:
            continue
        r = pearson_r(g["RH"], g["PE"])
        slope10 = 10 * line_slope(g["RH"], g["PE"])
        rows.append((band, g, slope10))
        print(f"  {str(band):<14}{len(g):>7}{r:>12.3f}{slope10:>18.2f}")
    overall = 10 * line_slope(df["RH"], df["PE"])
    print(f"  {'all hours':<14}{len(df):>7}{pearson_r(df['RH'], df['PE']):>12.3f}{overall:>18.2f}")
    print()

    # Method B: partial correlation. Remove AT's straight-line effect from
    # both variables, then correlate what is left.
    print("Method B — partial correlation with PE, controlling for AT")
    pe_res = remove_at(df["PE"], df["AT"])
    for col in ["V", "AP", "RH"]:
        raw = pearson_r(df[col], df["PE"])
        partial = pearson_r(remove_at(df[col], df["AT"]), pe_res)
        print(f"  {col:>2}: raw r = {raw:+.3f}  ->  partial r (AT removed) = {partial:+.3f}")

    # Figure: RH vs PE, one colour per temperature band, with its own line.
    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.get_cmap("coolwarm")
    for k, (band, g, _) in enumerate(rows):
        colour = cmap(k / max(len(rows) - 1, 1))
        ax.scatter(g["RH"], g["PE"], s=4, alpha=0.2, color=colour)
        slope = line_slope(g["RH"], g["PE"])
        xs = pd.Series([g["RH"].quantile(0.05), g["RH"].quantile(0.95)])
        ys = g["PE"].mean() + slope * (xs - g["RH"].mean())
        ax.plot(xs, ys, color=colour, linewidth=3, label=f"AT {band.left:.0f}–{band.right:.0f} °C")

    ax.set_xlabel(LABELS["RH"])
    ax.set_ylabel(LABELS["PE"])
    ax.set_title("RH vs PE inside each temperature band\n"
                 "(colour = ambient temperature, line = best fit within that band)")
    ax.legend(title="Temperature band", loc="lower left", fontsize=9)
    fig.tight_layout()

    out = FIG_DIR / "04_RH_vs_PE_by_temperature.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print()
    print("Saved:", out.relative_to(PROJECT_ROOT))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_FILE)
    step_1_1_distributions(df)
    step_1_2_scatter_vs_target(df)
    step_1_3_correlation(df)
    step_1_4_control_for_temperature(df)


if __name__ == "__main__":
    main()
