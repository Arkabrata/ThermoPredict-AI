"""Step 2.2 — Train / validation / test split and the mean baseline.

Creates data/processed/{train,val,test}.csv from data/raw/ccpp.csv.
The split is random but reproducible (fixed seed), so every model in the
project sees exactly the same rows.

Run from anywhere:
    python scripts/split_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "ccpp.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test gets the remaining 0.15
TARGET = "PE"


# ---------------------------------------------------------------- metrics
# Written from their definitions; reused by every later step.

def rmse(y, y_hat):
    """Root mean squared error, in MW. Penalises large errors heavily."""
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def mae(y, y_hat):
    """Mean absolute error, in MW. The typical size of an error."""
    return float(np.mean(np.abs(y - y_hat)))


def r2(y, y_hat):
    """R^2 = 1 - SS_res / SS_tot.

    1.0 = perfect. 0.0 = no better than predicting this data's own mean.
    Below 0 = worse than that.
    """
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot)


# ------------------------------------------------------------------ split

def make_split(n, seed=SEED):
    """Shuffle row positions 0..n-1 and cut them 70 / 15 / 15."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(TRAIN_FRAC * n))
    n_val = int(round(VAL_FRAC * n))
    return (order[:n_train],
            order[n_train:n_train + n_val],
            order[n_train + n_val:])


def duplicate_pairs_across_sets(df, set_of_row):
    """Decision D2: count duplicate pairs whose two copies landed in different sets."""
    cols = list(df.columns)
    dup = df[df.duplicated(keep=False)].copy()
    dup["set"] = set_of_row[dup.index]
    counts = {}
    for _, group in dup.groupby(cols):
        key = "-".join(sorted(group["set"]))
        counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    df = pd.read_csv(RAW_FILE)
    n = len(df)

    train_idx, val_idx, test_idx = make_split(n)

    # Sanity checks: every row used exactly once, no overlap.
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(all_idx) == n and len(np.unique(all_idx)) == n

    set_of_row = np.empty(n, dtype=object)
    set_of_row[train_idx], set_of_row[val_idx], set_of_row[test_idx] = "train", "val", "test"

    print(f"Step 2.2 — Split (seed = {SEED})")
    print("-" * 60)
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    print(f"{'set':<6}{'rows':>7}{'share':>8}{'PE mean':>10}{'PE std':>9}{'AT mean':>10}")
    for name, idx in splits.items():
        part = df.iloc[idx]
        print(f"{name:<6}{len(idx):>7}{len(idx) / n:>8.1%}"
              f"{part[TARGET].mean():>10.2f}{part[TARGET].std():>9.2f}{part['AT'].mean():>10.2f}")
    print()

    print("Duplicate pairs by where their two copies landed (decision D2):")
    for key, count in sorted(duplicate_pairs_across_sets(df, set_of_row).items()):
        crosses = "  <- crosses sets" if len(set(key.split("-"))) > 1 else ""
        print(f"  {key:<12} {count:>3}{crosses}")
    print()

    # Save. row_id = position in the raw file, so any row can be traced back.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, idx in splits.items():
        part = df.iloc[idx].copy()
        part.insert(0, "row_id", idx)
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print("Saved:", (OUT_DIR / f"{name}.csv").relative_to(PROJECT_ROOT))
    print()

    # ------------------------------------------------------- mean baseline
    # "Training" = computing one number from the TRAINING set only.
    y_train = df[TARGET].to_numpy()[train_idx]
    y_val = df[TARGET].to_numpy()[val_idx]
    train_mean = y_train.mean()

    print("Step 2.2 — Mean baseline")
    print("-" * 60)
    print(f"Learned parameter: mean PE of training set = {train_mean:.2f} MW")
    print(f"{'set':<6}{'RMSE':>9}{'MAE':>9}{'R2':>9}")
    for name, y in [("train", y_train), ("val", y_val)]:
        y_hat = np.full_like(y, train_mean)
        print(f"{name:<6}{rmse(y, y_hat):>9.3f}{mae(y, y_hat):>9.3f}{r2(y, y_hat):>9.4f}")
    print("test   (held out — evaluated once, at the end of the project)")


if __name__ == "__main__":
    main()
