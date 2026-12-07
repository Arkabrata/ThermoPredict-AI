"""Validate the raw CCPP dataset. Read-only: this script never modifies the data.

Run from anywhere:
    python scripts/inspect_dataset.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "ccpp.csv"

EXPECTED_COLUMNS = ["AT", "V", "AP", "RH", "PE"]
EXPECTED_ROWS = 9568

# Published (min, max) ranges from the UCI dataset page.
PUBLISHED_RANGES = {
    "AT": (1.81, 37.11),
    "V": (25.36, 81.56),
    "AP": (992.89, 1033.30),
    "RH": (25.56, 100.16),
    "PE": (420.26, 495.76),
}


def section(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def main():
    df = pd.read_csv(RAW_FILE)

    # 1. Structure: shape, columns and types.
    section("1. Structure")
    print("Shape:", df.shape, "| expected:", (EXPECTED_ROWS, len(EXPECTED_COLUMNS)))
    print("Columns match:", list(df.columns) == EXPECTED_COLUMNS)
    print(df.dtypes)

    # 2. Missing values: isna() gives True/False per cell; sum() counts the Trues.
    section("2. Missing values")
    print(df.isna().sum())

    # 3. Duplicate rows: rows where all 5 values equal an earlier row.
    section("3. Duplicate rows")
    dup_mask = df.duplicated(keep=False)  # keep=False marks every copy, not just the 2nd+
    n_extra = df.duplicated().sum()       # default marks only the repeats
    print("Rows that have an exact duplicate:", dup_mask.sum())
    print("Extra copies (rows that would be dropped):", n_extra)
    print("Unique rows:", len(df) - n_extra)
    if dup_mask.any():
        print("\nExample duplicated rows:")
        print(df[dup_mask].sort_values(EXPECTED_COLUMNS).head(6))

    # 4. Ranges: compare observed min/max with the published values.
    section("4. Observed vs published ranges")
    rows = []
    for col, (pub_min, pub_max) in PUBLISHED_RANGES.items():
        obs_min, obs_max = df[col].min(), df[col].max()
        rows.append({
            "column": col,
            "obs_min": obs_min,
            "pub_min": pub_min,
            "obs_max": obs_max,
            "pub_max": pub_max,
            "match": obs_min == pub_min and obs_max == pub_max,
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # 5. Physical check: relative humidity above 100 %.
    section("5. Relative humidity above 100 %")
    over = df[df["RH"] > 100]
    print("Rows with RH > 100:", len(over))
    if len(over):
        print(over.sort_values("RH", ascending=False).to_string())

    # 6. Summary statistics.
    section("6. Summary statistics")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()
