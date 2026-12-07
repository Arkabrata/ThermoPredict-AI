"""Download the UCI Combined Cycle Power Plant dataset and save an untouched raw copy.

Run from anywhere:
    python scripts/download_dataset.py
"""

from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

# Build paths from this file's location, so the script works no matter
# which folder you run it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "ccpp.csv"

UCI_DATASET_ID = 294  # Combined Cycle Power Plant


def main():
    # 1. Fetch from the UCI repository.
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)

    X = dataset.data.features  # AT, V, AP, RH -> shape (9568, 4)
    y = dataset.data.targets   # PE            -> shape (9568, 1)

    # 2. Variable metadata: names, roles, units, descriptions.
    print("Variables:")
    print(dataset.variables[["name", "role", "type", "units"]])
    print()

    # 3. Join features and target side by side (axis=1 = add columns).
    df = pd.concat([X, y], axis=1)
    print("Combined shape:", df.shape)
    print(df.head())
    print()

    # 4. Save the raw copy. index=False stops pandas writing the
    #    row numbers 0..9567 as an extra unnamed column.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_FILE, index=False)
    print("Saved raw data to:", RAW_FILE.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
