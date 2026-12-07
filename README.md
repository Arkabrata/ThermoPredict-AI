# ThermoPredict-AI

Predicting the net hourly electrical energy output of a combined cycle power plant from ambient conditions using machine learning.

## Dataset

[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) from the UCI Machine Learning Repository (ID 294) — 9,568 hourly readings collected over six years.

| Column | Description | Unit |
|---|---|---|
| `AT` | Ambient temperature | °C |
| `V`  | Exhaust vacuum | cm Hg |
| `AP` | Ambient pressure | millibar |
| `RH` | Relative humidity | % |
| `PE` | **Target:** net hourly electrical energy output | MW |

## Project structure

```
ThermoPredict-AI/
├── data/
│   ├── raw/          # Original downloaded data (git-ignored)
│   └── processed/    # Cleaned / transformed data (git-ignored)
├── docs/             # Notes and documentation
├── notebooks/        # Exploration and experiments
├── Practice/         # NumPy / pandas / matrix warm-up scripts
└── scripts/
    └── download_dataset.py   # Fetches the UCI dataset
```

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ucimlrepo pandas numpy
python scripts/download_dataset.py
```

## Roadmap

- [x] Practice: NumPy, pandas, and matrix form of a linear model (`Y = XW + b`)
- [x] Load the UCI dataset
- [ ] Save raw data to `data/raw/`
- [ ] Exploratory data analysis
- [ ] Baseline linear regression
- [ ] Try stronger models and compare metrics (MAE, RMSE, R²)
