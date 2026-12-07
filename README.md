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
├── docs/
│   └── problem_statement.md  # Problem, dataset, decisions, limitations
├── notebooks/        # Exploration and experiments
├── Practice/         # NumPy / pandas / matrix warm-up scripts
└── scripts/
    ├── download_dataset.py   # Fetches the UCI dataset → data/raw/ccpp.csv
    └── inspect_dataset.py    # Read-only validation of the raw data
```

## Getting started

```bash
conda create --name thermopredict python=3.12
conda activate thermopredict
python -m pip install -r requirements.txt
python scripts/download_dataset.py   # saves data/raw/ccpp.csv
python scripts/inspect_dataset.py    # validates the raw data
```

Full problem definition, data decisions and limitations: [docs/problem_statement.md](docs/problem_statement.md).

## Roadmap

- [x] Practice: NumPy, pandas, and matrix form of a linear model (`Y = XW + b`)
- [x] Load the UCI dataset
- [x] Save raw data to `data/raw/` and validate it
- [x] Problem statement and data decisions documented
- [ ] Exploratory data analysis
- [ ] Baseline linear regression
- [ ] Try stronger models and compare metrics (MAE, RMSE, R²)
