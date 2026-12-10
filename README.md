<a href="https://thermopredict-dashboard.vercel.app"><img src="docs/assets/banner.png" alt="ThermoPredict-AI: predicting a power plant's electrical output from the weather. Three models swept across temperature agree inside the training data and split apart outside it." width="100%"></a>

<p align="center">
  <a href="https://thermopredict-dashboard.vercel.app"><img src="https://img.shields.io/badge/live_demo-Vercel-000000?logo=vercel&logoColor=white" alt="Live demo on Vercel"></a>
  <a href="report/thermopredict_report.pdf"><img src="https://img.shields.io/badge/report-13_pages_PDF-b91c1c" alt="13-page technical report"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/XGBoost-3.4-ff9f0a" alt="XGBoost 3.4">
  <img src="https://img.shields.io/badge/PyTorch-2.15-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-TypeScript-3178c6?logo=typescript&logoColor=white" alt="React and TypeScript">
  <img src="https://img.shields.io/badge/tests-112_(pytest)-30d158" alt="112 pytest tests">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0a84ff" alt="MIT license"></a>
</p>

<h3 align="center">
  <a href="https://thermopredict-dashboard.vercel.app">▶ Try the live demo</a>
  &nbsp;·&nbsp; <a href="report/thermopredict_report.pdf">Technical report</a>
  &nbsp;·&nbsp; <a href="#-results">Results</a>
  &nbsp;·&nbsp; <a href="#-how-it-was-built">How it was built</a>
  &nbsp;·&nbsp; <a href="#getting-started">Quick start</a>
</h3>

<br>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/predict-dark.png"><img src="docs/assets/screenshots/predict-light.png" alt="The prediction panel at 45 °C and 15% humidity: a warning that both inputs are outside the training range, three models' predictions (413.40, 439.16 and 440.00 MW) and a chart of predicted output across temperature" width="88%"></picture></p>

<br>

## Why ThermoPredict-AI

A combined cycle power plant's output depends on the weather: hot, thin air means less power. **ThermoPredict-AI** predicts the plant's net hourly output (MW) from four ambient readings (temperature, exhaust vacuum, pressure and humidity), using 9,568 hours of public data, and takes the model all the way to a live, tested web app.

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>✦ Built from scratch, then verified</h3>
      Linear solvers, a regression tree, kernel ridge, a neural network with backpropagation and three optimisers, written in NumPy and each checked against scikit-learn or PyTorch, to as close as 10⁻¹⁷.
    </td>
    <td width="33%" valign="top">
      <h3>✓ An honest evaluation</h3>
      Eight models on the same five cross-validation folds; the test set used exactly once, at the end; and 39 predictions written down before their results, including the four that turned out wrong or half wrong.
    </td>
    <td width="33%" valign="top">
      <h3>⚡ Live and tested</h3>
      A FastAPI service and a React dashboard on Vercel, with 112 tests. The served models reproduce the evaluated predictions exactly, and inputs outside the training data are flagged.
    </td>
  </tr>
</table>

## 📊 Results

Every model was evaluated **once** on 1,435 held-out test hours, with settings chosen beforehand by cross-validation ([details](report/thermopredict_report.pdf)):

| Model | Test RMSE (MW) | 95% interval | Test R² |
|---|---|---|---|
| **XGBoost** (served) | **2.926** | 2.73–3.14 | **0.970** |
| Random Forest | 3.158 | 2.98–3.36 | 0.965 |
| Neural networks, average of 5 (served) | 3.543 | 3.36–3.74 | 0.956 |
| SVR (RBF kernel) | 3.675 | 3.49–3.87 | 0.953 |
| Kernel ridge (RBF kernel) | 3.678 | 3.51–3.86 | 0.953 |
| Polynomial regression, degree 5 | 3.962 | 3.78–4.15 | 0.945 |
| Linear regression (served) | 4.483 | 4.31–4.67 | 0.930 |
| *Predicting the average* | *16.938* | | |

The ranking chosen by cross-validation held on the test set, and every gap between neighbouring models is larger than the noise, except the tie between SVR and kernel ridge. **Outside the conditions they were trained on, the models disagree sharply** (see the banner above), so the API and dashboard flag any input outside the training range.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/leaderboard-dark.png"><img src="docs/assets/screenshots/leaderboard-light.png" alt="The dashboard's leaderboard of eight models by cross-validated RMSE, with the three served models highlighted" width="80%"></picture></p>

## 🧭 How it was built

The project ran in seven phases, each ending with written predictions about the next:

1. **Data:** exploration of the UCI dataset; humidity turns out to be a Simpson's paradox once temperature is held fixed.
2. **Maths from scratch:** linear regression, gradient descent, polynomial, ridge and lasso regression.
3. **Classical machine learning:** cross-validation, trees, Random Forest, gradient boosting (XGBoost), kernel methods.
4. **Neural networks:** backpropagation and optimisers in NumPy, network averaging, then the same network in PyTorch.
5. **API:** FastAPI with strict input validation, an out-of-range flag, batch predictions and tests that it never reads the test set.
6. **Dashboard:** React and TypeScript, with types generated from the API's schema and no data of its own.
7. **Report:** the single test-set evaluation and a [13-page technical report](report/thermopredict_report.pdf).

Every experiment is logged in [docs/experiment_log.md](docs/experiment_log.md) (E01–E32), and every prediction and its verdict in [docs/research_notes.md](docs/research_notes.md).

---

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
├── artifacts/        # The 4 served model files (committed; rebuilt byte-for-byte by train_final_models.py)
├── data/
│   ├── raw/          # Original downloaded data (git-ignored)
│   └── processed/    # Cleaned / transformed data (git-ignored)
├── frontend/         # React + TypeScript + Vite dashboard (Phase 6)
├── docs/
│   ├── assets/       # README banner and dashboard screenshots (+ scripts that make them)
│   ├── deployment.md         # Deploying the API and dashboard on Vercel
│   ├── problem_statement.md  # Problem, dataset, decisions, limitations
│   ├── research_notes.md     # Findings per phase + predictions for the next
│   ├── mathematical_foundations.md  # Derivations behind each model
│   └── experiment_log.md     # Split details and every model's results
├── notebooks/        # Exploration and experiments
├── Practice/         # NumPy / pandas / matrix warm-up scripts
├── reports/
│   └── figures/      # Plots generated by the scripts
├── src/
│   └── thermopredict/
│       ├── serving.py  # Loads saved models and predicts (used by the API)
│       ├── api.py      # FastAPI app: /health, /models, /experiments, /predict, /predict/batch
│       └── leaderboard.json  # Phase 2–4 leaderboard served by /experiments
├── tests/            # pytest suite for the serving code and the API
└── scripts/
    ├── download_dataset.py   # Fetches the UCI dataset → data/raw/ccpp.csv
    ├── inspect_dataset.py    # Read-only validation of the raw data
    ├── eda.py                # Phase 1 exploratory analysis → reports/figures/
    ├── split_data.py         # 70/15/15 split (seed 42) + mean baseline
    ├── linear_regression.py  # Normal-equation linear regression from scratch
    ├── residual_analysis.py  # Residual diagnostics for the linear model
    ├── gradient_descent.py   # Batch gradient descent from scratch (+ scaling study)
    ├── polynomial_regression.py  # Polynomial features, AT², degree sweep
    ├── ridge_regression.py   # Ridge (L2), bootstrap stability, VIF
    ├── lasso_regression.py   # Lasso (L1) by coordinate descent
    ├── cross_validation.py   # 5-fold CV from scratch (checked vs scikit-learn)
    ├── decision_tree.py      # Regression tree from scratch + depth by CV
    ├── random_forest.py      # Bagging from scratch + Random Forest tuned by CV
    ├── gradient_boosting.py  # Boosting from scratch + XGBoost tuned by CV
    ├── kernel_methods.py     # Kernel ridge from scratch + SVR
    ├── neural_network.py     # MLP + backpropagation from scratch (NumPy)
    ├── optimisers.py         # Mini-batch SGD, momentum, Adam from scratch
    ├── network_cv.py         # Network size by 5-fold CV, seeds, overfitting
    ├── network_ensemble.py   # Early stopping and averaging networks, by CV
    ├── pytorch_network.py    # The same network in PyTorch, checked against NumPy
    ├── train_final_models.py # Trains and saves the models the API serves
    ├── check_api.py          # Sends valid and invalid requests to the API
    ├── extrapolation.py      # Models outside the training range; the out-of-range flag
    ├── api_performance.py    # Batch endpoint and latency, against a real server
    └── export_openapi.py     # API schema → frontend/openapi.json + generated TypeScript types
```

## Getting started

```bash
conda create --name thermopredict python=3.12
conda activate thermopredict
python -m pip install -r requirements.txt
python scripts/download_dataset.py   # saves data/raw/ccpp.csv
python scripts/inspect_dataset.py    # validates the raw data
python scripts/eda.py                # Phase 1 analysis and figures
python scripts/split_data.py         # train/val/test split + mean baseline
python scripts/linear_regression.py  # linear regression (normal equation)
python scripts/residual_analysis.py  # residual diagnostics
python scripts/gradient_descent.py   # gradient descent, learning rates, scaling
python scripts/polynomial_regression.py  # polynomial regression
python scripts/ridge_regression.py   # Ridge regression + bootstrap
python scripts/lasso_regression.py   # Lasso regression (~1.5 min)
python scripts/cross_validation.py   # 5-fold CV of polynomial degree
python scripts/decision_tree.py      # regression trees
python scripts/random_forest.py      # bagging + Random Forest (~1 min)
python scripts/gradient_boosting.py  # gradient boosting + XGBoost (~9 min)
python scripts/kernel_methods.py     # kernel ridge + SVR (~4 min)
python scripts/neural_network.py     # neural network from scratch (~45 s)
python scripts/optimisers.py         # SGD, momentum, Adam (~40 s)
python scripts/network_cv.py         # network size by CV (~9 min)
python scripts/network_ensemble.py   # early stopping + averaging (~13 min)
python scripts/pytorch_network.py    # PyTorch version + gradient check (~17 min)
python scripts/train_final_models.py # train + save served models → artifacts/ (~1 min)
python scripts/check_api.py          # request checks against the API (seconds)
python scripts/extrapolation.py      # outside the training range (seconds)
python scripts/api_performance.py    # batch + latency on a real server (< 1 min)
python scripts/export_openapi.py     # after any API change: refresh the dashboard's types
```

Test the serving code and the API (after `train_final_models.py`; about 5 s):

```bash
python -m pytest
```

Serve the models (after `train_final_models.py`), then open http://127.0.0.1:8000/docs:

```bash
uvicorn thermopredict.api:app --app-dir src
```

Then, in a second terminal, start the dashboard (needs Node 24+) and open http://localhost:5173:

```bash
npm --prefix frontend install
```

```bash
npm --prefix frontend run dev
```

Rebuild the technical report (needs [Typst](https://typst.app) 0.15; output is byte-identical for a given commit):

```bash
python report/make_figures.py && python report/make_tables.py
```

```bash
typst compile --root . --input commit=$(git rev-parse --short HEAD) report/thermopredict_report.typ report/thermopredict_report.pdf
```

**Live:** dashboard https://thermopredict-dashboard.vercel.app · API https://thermopredict-api.vercel.app/docs. Deployment: [docs/deployment.md](docs/deployment.md).

Full problem definition, data decisions and limitations: [docs/problem_statement.md](docs/problem_statement.md).

## Roadmap

- [x] Practice: NumPy, pandas, and matrix form of a linear model (`Y = XW + b`)
- [x] Load the UCI dataset
- [x] Save raw data to `data/raw/` and validate it
- [x] Problem statement and data decisions documented
- [x] Exploratory data analysis ([findings](docs/research_notes.md))
- [x] **Phase 2 — Mathematical foundations** ([summary](docs/research_notes.md#phase-2--mathematical-foundations), [maths](docs/mathematical_foundations.md), [results](docs/experiment_log.md))
  - [x] Train/validation/test split (seed 42) and mean baseline
  - [x] Linear regression from scratch (normal equation)
  - [x] Residual analysis
  - [x] Gradient descent from scratch, with standardisation
  - [x] Polynomial regression
  - [x] Ridge (L2) with bootstrap stability analysis
  - [x] Lasso (L1) by coordinate descent
- [x] **Phase 3 — Classical ML** ([summary](docs/research_notes.md#phase-3--classical-machine-learning), [maths](docs/mathematical_foundations.md), [results](docs/experiment_log.md))
  - [x] 5-fold cross-validation from scratch, paired fold comparisons
  - [x] Regression tree from scratch
  - [x] Bagging from scratch and Random Forest
  - [x] Gradient boosting from scratch and XGBoost
  - [x] Kernel ridge from scratch and SVR
- [x] **Phase 4 — Neural networks** ([summary](docs/research_notes.md#phase-4--neural-networks), [maths](docs/mathematical_foundations.md), [results](docs/experiment_log.md))
  - [x] Network and backpropagation from scratch, gradient check
  - [x] Optimisers from scratch: mini-batch SGD, momentum, Adam
  - [x] Network size by cross-validation; seed variation; overfitting test
  - [x] Early stopping and averaging networks
  - [x] PyTorch version, checked against the NumPy network
- [x] **Phase 5 — Backend:** FastAPI prediction API, tested
  - [x] Train, save and reload the served models (linear, XGBoost, network average)
  - [x] FastAPI app with input validation: `/health`, `/models`, `/predict`
  - [x] Out-of-range flag on every prediction (inputs outside the training min–max)
  - [x] Batch predictions (`/predict/batch`, up to 10,000 rows) and latency measured
  - [x] pytest suite, including checks that the API never reads the test set
- [x] **Phase 6 — Frontend:** React/TypeScript scientific dashboard
  - [x] Vite + React + TypeScript app; API status and served models; CORS for the dashboard only
  - [x] Leaderboard of every model (`GET /experiments`, tested against the research notes)
  - [x] Prediction panel: all three models side by side, with the API's out-of-range warning
  - [x] TypeScript types generated from the API's OpenAPI schema (a renamed field fails the build)
  - [x] Sweep chart: one input across its range, all three models live via `/predict/batch`
  - [x] Checked: the dashboard contains no data; every number comes from the API
- [x] **Phase 7 — Technical report** and the single final test-set evaluation
  - [x] The test set, evaluated once (`scripts/final_evaluation.py`; dry run on validation first)
  - [x] Technical report: [report/thermopredict_report.pdf](report/thermopredict_report.pdf) (13 pages)

**Final test result (used once, Phase 7):** XGBoost, RMSE **2.926 MW** (95% CI 2.73–3.14), MAE 2.160 MW, R² 0.970, on 1,435 held-out rows (mean baseline: 16.938 MW).

**Current best (validation):** XGBoost (depth 6, η 0.03, subsample 0.8, 2,306 trees), RMSE 3.422 MW; CV RMSE 3.085 MW (mean baseline: 16.990 MW). Best neural network: average of five 64 × 64 tanh networks, RMSE 3.953 MW; CV RMSE 3.678 MW.

## License

The code is released under the [MIT License](LICENSE). The dataset is the UCI [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) dataset by Pınar Tüfekci and Heysem Kaya ([doi:10.24432/C5002N](https://doi.org/10.24432/C5002N)), licensed under CC BY 4.0; it is downloaded by `scripts/download_dataset.py` and not redistributed here.
