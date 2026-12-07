# Problem Statement — ThermoPredict AI

*Machine Learning for Combined Cycle Power Plant Performance Prediction*

> Scope: this is an independent technical study for learning purposes. It is not a claim of original scientific research.

## 1. Background

A combined cycle power plant (CCPP) produces electricity from two thermodynamic cycles linked together:

1. **Gas turbine (Brayton cycle).** The compressor draws in ambient air. Fuel burns in the combustor, and the hot gas drives the gas turbine and its generator.
2. **Steam turbine (Rankine cycle).** The gas turbine's hot exhaust passes through a Heat Recovery Steam Generator (HRSG), which turns water into steam. The steam drives a steam turbine and a second generator, then condenses back to water in the condenser.

The plant's net electrical output depends on ambient conditions and on how well the condenser is operating. Thermodynamic models can estimate it from first principles, but they need detailed data on mass flows, enthalpies and equipment, which this dataset does not include. Machine learning offers a data-driven alternative.

## 2. Problem

Estimate the **net hourly electrical output** of a CCPP from four measured variables.

## 3. Research question

How accurately can classical machine learning and artificial neural networks predict the electrical output of a CCPP? What trade-offs exist between prediction accuracy, computational cost and interpretability?

## 4. Mathematical formulation

This is a **supervised, multivariable regression** problem. For each observation *i*:

$$
\mathbf{x}_i = \begin{bmatrix} AT_i \\ V_i \\ AP_i \\ RH_i \end{bmatrix} \in \mathbb{R}^4,
\qquad y_i = PE_i \in \mathbb{R}
$$

We learn a function with parameters $\theta$:

$$
\widehat{PE} = f_\theta(AT,\ V,\ AP,\ RH)
$$

by minimising a loss over the training data, starting with mean squared error:

$$
J(\theta) = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - f_\theta(\mathbf{x}_i)\right)^2
$$

It is **regression, not classification**, because the target is a continuous quantity (MW), not a category.

## 5. Dataset

**Source:** UCI Machine Learning Repository, *Combined Cycle Power Plant*, ID 294.
DOI: [10.24432/C5002N](https://doi.org/10.24432/C5002N).
Hourly averages from a plant running at full load, 2006–2011.

| Variable | Description | Unit | Cycle | Range |
|---|---|---|---|---|
| AT | Ambient temperature | °C | Gas turbine (compressor inlet air) | 1.81 – 37.11 |
| V  | Exhaust vacuum | cm Hg | Steam turbine (condenser) | 25.36 – 81.56 |
| AP | Ambient pressure | mbar | Gas turbine (compressor inlet air) | 992.89 – 1033.30 |
| RH | Relative humidity | % | Gas turbine (compressor inlet air) | 25.56 – 100.16 |
| **PE** | **Net electrical output (target)** | **MW** | Both | 420.26 – 495.76 |

UCI's metadata spells the AP unit as "milibar"; the correct unit is millibar (mbar).

The way each variable affects output is a **hypothesis to test in Phase 1**, not an assumption.

## 6. Data validation (Step 0.7)

Validation script: `scripts/inspect_dataset.py`. Raw file: `data/raw/ccpp.csv`.

| Check | Result |
|---|---|
| Shape | (9568, 5) ✅ |
| Columns and types | AT, V, AP, RH, PE, all `float64` ✅ |
| Missing values | 0 ✅ |
| Observed min/max vs UCI published values | All 10 match exactly ✅ |
| Exact duplicate rows | 41 pairs (82 rows); 9,527 unique rows ⚠️ |
| RH > 100 % | 55 rows, max 100.16 % ⚠️ |

Summary statistics for the target: mean 454.37 MW, standard deviation 17.07 MW.

## 7. Data decisions

| # | Decision | Reason |
|---|---|---|
| D1 | **The raw data is never modified.** Any transformed data goes to `data/processed/`. | Reproducibility: there is always one fixed reference copy. |
| D2 | **Keep all 41 duplicate pairs** and use all 9,568 rows. | Matches how the original study and published benchmarks use the data, so our results can be compared. Risk: a duplicate pair split between train and test adds slight leakage. Mitigation: count the pairs that are split this way and report the number in `experiment_log.md`. |
| D3 | **Keep the 55 rows with RH > 100 % unchanged** (no capping at 100). | The excess (≤ 0.16 %) is well within normal humidity-sensor error, so it reflects saturated air, not a bad reading. Changing measured values without a physical reason would bias the data. |
| D4 | **Use only one sheet of the source data.** Never combine the five Excel sheets. | The five sheets are shuffled copies of the same 9,568 rows, not new observations. |

## 8. Experimental protocol

- **Split:** 70 % train / 15 % validation / 15 % test, with a fixed random seed for reproducibility.
- **Test set:** used only once, for the final evaluation. Model and hyperparameter choices use the validation set only.
- **Baseline:** every model is compared against a mean predictor (predict 454.37 MW every time). The mean predictor's RMSE is roughly the standard deviation of PE, about 17 MW.
- **Metrics:** RMSE, MAE and R², all in MW except R², which has no units.
- **Preprocessing:** any scaling is fitted on the training set only, then applied to the validation and test sets.

## 9. Limitations

1. **No timestamps.** The rows are shuffled, so held-out accuracy does **not** show the model can forecast future output, and we make no time-series claims.
2. **Full-load operation only.** The models are not valid for part-load, start-up or shutdown conditions.
3. **One plant.** Results may not carry over to plants with different equipment or climates.
4. **Correlation, not causation.** Sensitivity curves describe the model's behaviour. On their own they do not prove a thermodynamic relationship.
5. **Only four inputs.** Variables such as fuel flow, turbine inlet temperature and equipment wear are not in the data, so they appear as unexplained error.

## 10. Phase 0 completion checklist

- [x] Repository initialised and pushed to GitHub
- [x] Conda environment `thermopredict` with Python 3.12
- [x] NumPy, pandas and matrix practice
- [x] Dataset downloaded and saved to `data/raw/ccpp.csv`
- [x] Dataset validated (`scripts/inspect_dataset.py`)
- [x] Dependencies pinned in `requirements.txt`
- [x] Problem, data decisions and limitations documented (this file)
