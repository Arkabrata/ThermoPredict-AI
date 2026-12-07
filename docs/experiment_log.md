# Experiment Log — ThermoPredict AI

Every experiment, with its exact setup and results. Numbers are copied from script output, never typed from memory.

**Metrics:** RMSE (MW), MAE (MW) and R² (no units), defined in `scripts/split_data.py`.
**Rule:** validation results guide all choices. The test set is evaluated **once**, at the end of the project.

---

## Data split (Step 2.2)

**Script:** `scripts/split_data.py` · **Seed:** 42 · **Method:** random permutation of row positions, cut 70 / 15 / 15
**Output:** `data/processed/{train,val,test}.csv` (git-ignored; regenerate with the script). The `row_id` column is the row's position in `data/raw/ccpp.csv`.

| Set | Rows | Share | PE mean (MW) | PE std (MW) | AT mean (°C) |
|---|---|---|---|---|---|
| train | 6,698 | 70.0 % | 454.41 | 17.11 | 19.65 |
| val | 1,435 | 15.0 % | 454.77 | 16.99 | 19.43 |
| test | 1,435 | 15.0 % | 453.76 | 16.93 | 19.90 |

The three sets have similar PE and AT distributions, so the random split didn't produce an unrepresentative set.

**Duplicate pairs (decision D2 follow-up):** of the 41 exact-duplicate pairs:

| Where the two copies landed | Pairs |
|---|---|
| train – train | 19 |
| val – val | 2 |
| test – test | 2 |
| **train – val** | **12** |
| **train – test** | **6** |

So 6 test rows (0.42 % of the test set) and 12 validation rows (0.84 % of the validation set) have an exact copy in training. This leakage is small and is reported here as D2 requires.

---

## E01 — Mean baseline

**Model:** predict the training-set mean for every hour, $\hat y = \bar y_{\text{train}} = 454.41$ MW.
**Parameters learned:** 1 (the mean).

| Set | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|
| train | 17.110 | 14.915 | 0.0000 |
| val | 16.990 | 14.664 | −0.0005 |
| test | *held out* | | |

**Prediction P1 (test RMSE ≈ 17 MW):** consistent on validation (16.99 MW). The test result is pending.

**Notes**
- On the training set, R² is exactly 0 by definition: the model *is* the training mean.
- On validation, R² is very slightly negative. It's measured against the **validation** mean (454.77), and the model predicts the **training** mean (454.41), which is slightly worse.
- **This is the score every later model must beat: validation RMSE 16.99 MW.**

---

## E02 — Linear regression, AT only (normal equation)

**Script:** `scripts/linear_regression.py` · **Fit on:** train (6,698 rows) · **Solver:** `np.linalg.solve` on $X^\top X\theta = X^\top y$
**Model:** $\widehat{PE} = b + w_{AT}\,AT$ · **Parameters:** 2

| Parameter | Value |
|---|---|
| b | 497.1533 |
| w_AT | −2.1759 MW/°C |

| Set | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|
| train | 5.391 | 4.272 | 0.9007 |
| val | **5.587** | 4.289 | 0.8918 |

## E03 — Linear regression, all four inputs (normal equation)

**Model:** $\widehat{PE} = b + w_{AT}AT + w_V V + w_{AP}AP + w_{RH}RH$ · **Parameters:** 5

| Parameter | Value | Unit | × std of the input* | Effect of a typical (1 std) change |
|---|---|---|---|---|
| b | 469.1679 | MW | | |
| w_AT | −1.9910 | MW/°C | × 7.45 | **−14.8 MW** |
| w_V | −0.2303 | MW/cm Hg | × 12.71 | −2.9 MW |
| w_AP | +0.0479 | MW/mbar | × 5.94 | +0.3 MW |
| w_RH | −0.1592 | MW/% | × 14.60 | −2.3 MW |

*Standard deviations from the full dataset (Step 1.1), used only to compare effect sizes. The raw weights can't be compared directly because the inputs are on different scales.

| Set | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|
| train | 4.534 | 3.621 | 0.9298 |
| val | **4.739** | 3.649 | 0.9222 |

**Implementation checks (E02 and E03)**
- Matches the independent solver `np.linalg.lstsq` to within 3.2 × 10⁻⁹.
- Training residuals have mean ≈ 10⁻¹³, and $X^\top r \approx 10^{-7}$: zero to floating-point precision, confirming the orthogonality property from mathematical_foundations §1.8.

**Comparison (validation)**

| Model | RMSE (MW) | vs baseline |
|---|---|---|
| E01 Mean baseline | 16.990 | — |
| E02 Linear, AT only | 5.587 | −67 % |
| E03 Linear, all four | 4.739 | −72 % |

The train/validation gap is small (4.53 vs 4.74 MW): with 5 parameters and 6,698 rows, there's no sign of overfitting.

**Phase 1 predictions tested**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| P2 | AT alone: R² ≈ 0.90, RMSE ≈ 5–6 MW | val R² 0.892, RMSE 5.59 MW | ✅ Confirmed |
| P3 | All four beat AT alone, but only modestly | RMSE 5.59 → 4.74 MW (−15 %); R² 0.892 → 0.922 | ✅ Confirmed |
| P4 | RH coefficient is negative | w_RH = −0.159 MW/% (−1.6 MW per +10 % RH; Step 1.4 band slopes: −0.5 to −2.3) | ✅ Confirmed |
| P5 | AP coefficient is small | w_AP = +0.048 MW/mbar, about 0.3 MW per std (raw 5–95 % difference was +28.6 MW) | ✅ Confirmed |
| P6 | AT and V coefficients are the least stable | Not yet tested | ⏳ Step 2.x |
| P7 | Residuals curve at high AT | U-shaped residuals vs AT; +5.77 MW mean residual above 32 °C (see E03 residual analysis) | ✅ Confirmed |

### E03 residual analysis (Step 2.4)

**Script:** `scripts/residual_analysis.py` · **Data:** validation set (n = 1,435) · **Figure:** `reports/figures/05_residuals_linear_E03.png`

![E03 residuals](../reports/figures/05_residuals_linear_E03.png)

**Summary**

| Statistic | Value |
|---|---|
| Mean residual | −0.188 MW (not exactly 0: the zero-mean guarantee holds only on training data) |
| Std | 4.737 MW |
| Skew | −1.01 |
| Excess kurtosis | +8.50 (heavy tails) |
| \|error\| ≤ 5 / 10 / 15 MW | 73.0 % / 98.2 % / 99.6 % of hours |

**Mean residual by temperature band (tests P7)**

| AT band (°C) | Hours | Mean residual (MW) | Std (MW) |
|---|---|---|---|
| 0–8 | 97 | +1.07 | 8.01 |
| 8–12 | 194 | +0.85 | 4.55 |
| 12–16 | 228 | −0.69 | 4.22 |
| 16–20 | 190 | −1.30 | 3.74 |
| 20–24 | 262 | −1.20 | 3.95 |
| 24–28 | 268 | −0.74 | 4.02 |
| 28–32 | 165 | +1.22 | 4.78 |
| 32–40 | 31 | **+5.77** | 4.98 |

**Residual spread by predicted output (equal-count fifths)**

| Predicted PE (MW) | Mean residual | Std |
|---|---|---|
| 421–439 | +1.27 | 4.86 |
| 439–447 | −1.30 | 3.79 |
| 447–461 | −1.01 | 3.96 |
| 461–472 | −0.66 | 4.22 |
| 472–493 | +0.76 | **5.98** |

**Five largest errors**

| row_id | AT | V | AP | RH | PE | Predicted | Residual |
|---|---|---|---|---|---|---|---|
| 7664 | 7.14 | 41.22 | 1016.60 | 97.09 | 435.58 | 478.69 | −43.11 |
| 3383 | 6.22 | 39.85 | 1012.05 | 86.88 | 443.73 | 482.25 | −38.52 |
| 7398 | 7.06 | 41.74 | 1021.95 | 90.38 | 448.97 | 480.06 | −31.09 |
| 7375 | 18.60 | 58.71 | 1009.80 | 86.42 | 430.38 | 453.22 | −22.84 |
| 5604 | 9.26 | 40.11 | 1024.38 | 74.82 | 460.72 | 478.64 | −17.92 |

**Findings**
1. **Curvature in AT (P7 confirmed).** The residuals form a U shape: positive at both temperature extremes, negative in the middle. The true AT–PE relationship is **convex** (it bends upward), as seen in Step 1.2 where it flattens above about 28 °C. A straight line under-predicts at both ends and over-predicts in the middle. Above 32 °C it under-predicts by about 5.8 MW on average.
2. **Curvature in V:** the average residual rises above about 75 cm Hg. That's a smaller effect, and the high-V region has fewer hours.
3. **AP and RH:** the residual trend is flat, so straight-line terms are adequate for these two.
4. **Non-constant spread (heteroscedasticity):** errors are largest at high predicted output (std 5.98 MW) and in the coldest band (std 8.01 MW).
5. **Heavy left tail:** a handful of cold hours have actual output 30–43 MW **below** prediction. Conditions that normally give about 480 MW produced about 436–449 MW. A possible explanation (not verifiable from this data) is that the plant was not at full load in those hours, e.g. reduced dispatch or an equipment problem. These rows are kept unchanged, per D1. They drive the high kurtosis and inflate RMSE more than MAE.

**Implications for the next models**
- Adding an **AT² term** (polynomial regression) should remove most of the U shape.
- The large cold-weather misses are unlikely to be fixed by any model using only these four inputs. They mark a floor on the achievable error.
- Because the residuals aren't normal, standard-error formulas that assume normality would be unreliable. Use resampling (bootstrap) for coefficient uncertainty (P6).
