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
| P6 | AT and V coefficients are the least stable | Bootstrap std (MW per 1 std): AT 0.144, V 0.111, RH 0.073, AP 0.064 — same order as VIF (see E07) | ✅ Confirmed (practically small) |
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

---

## E04 — Linear regression by batch gradient descent (Step 2.5)

**Script:** `scripts/gradient_descent.py` · **Fit on:** train · **Start:** θ = 0 · **Stop:** ‖∇J‖ < 10⁻⁸ or 10,000 iterations
**Theory:** mathematical_foundations.md §2 · **Figure:** `reports/figures/06_gradient_descent_loss.png`

![Gradient descent loss curves](../reports/figures/06_gradient_descent_loss.png)

**Standardiser** (from the training set only)

| Input | Mean | Std |
|---|---|---|
| AT | 19.645 | 7.463 |
| V | 54.282 | 12.758 |
| AP | 1013.230 | 5.979 |
| RH | 73.325 | 14.510 |

**Shape of the loss bowl** ($H = \frac{2}{n}X^\top X$, with bias column)

| Inputs | λ_min | λ_max | κ = λ_max/λ_min | α_max = 2/λ_max |
|---|---|---|---|---|
| Raw | 4.69 × 10⁻⁵ | 2.07 × 10⁶ | **4.4 × 10¹⁰** | 9.7 × 10⁻⁷ |
| Standardised | 0.204 | 4.871 | **23.8** | 0.411 |

**Learning rate sweep, standardised inputs**

| α | Iterations | Final training MSE | Status |
|---|---|---|---|
| 0.01 | 9,371 | 20.557663 | converged |
| 0.1 | 930 | 20.557663 | converged |
| 0.205 (= 1/λ_max) | **449** | 20.557663 | converged |
| 0.421 (> α_max) | 225 | 1.1 × 10¹² | **diverged** |

The exact minimum MSE from the normal equation is 20.557663.

**Parameters (α = 0.205), converted to raw units**

| | β (per 1 std) | w (raw units) | Normal equation (E03) | \|difference\| |
|---|---|---|---|---|
| b | 454.4080 | 469.1679 | 469.1679 | 1.1 × 10⁻⁶ |
| AT | −14.8587 | −1.9910 | −1.9910 | 4.8 × 10⁻⁹ |
| V | −2.9385 | −0.2303 | −0.2303 | 2.1 × 10⁻⁹ |
| AP | +0.2864 | +0.0479 | +0.0479 | 1.1 × 10⁻⁹ |
| RH | −2.3104 | −0.1592 | −0.1592 | 8.0 × 10⁻¹⁰ |

**Validation:** RMSE 4.739, MAE 3.649, R² 0.9222. This is identical to E03, as it should be, because both reach the same θ.

**Raw (unscaled) inputs, α = 1/λ_max = 4.83 × 10⁻⁷, 10,000 iterations**

| | b | w_AT | w_V | w_AP | w_RH |
|---|---|---|---|---|---|
| Gradient descent, raw | 0.0003 | −0.4681 | −0.6644 | **+0.4808** | **+0.1706** |
| Exact | 469.1679 | −1.9910 | −0.2303 | +0.0479 | −0.1592 |

Final training MSE: 45.896 (the minimum is 20.558). Validation RMSE: 6.748, worse than the AT-only model (E02). At this rate, an estimated ~6 × 10¹¹ iterations would be needed to converge.

**Findings**
1. **Gradient descent reaches the exact least-squares solution:** every parameter matches the normal equation to within 10⁻⁶. The implementation is verified.
2. **The learning-rate limit matches the theory:** α = 0.421 is just above the predicted α_max = 0.411, and it diverges. α = 1/λ_max converges fastest.
3. **Standardising reduces κ about 2 billion-fold** (from 4.4 × 10¹⁰ to 23.8). Without it, gradient descent stalls after 10,000 iterations.
4. **On raw inputs, AP takes over the job of the bias:** b stays near 0 while w_AP ≈ 0.48 (≈ 487 MW ÷ 1013 mbar). The AP column and the bias column are almost parallel, which is exactly the near-singularity described in §2.4. **The stalled model even gets RH's sign wrong**, so an unconverged model can produce misleading coefficients.
5. **β on standardised inputs directly gives the "effect of a 1-std change"** (−14.86, −2.94, +0.29, −2.31 MW). This matches the hand calculation in E03.
6. **β₀ = 454.408 = the training mean of PE.** With centred inputs, the intercept is the average output.

---

## E05 — Linear + AT² (Step 2.6)

**Script:** `scripts/polynomial_regression.py` · **Inputs:** standardised with training statistics, then AT² = z_AT² added · **Solver:** `np.linalg.lstsq` · **Parameters:** 6
**Theory:** mathematical_foundations.md §3 · **Figure:** `reports/figures/07_polynomial_regression.png`

![Polynomial regression](../reports/figures/07_polynomial_regression.png)

Correlation of z_AT with z_AT² is **−0.132**; raw AT with AT² is **+0.983**. Centring before squaring removes almost all of the collinearity (§3.3).

| Parameter (standardised) | Value (MW) |
|---|---|
| b | 452.8444 |
| z_AT | −13.6223 |
| z_V | −3.6455 |
| z_AP | +0.5107 |
| z_RH | −1.7128 |
| z_AT² | **+1.5637** (positive = convex, bending upward, as Step 2.4 predicted) |

| Model | Train RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|
| E03 linear | 4.534 | 4.739 | 3.649 | 0.9222 |
| **E05 linear + AT²** | 4.301 | **4.535** | 3.478 | 0.9287 |

**Mean validation residual by AT band (MW)**

| AT band (°C) | E03 linear | E05 + AT² |
|---|---|---|
| 0–8 | +1.07 | −1.61 |
| 8–12 | +0.85 | +0.10 |
| 12–16 | −0.69 | −0.08 |
| 16–20 | −1.30 | +0.08 |
| 20–24 | −1.20 | −0.02 |
| 24–28 | −0.74 | −0.49 |
| 28–32 | +1.22 | −0.25 |
| 32–40 | +5.77 | +2.20 |

**Findings**
- One extra parameter removes the U shape in the 8–32 °C range: every band is now within ±0.5 MW. The remaining bias is at the extremes. The 32–40 °C band (31 hours) is still under-predicted by 2.2 MW. The 0–8 °C band (97 hours) turned negative, plausibly pulled down by the three large cold-weather misses from Step 2.4 (−31 to −43 MW), which a smooth curve can't follow.

---

## E06 — Full polynomial, degree sweep (Step 2.6)

All powers and interactions of the 4 standardised inputs up to degree d. Fitted on train, compared on validation.

| d | Features | Parameters | cond(X) | Train RMSE | Val RMSE | Val MAE | Val R² | Val − train gap |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 5 | 4.9 | 4.534 | 4.739 | 3.649 | 0.9222 | 0.205 |
| 2 | 14 | 15 | 25 | 4.225 | 4.473 | 3.402 | 0.9307 | 0.248 |
| 3 | 34 | 35 | 110 | 4.111 | 4.376 | 3.278 | 0.9336 | 0.265 |
| 4 | 69 | 70 | 587 | 4.041 | 4.322 | 3.211 | 0.9353 | 0.281 |
| **5** | 125 | 126 | 5,080 | 3.921 | **4.267** | 3.113 | 0.9369 | 0.346 |
| 6 | 209 | 210 | 56,500 | 3.839 | 4.273 | 3.099 | 0.9367 | 0.434 |

**Degree-2 coefficients (standardised, MW), largest first:** AT −13.505, V −3.828, RH −1.777, **AT·V +1.207**, AT² +0.797, **AT·RH −0.762**, AP +0.678, RH² −0.430, AP·RH −0.389, AP² −0.319, V² −0.207, V·AP +0.160, V·RH +0.100, AT·AP +0.043.

**Findings**
1. **Training error falls with every added degree,** as it must (§3.4). Validation error falls more and more slowly, reaches its lowest at d = 5, and rises slightly at d = 6.
2. **The gap between validation and training error widens steadily** (0.21 → 0.43 MW). That's the onset of overfitting: the extra flexibility is increasingly spent fitting the noise in the training sample.
3. **The gains shrink:** d1→d2 −0.27 MW, d2→d3 −0.10, d3→d4 −0.05, d4→d5 −0.06, d5→d6 +0.01. From d = 3 on, each step improves by less than 0.1 MW. Differences that small could come from which hours happened to land in the validation set. A single split can't separate them reliably; cross-validation can (Phase 3).
4. **Parsimony:** d = 5 has 126 parameters and is only 0.11 MW better than d = 3 (35 parameters). When the gain is this small, the simpler model is usually preferred: it's easier to interpret, more stable, and less likely to have overfit the validation set. **No final choice of degree yet.** It will be revisited with cross-validation and regularisation (Ridge/Lasso).
5. **Interactions mean something physically:**
   - **AT·V (+1.21):** temperature and vacuum each lower output, but together they lower it **less** than the sum of their separate effects. Their influence overlaps; they're strongly correlated, after all.
   - **AT·RH (−0.76):** the humidity penalty grows at higher temperatures. That roughly matches Step 1.4, where the band slopes were steeper in the 16–28 °C bands than in 8–16 °C.
6. **Numerical conditioning gets worse with degree:** cond(X) goes from 4.9 to 56,500. That's why `lstsq` (SVD) is used rather than forming $X^\top X$, which would square these numbers.

**Validation leaderboard so far**

| Model | Parameters | Val RMSE (MW) |
|---|---|---|
| E01 Mean baseline | 1 | 16.990 |
| E02 Linear, AT only | 2 | 5.587 |
| E03 Linear, 4 inputs | 5 | 4.739 |
| E05 Linear + AT² | 6 | 4.535 |
| E06 Polynomial d = 2 | 15 | 4.473 |
| E06 Polynomial d = 3 | 35 | 4.376 |
| E06 Polynomial d = 5 | 126 | 4.267 |

---

## E07 — Coefficient stability and Ridge, four-input linear model (Step 2.7)

**Script:** `scripts/ridge_regression.py` · **Inputs:** standardised (training statistics) · **Bootstrap:** 1,000 resamples of the training rows, seed 42
**Theory:** mathematical_foundations.md §4 · **Figure:** `reports/figures/08_ridge_regression.png`

![Ridge regression](../reports/figures/08_ridge_regression.png)

**Variance inflation factors and bootstrap spread of the least-squares weights (MW per 1 std)**

| Input | VIF | √VIF | Estimate | Bootstrap std | 95 % bootstrap interval | std / √VIF |
|---|---|---|---|---|---|---|
| AT | 5.98 | 2.45 | −14.859 | **0.1442** | [−15.129, −14.565] | 0.0589 |
| V | 3.99 | 2.00 | −2.939 | **0.1109** | [−3.145, −2.724] | 0.0555 |
| RH | 1.70 | 1.30 | −2.310 | 0.0726 | [−2.453, −2.164] | 0.0557 |
| AP | 1.43 | 1.20 | +0.286 | 0.0642 | [+0.159, +0.416] | 0.0536 |

Bootstrap correlation between the AT and V weights: **−0.830**.

**Ridge path (four-input model)**

| λ | Val RMSE | β_AT | β_V | β_AP | β_RH |
|---|---|---|---|---|---|
| 0 (least squares) | 4.7388 | −14.859 | −2.939 | +0.286 | −2.310 |
| 10⁻³ | 4.7376 | −14.778 | −2.988 | +0.303 | −2.282 |
| 10⁻² | **4.7370** | −14.116 | −3.385 | +0.444 | −2.043 |
| 10⁻¹ | 5.0075 | −10.590 | −5.147 | +1.236 | −0.711 |
| 1 | 7.5284 | −5.382 | −4.599 | +2.012 | **+1.062** |
| 10 | 14.2045 | −1.327 | −1.213 | +0.683 | +0.500 |

**Bootstrap std, least squares → Ridge (λ = 0.1):** AT 0.144 → 0.096, V 0.111 → 0.071, AP 0.064 → 0.061, RH 0.073 → 0.059. The mean AT weight is shrunk from −14.86 to −10.59.

**Findings**
1. **P6 confirmed.** The AT and V weights vary most across resamples, and the ordering AT > V > RH > AP matches the VIF ordering exactly. Dividing each spread by √VIF gives almost the same number for every input (0.054–0.059): the theory (§4.6) predicts this, and the data agrees closely.
2. **But the instability is small in practice.** The AT weight's 95 % interval spans about ±2 % of its value. With 6,698 rows, even a VIF of 6 leaves the weights well determined. P6 is right about the direction of the effect, but the effect is modest.
3. **The AT and V weights trade off against each other** (bootstrap correlation −0.83). When a resample attributes more of the loss to AT, it attributes less to V. That's exactly the poorly determined "AT up, V down" direction from §4.4.
4. **Ridge reduces variance by adding bias.** At λ = 0.1 the weight spread drops by about a third, but the weights are pulled far from their least-squares values and validation RMSE rises from 4.74 to 5.01 MW. Here, the added bias costs more than the variance reduction saves.
5. **Strong shrinkage brings back the Simpson's paradox.** As λ grows, the Ridge weights head toward the direction of the *raw* correlations ($Z^\top\mathbf y$). At λ = 1, RH turns **positive** (+1.06) and AP grows, matching the misleading one-at-a-time correlations from Step 1.3. Heavy regularisation throws away the "holding the others fixed" information that multivariable regression provides.
6. **For this model, Ridge offers essentially nothing:** the best λ (10⁻²) improves validation RMSE by 0.002 MW.

## E08 — Ridge on polynomial models (Step 2.7)

Polynomial features built from standardised inputs (Step 2.6), then **re-standardised** (training statistics) so the penalty treats every feature equally. λ chosen from 33 values (10⁻⁷ to 10¹) on validation.

| Degree | Parameters | Least squares val RMSE | Best λ | Ridge val RMSE | Ridge train RMSE |
|---|---|---|---|---|---|
| 1 | 5 | 4.739 | 5.6 × 10⁻³ | 4.735 | 4.538 |
| 2 | 15 | 4.473 | 5.6 × 10⁻³ | 4.467 | 4.228 |
| 3 | 35 | 4.376 | 1.0 × 10⁻³ | 4.376 | 4.112 |
| 5 | 126 | 4.267 | 1.0 × 10⁻⁴ | **4.260** | 3.929 |
| 6 | 210 | 4.273 | 1.8 × 10⁻⁵ | 4.265 | 3.846 |

**Findings**
1. **Ridge improves every degree by less than 0.01 MW.** The best λ is small in every case, and validation error only rises from λ ≈ 10⁻² upward.
2. **Overfitting at these sizes is mild.** With 6,698 training rows and at most 210 parameters, least squares isn't badly overfitting. The widening train/validation gap seen in E06 is real but small, and Ridge can't recover much from it.
3. **Degree still matters far more than λ:** going from d = 1 to d = 5 is worth about 0.47 MW; tuning λ is worth less than 0.01 MW.
4. **Conclusion for this dataset:** regularisation is a safeguard, not a source of accuracy. Its value here is diagnostic: it confirmed that the weights are stable (E07) and that the polynomial models aren't fitting mostly noise (E08).

---

## E09 — Lasso, four-input linear model (Step 2.8)

**Script:** `scripts/lasso_regression.py` · **Solver:** coordinate descent with soft-thresholding, warm-started along 40 λ values from λ_max down to 10⁻⁴·λ_max · **Tolerance:** max weight change < 10⁻⁷ per sweep, at most 5,000 sweeps
**Theory:** mathematical_foundations.md §5 · **Figure:** `reports/figures/09_lasso_regression.png`

![Lasso regression](../reports/figures/09_lasso_regression.png)

λ_max = 16.2383, equal in size to the covariance of z_AT with PE (−16.2383), as §5.4 predicts.

**Order in which features enter as λ decreases:** AT (λ = 12.82) → V (6.31) → AP (1.21) → RH (0.95).

| λ | Non-zero | Val RMSE | w_AT | w_V | w_AP | w_RH | KKT violation |
|---|---|---|---|---|---|---|---|
| 16.24 | 0 | 16.990 | 0 | 0 | 0 | 0 | 0 |
| 4.99 | 2 | 7.201 | −10.051 | −1.421 | 0 | 0 | 6.8 × 10⁻⁸ |
| 1.53 | 2 | 5.344 | −11.923 | −3.293 | 0 | 0 | 5.7 × 10⁻⁸ |
| 0.470 | 4 | 4.835 | −13.591 | −3.235 | +0.222 | −1.240 | 6.5 × 10⁻⁸ |
| 0.144 | 4 | 4.746 | −14.470 | −3.030 | +0.267 | −1.982 | 7.6 × 10⁻⁸ |
| 0.0136 | 4 | **4.7385** | −14.822 | −2.947 | +0.285 | −2.279 | 6.7 × 10⁻⁸ |
| 0.0016 | 4 | 4.7387 | −14.854 | −2.940 | +0.286 | −2.307 | 7.5 × 10⁻⁸ |
| least squares | 4 | 4.7388 | −14.859 | −2.939 | +0.286 | −2.310 | — |

**Findings**
1. **The implementation is verified:** the KKT conditions hold to within 10⁻⁷, and as λ → 0 the weights converge to the least-squares solution.
2. **The entry order is a ranking of usefulness:** AT first (the strongest correlation with PE), then V. A two-input model (AT + V, λ = 1.53) already reaches 5.34 MW, better than AT alone (E02, 5.59).
3. **AP enters before RH** even though RH's partial effect is larger in the final model. Lasso enters whichever feature best explains the *current* residual at each λ, so the order depends on what's already in the model.
4. **No accuracy gain:** the best Lasso (4.7385) equals least squares (4.7388). With 4 inputs and 6,698 rows, nothing needs removing.

## E10 — Lasso, degree-5 polynomial (125 candidate terms) (Step 2.8)

Polynomial features from standardised inputs, re-standardised with training statistics. Same path settings as E09. The path took 92 s.

| λ | Non-zero terms | Train RMSE | Val RMSE | KKT violation | Sweeps |
|---|---|---|---|---|---|
| 16.24 | 1* | 17.110 | 16.990 | 1 × 10⁻¹⁴ | 1 |
| 3.937 | 2 | 6.404 | 6.488 | 5 × 10⁻⁸ | 45 |
| 0.954 | 4 | 4.711 | 4.912 | 6 × 10⁻⁸ | 45 |
| 0.470 | 6 | 4.415 | 4.634 | 7 × 10⁻⁸ | 69 |
| 0.231 | 13 | 4.285 | 4.524 | 8 × 10⁻⁸ | 57 |
| 0.114 | 26 | 4.186 | 4.428 | 7 × 10⁻⁸ | 176 |
| 0.0561 | 30 | 4.122 | 4.361 | 8 × 10⁻⁸ | 447 |
| 0.0276 | 47 | 4.075 | 4.326 | 7 × 10⁻⁸ | 1,783 |
| 0.0136 | 54 | 4.038 | 4.299 | 1 × 10⁻⁷ | 734 |
| 0.0067 | 73 | 4.008 | 4.289 | 1 × 10⁻⁷ | 2,427 |
| 0.0033 | 88 | 3.972 | 4.277 | **1 × 10⁻⁵** | 5,000 (cap) |
| 0.0016 | 101 | 3.953 | **4.269** | **7 × 10⁻⁵** | 5,000 (cap) |

\*At λ = λ_max exactly, the first weight is at the threshold, so the count shows 1 while the fit is still the mean.

- **Best validation:** 4.269 MW with 101 of 125 terms (λ = 0.0016). Least-squares degree 5 (E06) gave 4.267, and Ridge (E08) 4.260.
- **Sparsest model within 1 % of the best:** **4.304 MW with 51 terms** (λ = 0.0172).
- The 10 largest weights in that 51-term model (MW per 1 std of the term): AT −13.45, V −3.95, **AT² +1.95**, RH −1.75, AP +1.55, AP² −1.17, AT·V² −1.15, AT²·V·AP −0.88, AT⁵ +0.86, AT·V⁴ +0.80. The other 41 terms each have |weight| < 0.75 MW.

**Findings**
1. **Convergence slows sharply as λ shrinks.** With strongly correlated polynomial columns (cond(X) about 5,000), each coordinate update undoes part of another's. The last two λ values reached the 5,000-sweep cap, with KKT violations of 1–7 × 10⁻⁵ (under 5 % of λ). Those fits are close to optimal but not exact; their validation scores are within 0.01 MW of the converged neighbours.
2. **The terms the data needs first are the physically sensible ones:** AT, V, AT², RH, AP. The first 6 terms already reach 4.63 MW.
3. **A hand-picked model can beat automatic selection.** E05 (4 inputs + AT², 5 terms, chosen from the residual analysis in Step 2.4) scores **4.535 MW**. Lasso's 6-term model scores **4.634 MW**. Part of the gap is Lasso's shrinkage: at large λ it shrinks the weights it keeps, which costs accuracy. Domain knowledge got there with fewer terms.
4. **Beyond about 30 terms, the selected high-order terms aren't interpretable** (e.g. AT²·V·AP, AT·V⁴). With highly correlated candidates, Lasso keeps one of each similar group fairly arbitrarily (§5.6). They improve validation RMSE by only about 0.06 MW in total.
5. **Regularisation summary for Phase 2:** neither Ridge nor Lasso improves accuracy meaningfully on this dataset (each < 0.01 MW). Their value here was diagnostic: they showed the weights are stable, that a few terms carry nearly all the predictive power, and how much the remaining terms are worth.

**Validation leaderboard (Phase 2)**

| Model | Terms | Val RMSE (MW) |
|---|---|---|
| E01 Mean baseline | 0 | 16.990 |
| E02 Linear, AT only | 1 | 5.587 |
| E03/E04 Linear, 4 inputs (normal eq. = gradient descent) | 4 | 4.739 |
| E05 Linear + AT² | 5 | 4.535 |
| E10 Lasso, degree 5, sparse | 51 | 4.304 |
| E06 Polynomial degree 3 | 34 | 4.376 |
| E06 Polynomial degree 5 | 125 | 4.267 |
| E08 Ridge, degree 5 | 125 | **4.260** |

---

# Phase 3 — Classical machine learning

## E11 — 5-fold cross-validation of polynomial degree (Step 3.1)

**Script:** `scripts/cross_validation.py` · **Data:** training set only (6,698 rows), 5 folds (1,340 / 1,340 / 1,340 / 1,339 / 1,339), seed 42 · **Within each fold:** standardise → polynomial features → least squares, with the standardiser fitted on that fold's fitting rows only
**Theory:** mathematical_foundations.md §6 · **Figure:** `reports/figures/10_cv_polynomial_degree.png`
**First library use:** scikit-learn 1.9.1 (pinned), used only to cross-check the from-scratch implementation.

![CV polynomial degree](../reports/figures/10_cv_polynomial_degree.png)

**Held-out RMSE per fold (MW)**

| Degree | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SD | SE |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.527 | 4.499 | 4.441 | 4.641 | 4.574 | 4.536 | 0.076 | 0.034 |
| 2 | 4.234 | 4.219 | 4.186 | 4.286 | 4.250 | 4.235 | 0.037 | 0.017 |
| 3 | 4.162 | 4.105 | 4.063 | 4.184 | 4.169 | 4.137 | 0.051 | 0.023 |
| 4 | 4.098 | 4.089 | 4.057 | 4.159 | 4.113 | 4.103 | 0.037 | 0.017 |
| **5** | 4.053 | 4.033 | 4.020 | 4.036 | 4.004 | **4.029** | 0.018 | 0.008 |
| 6 | 4.010 | 3.995 | 3.950 | **4.322** | 4.007 | 4.057 | 0.150 | 0.067 |

**Paired differences against degree 3** (δ = RMSE_d − RMSE_3 on the same fold)

| Degree | Mean δ (MW) | SE of δ | \|mean\| / SE | Folds where d beats 3 |
|---|---|---|---|---|
| 1 | +0.3995 | 0.0157 | 25.4 | 0 of 5 |
| 2 | +0.0983 | 0.0098 | 10.0 | 0 of 5 |
| 4 | −0.0335 | 0.0114 | 2.9 | 5 of 5 |
| **5** | **−0.1077** | 0.0229 | **4.7** | **5 of 5** |
| 6 | −0.0799 | 0.0554 | 1.4 | 4 of 5 |

**One-standard-error rule:** the best mean is degree 5 (4.029 ± 0.008). The simplest degree within one SE (≤ 4.037) is **degree 5** itself.

**Check against scikit-learn:** `StandardScaler → PolynomialFeatures → LinearRegression` on the same folds matches the from-scratch result for every degree and fold, to within 3 × 10⁻¹².

**Findings**
1. **Q7 refuted.** The prediction was that the fold-to-fold spread for degrees 3–6 would be larger than the differences between them. It isn't. Degree 5 beats degree 3 on **every one of the 5 folds**, by 0.108 MW on average (4.7 SE). The Phase 2 differences were small but **real**.
2. **Why the single split looked uncertain:** a single validation score has no error bar. Paired comparison on the same folds removes the fold-difficulty effect (one fold is simply harder for every model), and the SE of the difference (0.023) is much smaller than the spread of either model alone.
3. **Degree 6 is unstable.** It's best on 4 folds but jumps to 4.322 MW on fold 4. That's the variance side of the bias–variance trade-off: with 209 features, one unlucky fold can produce a poor fit. Its SD (0.150) is 8× that of degree 5.
4. **Degree 5 is selected** as the polynomial reference model for Phase 3. It has the lowest mean, the smallest spread, and passes the one-SE rule.
5. **The CV RMSE for degree 5 (4.03 MW) is lower than its validation RMSE (4.27 MW).** The validation set contains the three largest cold-weather misses (−31 to −43 MW in the linear model, Step 2.4). Squared errors that large weigh heavily in a set of 1,435 rows. This is plausible but not proven: the training folds also contain unusual hours. It's a reminder that one fixed split can be easier or harder than average.

**Phase 3 predictions**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q7 | CV spread for degrees 3–6 larger than their differences | d5 beats d3 on 5/5 folds by 4.7 SE | ❌ **Refuted** |

## E12 — Regression tree (Step 3.2)

**Script:** `scripts/decision_tree.py` · **Implementation:** from scratch (SSE splits with running sums), checked against `sklearn.tree.DecisionTreeRegressor`. The CV sweep uses scikit-learn on the **same 5 folds as E11**.
**Inputs:** raw (trees don't need standardisation) · **Theory:** mathematical_foundations.md §7 · **Figures:** `11_decision_tree.png`, `12_tree_depth3.png`

![Decision tree](../reports/figures/11_decision_tree.png)
![Depth-3 tree](../reports/figures/12_tree_depth3.png)

**From scratch vs scikit-learn (fitted on train, scored on validation)**

| Depth | Leaves | Ours, val RMSE | scikit-learn, val RMSE | Max \|prediction difference\| |
|---|---|---|---|---|
| 1 | 2 | 9.1566 | 9.1566 | 4 × 10⁻¹³ |
| 2 | 4 | 6.5503 | 6.5503 | 1 × 10⁻¹² |
| 3 | 8 | 5.4119 | 5.4119 | 6 × 10⁻¹³ |
| 5 | 32 | 4.7141 | 4.7141 | 5 × 10⁻¹³ |
| 8 | 251 | 4.2274 | 4.2261 | 3.9 MW |
| 12 | 1,877 | 4.4756 | 4.5368 | 12 MW |

Identical up to depth 5. The differences at depth 8 were traced node by node. Apart from tiny threshold differences (scikit-learn stores the data as 32-bit floats inside the tree), **every genuine difference is an exact tie**: in nodes of 2–9 rows, two different features give the **same** SSE reduction (difference 0.0), because they split those few rows identically. Our code takes the first feature; scikit-learn checks features in random order. Both trees are equally optimal on the training data, but they route new hours differently.

**Choosing depth by 5-fold CV (training set)**

| Depth | Leaves | Train RMSE | CV RMSE | CV SE |
|---|---|---|---|---|
| 1 | 2 | 8.978 | 9.006 | 0.102 |
| 3 | 8 | 5.079 | 5.149 | 0.056 |
| 5 | 32 | 4.289 | 4.443 | 0.062 |
| 6 | 64 | 3.981 | 4.245 | 0.041 |
| **7** | 128 | 3.704 | **4.210** | 0.052 |
| 8 | 251 | 3.400 | 4.291 | 0.091 |
| 10 | 810 | 2.723 | 4.298 | 0.077 |
| 12 | 1,878 | 2.051 | 4.403 | 0.068 |
| 15 | 4,070 | 1.152 | 4.663 | 0.077 |
| 20 | 6,195 | 0.349 | 4.721 | 0.079 |

**Alternative control, minimum leaf size (no depth limit)**

| min_samples_leaf | Leaves | Train RMSE | CV RMSE |
|---|---|---|---|
| 1 | 6,656 | 0.000 | 4.709 |
| 5 | 1,080 | 2.458 | 4.131 |
| 10 | 520 | 3.051 | 4.117 |
| **20** | 255 | 3.491 | **4.114** |
| 40 | 128 | 3.821 | 4.194 |
| 80 | 65 | 4.054 | 4.312 |

**Q1: the best tree vs the degree-5 polynomial**

| Model | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|
| Tree, depth 7 | 4.210 | 4.330 | 3.143 | 0.9350 |
| Tree, min_samples_leaf 20 | 4.114 | — | — | — |
| **Polynomial, degree 5** | **4.029** | **4.267** | 3.113 | 0.9369 |

Paired CV difference, depth-7 tree − polynomial: **+0.181 MW** (SE 0.055). The tree is worse on **5 of 5 folds**.

**Feature importance (depth-7 tree):** AT 91.1 %, V 7.7 %, AP 0.7 %, RH 0.5 %.

**Findings**
1. **Q1 confirmed.** The best single tree doesn't beat the degree-5 polynomial: 0.18 MW worse in CV for depth 7, worse on every fold. The best tree tuned by leaf size (4.114) is also worse on average, by 0.085 MW.
2. **This is the textbook overfitting curve.** Training error falls steadily to 0.35 MW at depth 20, while CV error is lowest at depth 7 and then rises. A fully grown tree (one row per leaf) memorises the training set and scores 4.7 MW in CV.
3. **Limiting leaf size works better than limiting depth** (4.114 vs 4.210). A depth limit stops every branch at the same level, but some regions of the data need finer splits than others. A leaf-size limit lets data-rich regions split further.
4. **Why the tree loses:** PE depends on AT smoothly and almost linearly. A tree approximates that slope with a staircase (right panel of figure 11). Each step adds a small error, and making the steps finer costs variance. The polynomial represents the slope directly.
5. **Deep trees chase individual hours.** In the depth-10 AT-only tree, the downward spikes near 3.5 °C and 8.7 °C are leaves fitted to single unusually low-output hours. These are the kind of "probably not at full load" points identified in Step 2.4.
6. **The depth-3 tree is readable engineering:** the first three questions are almost all about AT, and the only other split is V ≤ 66.2 on warm days. That matches the Phase 1 ranking, with AT dominant and V second.
7. **Importance is highly concentrated (AT 91 %).** This describes the tree's splits on training data. Note that AT and V are correlated, so a split on AT also captures part of V's effect.

**Phase 3 predictions**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | A single tree won't beat the degree-5 polynomial | Depth 7: +0.181 MW in CV, worse on 5/5 folds; val 4.330 vs 4.267 | ✅ Confirmed |
| Q7 | CV spread for degrees 3–6 larger than their differences | d5 beats d3 on 5/5 folds by 4.7 SE | ❌ Refuted |

## E13 — Bagging and Random Forest (Step 3.3)

**Script:** `scripts/random_forest.py` (about 1 minute) · **Bagging:** from scratch (bootstrap + scikit-learn trees + averaging + OOB bookkeeping) · **Random Forest:** `sklearn.ensemble.RandomForestRegressor`, 300 trees, seed 42, tuned by 5-fold CV on the **same folds as E11**
**Theory:** mathematical_foundations.md §8 · **Figure:** `reports/figures/13_random_forest.png`

![Random Forest](../reports/figures/13_random_forest.png)

**Bagging from scratch (300 fully grown trees)**

| Quantity | Value |
|---|---|
| Share of rows left out of each bootstrap | 0.368 (theory: 1/e = 0.368) |
| OOB RMSE after 1 / 10 / 50 / 100 / 300 trees | 4.872 / 3.964 / 3.436 / 3.387 / **3.343** |
| Val RMSE: one deep tree → bag of 300 | 4.881 → **3.641** |
| scikit-learn bagging (`max_features` = all), same settings | OOB 3.343, val 3.641 |

The from-scratch and scikit-learn bags use different random draws, so exact agreement isn't expected. Agreement to 3 decimals shows that 300 trees make the result stable.

**Average correlation between individual trees' validation errors (ρ in §8.1):** bagging 0.518, Random Forest with 2 features per split 0.483.

**Tuning (5-fold CV RMSE, MW; SE ≈ 0.03 throughout)**

| max_features \ min_samples_leaf | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| 1 | 3.426 | 3.524 | 3.745 | 3.966 |
| **2** | **3.331** | 3.370 | 3.530 | 3.687 |
| 3 | 3.397 | 3.421 | 3.549 | 3.690 |
| 4 (bagging) | 3.438 | 3.456 | 3.575 | 3.712 |

**Chosen forest:** max_features = 2, min_samples_leaf = 1, 300 trees.

| Model | Train RMSE | OOB RMSE | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|---|---|
| **Random Forest** | 1.187 | 3.238 | **3.331** | **3.544** | 2.343 | 0.9565 |
| Polynomial, degree 5 | 3.921 | — | 4.029 | 4.267 | 3.113 | 0.9369 |

Paired CV difference, forest − polynomial: **−0.698 MW** (SE 0.031). The forest is better on **5 of 5 folds**.

**Feature importance (chosen forest)**

| Feature | Impurity share (train) | Permutation: val RMSE increase when shuffled |
|---|---|---|
| AT | 60.0 % | 13.67 ± 0.22 MW |
| V | 32.4 % | 4.55 ± 0.13 MW |
| AP | 5.6 % | 0.93 ± 0.06 MW |
| RH | 2.1 % | 0.73 ± 0.04 MW |

**The three cold-weather hours (validation set)**

| row_id | AT | Actual | Forest | Error | Polynomial | Error |
|---|---|---|---|---|---|---|
| 7664 | 7.14 | 435.58 | 483.77 | **−48.19** | 482.67 | −47.09 |
| 3383 | 6.22 | 443.73 | 485.57 | **−41.84** | 485.87 | −42.14 |
| 7398 | 7.06 | 448.97 | 485.13 | **−36.16** | 482.92 | −33.95 |

Val RMSE without these 3 hours: forest **2.972**, polynomial 3.828.

**Findings**
1. **Q2 confirmed, by a wide margin.** The Random Forest cuts CV RMSE by 0.70 MW (17 %) compared with the best polynomial, on every fold (22 SE). That's the largest improvement since adding AT² in Phase 2.
2. **Averaging turns a weak model into a strong one.** One deep tree scores 4.88 MW on validation; the average of 300 scores 3.64. Most of the gain comes in the first ~50 trees, after which the OOB curve flattens. That's the $\rho\sigma^2$ floor from §8.1: adding trees can't remove the error that all trees share.
3. **Q3 confirmed:** train RMSE 1.19 vs CV 3.33, a gap of 2.1 MW (the polynomial's gap is 0.1). **A large train/CV gap doesn't by itself mean a bad model:** the forest nearly memorises the training rows, yet it still generalises better than anything before it. Only held-out error can judge generalisation.
4. **Random feature subsets help, modestly.** max_features = 2 beats plain bagging (3.331 vs 3.438). The error correlation between trees drops only from 0.52 to 0.48, because AT is so dominant that most trees still find it within a couple of splits. max_features = 1 is too restrictive: each tree becomes too weak.
5. **Q4 confirmed.** The three cold-weather hours are missed by 36–48 MW by **both** the forest and the polynomial: about 480 MW predicted, 436–449 MW delivered. No model using these four inputs can see whatever reduced the output. On the other 1,432 validation hours, the forest's RMSE is 2.97 MW.
6. **Q5 confirmed:** AT first and V second on both importance measures. Shuffling AT raises validation RMSE by 13.7 MW; shuffling V by 4.6 MW.
7. **V matters more to the forest than to the single tree** (impurity share 32 % vs 7.7 %; 4.6 MW by permutation). One possible reason, not proven: V takes a small number of common values (the stripes in Step 1.2, which may correspond to condenser operating states), and trees can model such region-like structure directly, while a smooth polynomial can't.

**Validation leaderboard (all models so far)**

| Model | CV RMSE | Val RMSE |
|---|---|---|
| Mean baseline | — | 16.990 |
| Linear, 4 inputs | 4.536 | 4.739 |
| Single tree (depth 7) | 4.210 | 4.330 |
| Polynomial degree 5 | 4.029 | 4.267 |
| **Random Forest** | **3.331** | **3.544** |

**Phase 3 predictions**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | A single tree won't beat the degree-5 polynomial | +0.181 MW in CV, worse on 5/5 folds | ✅ Confirmed |
| Q2 | RF / XGBoost will beat 4.26 MW | RF: val 3.544, CV 3.331 (−0.70 MW vs polynomial, 5/5 folds) | ✅ Confirmed for RF (XGBoost pending) |
| Q3 | Tree ensembles show a much larger train/val gap | RF train 1.19 vs CV 3.33 (polynomial gap 0.11) | ✅ Confirmed |
| Q4 | All models miss the 3 cold hours by > 25 MW | RF −48, −42, −36 MW | ✅ Confirmed so far |
| Q5 | Importance: AT first, V second | Impurity and permutation both rank AT > V > AP > RH | ✅ Confirmed |
| Q7 | CV spread for degrees 3–6 larger than their differences | d5 beats d3 on 5/5 folds by 4.7 SE | ❌ Refuted |

## E14 — Gradient boosting and XGBoost (Step 3.4)

**Script:** `scripts/gradient_boosting.py` (about 9 minutes, mostly the XGBoost grid) · **Boosting:** from scratch (residual fitting with scikit-learn trees), checked against `GradientBoostingRegressor` · **XGBoost:** 3.4.1 (pinned), tuned with `xgboost.cv` on the **same 5 folds as E11**, up to 5,000 rounds, early stopping after 200 rounds without improvement
**Theory:** mathematical_foundations.md §9 · **Figure:** `reports/figures/14_gradient_boosting.png`

![Gradient boosting](../reports/figures/14_gradient_boosting.png)

**From scratch vs scikit-learn (fitted on train, scored on validation)**

| Trees | η | Depth | Ours | scikit-learn | Max \|prediction difference\| |
|---|---|---|---|---|---|
| 50 | 0.1 | 3 | 4.2397 | 4.2397 | 3 × 10⁻¹³ |
| 200 | 0.1 | 3 | 3.9593 | 3.9601 | 1.0 MW |
| 200 | 0.3 | 4 | 3.5007 | 3.5008 | 3.0 MW |

Traced for the 200-tree, η = 0.1 case: the two are identical for the first 105 trees (training predictions agree to 6 × 10⁻¹³). Tree 106 differs at one node of **4 rows**, where RH ≤ 35.67 (ours) and AP ≤ 1006.575 (scikit-learn) give **the same partition and the same gain** (17.4911). It's the same exact-tie effect found in E12. Every later tree is then fitted to slightly different residuals.

**Learning curves (fit on folds 2–5, scored on fold 1; depth-4 trees, from scratch)**

| η | Best held-out RMSE | At tree | After 1,500 trees: train / held-out |
|---|---|---|---|
| 1.0 | 4.171 | 47 | 0.008 / 4.501 |
| 0.3 | 3.286 | 657 | 0.273 / 3.323 |
| 0.1 | **3.228** | 1,169 | 1.162 / 3.241 |

**XGBoost tuning (5-fold CV RMSE, MW; rounds chosen by early stopping)**

| max_depth | η = 0.03, subsample 0.8 | η = 0.03, 1.0 | η = 0.1, 0.8 | η = 0.1, 1.0 |
|---|---|---|---|---|
| 3 | 3.259 (5000*) | 3.302 (5000*) | 3.245 (3109) | 3.238 (2687) |
| 4 | 3.150 (5000*) | 3.197 (5000*) | 3.171 (1708) | 3.186 (1574) |
| **6** | **3.085 (2306)** | 3.143 (2144) | 3.145 (832) | 3.139 (730) |
| 8 | 3.112 (1634) | 3.186 (1669) | 3.158 (384) | 3.178 (547) |

\*Hit the 5,000-round limit while still improving slightly. These four settings might score a little lower with more rounds; the chosen depth-6 setting stopped well before the limit.

**Chosen XGBoost:** max_depth 6, η 0.03, subsample 0.8, 2,306 trees. The number of rounds was picked on the same folds it's scored on, so the CV figure is slightly optimistic; the validation score below has no such bias.

| Model | Train RMSE | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|---|
| **XGBoost** | 0.926 | **3.085** | **3.422** | 2.165 | 0.9594 |
| Random Forest | 1.187 | 3.331 | 3.544 | 2.343 | 0.9565 |
| Polynomial, degree 5 | 3.921 | 4.029 | 4.267 | 3.113 | 0.9369 |

Paired CV differences (same folds): XGBoost − Random Forest **−0.246 MW** (SE 0.024, better on 5/5 folds). XGBoost − polynomial **−0.944 MW** (SE 0.036, 5/5 folds).

**Feature importance (XGBoost)**

| Feature | Total-gain share | Permutation: val RMSE increase |
|---|---|---|
| AT | 89.7 % | 17.05 ± 0.24 MW |
| V | 6.6 % | 3.52 ± 0.11 MW |
| AP | 2.1 % | 1.10 ± 0.04 MW |
| RH | 1.6 % | 0.86 ± 0.04 MW |

**The three cold-weather hours (validation)**

| row_id | AT | Actual | XGBoost | Error | RF | Error |
|---|---|---|---|---|---|---|
| 7664 | 7.14 | 435.58 | 483.67 | −48.09 | 483.77 | −48.19 |
| 3383 | 6.22 | 443.73 | 486.06 | −42.33 | 485.57 | −41.84 |
| 7398 | 7.06 | 448.97 | 485.02 | −36.05 | 485.13 | −36.16 |

Val RMSE without these 3 hours: XGBoost **2.821**, RF 2.972.

**Findings**
1. **Q2 confirmed for XGBoost**, and it's the new best: CV 3.085, val 3.422. It beats the Random Forest by 0.25 MW and the polynomial by 0.94 MW, on every fold.
2. **The learning rate matters a lot.** With η = 1.0 (each tree fixes the whole remaining error), the held-out error is lowest after 47 trees (4.17) and then rises while training error goes to 0: classic overfitting. With η = 0.1, it reaches 3.23 and is still almost flat after 1,500 trees. Small steps let many trees each contribute a little, so no single tree fits the noise.
3. **Boosting needs early stopping; a forest doesn't.** Compare the η = 1.0 curve with the forest's OOB curve in E13, which never rises.
4. **The optimum is moderately deep trees (depth 6)** with a small learning rate and row subsampling. Subsampling 0.8 helped in 5 of the 8 depth/η combinations, consistent with its variance-reducing role (§9.4).
5. **Q3 confirmed:** train RMSE 0.93 vs CV 3.09.
6. **Q4 confirmed:** XGBoost misses the three cold hours by 36–48 MW, almost exactly as much as the Random Forest and the polynomial. **Three very different model families agree on these predictions to within about 2 MW**, which strongly suggests that something outside the four inputs (most plausibly part-load operation) explains these hours. It isn't a modelling failure.
7. **Q5 confirmed:** AT, then V, on both measures.
8. **Feature importance depends on the model.** V gets 32 % of the impurity share in the Random Forest but only 6.6 % of the gain in XGBoost. The forest's max_features = 2 often forces trees to split on V when AT isn't available; XGBoost uses AT whenever it helps most. Permutation importance on held-out data is more comparable across models: V costs 4.6 MW (RF) and 3.5 MW (XGBoost) when shuffled.

**Cross-validated leaderboard (same 5 folds for every model)**

| Model | CV RMSE | Val RMSE |
|---|---|---|
| Linear, 4 inputs | 4.536 | 4.739 |
| Single tree (depth 7) | 4.210 | 4.330 |
| Polynomial degree 5 | 4.029 | 4.267 |
| Random Forest | 3.331 | 3.544 |
| **XGBoost** | **3.085** | **3.422** |

**Phase 3 predictions**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | A single tree won't beat the degree-5 polynomial | +0.181 MW in CV, worse on 5/5 folds | ✅ Confirmed |
| Q2 | RF / XGBoost will beat 4.26 MW | RF val 3.544; XGBoost val 3.422 | ✅ Confirmed |
| Q3 | Tree ensembles show a much larger train/val gap | RF 1.19 vs 3.33; XGBoost 0.93 vs 3.09 | ✅ Confirmed |
| Q4 | All models miss the 3 cold hours by > 25 MW | Polynomial, RF and XGBoost: 34–48 MW | ✅ Confirmed so far |
| Q5 | Importance: AT first, V second | RF and XGBoost, both measures | ✅ Confirmed |
| Q6 | SVR within ±0.2 MW of the polynomial | — | ⏳ Step 3.5 |
| Q7 | CV spread for degrees 3–6 larger than their differences | d5 beats d3 on 5/5 folds by 4.7 SE | ❌ Refuted |

## E15 — Kernel ridge and Support Vector Regression (Step 3.5)

**Script:** `scripts/kernel_methods.py` (about 3–4 minutes) · **Kernel ridge:** from scratch (RBF kernel matrix + Cholesky solve), checked against `sklearn.kernel_ridge.KernelRidge` · **SVR:** `sklearn.svm.SVR` (libsvm) · **CV:** 5 folds, the **same folds as E11**, inputs standardised inside each fold
**Theory:** mathematical_foundations.md §10 · **Figure:** `reports/figures/15_kernel_methods.png`

![Kernel methods](../reports/figures/15_kernel_methods.png)

**From scratch vs scikit-learn (γ = 0.5, λ = 0.1; 6,698 × 6,698 kernel matrix):** val RMSE 4.1845 for both; max prediction difference 3.9 × 10⁻¹². The solve took 2.0 s.

**Kernel ridge, 5-fold CV RMSE (MW)**

| γ \ λ | 0.001 | 0.01 | 0.1 | 1 |
|---|---|---|---|---|
| 0.1 | 3.961 | 4.004 | 4.064 | 4.109 |
| 0.3 | 3.881 | 3.910 | 3.940 | 4.014 |
| **1** | 4.102 | 3.863 | **3.850** | 3.966 |
| 3 | 5.060 | 4.157 | 3.901 | 4.097 |

**SVR (ε = 1 MW), 5-fold CV RMSE (MW)**

| C \ γ | 0.1 | 0.3 | 1 |
|---|---|---|---|
| 10 | 4.110 | 4.009 | 3.940 |
| **100** | 4.069 | 3.964 | **3.854** |
| 1000 | 4.014 | 3.949 | 3.935 |

**SVR ε sweep (C = 100, γ = 1)**

| ε (MW) | CV RMSE | Support vectors (full training set) |
|---|---|---|
| 0.25 | 3.879 | 6,240 (93 %) |
| 0.5 | 3.864 | 5,793 (86 %) |
| **1.0** | **3.854** | 4,884 (73 %) |
| 2.0 | 3.866 | 3,527 (53 %) |
| 4.0 | 3.952 | 1,812 (27 %) |

**Comparison (same folds)**

| Model | Train RMSE | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|---|
| Kernel ridge (RBF, γ 1, λ 0.1) | 3.493 | 3.850 | 4.094 | 2.865 | 0.9419 |
| SVR (RBF, C 100, γ 1, ε 1) | 3.494 | 3.854 | 4.108 | 2.774 | 0.9415 |
| Polynomial, degree 5 | 3.921 | 4.029 | 4.267 | 3.113 | 0.9369 |
| XGBoost (E14 settings) | 0.926 | 3.085 | 3.422 | 2.165 | 0.9594 |

Paired CV differences: kernel ridge − polynomial **−0.179 MW** (SE 0.018, 5/5 folds). SVR − polynomial **−0.175 MW** (SE 0.016, 5/5 folds). Kernel ridge − XGBoost **+0.766 MW** (SE 0.037, 0/5 folds). SVR − XGBoost **+0.769 MW** (SE 0.034, 0/5 folds).

The XGBoost scores in this script come from refitting with the E14 settings, and they reproduce E14 exactly (CV 3.085, val 3.422).

**The three cold-weather hours (validation): error = actual − predicted (MW)**

| row_id | Actual | Kernel ridge | SVR | Polynomial | XGBoost |
|---|---|---|---|---|---|
| 7664 | 435.58 | −45.74 | −46.82 | −47.09 | −48.09 |
| 3383 | 443.73 | −41.56 | −41.84 | −42.14 | −42.33 |
| 7398 | 448.97 | −33.46 | −33.46 | −33.95 | −36.05 |

Val RMSE without these 3 hours: kernel ridge 3.654, SVR 3.658, polynomial 3.828, XGBoost 2.821.

**Findings**
1. **Q6 confirmed, narrowly.** SVR is 0.175 MW better than the degree-5 polynomial in CV and 0.159 MW better on validation, inside the predicted ±0.2 MW. It's **consistently** better, though (5/5 folds, about 11 SE), so "competitive" understates it slightly: the RBF kernel is a modestly better smooth function class than a degree-5 polynomial here.
2. **Kernel ridge and SVR are essentially tied** (3.850 vs 3.854 CV). They use the same kernel and differ only in the loss (squared vs ε-insensitive). SVR has a slightly lower MAE (2.774 vs 2.865) and a slightly higher RMSE, as expected: its linear penalty gives large errors less weight in fitting.
3. **The bias–variance trade-off in two hyperparameters.** In the kernel ridge grid, a small γ (broad, smooth kernels) underfits, while γ = 3 with almost no regularisation (λ = 0.001) overfits badly (5.06 MW). The best results lie along a diagonal: more local kernels need more regularisation.
4. **ε controls sparsity much more than accuracy.** Going from ε = 0.25 to 2 MW changes CV RMSE by only 0.013 MW but cuts the support vectors from 93 % to 53 % of the rows. At ε = 4 MW (wider than a typical error), accuracy starts to fall.
5. **All smooth models trail the tree ensembles by about 0.77 MW.** Polynomial, kernel ridge and SVR all assume a smooth surface. XGBoost and Random Forest can represent sharp, region-like structure, plausibly linked to V's discrete operating levels (E13 finding 7). That's the main structural lesson of Phase 3.
6. **Q4 holds across five model families:** linear/polynomial, kernel ridge, SVR, Random Forest and XGBoost all miss the three cold hours by 33–48 MW, and agree with each other to within about 4 MW. SVR's outlier-robust loss changes how those hours influence the *fit*, but it can't *predict* them, because nothing in the inputs signals the reduced output.
7. **Limitations:**
   - The best SVR γ (1.0) is at the edge of its grid. Kernel ridge suggests larger γ doesn't help (γ = 3 was worse at every λ), but SVR wasn't checked beyond 1.
   - Kernel methods scale as n² in memory and n³ in time. They're practical at 6,698 rows (2 s per solve) but wouldn't be at 10⁶.

**Cross-validated leaderboard (same 5 folds for every model)**

| Model | CV RMSE | Val RMSE |
|---|---|---|
| Linear, 4 inputs | 4.536 | 4.739 |
| Single tree (depth 7) | 4.210 | 4.330 |
| Polynomial degree 5 | 4.029 | 4.267 |
| SVR (RBF) | 3.854 | 4.108 |
| Kernel ridge (RBF) | 3.850 | 4.094 |
| Random Forest | 3.331 | 3.544 |
| **XGBoost** | **3.085** | **3.422** |

**Phase 3 predictions: final status**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | A single tree won't beat the degree-5 polynomial | +0.181 MW in CV, worse on 5/5 folds | ✅ Confirmed |
| Q2 | RF / XGBoost will beat 4.26 MW | RF val 3.544; XGBoost val 3.422 | ✅ Confirmed |
| Q3 | Tree ensembles show a much larger train/val gap | RF 1.19 vs 3.33; XGBoost 0.93 vs 3.09 | ✅ Confirmed |
| Q4 | All models miss the 3 cold hours by > 25 MW | Five model families: 33–48 MW | ✅ Confirmed |
| Q5 | Importance: AT first, V second | RF and XGBoost, both measures | ✅ Confirmed |
| Q6 | SVR within ±0.2 MW of the polynomial | −0.175 MW CV, −0.159 MW val (consistently better) | ✅ Confirmed (narrowly) |
| Q7 | CV spread for degrees 3–6 larger than their differences | d5 beats d3 on 5/5 folds by 4.7 SE | ❌ Refuted |

## E16 — Neural network from scratch in NumPy (Step 4.1)

**Script:** `scripts/neural_network.py` (about 45 seconds) · **Implementation:** from scratch: forward pass, MSE loss, backpropagation, Xavier-style initialisation, full-batch gradient descent · **Scaling:** inputs **and** target standardised with training-set mean and std (target: 454.408 ± 17.110 MW); predictions converted back to MW before scoring · **Seed:** 42
**Theory:** mathematical_foundations.md §11 · **Figure:** `reports/figures/16_neural_network_scratch.png`

![Neural network from scratch](../reports/figures/16_neural_network_scratch.png)

This step checks the machinery. **Nothing here is tuned, and no cross-validation is used yet.**

**1. Gradient check** (backprop vs central differences, h = 10⁻⁵, 50 training rows)

| Layers | Parameters | Relative error | Max \|difference\| |
|---|---|---|---|
| 4 → 1 | 5 | 6.1 × 10⁻¹² | 2.4 × 10⁻¹² |
| 4 → 8 → 1 | 49 | 1.4 × 10⁻¹¹ | 1.8 × 10⁻¹¹ |
| 4 → 8 → 6 → 1 | 101 | 2.4 × 10⁻¹¹ | 8.9 × 10⁻¹² |

**2. Prediction R1: no hidden layer** (α = 0.5, 2,000 full-batch steps)

| | Intercept | AT | V | AP | RH | Val RMSE |
|---|---|---|---|---|---|---|
| Normal equation (E03) | 469.1679 | −1.9910 | −0.2303 | 0.0479 | −0.1592 | 4.7388 |
| Network | 469.1679 | −1.9910 | −0.2303 | 0.0479 | −0.1592 | 4.7388 |

Max weight difference (original units) 3.2 × 10⁻⁹; max validation prediction difference 6.5 × 10⁻¹¹ MW.

**3. One hidden layer of tanh units** (α = 0.1, 20,000 full-batch steps, not tuned)

| Model | Parameters | Train RMSE | Val RMSE | Val MAE | Val R² | Time |
|---|---|---|---|---|---|---|
| Linear (normal equation) | 5 | 4.534 | 4.739 | 3.649 | 0.9222 | — |
| tanh, 4 hidden units | 25 | 4.167 | 4.410 | 3.305 | 0.9326 | 11 s |
| tanh, 16 hidden units | 97 | 4.081 | 4.351 | 3.241 | 0.9344 | 31 s |

For reference: polynomial d5 val 4.267, kernel ridge 4.094, XGBoost 3.422.

Cold hours, 16 hidden units (error = actual − predicted): row_id 7664 −45.90, 3383 −41.81, 7398 −33.47 MW.

**Findings**
1. **Backpropagation is correct.** Gradients agree with finite differences to about 10⁻¹¹ relative error, for networks with 0, 1 and 2 hidden layers. That's far below the 10⁻⁸ threshold in §11.4.
2. **R1 confirmed.** With no hidden layer, the network is linear regression, and gradient descent reaches the normal-equation weights to 3 × 10⁻⁹. Validation RMSE agrees to 10⁻¹² MW, far inside the predicted 0.01 MW.
3. **One hidden layer learns the curvature.** Along AT (right panel), the network bends where the straight line can't: it flattens at high temperature, which is where the linear model under-predicted (P7, Step 2.4). With only 25 parameters, 4 tanh units already beat the linear model by 0.33 MW on validation.
4. **Plain full-batch gradient descent is slow for networks.** The 16-unit network is **still improving after 20,000 steps** (left panel): it sits on a near-flat stretch from about 1,000 to 8,000 steps and then starts falling again. Such plateaus are typical of non-convex losses (§11.6). These scores are therefore **not** the network's capability, only a working first fit. Faster optimisers (mini-batches, momentum, Adam) come next.
5. **Q4/R6 so far:** the 16-unit network misses the three cold hours by 33–46 MW, like every earlier model.

**Phase 4 predictions**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| R1 | No hidden layer reproduces linear regression to within 0.01 MW | Val RMSE equal to 10⁻¹² MW; weights to 3 × 10⁻⁹ | ✅ Confirmed |
| R6 | Every network misses the 3 cold hours by > 25 MW | 16 hidden units: 33–46 MW | ✅ So far |

## E17 — Optimisers: mini-batch SGD, momentum, Adam (Step 4.2)

**Script:** `scripts/optimisers.py` (about 40 seconds) · **Implementation:** all three optimisers from scratch, on the Step 4.1 network (4 → 16 tanh → 1, seed 42, **identical initial weights** for every run) · **Protocol:** fit on CV folds 2–5 (5,358 rows), score on held-out **fold 1** (1,340 rows), the same folds as E11. Mini-batches of 64 rows (84 steps per epoch), 300 epochs. Inputs and target standardised on the fitting rows. Validation used once, for the refitted final model.
**Theory:** mathematical_foundations.md §12 · **Figure:** `reports/figures/17_optimisers.png`

![Optimisers](../reports/figures/17_optimisers.png)

**Baseline:** full-batch gradient descent (α 0.1), 20,000 steps (= 20,000 epochs): held-out RMSE **4.128 MW**, about 20 s.

**Learning-rate sweep, held-out fold-1 RMSE (MW)**: "final" is the mean of the last 10 epochs; "best" is the best single epoch

| Optimiser | α | Final | Best (epoch) |
|---|---|---|---|
| SGD | 0.01 | 4.193 | 4.191 (293) |
| SGD | 0.03 | 4.170 | 4.165 (296) |
| SGD | 0.1 | 4.144 | 4.122 (258) |
| **SGD** | **0.3** | **4.138** | 4.076 (280) |
| Momentum (β 0.9) | 0.003 | 4.173 | 4.165 (295) |
| Momentum | 0.01 | 4.134 | 4.123 (296) |
| **Momentum** | **0.03** | **4.103** | 4.072 (296) |
| Momentum | 0.1 | 4.189 | 4.086 (240) |
| Adam | 0.0003 | 4.145 | 4.138 (295) |
| Adam | 0.001 | 4.125 | 4.113 (296) |
| **Adam** | **0.003** | **4.086** | 4.063 (299) |
| Adam | 0.01 | 4.104 | 4.057 (270) |

Each run takes 1–1.6 s. The first grid stopped at SGD 0.1, momentum 0.03 and Adam 0.003, all at the top edge, so one larger value was added for each and everything was rerun; the earlier rows reproduced exactly.

**Time to reach the full-batch end point (4.128 MW)**

| Optimiser | Epochs | Seconds |
|---|---|---|
| SGD (α 0.3) | 118 | 0.3 |
| Momentum (α 0.03) | 119 | 0.3 |
| Adam (α 0.003) | 70 | 0.3 |
| Full-batch GD (α 0.1) | 20,000 | ≈ 20 |

**Refit on the full training set, Adam α 0.003, 300 epochs (1.7 s)**

| Model | Train RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|
| 16 tanh units, Adam | 3.998 | **4.289** | 3.147 | 0.9363 |
| 16 tanh units, full-batch GD (E16) | 4.081 | 4.351 | 3.241 | 0.9344 |
| Polynomial, degree 5 (reference) | 3.921 | 4.267 | 3.113 | 0.9369 |

Cold hours (actual − predicted): 7664 −46.33, 3383 −41.51, 7398 −33.23 MW.

**Findings**
1. **Mini-batches are the big win: about 60× faster.** All three mini-batch optimisers pass the full-batch end point in 0.3 s instead of about 20 s. In epochs, 70–120 instead of 20,000. Many cheap, slightly noisy steps beat one exact step.
2. **Among the three, differences are small on this problem.** Adam reaches the target in the fewest epochs (70) and has the best final score (4.086), but momentum (4.103) and SGD (4.138) are close. With standardised inputs and target, the problem is already well scaled, which is the issue Adam's per-weight step sizes are designed to fix (§12.3). These are scores on **one** fold, so differences of a few hundredths of a MW aren't meaningful.
3. **Noise sets the useful learning rate.** At large α the gap between "best" and "final" widens (SGD 0.3: 4.076 vs 4.138), and the SGD curve shows spikes up to 4.6 MW (left panel). With a fixed α, mini-batch noise never dies out. Momentum at α 0.1 (effective step about 1.0) was already too noisy. A learning rate that decreases over training, or averaging the last epochs, would address this.
4. **Training isn't finished at 300 epochs.** Most best epochs fall in the last 10–60 epochs, so the curves are still drifting down. A faster optimiser doesn't change **what** the 16-unit network can learn, only how quickly it gets there.
5. **On validation, the Adam-trained network (4.289) is now level with the degree-5 polynomial (4.267)** and 0.06 MW better than the same network trained by full-batch GD. It's still well behind kernel ridge (4.094) and XGBoost (3.422). Whether a larger or deeper network closes that gap, prediction R3, needs a proper architecture search with cross-validation (next step).
6. **R6 so far:** cold hours missed by 33–46 MW again.

**Limitations:** single fold and single seed; SGD's best α (0.3) is at the edge of its grid, though momentum at an effective step of 1.0 already performed worse, suggesting larger α wouldn't help.

## E18 — Network size by 5-fold cross-validation (Step 4.3)

**Script:** `scripts/network_cv.py` (about 8–9 minutes) · **Network and optimiser:** from scratch (Steps 4.1–4.2): tanh hidden layers, Adam α 0.003, mini-batches of 64, 500 epochs, seed 42 · **CV:** the **same 5 folds as E11**; inputs and target standardised inside each fold · **Fold score:** mean held-out RMSE over the last 10 epochs (smooths mini-batch noise) · **References** recomputed on the same folds: polynomial d5, kernel ridge (γ 1, λ 0.1), XGBoost (E14 settings)
**Theory:** mathematical_foundations.md §11–§12 · **Figure:** `reports/figures/18_network_cv.png`

![Network CV](../reports/figures/18_network_cv.png)

**1. Cross-validated RMSE by architecture (MW)**

| Hidden layers | Parameters | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SE | Best epoch* |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 49 | 4.082 | 4.103 | 4.062 | 4.101 | 4.102 | 4.090 | 0.008 | 480 |
| 16 | 97 | 4.061 | 4.043 | 4.037 | 4.069 | 4.057 | 4.054 | 0.006 | 480 |
| 32 | 193 | 4.052 | 4.014 | 3.956 | 4.048 | 4.006 | 4.015 | 0.017 | 412 |
| 64 | 385 | 4.055 | 4.009 | 3.912 | 3.997 | 4.029 | 4.000 | 0.024 | 412 |
| 16 × 16 | 369 | 3.963 | 3.927 | 3.917 | 3.880 | 3.908 | 3.919 | 0.014 | 496 |
| 32 × 32 | 1,249 | 3.974 | 3.912 | 3.856 | 3.967 | 3.863 | 3.914 | 0.025 | 387 |
| **64 × 64** | 4,545 | 3.890 | 3.894 | 3.873 | 3.929 | 3.828 | **3.883** | 0.016 | 358 |
| Polynomial d5 | 125 | 4.053 | 4.033 | 4.020 | 4.036 | 4.004 | 4.029 | 0.008 | — |
| Kernel ridge | — | 3.883 | 3.814 | 3.798 | 3.899 | 3.858 | 3.850 | 0.020 | — |
| XGBoost | — | 3.050 | 2.993 | 3.160 | 3.174 | 3.047 | 3.085 | 0.035 | — |

*Epoch with the lowest fold-averaged held-out RMSE (a single noisy epoch; for information only). The reference scores match the earlier entries: polynomial fold by fold (E11), kernel ridge and XGBoost means (E15, E14).

**Paired CV differences, 64 × 64 network minus reference:** polynomial **−0.146 MW** (SE 0.012, network better on 5/5 folds); kernel ridge **+0.032 MW** (SE 0.021, better on 1/5); XGBoost **+0.798 MW** (SE 0.033, better on 0/5).

**2. Seeds: 64 × 64 refitted on the full training set, 500 epochs** (the seed sets both the initial weights and the batch order)

| Seed | Train RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|
| 42 | 3.194 | 4.189 | 2.882 | 0.9392 |
| 1 | 3.236 | 4.160 | 2.915 | 0.9400 |
| 2 | 3.229 | 4.107 | 2.882 | 0.9415 |
| 3 | 3.157 | 4.160 | 2.926 | 0.9400 |
| 4 | 3.232 | 4.298 | 2.981 | 0.9360 |
| **Mean (std)** | | **4.183 (0.071)** | | |
| **Average of the 5 networks' predictions** | | **3.953** | **2.688** | **0.9459** |

Cold hours, averaged network (actual − predicted): 7664 −48.53, 3383 −42.71, 7398 −33.21 MW.

**3. Overfitting test: 128 × 128 tanh (17,281 parameters), 2,000 epochs, no early stopping, fit on folds 2–5, fold 1 held out**

| Epoch | 10 | 50 | 100 | 250 | 500 | 1,000 | 1,500 | 2,000 |
|---|---|---|---|---|---|---|---|---|
| Train RMSE | 4.043 | 3.777 | 3.573 | 3.144 | 3.020 | 2.425 | 2.143 | 2.073 |
| Held-out RMSE | 4.107 | 3.948 | 3.872 | 3.928 | 4.236 | 4.185 | 4.457 | 4.641 |

Held-out minimum (25-epoch moving average): **3.880 MW near epoch 169**. Mean of the last 25 epochs: 4.570 MW.

**Findings**
1. **Depth helps more than width.** One layer of 64 units (385 parameters) scores 4.000; two layers of 16 (369 parameters) score 3.919. With the same number of weights, composing two nonlinear layers builds more complex shapes than adding units side by side.
2. **R3 is half refuted.** The best network (64 × 64, CV 3.883) beats the polynomial on every fold but **doesn't beat kernel ridge** (+0.032 MW, better on only 1/5 folds): the two are essentially tied, and the prediction said the network would be better. The second half holds: it's 0.80 MW behind XGBoost on every fold.
3. **The smooth-versus-trees gap from Phase 3 holds for networks too.** A tanh network is a smooth function, and the best one lands with the other smooth models (3.85–4.03), not with the tree ensembles (3.09–3.33). Extra flexibility didn't close the gap. That supports the Phase 3 reading: the remaining structure is sharp and region-like, and trees capture it more easily.
4. **R4 confirmed.** The 128 × 128 network's held-out error bottoms out near epoch 170 (3.88 MW) and then climbs steadily to 4.6 MW, while training error keeps falling to 2.07 MW: the classic overfitting curve, like boosting with η = 1 (E14). Its minimum is no better than the 64 × 64 network's fold-1 score (3.890), so a larger network gives no gain at this budget **unless** it's stopped early.
5. **R5 confirmed, more strongly than predicted.** Across 5 seeds, validation RMSE has a standard deviation of **0.071 MW** (predicted ≥ 0.03) and a range of 0.19 MW. That's larger than the CV differences between the three largest architectures (0.031–0.036 MW), so comparing networks from one seed each is unreliable.
6. **Averaging networks helps a lot.** The average of the five seeds' predictions scores **val 3.953 MW**: 0.23 MW better than a typical single network and better than kernel ridge on validation (4.094). Different seeds make partly independent errors, which averaging cancels, as in bagging (§8.1). This ensemble wasn't evaluated by CV, so it isn't counted for R3. It's a candidate for the next step.
7. **R6 holds:** the averaged network misses the three cold hours by 33–49 MW.

**Limitations:** the largest architecture in the grid (64 × 64) was the best, so the grid is at its edge. The 128 × 128 test suggests a larger network needs early stopping rather than more capacity. A fixed learning rate and epoch budget were used for every size, which may favour some sizes. Only one seed per architecture in the CV search, and finding 5 shows that seed noise is comparable to the differences between the largest networks.

**Phase 4 predictions so far**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| R1 | No hidden layer reproduces linear regression to within 0.01 MW | Equal to 10⁻¹² MW | ✅ Confirmed |
| R3 | Best network beats kernel ridge (CV < 3.85) but not XGBoost | CV 3.883: tied with kernel ridge (+0.032, 1/5 folds); 0.80 behind XGBoost | ❌ Half refuted (first half wrong) |
| R4 | A large network without early stopping overfits | Held-out min 3.88 at ~epoch 170, then rises to 4.57 | ✅ Confirmed |
| R5 | Seed std of val RMSE ≥ 0.03 MW | 0.071 MW | ✅ Confirmed |
| R6 | Every network misses the 3 cold hours by > 25 MW | 33–49 MW so far | ✅ So far |

## E19 — Early stopping and averaging networks (Step 4.4)

**Script:** `scripts/network_ensemble.py` (about 10–13 minutes) · **Network:** 64 × 64 tanh, from scratch, Adam α 0.003, batch 64, up to 500 epochs · **Seeds:** 42, 1, 2, 3, 4 (initial weights + batch order) · **Early stopping:** in each fold, 10 % of the fitting rows (fixed split, seed 42) form a stopping set; the network trains on the other 90 % and keeps the weights from its best stopping-set epoch · **CV:** the same 5 folds as E11; fold scores use the **final** (or early-stopped) weights, not the last-10-epoch mean used in E18 · Validation used once, for the configuration chosen by CV
**Theory:** mathematical_foundations.md §13 · **Figure:** `reports/figures/19_network_ensemble.png`

![Early stopping and averaging](../reports/figures/19_network_ensemble.png)

**1. Cross-validated RMSE (MW)**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SE |
|---|---|---|---|---|---|---|---|
| 64 × 64 fixed, seed 42 | 3.858 | 3.898 | 3.879 | 3.885 | 3.854 | 3.875 | 0.008 |
| 64 × 64 fixed, one network (mean over 5 seeds) | 3.965 | 3.895 | 3.923 | 3.947 | 3.921 | 3.930 | 0.012 |
| 64 × 64 early stop, seed 42 | 3.948 | 3.858 | 3.910 | 3.871 | 3.780 | 3.873 | 0.028 |
| 64 × 64 early stop, one network (mean over 5 seeds) | 3.933 | 3.884 | 3.900 | 3.917 | 3.837 | 3.894 | 0.017 |
| 128 × 128 early stop, seed 42 | 4.016 | 3.854 | 3.934 | 3.859 | 3.858 | 3.904 | 0.032 |
| **64 × 64 fixed, average of 5** | 3.711 | 3.647 | 3.670 | 3.688 | 3.674 | **3.678** | 0.011 |
| 64 × 64 early stop, average of 5 | 3.770 | 3.708 | 3.792 | 3.801 | 3.716 | 3.758 | 0.019 |
| Polynomial d5 | 4.053 | 4.033 | 4.020 | 4.036 | 4.004 | 4.029 | 0.008 |
| Kernel ridge | 3.883 | 3.814 | 3.798 | 3.899 | 3.858 | 3.850 | 0.020 |
| XGBoost | 3.050 | 2.993 | 3.160 | 3.174 | 3.047 | 3.085 | 0.035 |

Early-stopping epochs: 64 × 64, median 248 (range 100–472 over 25 runs); 128 × 128: 345, 131, 89, 86, 83.

**Paired CV differences (mean, SE, folds where the first is better)**

| Comparison | Difference (MW) | SE | Better on |
|---|---|---|---|
| Fixed average of 5 − kernel ridge | **−0.172** | 0.013 | 5/5 |
| Fixed average of 5 − XGBoost | +0.593 | 0.034 | 0/5 |
| Early-stop average of 5 − kernel ridge | −0.093 | 0.023 | 5/5 |
| Early-stop average of 5 − XGBoost | +0.673 | 0.020 | 0/5 |
| Early-stop average − fixed average | +0.080 | 0.016 | 0/5 |

**2. CV RMSE of the average of the first M seeds**

| M | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Fixed 500 epochs | 3.875 | 3.749 | 3.714 | 3.692 | 3.678 |
| Early stopping | 3.873 | 3.795 | 3.781 | 3.763 | 3.758 |

**3. Validation: chosen by CV, 64 × 64 fixed, average of 5, refitted on the full training set**

| | Val RMSE | Val MAE | Val R² |
|---|---|---|---|
| Single networks (seeds 42, 1, 2, 3, 4) | 4.189, 4.160, 4.107, 4.160, 4.298 | — | — |
| **Average of 5** | **3.953** | **2.688** | **0.9459** |
| Kernel ridge (E15) | 4.094 | 2.865 | 0.9419 |
| XGBoost (E14) | 3.422 | 2.165 | 0.9594 |

These single-network scores and the average reproduce E18 exactly. Cold hours (actual − predicted): 7664 −48.53, 3383 −42.71, 7398 −33.21 MW.

**Findings**
1. **Averaging is the big gain.** Five 64 × 64 networks averaged score CV **3.678 MW**, 0.25 MW better than a typical single network (3.930) and **0.172 MW better than kernel ridge on every fold** (13 SE). The network family now sits between kernel ridge (3.850) and the Random Forest (3.331). It's still 0.59 MW behind XGBoost on every fold.
2. **Most of the gain comes from the first few networks**, as §13.2 predicts: 3.875 → 3.749 from adding the second network, then smaller steps (3.714, 3.692, 3.678).
3. **Early stopping doesn't help here.** For a single network it's slightly better on average (3.894 vs 3.930), but the averaged early-stopped networks are **worse** (3.758 vs 3.678, on every fold). Two reasons are plausible: each early-stopped network trains on 10 % fewer rows, and early stopping makes the networks more alike (smoother, less overfitted), so there's less seed-specific error for averaging to cancel. Averaging gained 0.25 MW for the fixed networks but only 0.14 MW for the early-stopped ones. That's the same logic as the Random Forest (§8.1): **averaging works best on low-bias, high-variance members**, which is why forests use fully grown trees.
4. **A single seed can mislead.** Seed 42 alone scores 3.875 (fixed), but the mean over 5 seeds is 3.930. E18's architecture choice rested on seed 42, so its CV numbers were slightly lucky. R5 matters in practice.
5. **A larger network doesn't help.** 128 × 128 with early stopping scores 3.904, no better than 64 × 64. That resolves the E18 grid-edge limitation for single networks. Its stopping epochs (83–345) are early, consistent with the overfitting seen in E18.
6. **Validation agrees with CV:** the 5-network average scores 3.953 MW, 0.14 better than kernel ridge (4.094) and 0.53 behind XGBoost (3.422).
7. **R6 holds:** the three cold hours are missed by 33–49 MW.

**R3 revisited.** R3 was recorded for "the best small network". As a **single** network, the best result is still a tie with kernel ridge, so the verdict in E18 stands. **Averaging** five networks does beat kernel ridge, but it's a different model (an ensemble, like the Random Forest), so it's reported separately rather than used to change the verdict after the fact.

**Limitations:** five seeds per configuration; a single fixed stopping split per fold; the learning rate and epoch budget were not re-tuned for early stopping. Averaging more than 5 networks wasn't tested; the M curve is flattening but hasn't stopped.

## E20 — The network in PyTorch (Step 4.5)

**Script:** `scripts/pytorch_network.py` (about 15–20 minutes) · **Library:** PyTorch 2.15.0 (pinned; CPU, one thread) · **Network:** 64 × 64 tanh, Adam α 0.003, batch 64, 500 epochs · **CV:** the same 5 folds as E11, seeds 42, 1, 2, 3, 4 · Validation used once, for the idiomatic PyTorch average
**Theory:** mathematical_foundations.md §14 · **Figure:** `reports/figures/20_pytorch_network.png`

![PyTorch network](../reports/figures/20_pytorch_network.png)

**1. Prediction R7: gradients on one batch of 64 rows (fitting rows of folds 2–5), identical weights**

| Precision | Overall relative difference | Max \|difference\| | Per tensor (6 tensors) |
|---|---|---|---|
| 64-bit | 6.7 × 10⁻¹⁷ | 1.1 × 10⁻¹⁶ | 6 × 10⁻¹⁷ to 2 × 10⁻¹⁶ |
| 32-bit | 5.6 × 10⁻⁸ | 1.0 × 10⁻⁷ | 4 × 10⁻⁸ to 9 × 10⁻⁸ |

**2. Exact replay: same initial weights, same batch order, `torch.optim.Adam` vs the NumPy Adam (64-bit)**

| Epochs (steps) | Max \|weight difference\| | Max \|held-out prediction difference\| | Held-out RMSE (both) |
|---|---|---|---|
| 1 (84) | 1.4 × 10⁻¹⁶ | 5.7 × 10⁻¹⁴ MW | 4.7584 |
| 10 (840) | 8.9 × 10⁻¹⁶ | 5.7 × 10⁻¹⁴ MW | 4.2183 |
| 50 (4,200) | 3.0 × 10⁻¹⁵ | 5.7 × 10⁻¹⁴ MW | 4.0228 |

**3. E19 configuration by 5-fold CV: NumPy (64-bit, Xavier-style init) vs idiomatic PyTorch (32-bit, PyTorch's default init and shuffling)**

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SE |
|---|---|---|---|---|---|---|---|
| NumPy, one network (mean over seeds) | 3.965 | 3.895 | 3.923 | 3.947 | 3.921 | 3.930 | 0.012 |
| NumPy, average of 5 | 3.711 | 3.647 | 3.670 | 3.688 | 3.674 | **3.678** | 0.011 |
| PyTorch, one network (mean over seeds) | 3.906 | 3.810 | 3.861 | 3.912 | 3.836 | 3.865 | 0.020 |
| PyTorch, average of 5 | 3.743 | 3.646 | 3.657 | 3.700 | 3.675 | **3.684** | 0.017 |

PyTorch − NumPy (average of 5): **+0.006 MW** (SE 0.007), PyTorch better on 2/5 folds. Correlation between the two averaged predictions on held-out rows: 0.9982. The NumPy rows reproduce E19 exactly.

Seed-to-seed std of single-network CV RMSE: NumPy 0.043 MW, PyTorch 0.022 MW. Time for 25 networks: NumPy 186 s, PyTorch 288 s.

**4. Validation: idiomatic PyTorch, refitted on the full training set**

| | Val RMSE | Val MAE | Val R² |
|---|---|---|---|
| Single networks (seeds 42, 1, 2, 3, 4) | 4.152, 4.112, 4.187, 4.118, 4.052 (std 0.050) | — | — |
| **PyTorch, average of 5** | **3.958** | 2.714 | 0.9457 |
| NumPy, average of 5 (E19) | 3.953 | 2.688 | 0.9459 |

Cold hours (actual − predicted): 7664 −48.53, 3383 −41.72, 7398 −33.30 MW.

**Findings**
1. **R7 confirmed.** PyTorch's automatic differentiation and the hand-written backpropagation agree to **7 × 10⁻¹⁷** in 64-bit, the limit of floating-point precision. In 32-bit the difference is 6 × 10⁻⁸, ordinary rounding, still far below the predicted 10⁻⁶.
2. **Training is reproduced step for step.** From the same weights and batches, PyTorch's Adam and the NumPy Adam stay identical (weights within 3 × 10⁻¹⁵ after 4,200 steps; held-out RMSE identical to 4 decimals). The from-scratch implementation of the whole training loop, not just the gradients, is correct.
3. **Idiomatic PyTorch gives the same result statistically.** With PyTorch's own initialisation, 32-bit arithmetic and shuffling, the 5-network average scores CV 3.684 vs 3.678 (difference 0.006 ± 0.007 MW) and validation 3.958 vs 3.953. The two averaged predictions correlate at 0.998.
4. **Initialisation changes the members, not the average.** PyTorch's default initialisation (uniform within ±1/√d_in, variance 1/(3 d_in), a third of the variance used here; biases also drawn from that range instead of starting at 0) gives **better and more similar single networks** (3.865 vs 3.930; seed std 0.022 vs 0.043), but averaging gains less (0.18 vs 0.25 MW), and the two averages end up level. That fits E19 finding 3: more similar members leave less for averaging to cancel. It's plausible, not proven, that the smaller starting weights are the cause.
5. **PyTorch isn't faster here.** For a network this small, each step costs more in PyTorch's bookkeeping (building and walking the graph) than in the arithmetic itself: 288 s vs 186 s for 25 networks. Its advantages (automatic gradients, GPUs, large models) don't apply to a 4-input network with a few thousand rows.
6. **R5 holds in PyTorch too** (validation seed std 0.050 MW ≥ 0.03), and **R6 holds** (cold hours missed by 33–49 MW).

**Phase 4 predictions so far**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| R1 | No hidden layer reproduces linear regression to within 0.01 MW | Equal to 10⁻¹² MW | ✅ Confirmed |
| R3 | Best network beats kernel ridge but not XGBoost | Single network tied with kernel ridge; 0.80 behind XGBoost | ❌ Half refuted |
| R4 | A large network without early stopping overfits | Held-out min near epoch 170, then rises | ✅ Confirmed |
| R5 | Seed std of val RMSE ≥ 0.03 MW | NumPy 0.071, PyTorch 0.050 | ✅ Confirmed |
| R6 | Every network misses the 3 cold hours by > 25 MW | 33–49 MW in every run | ✅ So far |
| R7 | NumPy gradients match PyTorch to 10⁻⁶ | 7 × 10⁻¹⁷ (64-bit), 6 × 10⁻⁸ (32-bit) | ✅ Confirmed |

## E21 — Saving and reloading the served models (Step 5.1)

**Script:** `scripts/train_final_models.py` (about 1 minute) · **Serving code:** `src/thermopredict/serving.py`, independent of `scripts/` (its own linear formula, XGBoost loader and tanh forward pass) · **Artefacts:** `artifacts/` (git-ignored; rebuilt by the script) · All three models fitted on the **training set only**, with the settings chosen earlier; validation used only to check. **The test set is not touched.**

| Model | Settings (from) | File | Size |
|---|---|---|---|
| `linear` | Four-input normal equation (E03) | `linear.json` | 0.2 KB |
| `xgboost` | Depth 6, η 0.03, subsample 0.8, 2,306 rounds, seed 42 (E14) | `xgboost.json` | 13.0 MB |
| `network_ensemble` | Five 64 × 64 tanh networks, Adam 0.003, 500 epochs, seeds 42, 1, 2, 3, 4, with input and target scaling statistics (E19) | `network_ensemble.npz` | 186 KB |

`metadata.json` records the feature order and units, the training-file SHA-256, the min and max of every input in the training set, library versions, the git commit, each model's settings, its CV RMSE (from the experiment log) and its validation scores (recomputed from the reloaded model).

**Prediction S1: reloaded (serving code) vs in-memory (research code), 1,435 validation rows**

| Model | Max \|difference\| | Bit-identical | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|---|
| linear | 1.1 × 10⁻¹³ MW | No | 4.739 | 3.649 | 0.9222 |
| xgboost | 0 | Yes | 3.422 | 2.165 | 0.9594 |
| network_ensemble | 0 (each of the 5 members too) | Yes | 3.953 | 2.688 | 0.9459 |

All three validation scores match the logged values (E03, E14, E19). Loading all three models takes 0.37 s.

**Why the linear model isn't bit-identical:** the saved weights round-trip **exactly** (checked: intercept and weights equal, and the research formula applied to the loaded weights gives identical predictions). The 10⁻¹³ MW comes only from the order of arithmetic: the research code computes $[1, \mathbf x]\,\theta$ as one dot product, while the serving code computes $b + \mathbf x\mathbf w$. Floating-point addition isn't associative, so the last digit can differ.

**Findings**
1. **S1 confirmed:** every reloaded model reproduces the training-time predictions to within 10⁻¹³ MW, far inside 10⁻⁶. XGBoost and the network average are bit-identical.
2. **The sub-claim "bit-identical for the linear model" was wrong**, for a reason unrelated to saving: a different but equivalent formula rounds differently in the last digit. Bit-identity holds only when the arithmetic is done in the same order.
3. **The scaling statistics are part of the network model.** They're saved in the same file as the weights, so the API can't accidentally standardise with different numbers (the failure S1 was designed to catch).
4. **XGBoost's file is large** (13 MB as JSON, for 2,306 trees). That's fine for a local service; a binary format would be smaller if it ever mattered.

## E22 — The FastAPI app and input validation (Step 5.2)

**App:** `src/thermopredict/api.py` (FastAPI 0.166.0, Pydantic 2.14.4, uvicorn 0.56.0) · **Checks:** `scripts/check_api.py` (FastAPI's TestClient: real HTTP requests to the app in-process; server errors reported as status codes, not raised) · Validation rows only; **the test set is not touched.**

**Endpoints**

| Endpoint | Returns |
|---|---|
| `GET /health` | `status`, the loaded models, and when and from which commit the artefacts were built |
| `GET /models` | Features, units, training rows, training range, and each model's settings, CV RMSE and validation scores (from `metadata.json`) |
| `POST /predict` | `{AT, V, AP, RH, model?}` → `{model, PE_MW, inputs}`; `model` defaults to `xgboost` (best CV) |

The request schema accepts **strict JSON numbers only** (no strings such as `"14.96"`, no booleans, no null), **finite numbers only**, and **no unknown fields** (so a misspelt `Rh` is an error rather than silently ignored). `model` must be one of the three served models.

**Valid requests:** for three validation rows and every model, `/predict` returns exactly what the serving code returns when called directly (max difference 0 MW).

**Prediction S5, first run: refuted.** With only the limits S5 named (RH in [0, 100.2], V > 0, AP > 0), 3 of 22 requests crashed with a 500, and 1 returned a 200 with a null prediction:

| Request | Status | Cause |
|---|---|---|
| `AT` is NaN | 500 | Validation correctly rejected it, but FastAPI's 422 response echoes the bad input back, and NaN is not valid JSON, so **building the error response** crashed. |
| `AT` = 1e400 (parsed as inf) | 500 | Same as above. |
| `AT` = 1e308, `xgboost` | 500 | A finite float64, so it passed validation. XGBoost converts inputs to float32, where 1e308 is inf, and refuses the input. |
| `AT` = 1e308, `linear` | 200, `PE_MW: null` | −1.97 × 1e308 overflows to −inf; Pydantic serialises inf as `null`. A silent wrong answer, arguably worse than a crash. |
| `AT` = 1e308, `network_ensemble` | 200, 431.6 MW | tanh saturates, so the arithmetic stays finite (the number is still meaningless). |

**Fixes**
1. **Loose physical limits on every input**, rejecting values no plant could see while allowing unusual ones: AT −90 to 60 °C (Earth's records −89 and 57), V in (0, 200] cm Hg (training 25–82), AP 500–1,100 mbar (about 600 at 4,000 m; sea-level record 1,084), RH 0–100.2 %. Within these limits every model's arithmetic is finite. Inputs outside the **training** range are still accepted; flagging them is S2.
2. **A validation-error handler** that converts NaN and ±inf in the echoed input to strings (`"nan"`), so the 422 can always be encoded.

**Prediction S5, after the fixes: confirmed.** 0 server errors in 28 requests:

| Kind of request | Count | Status |
|---|---|---|
| Missing fields, `{}`, no body, a JSON list, invalid JSON | 5 | 422 |
| Not a number: null, `"14.96"`, `"hot"`, `true` | 4 | 422 |
| NaN, 1e400 | 2 | 422, "Input should be a finite number" |
| Outside the physical limits: RH −1 / 100.3, V 0, AP −5 / 1,200, AT 60.01, AT 1e308 (three models) | 9 | 422, naming the field and the limit |
| Misspelt field `Rh`, unknown model `svr` | 2 | 422 |
| Every model at two corners of the physical limits | 6 | 200, finite prediction |

**Real server:** `uvicorn thermopredict.api:app --app-dir src` started (models loaded) in 1.9 s and answered `/health`, `/predict` (200 and 422) and `/docs` (the interactive documentation FastAPI generates) over HTTP.

**Findings**
1. **S5 was refuted as first built and confirmed after two fixes.** Validating each field wasn't enough: one crash came from the *error response itself* (echoing a NaN), and another came from a value that's valid as a float64 but not as XGBoost's float32.
2. **"Finite" isn't the same as "safe":** a finite input can still produce an infinite output (linear) or be refused by a library (XGBoost). Physical limits close this gap, because bounded inputs give bounded outputs for all three models.
3. **A silent `null` is worse than a crash.** The linear model's −inf became a 200 with `PE_MW: null`, which a client could easily misread. Checking every response, not just the status code, is what exposed it.
4. **Preview of S2:** at the corners of the physical limits, the three models give 626 / 479 / 462 MW (corner 1, the coldest corner) and 386 / 438 / 448 MW (corner 2, the hottest corner). Training PE runs from 420.26 to 495.76 MW, so the linear model's 626 and 386 MW lie far outside anything observed, while XGBoost and the network average stay inside that range. All three are extrapolating, which is exactly why S2 calls for an out-of-range flag.

## E23 — Outside the training range, and the out-of-range flag (Step 5.3)

**Script:** `scripts/extrapolation.py` (seconds) · **Figure:** `reports/figures/21_extrapolation.png` · **App change:** `/predict` now also returns `in_training_range` and `out_of_range` · Uses the saved models; training data only for medians and the figure; validation rows only for the flag count. **The test set is not touched.**

![Extrapolation](../reports/figures/21_extrapolation.png)

**Method:** sweep one input over the API's whole accepted range (2,001 points plus the two training edges), holding the other three at their training medians (AT 20.345, V 52.05, AP 1012.91, RH 74.965). For each side of the training range, measure the *spread* (max − min) of each model's predictions over all points beyond the edge.

**Prediction S2: spread of predictions beyond the training edge (MW)**

| Input | Side | Beyond (from → to) | Linear | XGBoost | Network average |
|---|---|---|---|---|---|
| AT | below | −90 → 2.34 | 183.850 | **0** | 4.754 |
| AT | above | 37.11 → 60 | 45.574 | **0** | 2.303 |
| V | below | 0.01 → 25.36 | 5.839 | **0** | 4.171 |
| V | above | 81.56 → 200 | 27.279 | **0** | 2.849 |
| AP | below | 500 → 992.89 | 23.608 | **0** | 6.695 |
| AP | above | 1033.3 → 1100 | 3.195 | **0** | 6.231 |
| RH | below | 0 → 26.3 | 4.188 | **0** | 1.186 |
| RH | above | 100.15 → 100.2 | 0.008 | **0** | 0.003 |

XGBoost is **exactly** constant (every grid point equal) beyond all eight edges.

**The flag (through the API):** an input is out of range if it lies outside the training [min, max], inclusive.

| Request | `in_training_range` | Flagged |
|---|---|---|
| Validation row 0 | true | — |
| AT = 37.11 (the training max) | true | — |
| AT = 37.12 | false | AT |
| AT = 45, RH = 15 | false | AT and RH |
| AT = 1 | false | AT |

On the 1,435 validation rows, **3 are flagged (0.21%)**: RH 25.89, AT 1.81 and RH 100.16, each just past an edge. That's what chance predicts: a new row from the same distribution falls past a given training extreme with probability about 1/(6,698 + 1), so across 8 edges and 1,435 rows we expect about 8 × 1,435 / 6,699 ≈ 1.7 flagged rows (ties and rows past two edges aside).

The Step 5.2 request checks (`check_api.py`) give output identical to E22 with the new response fields.

**Findings**
1. **S2 confirmed for XGBoost and the linear model.** Every tree splits on values seen in training, so past the last split each tree lands in the same leaf: the prediction is exactly flat, in every direction. The linear model keeps its slope. Its AT prediction reaches 531 MW at −18 °C and 378 MW at 58 °C, both outside the 420–496 MW the plant produced in training.
2. **The networks need a nuance, which S2 didn't anticipate:** they do keep changing, but they **bend towards flat**. Each tanh unit saturates as its input grows, so a tanh network tends to a constant far from the data, much more slowly than XGBoost. Over the 92 °C below the AT range, the network average changes by 4.8 MW, against 184 MW for the linear model.
3. **The three models disagree most where they know least.** For AT just past 37.11 °C, XGBoost holds at 444 MW, the network average drifts to 435 MW and the linear model falls past 420 MW. No model is "right" there, because the training data say nothing. That's why the API returns the flag with every prediction rather than choosing one behaviour.
4. **XGBoost goes flat before the edge**, from about AT 4 °C and RH 34 %, because few training rows lie in those tails and no split was made there. A min–max flag doesn't catch this sparse region inside the range.
5. **Limitation of the flag:** it checks each input on its own (a box). It can't see combinations that never occurred together, such as a hot day with a very low exhaust vacuum (AT and V are correlated at +0.84), while each value is individually in range. A joint check, such as the distance to the nearest training rows, would catch those. It isn't built.
6. Inside the training range, the one-input slices show XGBoost's step-function shape: jagged, with narrow dips such as about 8 MW near AP 1,023 mbar. The network average is smooth. Slices through the medians show only one line through four-dimensional space, so they illustrate shape, not accuracy.

## E24 — Batch predictions and speed (Step 5.4)

**Script:** `scripts/api_performance.py` (under a minute) · **App change:** `POST /predict/batch`, which takes `{rows: [{AT, V, AP, RH}, …], model?}` (1 to 10,000 rows, each validated exactly like `/predict`) and returns one `{PE_MW, in_training_range, out_of_range}` per row, in order, plus `n_out_of_range`. The model is called **once** on all rows. · Validation rows only; **the test set is not touched.**

**Setup:** the real API (uvicorn, one worker) in a separate process on a free localhost port, with requests sent by an `httpx` client (keep-alive) from the script. Timings are therefore **end to end** from the client's side: JSON encoding, HTTP over localhost, validation, the model and the response. The machine is an Apple arm64 laptop with 12 CPUs, macOS 15.6.1 and Python 3.12.16. Requests were sent **one at a time**, with no concurrency. The server was ready 1.3 s after launch.

**1. The batch endpoint, all 1,435 validation rows**

| Model | Max \|API − direct\| | Val RMSE via API | Logged (E21) | Rows flagged | Batch vs one row at a time |
|---|---|---|---|---|---|
| linear | 5.7 × 10⁻¹⁴ MW | 4.7388 | 4.7388 | 3 | 5.7 × 10⁻¹⁴ MW |
| xgboost | 0 | 3.4219 | 3.4219 | 3 | 0 |
| network_ensemble | 0 | 3.9527 | 3.9527 | 3 | 1.7 × 10⁻¹³ MW |

The API reproduces every logged validation score and flags the same 3 rows as E23. Bad batches get a 422 that names the row and the field. For example, if row 5 has RH = 120, the error is located at `rows.5.RH`. An empty list, 10,001 rows and a missing `rows` field are also rejected with 422.

**Why the linear model differs by 5.7 × 10⁻¹⁴:** the JSON round trip is exact (checked: the inputs are bit-identical). The difference comes from **memory layout**. pandas' `to_numpy()` returns a column-major array, while the API builds a row-major one. NumPy's matrix–vector product takes a different code path for each, adding the four terms in a different order. Converting the pandas array to row-major (`np.ascontiguousarray`) gives exactly 0. This is the same kind of last-digit effect as E21. The network's 1.7 × 10⁻¹³ (batch vs one row) is the same effect, from matrix–matrix vs vector–matrix products.

**2. Prediction S3: one-row `/predict`, 100 requests per model after 10 warm-up requests (ms)**

| Model | Median | 95th percentile | Max | Model alone (median) |
|---|---|---|---|---|
| linear | 0.71 | 2.23 | 5.32 | 0.001 |
| xgboost | **1.75** | 2.74 | 3.54 | 0.448 |
| network_ensemble | 0.67 | 2.50 | 4.44 | 0.038 |

**S3 confirmed:** the median XGBoost request takes 1.75 ms, about 11 times under the 20 ms limit. Even the slowest of the 300 requests (5.3 ms) is well inside.

**3. Prediction S4: `/predict/batch` with 1,435 rows, 10 requests per model after 1 warm-up (ms)**

| Model | Median | Max | Per row | Model alone (median) |
|---|---|---|---|---|
| linear | 5.4 | 5.8 | 0.004 | 0.00 |
| xgboost | 11.8 | 13.3 | 0.008 | 5.26 |
| network_ensemble | 11.9 | 15.3 | 0.008 | 3.78 |

**S4 confirmed:** the slowest batch (15.3 ms) is about 65 times under the 1 s limit.

**Findings**
1. **Both speed predictions held, with very wide margins.** S3 and S4 were conservative guesses, since the models are small: 2,306 shallow trees, or five 64 × 64 networks.
2. **For one row, the model is a small part of the time.** XGBoost spends about 0.45 ms of 1.75 ms in the model; the rest is HTTP, JSON and validation. For the linear model and the networks, the model takes under 0.04 ms, so the request is almost all overhead. This is why the three models take similar times per request despite very different costs.
3. **Batching is about 100–200 times cheaper per row:** 0.004–0.008 ms per row in a batch, against 0.7–1.75 ms per one-row request. A client scoring many rows should use `/predict/batch`.
4. **In a batch, about half the time is outside the model:** JSON parsing, validating 1,435 rows and building 1,435 response objects. That's about 5–8 ms, roughly the same for all three models.
5. **Limitations:** one machine, localhost (no network latency), one worker, and requests sent one at a time. Throughput under concurrent load wasn't measured. The numbers show the API isn't a bottleneck for this use; they aren't a capacity plan.

## E25 — The test suite, and prediction S6 (Step 5.5)

**Tests:** `tests/` (pytest 9.2.0; configured in `pytest.ini`, run with `python -m pytest`) · Needs the artefacts from `scripts/train_final_models.py` (the suite stops with that instruction if they're missing) · Reads the **validation** split only, to check scores. **The test split is never opened, not even to hash it.**

**61 tests, all passing in about 4.4 s:**

| File | Tests | What they check |
|---|---|---|
| `test_serving.py` | 11 | All models load; each reproduces its logged validation RMSE; predictions are finite and plausible; the network average is the mean of its 5 members; save → load round trips are exact; the metadata records provenance |
| `test_api.py` | 46 | `/health`, `/models`; `/predict` equals the serving code exactly; default model; **S5**: 16 invalid JSON bodies and 5 invalid raw bodies (including NaN, inf, 1e400) give a 422 whose body is valid JSON; every model gives a finite prediction at the corners of the physical limits; **S2**: the flag (edges count as in range; several features flagged), XGBoost exactly flat beyond the AT edge, linear still falling; batches equal the serving code exactly, keep the row order, locate a bad row, and enforce 1 to 10,000 rows |
| `test_no_test_set.py` | 4 | **S6** (below) and provenance |

**Prediction S6: the API never reads the test set.** No single test can prove something *doesn't* happen, so there are three independent checks:

1. **Static:** no file in `src/thermopredict/` mentions `test.csv`, `val.csv`, `train.csv`, `data/`, `processed`, `read_csv`, `pandas` or `ucimlrepo`.
2. **Dynamic:** in a fresh subprocess (`python -I`), a Python **audit hook** records every file opened while the API starts and serves every endpoint for every model. No path under `data/` appears. To confirm the hook actually works, the test also requires it to have seen `metadata.json`, `linear.json` and `network_ensemble.npz`.
3. **Isolated:** the package and `artifacts/` are copied into an empty temporary folder **with no `data/` at all**, and the API is started from there in a fresh subprocess. It serves every endpoint, and its predictions are **identical** to the repository's. The test also confirms the copy, not the repository, was what got imported.

Plus provenance: `metadata.json` names `data/processed/train.csv` as the training file, and its SHA-256 and row count (6,698) match that file.

**S6 confirmed.** Check 3 also covers the audit hook's blind spot: the hook only sees files opened through Python, not by compiled code (XGBoost loads its model file in C++), but in the isolated copy there's no data file to open at all.

**Do the tests catch real faults? (mutation check)** Each fault was put into `api.py` on its own, the suite was run, and the original file was restored:

| Fault introduced | Result | Caught by |
|---|---|---|
| The NaN-safe error handler removed (the E22 bug back) | 3 failed | `test_invalid_raw_body_is_422_and_json` (NaN, inf, 1e400) |
| The physical limit on AT removed | 2 failed | `test_invalid_json_body_is_422` (AT 60.01, AT 1e308) |
| Out-of-range check made exclusive at the edges | 4 failed | `test_training_edge_is_in_range`, `test_batch_matches_serving_and_keeps_order` (flag count) |
| The API reads `val.csv` at start-up | 3 failed | **all three** S6 checks: static, dynamic and isolated |

After restoring: 61 passed.

**Findings**
1. **S6 confirmed** by three independent checks, each of which catches a deliberately introduced data read on its own.
2. **Every fault was caught**, each by the test written for it. The suite would have caught the E22 bug (the NaN echo) had it existed then.
3. **The audit hook can't see C++ file access**, so a "no file opened" test alone would be weaker than it looks. Running from a folder with no data closes that gap.
4. The suite runs in about 4.4 s. It complements the scripts: `check_api.py`, `extrapolation.py` and `api_performance.py` produce the logged *reports* and figures; `tests/` *asserts* the same behaviour, so a regression fails loudly.

## E26 — The dashboard's first request, and CORS (Step 6.1)

**Code:** `frontend/` (React 19.3.1, TypeScript 7.0.2, Vite 8.4.2, scaffolded with create-vite 9.4.0; exact versions pinned in `package.json`, full tree in `package-lock.json`; Node 24.10.0) · **API change:** CORS middleware (`THERMOPREDICT_CORS_ORIGINS`) · **Tests:** `tests/test_cors.py` (12) · **The test set is not touched.**

The first page is minimal: it calls `GET /health` and `GET /models` and shows the result, or the exact error. The API address comes from `VITE_API_URL` (default `http://127.0.0.1:8000`). The dashboard ran on the Vite development server at `http://localhost:5173`, the API on uvicorn at `http://127.0.0.1:8000`, viewed in a real browser (Chromium).

**Before any CORS configuration**

| Where | What happened |
|---|---|
| Page | "Cannot reach the API: TypeError: Failed to fetch" for both calls; nothing more specific is visible to the page's code |
| Browser console | "Access to fetch at 'http://127.0.0.1:8000/health' from origin 'http://localhost:5173' has been blocked by CORS policy: No 'Access-Control-Allow-Origin' header is present" (same for `/models`) |
| API log | Every request **answered 200 OK** |
| Python (`httpx`), same request with the same `Origin` header | 200, body read normally; no `Access-Control-Allow-Origin` in the response |

So the request reached the API and was answered; **the browser** refused to give the response to the page. Each call appears twice because React's development mode (`StrictMode`) deliberately runs effects twice to expose bugs; production builds call once.

**The fix:** FastAPI's `CORSMiddleware`, allowing only the origins in `THERMOPREDICT_CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`), only `GET` and `POST`, and only the `Content-Type` header (JSON POSTs need it allowed in the preflight). No wildcard `*`.

**After the fix**

| Origin | Preflight for a JSON POST | `GET /health` | `Access-Control-Allow-Origin` |
|---|---|---|---|
| `http://localhost:5173` | 200 | 200 | `http://localhost:5173` |
| `http://127.0.0.1:5173` | 200 | 200 | `http://127.0.0.1:5173` |
| `http://localhost:5174` | 400 | 200 | none |
| `https://evil.example` | 400 | 200 | none |

The page now shows the status (`ok`; artefacts built 2026-12-10T07:56:42 from commit 5712dec) and the three served models with the scores in E21. A `POST /predict` from the page succeeded after an `OPTIONS` preflight (API log: `OPTIONS /predict` 200, then `POST /predict` 200).

`tests/test_cors.py` turns this into 12 tests: allowed origins are echoed (never `*`); their preflight allows `POST` with `Content-Type`; other origins (another port, another site, `null`) get no CORS header on GET and a 400 on preflight; requests with no `Origin` (Python, curl) are unaffected; and the origin list is read from the environment. The full suite: **73 passed**.

**Findings**
1. **T1 confirmed:** the first browser request failed with a CORS error while the identical request from Python succeeded. It worked once the dashboard's origin, and only that origin, was allowed.
2. **CORS is enforced by the browser, not the server.** The API answered every blocked request; a different port alone (`5173` vs `8000`) makes a different origin. CORS decides which *web pages* may read responses. **It isn't access control:** any non-browser client can still call the API, which has no authentication (a Phase 5 limitation that still stands).
3. **What the page sees is deliberately vague** ("Failed to fetch"); the reason is only in the browser console. The dashboard therefore shows the raw error and logs it to the console, so the cause can be found.
4. **For disallowed origins, a JSON POST is never sent:** the preflight fails first. A plain GET is still answered, just not readable by the page.

## E27 — The leaderboard endpoint and view (Step 6.2)

**Data:** `src/thermopredict/leaderboard.json` (ships inside the package, so the API needs no `docs/` or `data/` folder) · **API:** `GET /experiments` · **Dashboard:** `frontend/src/Leaderboard.tsx` · **Tests:** `tests/test_experiments.py` (6) · Decision (2026-12-10): the leaderboard comes from the API, not from a file in the dashboard, so the dashboard stays a pure API client (T6). **The test set is not touched.**

**What's served:** the 8 models of the Phase 4 cross-validated leaderboard (`research_notes.md`), each with its name, family, phase, experiment-log entries, CV RMSE, validation RMSE / MAE / R² (null where never computed: the single-network row), and `served_as`, the `/models` name if it's one of the three served models. Plus the mean baseline (E01: val RMSE 16.990, MAE 14.664) for scale, and `test_set_used: false`. The file is validated against a declared schema at start-up: unknown fields are refused, `served_as` must be a served model name, and `test_set_used` must be `false`. The endpoint returns the models sorted by CV RMSE, best first.

**Tying it to its sources (tests):**

| Test | Checks |
|---|---|
| Matches the research notes | Parses the Phase 4 leaderboard table in `research_notes.md` and requires **every row to be identical** (name and all four numbers) |
| Baseline | Equals E01's validation row in `experiment_log.md` |
| Experiment IDs | Every cited entry (E03, E06, E11, E13–E15, E18, E19, E01) is a heading in the experiment log |
| Served models | The three `served_as` rows equal their own `metadata.json` (CV RMSE; validation RMSE and MAE to 3 decimals) |
| Order, test-set flag | Best first (XGBoost); `test_set_used` is `false` |

Changing one number in the JSON (SVR's CV RMSE, 3.854 → 3.855) makes the research-notes test fail; restoring it makes it pass. The S6 isolation test now also calls `/experiments` from a copy with no `docs/` or `data/`. Full suite: **79 passed**.

**In the browser:** the dashboard shows the leaderboard below the served models. Each row has the rank, name, family and phase, a bar for CV RMSE, the three validation scores and the log entries; the three served models are highlighted and badged. The bars start at zero and are exactly proportional (measured: XGBoost 117 px of a 173 px track = 68.0% = 3.085 / 4.536). A first version capped the longest bar's width to make room for its label, which would have distorted only that bar; the label was moved beside a separate track before the check. At phone width (375 px) the page doesn't scroll sideways; the table scrolls inside its card.

**Findings**
1. **One source of truth, enforced by a test.** The leaderboard numbers exist in the research notes (for people) and in `leaderboard.json` (for the API). Rather than trusting copies to stay equal, a test parses the documentation table and fails on any difference, down to 0.001 MW.
2. **Bars that start at zero make the differences look modest, and they are.** The best model's CV RMSE is 68% of the worst one's, a 1.45 MW gap on errors of 3–4.5 MW. For scale, the mean baseline (17 MW) would be almost four times the longest bar; it's stated in the note under the table rather than drawn.
3. **Limitation:** on a phone, the scores start off-screen (the table scrolls sideways inside its card). A narrow-screen layout isn't built.

## E28 — The prediction panel and the out-of-range warning (Step 6.3)

**Code:** `frontend/src/PredictionPanel.tsx`; `frontend/src/api.ts` (`postJson`, `ApiError` keeping the API's 422 messages per field) · Checked in a real browser (Chromium) against the running API · **The test set is not touched.**

**What it does:** four inputs (AT, V, AP, RH), each a slider and a number box. The slider spans the training range plus 15% on each side; the number box accepts anything, and **the API is the only validator**. Inputs start at the middle of each training range, taken from `/models`. Every change sends one `/predict` per served model (debounced 150 ms; a newer change cancels the older requests), and the three predictions are shown side by side with each model's CV RMSE. The out-of-range warning and the highlighted input rows come **only from the API's `out_of_range` field**; the dashboard never compares inputs with the training range itself. A 422 shows the API's message next to the field; a box that isn't a number shows "Enter a number" and sends nothing.

**Prediction T3 (warning exactly when the API flags it):** values typed into the number boxes as a user would, then the page compared with direct API calls on the same inputs, for all three models:

| Inputs (others at the middle of the range) | Warning on the page | API flags | Highlighted rows | All 3 predictions identical to the API |
|---|---|---|---|---|
| Middle of every range | — | — | — | Yes |
| AT = 37.11 (training max) | — | — | — | Yes |
| AT = 37.12 | AT | AT | AT | Yes |
| AT = 45, RH = 15 | AT, RH | AT, RH | AT, RH | Yes |
| AT = 1 | AT | AT | AT | Yes |
| V = 20, AP = 1040 | V, AP | V, AP | V, AP | Yes |

**T3 confirmed** in all 6 cases. The predictions on the page are the API's 64-bit values exactly (compared as numbers; the display rounds to 2 decimals). Just past the AT edge (37.11 → 37.12), XGBoost's prediction doesn't change (440.348 MW both times), as E23 found. At AT 45, RH 15 the three models spread from 413.4 to 440.0 MW, against about 4 MW in the middle of the range.

**A bug found and fixed during the check:** after RH = 120 (rejected: "RH: Input should be less than or equal to 100.2"), setting RH back to 63.23 and clearing AT still showed **the old RH error**. A box that isn't a number sends no request, so the previous result stayed on screen. The fix tags every finished request with the inputs it was made for, and shows only a result for the inputs now on screen. While a newer request is pending, the last predictions and their warning stay visible but dimmed, so dragging a slider doesn't flicker; errors from older inputs are never shown. After the fix, the same sequence shows only "Enter a number" next to AT, and then valid predictions once AT is filled in.

**Fast typing:** five AT values typed 20 ms apart (10, 20, 30, 40, 45). The final display equals the API's answer for AT = 45, the last value, and is flagged. Earlier requests were cancelled or ignored.

**Layout:** the input rows share fixed column widths, so the sliders line up; a first version sized each row separately and they didn't. At phone width (375 px), each label sits above its slider and number box, with no sideways scrolling.

**Findings**
1. **T3 confirmed:** the warning appears exactly when the API flags an input, for the right features, because the dashboard displays the flag instead of recomputing it. There's one rule for the range check, in one place.
2. **A stale result is a correctness bug, not a cosmetic one.** The old error described inputs no longer on screen. Tagging each result with its inputs makes "what's shown belongs to what's entered" a rule the code enforces.
3. **Seeing all three models together makes extrapolation visible:** they agree within about 4 MW in the middle of the range and spread by 27 MW at AT 45, RH 15. The warning tells you, and the spread shows you.
4. **Limitation:** these checks were run by script in the browser, not as an automated test that runs with `pytest` or `npm test`. A browser test runner (such as Playwright) isn't set up.

## E29 — Types generated from the API's schema (Step 6.4)

**Code:** `scripts/export_openapi.py` (exports the schema and generates the types) → `frontend/openapi.json` and `frontend/src/generated/api.ts`, both committed · **API change:** response models for `/health` and `/models` · **Tests:** `tests/test_openapi.py` (13) · **The test set is not touched.**

**Two gaps found first**

1. **Two endpoints had no declared response.** In the published schema, `/health` and `/models` returned `{}` ("anything"), so generated types would have been `unknown`. Both now declare a response model (`HealthResponse`, `ModelsResponse`, with `ServedModel`, `ValidationScores` and `Range`). A response model silently drops undeclared fields, so this was checked: `/models` still returns every metadata field unchanged. A test now requires every endpoint to declare a typed response.
2. **The usual generator can't run with this compiler.** `openapi-typescript` 7.13.0 (latest, and the `next` 7.0.0-rc.1) requires TypeScript 5, and builds its output with TypeScript's JavaScript API. The dashboard uses TypeScript 7.0.2, the native rewrite, whose npm package has **no JavaScript API at all** (`require('typescript').factory` is undefined). So forcing the install would break at runtime. `@hey-api/openapi-ts` allows TypeScript ≥ 5.5.3 on paper but is built the same way; `orval` is a much larger framework.

**The generator:** about 100 lines in `scripts/export_openapi.py`. It translates exactly the JSON Schema features this API uses (`$ref`, `anyOf`, `enum`, `const`, `type`, `items`, `properties`/`required`, `additionalProperties`, `propertyNames`), and **raises an error on anything else** (for example `pattern`, `oneOf`) instead of quietly producing `unknown`. Validation limits and defaults go into doc comments (`AT: Accepted: ≥ -90.0, ≤ 60.0`). It also writes an `Endpoints` map (`'POST /predict': { body: PredictRequest; response: PredictResponse }`), and the dashboard's `getJson` / `postJson` are typed by path through it, so the path chooses the body and response types. All hand-written API interfaces were removed from the dashboard.

**What the stricter types found in the dashboard**

| Problem | Fix |
|---|---|
| The panel sent model names taken from `Object.keys`, typed as any `string`; the API accepts only `"linear" \| "xgboost" \| "network_ensemble"` | The API now declares `/models`' keys as model names (`dict[ModelName, …]`, so `Record<"linear" \| …, ServedModel>`), and the panel uses that type |
| `Inputs` built with `Object.fromEntries(…) as Inputs`, an unchecked cast | Built field by field: `{ AT: …, V: …, AP: …, RH: … }` |
| The first version of the path-typing helper was too indirect for TypeScript to follow through a generic hook | Rewritten as plain lookup tables by path |

**Prediction T4:** three breaking changes made to `api.py` one at a time, then restored:

| Change to the API | Drift test before regenerating | TypeScript build after regenerating |
|---|---|---|
| Field `PE_MW` renamed `PE` | 2 failed | Fails: `Property 'PE_MW' does not exist on type 'PredictResponse'` at the 2 places it's used |
| Path `/predict` renamed `/predictions` | 2 failed | Fails: `'"/predict"' is not assignable to parameter of type '"/predict/batch" \| "/predictions"'` |
| Field `out_of_range` removed | 2 failed | Fails: 3 errors where the warning is built |

After restoring: the TypeScript build is clean and the drift tests pass. In the browser, the dashboard works as before: the same predictions (413.40 / 439.16 / 440.00 MW at AT 45, RH 15) and the same warning (AT, RH). Full suite: **92 passed**.

**Findings**
1. **T4 confirmed:** a renamed field, a renamed path and a removed field each fail the TypeScript build at exactly the lines that use them. With the old hand-written types, the build would have passed, because those types declared `PE_MW` whatever the API did. The failure would have reached the browser, where `undefined.toFixed()` throws while rendering.
2. **The contract has two halves, and both are now checked.** The build catches a dashboard that disagrees with the schema; the drift test catches a schema that disagrees with the API (someone changed the API and didn't regenerate).
3. **Making the contract explicit exposed loose spots on both sides:** two untyped endpoints in the API, and two unchecked assumptions in the dashboard. Each was invisible while the types were written by hand.
4. **A dependency's constraints can rule out the standard tool.** Choosing TypeScript 7 (the Vite template's default) excluded every generator that relies on TypeScript's JavaScript API. A small generator that rejects anything it doesn't understand was a safer choice than forcing an incompatible install.

## E30 — The sweep chart (Step 6.5)

**Code:** `frontend/src/SweepChart.tsx` (hand-built SVG; no chart library) · **API change:** `/models` also returns `accepted_range`, the physical limits `/predict` enforces, read from the request schema; types regenerated (`scripts/export_openapi.py`) · **Tests:** 4 new (published limits = enforced limits), 96 in all · **The test set is not touched.**

**What it shows:** the dashboard version of figure 21. Choose one input (AT, V, AP or RH); it's swept over 200 evenly spaced points from 15% below to 15% above its training range, clipped to what the API accepts. The other three inputs are held at the prediction panel's values. Each served model is called once with `/predict/batch` (200 rows), so a sweep is 3 requests. The chart shades the training range, marks the current value with a dashed line, and shows a crosshair with a tooltip on hover (including "outside the training range"). Every change is timed from the requests' start until React has written the new chart into the page.

**Design (dataviz method):** colour follows the model, never its rank (linear = slot 1 blue, XGBoost = slot 2 orange, network average = slot 3 aqua), from the reference palette's first three slots. These were validated with the palette script against this dashboard's own card surfaces: light (`#ffffff`) passes every check, with a contrast warning for aqua (2.82 : 1) that requires relief; dark (`#292524`) passes all checks. The relief is **direct labels at the line ends** (nudged apart when they'd collide) in addition to the legend. Lines are 2 px with a surface-coloured halo; the grid and axes are recessive; one y-axis. On narrow screens the direct labels give way to the legend.

**Why `accepted_range`:** the RH sweep would run to 111% (training max + 15%), which the API rejects (limit 100.2). Rather than copy the API's limits into the dashboard, `/models` now publishes them, read from the same `Field(ge=…, le=…)` declarations that enforce them. A test checks each published limit against `/predict` (at the limit, and 10⁻⁹ either side). The prediction panel's sliders now use them too, so a slider can no longer produce a value the API refuses (before, the RH slider went up to 111).

**Two bugs found while testing**

1. **The RH sweep always failed.** The last grid point, `lo + (hi − lo) × 199 / 199`, came out as **100.20000000000002**, one unit in the last place above the API's limit, and the API correctly rejected row 199 (`rows.199.RH: Input should be less than or equal to 100.2`). It's the same rounding effect as E21 and E24, but here it changes behaviour, not just the 13th decimal. Fixed by making both ends of the grid exact (`hi` for the last point, never above `hi` for any).
2. **The first timing measurement was wrong.** It waited for the next animation frame, and the Browser pane was hidden, so frames were throttled: about 730 ms per update while the requests took about 31 ms, and runs that never finished measuring. Now the timing stops when React has committed the chart (a layout effect, written straight to its label rather than through state). The paint follows on the next frame, about 16 ms later on a visible page.

**Prediction T5, speed:** 20 sweeps (all four inputs, with and without input changes) after the fixes, pane hidden:

| | Median | 95th percentile | Max |
|---|---|---|---|
| Request start → chart in the page | 27.5 ms | 35 ms | 125 ms |
| Of which, the 3 batch requests | 23.5 ms | — | 123 ms |

19 of 20 updates were under 100 ms. The one outlier (125 ms) spent 123 ms waiting for the requests, not rendering. Not included: the deliberate 150 ms pause after the last keystroke, and the final paint.

**Prediction T5, exactness (and T2):** with the other inputs at the training medians (AT 20.345, V 52.05, AP 1012.91, RH 74.965, as in figure 21), the browser's sweep data was fingerprinted (SHA-256 of the raw 64-bit values). Python rebuilt the same grids with the same arithmetic and predicted with the serving code:

| Input | x grid | linear | XGBoost | network average |
|---|---|---|---|---|
| AT, V, AP, RH | identical | identical | identical | identical |

**All 12 sweeps (2,400 predictions) are bit-identical** to the Python serving code. XGBoost has exactly one distinct value beyond each training edge, as in E23 (for example 23 points below and 23 above for AT; 26 below for RH; above RH's edge only the final point at 100.2 lies outside).

**Findings**
1. **T5 confirmed for exactness; for speed, confirmed at the median and 95th percentile, with 1 of 20 updates over 100 ms** (125 ms, from the requests). Rendering 600 points in SVG is not the cost; the requests are.
2. **T2 confirmed:** 2,400 values parsed by the browser are bit-identical to Python's. JSON carries 64-bit floats exactly between the two languages.
3. **A last-digit rounding error can change behaviour** when a value is checked against a limit: a grid meant to end at 100.2 ended just above it, and the API's (correct) strict check rejected the whole sweep. Endpoints that matter should be set exactly, not computed.
4. **Measure with a clock that the environment doesn't distort.** Frame-based timing on a hidden page measured the browser's throttling, not the dashboard.
5. **Limitation:** like E28, these were scripted browser checks, not an automated test runner.

## E31 — The dashboard contains no data (Step 6.6, prediction T6)

**Tests:** `tests/test_dashboard_static.py` (16) · **The test set is not touched.**

Three independent checks, as for S6:

1. **The production build** (`npm run build`) contains 4 files: `index.html`, one JavaScript bundle (234.5 kB; 73.6 kB gzipped), one CSS file and the icon. No CSV or JSON data. None of 22 data strings appear in the bundle: the CSV file names, the row counts (6698, 6,698, 1435), training edges (37.11, 2.34, 1033.3, 992.89, 100.15, 26.3), scores (3.085, 3.422, 4.536, 4.739, 3.678, 3.953), the baseline (16.99) and the medians (20.345, 74.965). The development-only `window.__sweep` hook is stripped. Positive control: strings that should be there are found (`/predict/batch`, `accepted_range`, `out_of_range`, "training range"). Searching for a number must allow for minification, which writes `0.15` as `.15`; none of the data values above begin with `0.`.
2. **With the API stopped**, the dashboard was reloaded in the browser. The only numbers left on the page are the API's address (`127.0.0.1`, `8000`) and "Phases 2–4" in a heading. Every score, range and prediction is gone, replaced by "Not available: TypeError: Failed to fetch".
3. **A source scan (pytest)** reads every data value the API serves (training ranges, row counts, every score in `metadata.json` and the leaderboard) and fails if any appears as a literal in `frontend/src` (the generated API types excluded), or if a source file mentions `.csv`, `data/raw`, `data/processed` or `metadata.json`. Positive control: copying `37.11` into `Leaderboard.tsx` makes it fail ("Leaderboard.tsx contains data values [37.11]"); restored, it passes.

Full suite: **112 passed**.

**Finding:** **T6 confirmed.** The dashboard's only source of numbers is the API: the build carries none, the page shows none without the API, and a test keeps it that way.

## E32 — The final evaluation on the test set (Step 7.1)

**Script:** `scripts/final_evaluation.py` · **Results:** `reports/final_test_results.json` (written once; the script refuses to run on the test set again) · **Test file:** `data/processed/test.csv`, 1,435 rows, SHA-256 `3bf1f1d6d34342b0…` (full hash in the results file) · Date: 2026-12-10

**Protocol.** Every leaderboard model and the mean baseline, with the settings chosen in Phases 2–4, fitted on the **training set only** (6,698 rows). Nothing was tuned or changed after the test set was read. The three served models are the saved artefacts (exactly what the API serves); the others were refitted with their logged settings:
- the degree-5 polynomial (standardised, least squares);
- the Random Forest (300 trees, `max_features` 2, `min_samples_leaf` 1, seed 42);
- kernel ridge (γ 1, λ 0.1, the project's own implementation);
- SVR (C 100, γ 1, ε 1, standardised).

The single-network row is the mean RMSE of the ensemble's five members. Uncertainty: 95% bootstrap intervals (2,000 resamples of the test rows, seed 42), and paired bootstrap differences between neighbouring ranks (the same resamples for both models).

**Dry run first (validation set):** all 8 models reproduced their logged validation RMSE to 0.001 MW, and the single-network mean reproduced 4.183. The script stops if any model doesn't. Only then was it run on the test set, once.

**Disclosure:** while checking the evaluation file's format, before the dry run, `head -5` printed 4 rows of `test.csv` (including PE) to the terminal. No setting depended on it: all were fixed in Phases 2–4, and none was changed afterwards.

**Test results**

| Model | Test RMSE | 95% CI | MAE | R² | Worst miss (actual − predicted) | CV | Val |
|---|---|---|---|---|---|---|---|
| **XGBoost** | **2.926** | 2.73–3.14 | 2.160 | 0.9701 | −24.65 | 3.085 | 3.422 |
| Random Forest | 3.158 | 2.98–3.36 | 2.367 | 0.9652 | −23.49 | 3.331 | 3.544 |
| Network, 64 × 64 tanh, average of 5 | 3.543 | 3.36–3.74 | 2.676 | 0.9562 | −21.64 | 3.678 | 3.953 |
| SVR (RBF) | 3.675 | 3.49–3.87 | 2.749 | 0.9529 | −21.78 | 3.854 | 4.108 |
| Kernel ridge (RBF) | 3.678 | 3.51–3.86 | 2.845 | 0.9528 | −20.56 | 3.850 | 4.094 |
| Network, single (mean of 5 members) | 3.791 | — | — | — | — | 3.930 | 4.183 |
| Polynomial, degree 5 | 3.962 | 3.78–4.15 | 3.109 | 0.9452 | −22.67 | 4.029 | 4.267 |
| Linear, 4 inputs | 4.483 | 4.31–4.67 | 3.612 | 0.9298 | −23.26 | 4.536 | 4.739 |
| Mean baseline | 16.938 | 16.48–17.34 | 14.663 | −0.0015 | −29.23 | — | 16.990 |

The single network's five members scored 3.753, 3.799, 3.775, 3.748 and 3.877.

**Paired differences between neighbours (test RMSE, MW, 95% bootstrap CI):**

| Comparison | Difference | 95% CI |
|---|---|---|
| XGBoost − Random Forest | −0.232 | −0.321 to −0.152 |
| Random Forest − network average | −0.385 | −0.490 to −0.289 |
| Network average − SVR | −0.131 | −0.214 to −0.046 |
| SVR − kernel ridge | −0.003 | −0.048 to +0.042 (no difference) |
| Kernel ridge − polynomial | −0.284 | −0.354 to −0.213 |
| Polynomial − linear | −0.522 | −0.622 to −0.421 |

Every neighbouring pair is distinguishable except SVR and kernel ridge, which were already tied in CV and on validation.

**Other checks:** 1 test row lies outside the training range (row_id 8061, RH 25.56). The API's `/predict/batch` returns exactly the serving code's predictions for all three served models on all 1,435 rows.

**Verdicts (U1–U6, recorded at the end of Phase 6)**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| U1 | Mean baseline about 17 MW (P1, Phase 1) | 16.938 | ✅ (P1 confirmed) |
| U2 | XGBoost between 2.9 and 3.8 MW | 2.926 | ✅ (near the lower bound) |
| U3 | Ranking: XGBoost, RF, network average, kernel ridge / SVR, polynomial, linear | Exactly this order; SVR ahead of kernel ridge by 0.003 (no real difference) | ✅ |
| U4 | Every model misses at least one hour by more than 25 MW | No model does; the worst miss is −24.65 MW (XGBoost). Only the mean baseline has 45 | ❌ Refuted |
| U5 | About 2 rows (0–5) flagged | 1 | ✅ |
| U6 | API predictions equal the serving code | Identical for all 3 | ✅ |

**Findings**
1. **The final ranking is the one chosen by cross-validation, and it isn't noise:** every gap between neighbours excludes zero, except the tie between SVR and kernel ridge. XGBoost is best on test (2.926 MW, R² 0.970), 0.23 MW ahead of the Random Forest and 1.56 MW ahead of the linear model.
2. **Every model scored better on test than on CV (by 0.05–0.18 MW) and on validation (by 0.26–0.50 MW).** The validation set contained three unusual cold hours that every model missed by 30–49 MW. Without them, XGBoost scored 2.821 on validation, much closer to its 2.926 on test. The test set has no such hours.
3. **U4 is refuted, and it shows what the "error floor" was:** a property of three hours in the validation set, not of the models. Predicting it for the test set assumed that such hours occur everywhere; at least in this sample of 1,435 test hours, they don't. Whether they're measurement problems or real operating conditions (for example, the plant not at full load) can't be decided from this data.
4. **Cross-validation was the better guide to test performance than the single validation set** (CV within 0.05–0.18 MW of test; validation 0.26–0.50 MW away). Five folds of 1,340 rows average out unusual hours that a single split of 1,435 rows can't.
5. **The served API reproduces the final evaluation exactly** (U6), so the scores reported here are the scores of the deployed models.
