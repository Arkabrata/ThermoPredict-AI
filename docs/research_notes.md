# Research Notes — ThermoPredict AI

Notes for each phase, recording what was done, what was found and what it means for the next phase. Each phase's notes are written before the next phase starts, so predictions are on record before any results.

---

## Phase 1 — Exploratory data analysis

**Data:** the full raw dataset, `data/raw/ccpp.csv` (9,568 rows; see decisions D1–D4 in [problem_statement.md](problem_statement.md)).
**Code:** `scripts/eda.py` (run `python scripts/eda.py`). Every number below comes from that script.
**Scope note:** EDA used the full dataset, before any train/validation/test split. That's acceptable here because no model was fitted or tuned and nothing was chosen based on test performance. From Phase 2 on, every statistic used to *build* a model (scaling, fitted parameters) comes from the training set only.

### 1.1 Distributions

![Distributions](../reports/figures/01_distributions.png)

| Variable | Mean | Median | Std | Skew | Shape |
|---|---|---|---|---|---|
| AT (°C) | 19.65 | 20.34 | 7.45 | −0.14 | Two peaks, near 14 °C and 25 °C |
| V (cm Hg) | 54.31 | 52.08 | 12.71 | +0.20 | Uneven, with tall spikes near 40–41 and around 70 |
| AP (mbar) | 1013.26 | 1012.94 | 5.94 | +0.27 | Bell-shaped, narrow, centred near standard atmospheric pressure |
| RH (%) | 73.31 | 74.97 | 14.60 | −0.43 | Skewed left, with a sharp cut-off at 100 % |
| PE (MW) | 454.37 | 451.55 | 17.07 | +0.31 | Two peaks, near 440 MW and 467 MW |

**Interpretation**
- AT's two peaks most likely reflect cool and warm seasons. PE's two peaks mirror them, with high output in cool hours and low output in warm hours (confirmed in 1.2).
- V's spikes suggest the condenser runs at a small number of common operating levels.
- The mean-only baseline predicts 454 MW, which falls **between** PE's two peaks, so few real hours are close to it. Its RMSE is about 17 MW.
- The variables have very different scales (AP ≈ 1013 ± 6, AT ranges 2–37). Standardising the features will be needed for gradient descent in Phase 2.
- Linear regression does **not** require normally distributed inputs. Its assumptions are about the residuals, which get checked in Phase 2.

### 1.2 Each input vs PE

![Scatter vs PE](../reports/figures/02_scatter_vs_PE.png)

Average PE for the hours with the lowest 5 % of each input vs the highest 5 %:

| Input | PE at low input | PE at high input | Difference |
|---|---|---|---|
| AT | 485.2 MW | 432.7 MW | **−52.6 MW** |
| V | 476.0 MW | 435.0 MW | −41.0 MW |
| AP | 444.8 MW | 473.3 MW | +28.6 MW |
| RH | 442.0 MW | 465.1 MW | +23.0 MW |

**Interpretation**
- **AT:** a tight, nearly straight downward relationship that flattens slightly above about 28 °C. *Physics:* warmer air is less dense, so the compressor takes in less air mass per second and the gas turbine (Brayton cycle) produces less.
- **V:** downward, forming vertical stripes at the common operating levels. PE still varies by about ±20 MW within a single stripe. *Physics:* poorer condenser vacuum raises the steam turbine's exhaust pressure, so the steam does less work (Rankine cycle).
- **AP:** upward but widely scattered. *Physics:* denser air gives more air mass flow.
- **RH:** a weak upward trend. This is unexpected, because humid air is slightly *less* dense. Hypothesis: confounding by AT (investigated in 1.3 and 1.4).

### 1.3 Correlation matrix

![Correlation matrix](../reports/figures/03_correlation_matrix.png)

|    | AT | V | AP | RH | PE |
|---|---|---|---|---|---|
| **AT** | 1.000 | 0.844 | −0.508 | −0.543 | −0.948 |
| **V** | 0.844 | 1.000 | −0.414 | −0.312 | −0.870 |
| **AP** | −0.508 | −0.414 | 1.000 | 0.100 | 0.518 |
| **RH** | −0.543 | −0.312 | 0.100 | 1.000 | 0.390 |
| **PE** | −0.948 | −0.870 | 0.518 | 0.390 | 1.000 |

The hand-written `pearson_r()` gives the same r(AT, PE) as pandas: −0.948128.

**Interpretation**
- **AT dominates:** r² = 0.899, so a straight line on AT alone explains about 90 % of PE's variance. The rough error left over is 17.07 × √(1 − 0.899) ≈ 5.4 MW. This is arithmetic on the full dataset, not a held-out model result.
- **The inputs overlap:** the single-input r² values add up to 2.08, far above 1, so the inputs share information.
- **Multicollinearity:** AT and V have r = +0.84. On hot days condenser vacuum is also worse, plausibly because the cooling water is warmer. In a linear model this makes the individual AT and V coefficients unstable, even if predictions are fine. That motivates Ridge regression.
- AT is also correlated with RH (−0.54) and AP (−0.51): cool hours tend to be more humid and to have higher pressure.

### 1.4 Controlling for temperature

![RH vs PE by temperature band](../reports/figures/04_RH_vs_PE_by_temperature.png)

**Method A: RH slope within 4 °C temperature bands**

| AT band (°C) | Hours | r(RH, PE) | PE change per +10 % RH |
|---|---|---|---|
| 4–8 | 576 | −0.241 | −1.32 MW |
| 8–12 | 1,235 | −0.196 | −1.00 MW |
| 12–16 | 1,569 | −0.103 | −0.47 MW |
| 16–20 | 1,240 | −0.483 | −2.08 MW |
| 20–24 | 1,663 | −0.460 | −2.31 MW |
| 24–28 | 1,833 | −0.456 | −2.02 MW |
| 28–32 | 1,182 | −0.214 | −0.94 MW |
| **All hours pooled** | 9,568 | **+0.390** | **+4.56 MW** |

**Method B: partial correlation with PE, after removing AT's straight-line effect**

| Input | Raw r | Partial r (AT removed) |
|---|---|---|
| V | −0.870 | −0.408 |
| AP | +0.518 | +0.136 |
| RH | +0.390 | **−0.467** |

**Interpretation**
- **RH is a Simpson's paradox.** All 7 temperature bands show a *negative* RH effect, while the pooled data shows a positive one. Cold hours are both more humid and more productive, which creates the misleading pooled trend. Once AT is held fixed, more humidity means less output, matching the physics.
- **AP:** most of its raw correlation was AT showing through. A small positive effect remains.
- **V:** keeps a substantial independent effect, so the condenser carries information that AT doesn't.
- The within-band lines are roughly parallel, so an additive model is a reasonable first approach.
- **Limitations:** both methods control for AT only, and only approximately (AT still varies within each 4 °C band, and Method B removes only a straight-line effect). They don't control for V or AP.

### Phase 1 summary

1. AT is the dominant predictor. The AT–PE relationship is close to linear, with slight curvature at high temperatures.
2. V adds substantial independent information. AP and RH add smaller amounts.
3. Looking at one variable at a time can mislead: RH's raw direction is reversed.
4. The features are strongly correlated with each other (AT–V r = +0.84).
5. The data quality is good (Phase 0). No transformation or removal of data is needed before modelling.

### Predictions for Phase 2 (recorded before any model is fitted)

| # | Prediction | Basis |
|---|---|---|
| P1 | A mean-only baseline will have a test RMSE of about **17 MW**. | Std of PE = 17.07 MW |
| P2 | Linear regression on **AT alone** will reach R² ≈ **0.90** and RMSE ≈ **5–6 MW** on held-out data. | r(AT, PE)² = 0.899 |
| P3 | Linear regression on **all four inputs** will beat P2, but only modestly, because the inputs overlap. | The r² values sum to 2.08; V's partial r = −0.41 |
| P4 | The **RH coefficient will be negative** in the four-input linear model. | Every band's slope is negative; partial r = −0.47 |
| P5 | The **AP coefficient will be small** compared with its raw correlation. | Partial r = +0.14 |
| P6 | The **AT and V coefficients will be less stable** (more sensitive to the data sample) than the AP and RH coefficients. | AT–V r = +0.84 |
| P7 | Residual plots will show slight curvature at high AT that a linear model misses. | The flattening above about 28 °C in 1.2 |

Each prediction will be marked as confirmed or refuted, with evidence, in the Phase 2 notes.

---

## Phase 2 — Mathematical foundations

**Code:** `scripts/split_data.py`, `linear_regression.py`, `residual_analysis.py`, `gradient_descent.py`, `polynomial_regression.py`, `ridge_regression.py`, `lasso_regression.py`
**Theory:** [mathematical_foundations.md](mathematical_foundations.md) §1–§5 · **Full results:** [experiment_log.md](experiment_log.md), E01–E10
**Data:** train 6,698 / validation 1,435 rows (seed 42). **The test set has not been used.**

Everything in Phase 2 was implemented from scratch in NumPy (no scikit-learn) and checked against an independent reference: `np.linalg.lstsq`, the normal equation, or the optimality conditions.

### What was built

| Step | Method | How it was checked |
|---|---|---|
| 2.1 | Derivation of least squares: $\theta^* = (X^\top X)^{-1}X^\top y$ | Worked example by hand, confirmed in NumPy |
| 2.2 | Reproducible 70/15/15 split, metric functions, mean baseline | Every row used once; leakage from duplicate pairs counted |
| 2.3 | Normal equation | Matches `lstsq` to 3 × 10⁻⁹; $X^\top r \approx 0$ |
| 2.4 | Residual diagnostics | — |
| 2.5 | Batch gradient descent with standardisation | Matches the normal equation to 10⁻⁶; divergence just above the predicted α_max |
| 2.6 | Polynomial features (degree 1–6) | Feature counts match $\binom{p+d}{d} - 1$ |
| 2.7 | Ridge (closed form), VIF, bootstrap | Spread ÷ √VIF is nearly constant across inputs, as theory predicts |
| 2.8 | Lasso by coordinate descent | KKT conditions hold to 10⁻⁷ (10⁻⁵ at the two smallest λ) |

### Verdicts on the Phase 1 predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | Mean baseline RMSE ≈ 17 MW | 16.99 MW on validation | ✅ on validation; test pending |
| P2 | AT alone: R² ≈ 0.90, RMSE 5–6 MW | R² 0.892, RMSE 5.59 MW | ✅ |
| P3 | Four inputs beat AT alone, but modestly | 5.59 → 4.74 MW (−15 %) | ✅ |
| P4 | RH weight is negative | −0.159 MW/% | ✅ |
| P5 | AP weight is small | +0.3 MW per std | ✅ |
| P6 | AT and V weights are least stable | Bootstrap spread follows VIF (AT 6.0, V 4.0) | ✅, but practically small (±2 %) |
| P7 | Straight line misses curvature at high AT | U-shaped residuals; +5.8 MW above 32 °C | ✅ |

All seven were confirmed. The Phase 1 analysis, done before any model was fitted, correctly predicted the structure the models then found.

### Main findings

1. **Temperature dominates.** With the others held fixed, each 1 °C rise costs about 2 MW (≈ 14.9 MW per standard deviation of AT). V, RH and AP are corrections of about 2.9, 2.3 and 0.3 MW per standard deviation.
2. **The relationship is convex in AT.** A single AT² term (E05) removed most of the residual pattern and cut validation RMSE from 4.74 to 4.54 MW. That's the biggest gain from any single change after adding the inputs themselves.
3. **More flexibility gives shrinking returns.** Polynomial degree 2 → 5 improves validation RMSE by 0.21 MW using about 8× as many parameters. The train/validation gap widens steadily, the early sign of overfitting.
4. **Regularisation didn't improve accuracy** (Ridge and Lasso each gained < 0.01 MW). With 6,698 rows, the limiting factor was **bias** (missing curvature), not **variance**. It was still useful as a diagnostic: it showed the weights are stable and that a few terms carry nearly all the predictive power.
5. **Domain knowledge beat automatic selection at small model sizes.** E05 (5 hand-picked terms) scored 4.535 MW; Lasso's 6-term model scored 4.634 MW.
6. **There's an error floor.** A few cold hours fall 30–43 MW below every model's prediction. Conditions suggest about 480 MW, but actual output was about 436–449 MW, consistent with the plant not being at full load. No model using only AT, V, AP and RH can predict these, so they limit the achievable RMSE.
7. **Standardisation is essential for iterative training.** It reduced the condition number from 4.4 × 10¹⁰ to 23.8; without it, gradient descent stalls. The same will apply to neural networks in Phase 4.
8. **Strong regularisation can bring back misleading relationships.** At large λ, Ridge weights move toward the raw correlations, and RH's sign flips back to positive (the Simpson's paradox from Phase 1).

### Validation leaderboard at the end of Phase 2

| Model | Terms | Val RMSE (MW) | Val R² |
|---|---|---|---|
| E01 Mean baseline | 0 | 16.990 | −0.001 |
| E02 Linear, AT only | 1 | 5.587 | 0.892 |
| E03 Linear, 4 inputs | 4 | 4.739 | 0.922 |
| E05 Linear + AT² | 5 | 4.535 | 0.929 |
| E06 Polynomial d = 3 | 34 | 4.376 | 0.934 |
| E06 Polynomial d = 5 | 125 | 4.267 | 0.937 |
| E08 Ridge, d = 5 | 125 | **4.260** | — |

**Choice of degree is still open.** Differences of less than 0.1 MW between degrees 3–6 come from a single validation split and could reflect which hours landed in it. This will be revisited with k-fold cross-validation in Phase 3.

### Limitations of Phase 2

- **One random split:** every comparison uses the same 1,435 validation rows, and small differences aren't tested for significance.
- **Hyperparameters were chosen on validation:** degree and λ were selected by validation RMSE, so the best validation scores are slightly optimistic. The untouched test set is what corrects for this.
- **Two Lasso fits didn't fully converge** (E10, smallest λ values). Their scores are within 0.01 MW of converged neighbours, so the conclusions are unaffected.
- **Heavy-tailed residuals** make RMSE sensitive to a few hours. MAE is reported alongside for that reason.

### Predictions for Phase 3 (recorded before any Phase 3 model is fitted)

| # | Prediction | Basis |
|---|---|---|
| Q1 | A **single decision tree** (depth tuned on validation) will **not** beat the degree-5 polynomial (4.26 MW). | A tree predicts in steps, so a smooth, mostly linear AT effect needs many splits to approximate. |
| Q2 | **Random Forest and gradient boosting (XGBoost)** will **beat 4.26 MW** on validation. | Ensembles capture interactions and local structure automatically and average away the step artefacts of a single tree. |
| Q3 | Tree ensembles will show a **much larger train/validation gap** than the polynomial models (train RMSE far below validation). | Trees can almost memorise the training rows. |
| Q4 | **Every Phase 3 model will still miss the three cold-weather hours** (row_id 7664, 3383, 7398) by more than 25 MW. | The plant was probably not at full load; nothing in the four inputs reveals that. |
| Q5 | Tree-based feature importance will rank **AT first and V second**. | Phase 1 correlations, and the Lasso entry order (E09) |
| Q6 | **SVR with an RBF kernel**, on standardised inputs, will be competitive with the degree-5 polynomial (within ±0.2 MW). | Both are smooth, flexible function classes. |
| Q7 | Under **5-fold cross-validation** on the training set, the **spread across folds** for polynomial degrees 3–6 will be **larger than the differences between them**, so a lower degree will be defensible. | Differences on a single split were < 0.1 MW. |

Each prediction will be marked as confirmed or refuted in the Phase 3 notes.
