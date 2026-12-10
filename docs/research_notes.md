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

---

## Phase 3 — Classical machine learning

**Code:** `scripts/cross_validation.py`, `decision_tree.py`, `random_forest.py`, `gradient_boosting.py`, `kernel_methods.py`
**Theory:** [mathematical_foundations.md](mathematical_foundations.md) §6–§10 · **Full results:** [experiment_log.md](experiment_log.md), E11–E15
**Data:** train 6,698 / validation 1,435 rows (seed 42). Hyperparameters were chosen by **5-fold cross-validation on the training set**, using the same folds for every model. Validation was used only to report. **The test set has not been used.**

Each method was first built from scratch (or its key part was), checked against a library, and then tuned with the library version.

### What was built

| Step | Method | From scratch | How it was checked |
|---|---|---|---|
| 3.1 | k-fold cross-validation, paired fold differences, one-SE rule | Fold splitting and CV loop | A scikit-learn pipeline on the same folds matches to 3 × 10⁻¹² |
| 3.2 | Regression tree | SSE splits with running sums, recursive growth | Identical to scikit-learn up to depth 5; deeper differences traced to exact ties |
| 3.3 | Bagging, out-of-bag error, Random Forest | Bootstrap, averaging, OOB bookkeeping | OOB share 0.368 = 1/e; scikit-learn bag agrees to 3 decimals |
| 3.4 | Gradient boosting, XGBoost | Residual fitting with shrinkage | Identical to scikit-learn for 105 trees; first difference is an exact tie in a 4-row node |
| 3.5 | Kernel ridge, SVR | RBF kernel matrix + Cholesky solve | Matches scikit-learn `KernelRidge` to 4 × 10⁻¹² |

### Verdicts on the Phase 2 predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | A single tree won't beat the degree-5 polynomial | Depth 7: +0.181 MW in CV, worse on 5/5 folds | ✅ |
| Q2 | Random Forest and XGBoost will beat 4.26 MW | RF val 3.544; XGBoost val 3.422 | ✅ |
| Q3 | Tree ensembles show a much larger train/validation gap | RF 1.19 vs 3.33 (CV); XGBoost 0.93 vs 3.09; polynomial 3.92 vs 4.03 | ✅ |
| Q4 | Every model misses the 3 cold hours by > 25 MW | Five model families: 33–48 MW | ✅ |
| Q5 | Importance ranks AT first, V second | RF and XGBoost, impurity/gain and permutation | ✅ |
| Q6 | SVR within ±0.2 MW of the polynomial | −0.175 MW in CV, better on 5/5 folds | ✅ (narrowly) |
| Q7 | CV spread for degrees 3–6 larger than their differences | Degree 5 beats degree 3 on 5/5 folds by 4.7 SE | ❌ |

Six of seven were confirmed. **Q7 was wrong, and usefully so:** a single split has no error bar, and paired cross-validation showed that differences of 0.1 MW, which looked like noise, were real.

### Main findings

1. **Tree ensembles are clearly the best classical models.** XGBoost reaches CV 3.085 MW (val 3.422), 0.94 MW better than the polynomial and 0.25 MW better than the Random Forest, on every fold.
2. **The models split into two groups.** Smooth models (linear, polynomial, kernel ridge, SVR) reach CV 3.85–4.54 MW. Tree ensembles reach 3.09–3.33 MW. The gap of about 0.77 MW suggests sharp, region-like structure that a smooth surface can't follow. A plausible, unproven source is V's small set of common values (the stripes in Step 1.2), which may correspond to condenser operating states.
3. **A single tree loses, an average of trees wins.** One tree approximates the smooth AT slope with a staircase and is worse than the polynomial (Q1). Averaging 300 trees (bagging) cuts validation RMSE from 4.88 to 3.64 MW. Boosting, which fits each new tree to the remaining errors, does better still.
4. **A large train/validation gap doesn't by itself mean a bad model.** XGBoost fits the training rows to 0.93 MW yet generalises better than anything else. Only held-out error can judge generalisation.
5. **Boosting needs a small learning rate and early stopping; a forest doesn't.** With η = 1, held-out error is lowest after 47 trees and then rises. With η = 0.1 it reaches 3.23 MW and stays almost flat after 1,500 trees; the chosen XGBoost (η = 0.03) uses 2,306. A forest's OOB error never rises as trees are added.
6. **Paired cross-validation is the right way to compare models.** Fold difficulty affects every model alike, so the SE of a paired difference is much smaller than either model's spread. Every ranking above holds on all 5 folds.
7. **The cold-hour error floor is a property of the data, not the models.** Five model families miss row_ids 7664, 3383 and 7398 by 33–48 MW and agree with each other to within about 4 MW. Without these three hours, XGBoost's validation RMSE falls from 3.42 to 2.82 MW.
8. **Feature importance depends on the model and the measure.** V has 32 % of the Random Forest's impurity share but 6.6 % of XGBoost's gain. Permutation importance on validation data is more comparable: AT costs 13.7 MW (RF) and 17.1 MW (XGBoost) when shuffled, V 4.6 and 3.5 MW, AP and RH about 1 MW or less.
9. **Libraries can disagree for legitimate reasons.** Every from-scratch versus scikit-learn difference in trees and boosting was traced to an exact tie: two features giving the same split and gain in a node of a few rows. Both answers are equally optimal.

### Cross-validated leaderboard at the end of Phase 3

| Model | Train RMSE | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|---|
| Mean baseline | — | — | 16.990 | — | −0.001 |
| Linear, 4 inputs | — | 4.536 | 4.739 | — | 0.922 |
| Single tree, depth 7 | — | 4.210 | 4.330 | 3.143 | 0.935 |
| Polynomial, degree 5 | 3.921 | 4.029 | 4.267 | 3.113 | 0.937 |
| SVR (RBF, C 100, γ 1, ε 1) | 3.494 | 3.854 | 4.108 | 2.774 | 0.942 |
| Kernel ridge (RBF, γ 1, λ 0.1) | 3.493 | 3.850 | 4.094 | 2.865 | 0.942 |
| Random Forest (300 trees, max_features 2) | 1.187 | 3.331 | 3.544 | 2.343 | 0.957 |
| **XGBoost** (depth 6, η 0.03, subsample 0.8, 2,306 rounds) | 0.926 | **3.085** | **3.422** | **2.165** | **0.959** |

### Limitations of Phase 3

- **One seed per model.** Random Forest, XGBoost (row subsampling) and the CV folds all use seed 42. Seed-to-seed variation wasn't measured, so differences of a few hundredths of a MW between models shouldn't be over-read. The main gaps are 3–22 SE of the paired difference and consistent on all 5 folds, so they aren't in doubt.
- **Grid edges.** The best SVR γ sits at the edge of its grid. Kernel ridge suggests larger γ doesn't help, but SVR wasn't checked there.
- **Selection is still optimistic.** Hyperparameters were chosen by CV on the training set, so CV scores are slightly optimistic for the chosen settings. Validation and, finally, the test set correct for this.
- **Interpretation of V's structure is a hypothesis.** The link between V's discrete levels and the tree ensembles' advantage is plausible but untested.
- **Kernel methods don't scale** (n² memory, n³ time). That's fine at 6,698 rows, not at millions.

### Predictions for Phase 4 (recorded before any network is trained)

Phase 4 builds a feed-forward neural network (multilayer perceptron) from scratch in NumPy, then in PyTorch. These predictions use the same 5 folds and the same validation set.

| # | Prediction | Basis |
|---|---|---|
| R1 | A network with **no hidden layer** (linear output, MSE loss), trained by gradient descent, will reproduce the four-input linear regression (val RMSE 4.739) to within 0.01 MW. | It is the same model with the same convex loss (Step 2.5 showed gradient descent reaches the normal-equation solution). |
| R2 | Without input standardisation, training will stall or diverge at learning rates that work well with standardised inputs. | Phase 2: the condition number falls from 4.4 × 10¹⁰ to 23.8 with standardisation. |
| R3 | The best small network (1–2 hidden layers, tuned by CV) will **beat the kernel methods** (CV < 3.85 MW) but **not beat XGBoost** (CV ≥ 3.085 MW). | A network is far more flexible than a degree-5 polynomial, but its fitted surface is continuous, and Phase 3 found that smooth models trail the tree ensembles by about 0.77 MW. |
| R4 | A network large enough to overfit, trained without early stopping or weight decay, will show a held-out error that reaches a minimum and then rises, like boosting with η = 1. | Bias–variance; E14 learning curves. |
| R5 | Validation RMSE will vary across random initialisations by **at least 0.03 MW** (standard deviation over 5 seeds), comparable to the differences between nearby architectures. | The loss is non-convex, so different seeds reach different solutions. |
| R6 | **Every network will still miss the three cold hours by more than 25 MW.** | Q4 held across five model families; the cause is outside the four inputs. |
| R7 | The NumPy implementation will match PyTorch's gradients (same weights, same batch) to within 10⁻⁶ relative error. | Backpropagation is exact; only floating-point rounding should differ. |

Each prediction will be marked as confirmed or refuted in the Phase 4 notes.

---

## Phase 4 — Neural networks

**Code:** `scripts/neural_network.py`, `optimisers.py`, `network_cv.py`, `network_ensemble.py`, `pytorch_network.py`
**Theory:** [mathematical_foundations.md](mathematical_foundations.md) §11–§14 · **Full results:** [experiment_log.md](experiment_log.md), E16–E20
**Data:** train 6,698 / validation 1,435 rows (seed 42). Network size, optimiser, early stopping and averaging were chosen on the training set (the same 5 folds as every Phase 3 model, or fold 1 alone for the learning rate in Step 4.2). Validation was used only to report. **The test set has not been used.**

The network, backpropagation and all three optimisers were written from scratch in NumPy, checked at every level, and only then rebuilt in PyTorch.

### What was built

| Step | Method | How it was checked |
|---|---|---|
| 4.1 | Multilayer perceptron, backpropagation, full-batch gradient descent | Gradients match finite differences to 10⁻¹¹; with no hidden layer it reproduces the normal equation |
| 4.2 | Mini-batch SGD, momentum, Adam | Same network and initial weights for every optimiser; learning-rate grid widened until no optimiser's best was at the edge (except SGD) |
| 4.3 | Network size by 5-fold CV; seed variation; overfitting test | Reference models recomputed on the same folds and matching earlier entries |
| 4.4 | Early stopping (separate stopping set) and averaging networks | Stopping set kept separate from the scoring rows in every fold |
| 4.5 | The same network in PyTorch | Autograd gradients and `torch.optim.Adam` reproduce the NumPy code to 10⁻¹⁵–10⁻¹⁷ in 64-bit |

### Verdicts on predictions R1–R7 (recorded at the end of Phase 3)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| R1 | No hidden layer reproduces linear regression to within 0.01 MW | Val RMSE equal to 10⁻¹² MW; weights to 3 × 10⁻⁹ | ✅ |
| R2 | Without standardisation, training stalls or diverges | Not run: every network in Phase 4 used standardised inputs and target | ⏳ Not tested |
| R3 | Best network beats kernel ridge (CV < 3.85) but not XGBoost | Best single network CV 3.883: tied with kernel ridge (+0.032, 1/5 folds); 0.80 behind XGBoost | ❌ Half refuted |
| R4 | A large network without early stopping overfits | 128 × 128: held-out minimum near epoch 170, then rises from 3.88 to 4.6 MW | ✅ |
| R5 | Seed std of val RMSE ≥ 0.03 MW | 0.071 (NumPy), 0.050 (PyTorch) | ✅ |
| R6 | Every network misses the 3 cold hours by > 25 MW | 33–49 MW in every run | ✅ |
| R7 | NumPy gradients match PyTorch to 10⁻⁶ | 7 × 10⁻¹⁷ (64-bit), 6 × 10⁻⁸ (32-bit) | ✅ |

Five confirmed, one half refuted, one not tested. **R3's miss is informative:** the prediction assumed a far more flexible model would beat a kernel method, but one network is still a smooth function, and it landed with the other smooth models. R2 remains open; it's a quick check if wanted, but the Phase 2 gradient-descent study (κ falling from 4.4 × 10¹⁰ to 23.8) already showed the mechanism.

### Main findings

1. **A single network is a good smooth model, not a better one.** The best single network (64 × 64 tanh, CV 3.883) beats the polynomial on every fold but only ties kernel ridge. Like every smooth model, it trails the tree ensembles by about 0.8 MW. This is the strongest support yet for the Phase 3 reading: the remaining structure is sharp and region-like.
2. **Averaging networks is what moves the result.** Five networks trained with different seeds and averaged score CV **3.678** MW, better than kernel ridge on every fold (−0.172 MW, 13 SE), placing networks between kernel ridge and the Random Forest. XGBoost (3.085) remains best by 0.59 MW on every fold.
3. **Averaging works best on varied, flexible members.** Early stopping made single networks slightly better but the average worse (3.758 vs 3.678). PyTorch's smaller default initialisation did the same: better, more similar members, a smaller averaging gain, and the same final average. This is the same logic as fully grown trees in a Random Forest.
4. **How a network is trained matters as much as its shape.** Plain full-batch gradient descent needed about 20 s and 20,000 steps to reach what mini-batch methods reach in 0.3 s (about 60× faster). Full-batch training also sat on long flat stretches. Among the mini-batch optimisers, differences were small on this well-scaled problem.
5. **Depth helps more than width.** At about the same number of weights, two layers of 16 units (CV 3.919) beat one layer of 64 (4.000). Beyond 64 × 64, a larger network only overfits unless it's stopped early.
6. **Random seeds matter.** Changing only the seed moves validation RMSE by 0.05–0.07 MW (standard deviation), more than the differences between the largest architectures. A ranking built on one seed was slightly lucky (seed 42: 3.875; 5-seed mean: 3.930). Network comparisons need several seeds.
7. **The implementation is verified at every level:** finite differences (10⁻¹¹), equivalence to linear regression (10⁻¹²), PyTorch gradients (10⁻¹⁷) and a step-by-step replay of training (10⁻¹⁵). Idiomatic PyTorch, with its own defaults, reproduces the averaged result statistically (CV 3.684 vs 3.678; val 3.958 vs 3.953).
8. **The cold-hour error floor holds for a sixth model family.** Every network misses the same three hours by 33–49 MW.

### Cross-validated leaderboard at the end of Phase 4

| Model | CV RMSE | Val RMSE | Val MAE | Val R² |
|---|---|---|---|---|
| Linear, 4 inputs | 4.536 | 4.739 | 3.649 | 0.922 |
| Polynomial, degree 5 | 4.029 | 4.267 | 3.113 | 0.937 |
| Network, 64 × 64 tanh, single (5-seed mean) | 3.930 | 4.183 | — | — |
| SVR (RBF) | 3.854 | 4.108 | 2.774 | 0.942 |
| Kernel ridge (RBF) | 3.850 | 4.094 | 2.865 | 0.942 |
| **Network, 64 × 64 tanh, average of 5** | **3.678** | **3.953** | **2.688** | **0.946** |
| Random Forest | 3.331 | 3.544 | 2.343 | 0.957 |
| **XGBoost** | **3.085** | **3.422** | **2.165** | **0.959** |

(The single-network val RMSE is the mean over 5 seeds, from E18.)

### Limitations of Phase 4

- **One activation function (tanh)**, one learning rate (chosen on fold 1 only) and one epoch budget for every size. ReLU, learning-rate schedules, weight decay and dropout weren't tried.
- **Five seeds** per configuration. Averaging more networks wasn't tested; the gain curve was flattening but hadn't stopped.
- **Seed noise in the size search:** Step 4.3 used one seed per architecture, and Step 4.4 showed the seed effect is comparable to the differences between the largest sizes.
- **R2 wasn't tested.**
- The ensemble is a different kind of model from the "best small network" R3 was written about, so it's reported separately rather than used to change R3's verdict.

### Reproducibility

Steps 4.3–4.5 were each run twice with identical output (timings aside). Steps 4.1 and 4.2 were re-run for this summary and reproduce E16 and E17 exactly; figure 16 is byte-identical. Figure 17 is not, only because its right panel plots wall-clock time.

### Predictions for Phase 5 (recorded before any backend code is written)

Phase 5 wraps the trained models in a FastAPI service. Its job is to serve **exactly** the models evaluated here, so most predictions are about faithfulness and behaviour rather than accuracy. The models to serve are an open decision; the working assumption is XGBoost (best CV), the 5-network average, and the four-input linear model as an interpretable baseline.

| # | Prediction | Basis |
|---|---|---|
| S1 | A model saved to disk and loaded by the API gives **the same predictions** on the 1,435 validation rows as the training script, to within 10⁻⁶ MW (bit-identical for XGBoost and the linear model). | Saving stores the fitted parameters; nothing is re-fitted. Any larger difference would mean a different preprocessing step (for example, standardisation statistics not saved with the network). |
| S2 | **Outside the training range**, the models disagree in a predictable way: XGBoost's prediction goes flat (constant) beyond the extreme AT values seen in training, while the linear model and the networks keep changing. | Trees can only predict values seen in their leaves; smooth models extrapolate their fitted shape. So the API needs to flag inputs outside the training range. |
| S3 | A single prediction request answered by XGBoost takes **under 20 ms** end to end on this machine (median of 100 requests). | Predicting one row through 2,306 trees is microseconds to milliseconds; HTTP and JSON overhead dominate. |
| S4 | A batch request for all 1,435 validation rows takes **under 1 second** for every served model. | Prediction is vectorised in both XGBoost and NumPy. |
| S5 | **Invalid inputs** (missing fields, non-numbers, physically impossible values such as RH < 0 or > 100.2) are rejected with a clear validation error, never a server crash. | FastAPI validates request bodies against a declared schema (Pydantic). |
| S6 | The API **never reads the test set.** A test that runs the service while the test file is unavailable will pass. | The test set is reserved for the single final evaluation in Phase 7. |

Each prediction will be marked as confirmed or refuted in the Phase 5 notes.

---

## Phase 5 — Backend

**Code:** `src/thermopredict/` (`serving.py`, `api.py`) · **Scripts:** `train_final_models.py`, `check_api.py`, `extrapolation.py`, `api_performance.py` · **Tests:** `tests/` (61) · **Full results:** [experiment_log.md](experiment_log.md), E21–E25
**Data:** the served models were fitted on the training set only (6,698 rows), with settings chosen in Phases 2–4. Validation was used only to check that serving reproduces the logged scores. **The test set has not been used**, and Step 5.5 shows the API can't use it.

The goal was to serve **exactly** the models evaluated earlier, so most of the work was checking faithfulness and failure behaviour rather than accuracy.

### What was built

| Step | Piece | How it was checked |
|---|---|---|
| 5.1 | Train, save and reload the three served models; `metadata.json` with provenance | Reloaded predictions vs training-time predictions on all validation rows |
| 5.2 | FastAPI app: `/health`, `/models`, `/predict`, strict input validation | 22 (then 28) valid and invalid requests; a real uvicorn server |
| 5.3 | Out-of-range flag on every prediction | One-input sweeps over the whole accepted range (figure 21); flag cases through the API |
| 5.4 | `/predict/batch` (1 to 10,000 rows) | Reproduces the logged validation scores; timed end to end on a real server |
| 5.5 | pytest suite (61 tests), including three no-test-set checks | Four faults put in on purpose; each was caught |

### Verdicts on predictions S1–S6 (recorded at the end of Phase 4)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| S1 | Reloaded models give the same predictions to within 10⁻⁶ MW; bit-identical for XGBoost and linear | XGBoost and the network average bit-identical; linear 1.1 × 10⁻¹³ MW (arithmetic order, not saving) | ✅ (bit-identical sub-claim wrong for linear) |
| S2 | Outside the training range XGBoost goes flat, while the linear model and networks keep changing | XGBoost exactly constant beyond all 8 edges; linear keeps its slope; networks change but bend towards flat | ✅ with a nuance |
| S3 | One XGBoost request under 20 ms (median of 100) | 1.75 ms (0.90 ms on the rerun) | ✅ |
| S4 | A 1,435-row batch under 1 s for every model | Slowest of 30 batches: 15.3 ms | ✅ |
| S5 | Invalid input gets a validation error, never a crash | First build: 3 of 22 requests crashed (500) and 1 returned `null`; after two fixes, 0 of 28 | ⚠️ Refuted as first built, confirmed after fixes |
| S6 | The API never reads the test set | Source mentions no data file; an audit hook sees no file under `data/` opened; a copy with no `data/` serves identical predictions | ✅ |

Five confirmed, one confirmed only after the first build failed it. **S5's first failure is the most useful result of the phase.** Validating each field wasn't enough. One crash came from the *error response itself* (FastAPI echoes the bad input, and NaN isn't valid JSON). Another came from a number valid in 64-bit but not in XGBoost's 32-bit. The speed predictions (S3, S4) were far too cautious: the margins were 11× and 65×.

### Main findings

1. **Serving can be checked to the last bit, and every difference had an explanation.** Retraining gives byte-identical model files. Every difference found (10⁻¹⁴ to 10⁻¹³ MW) came from the *order* of floating-point arithmetic: a different but equivalent formula (E21), a different memory layout (E24), or a batch vs one row. None came from saving, loading or JSON, which are exact.
2. **Robust validation is about the error path and the libraries, not just the fields.** "Finite" isn't "safe": a finite input can overflow a model (the linear model gave −inf, which became `null`) or be refused by a library (XGBoost's float32). Loose physical limits on every input (rejecting the impossible, not the unusual) keep every model's arithmetic finite. **A silent `null` with status 200 is worse than a crash**, and only checking the response body, not just the status code, revealed it.
3. **The three model families extrapolate in three different ways.** Trees are exactly flat beyond their last split. The linear model keeps its slope, reaching outputs the plant never produced (531 and 378 MW, against 420–496 MW in training). tanh networks keep changing but saturate towards flat. Just past the training range the models already disagree by over 20 MW, and the data can't say which is right. So the API **flags** extrapolation instead of choosing a behaviour.
4. **Speed is not a constraint.** A one-row request takes about 1–2 ms, mostly HTTP, JSON and validation rather than the model. Batching makes each row 100–200 times cheaper.
5. **"Never touches the test set" is now enforced by tests, not just a convention.** Three independent checks each catch a deliberately introduced data read. The audit hook has a blind spot: it can't see files opened by compiled code. Running from a folder with no data closes it.
6. **The tests were themselves tested.** A suite that has never failed proves little. Four deliberate faults (including putting back the E22 crash) were each caught by the test written for them.

### The served models

| Model | CV RMSE | Val RMSE | Val MAE | Val R² | File | One-row request (median) |
|---|---|---|---|---|---|---|
| Linear, 4 inputs | 4.536 | 4.739 | 3.649 | 0.922 | 0.2 KB | 0.5–0.7 ms |
| Network, 64 × 64 tanh, average of 5 | 3.678 | 3.953 | 2.688 | 0.946 | 186 KB | 0.6–0.7 ms |
| **XGBoost** (the default) | **3.085** | **3.422** | **2.165** | **0.959** | 13 MB | 0.9–1.8 ms |

(The latency ranges span the two runs; the test set hasn't been used, so these remain development scores.)

### Limitations of Phase 5

- **The out-of-range flag checks each input on its own.** It can't see combinations that never occurred together (AT and V are correlated at +0.84), and it doesn't see sparse regions inside the range. XGBoost already goes flat below about AT 4 °C.
- **No uncertainty:** every prediction is a single number, with no interval. The 3 cold hours the models miss by 30–49 MW would look exactly as confident as any other.
- **Not production-ready:** no authentication, no rate limiting, no logging or monitoring, one worker, and no container. Latency was measured on one machine over localhost, one request at a time; behaviour under concurrent load is unknown.
- **No CORS configuration yet.** A browser page served from another origin (such as the Phase 6 dashboard's development server) can't call the API until it's allowed.
- **No experiments endpoint:** `/models` gives the three served models' scores, but the full leaderboard (13+ models across Phases 2–4) exists only in the docs. Whether the dashboard needs it is an open decision.
- **R2** (from Phase 4) is still untested.

### Reproducibility

For this summary, `train_final_models.py` was rerun from scratch. The three model files are **byte-identical** (SHA-256), and `metadata.json` is identical apart from its timestamp and commit. Rerunning `check_api.py`, `extrapolation.py` (figure 21 byte-identical) and the correctness part of `api_performance.py` gives output identical to E22–E24; only `/health`'s build time differs. The test suite passes (61). Timings differ between runs (XGBoost's median single request: 1.75 ms, then 0.90 ms); both runs are far inside S3 and S4.

### Predictions for Phase 6 (recorded before any dashboard code is written)

Phase 6 builds a React + TypeScript + Vite dashboard on top of this API. Its job is to show the served models **faithfully** (the same numbers, the same warnings) and make their behaviour explorable. Open decision: whether the dashboard should show the full Phase 2–4 leaderboard, which would need an endpoint (or a static file) for it.

| # | Prediction | Basis |
|---|---|---|
| T1 | The first browser request from the Vite development server to the API **fails with a CORS error**, while the same request from Python succeeds. It works once the API allows the dashboard's origin, and only that origin. | A different port is a different origin; browsers enforce CORS, Python clients don't (Phase 5 limitation). |
| T2 | A prediction parsed in the browser is the **same 64-bit number** the API sent: identical to the Python value, with differences appearing only through deliberate display rounding (2 decimals). | JSON numbers round-trip exactly between Python and JavaScript; both use IEEE 754 doubles. |
| T3 | The dashboard shows the out-of-range warning **exactly** when the API flags it: on all the E23 cases (37.11 not flagged, 37.12 flagged, AT 45 with RH 15 flags both), with no warning for any in-range input. | The dashboard displays the API's flag rather than recomputing it. |
| T4 | Types generated from the API's OpenAPI schema make a renamed response field (for example `PE_MW`) **fail the TypeScript build**, not fail silently in the browser. | FastAPI publishes its schema; generated types turn the contract into a compile-time check. |
| T5 | A 200-point sweep of one input (figure 21 in the browser) through `/predict/batch` updates in **under 100 ms** from the browser's side, and the plotted values equal those in E23 exactly. | One 1,435-row batch took ≤ 15 ms end to end (E24); 200 rows is less. |
| T6 | The built dashboard contains **no data file** and gets every number it shows (scores, training ranges, predictions) from the API. | Keeps one source of truth, and keeps the test set out of reach of the front end too. |

Each prediction will be marked as confirmed or refuted in the Phase 6 notes.

---

## Phase 6 — Frontend

**Code:** `frontend/` (React 19.3.1, TypeScript 7.0.2, Vite 8.4.2; Node 24) · **API additions:** CORS, `/experiments`, response models for `/health` and `/models`, `accepted_range` · **Scripts:** `export_openapi.py` (schema and TypeScript types) · **Tests:** 112 in all (51 added in Phase 6) · **Full results:** [experiment_log.md](experiment_log.md), E26–E31
**Data:** the dashboard shows only what the API serves. **The test set has not been used.**

The goal was a dashboard that shows the served models **faithfully** (the same numbers, the same warnings) and makes their behaviour explorable, without ever becoming a second source of truth.

### What was built

| Step | Piece | How it was checked |
|---|---|---|
| 6.1 | Vite + React + TypeScript app; API status and served models; CORS for the dashboard's origin only | The first browser request, before and after CORS; 12 CORS tests |
| 6.2 | `GET /experiments` and the leaderboard view | A test parses the research notes' leaderboard table and requires the served data to match exactly |
| 6.3 | Prediction panel: all three models side by side, with the API's out-of-range warning | The six E23 cases typed into the page and compared with direct API calls |
| 6.4 | TypeScript types generated from the API's OpenAPI schema | Three breaking API changes, each made on purpose |
| 6.5 | Sweep chart (figure 21, live) through `/predict/batch` | 20 timed updates; 2,400 plotted values fingerprinted against Python |
| 6.6 | No data in the dashboard | Production bundle, a page with the API stopped, and a source scan |

### Verdicts on predictions T1–T6 (recorded at the end of Phase 5)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| T1 | The first browser request fails with a CORS error while Python succeeds; it works once only the dashboard's origin is allowed | Blocked by CORS, though the API answered 200; Python read the same response; after the fix, other origins get no CORS header and their preflights fail | ✅ |
| T2 | The browser parses the exact 64-bit numbers Python computed | 2,400 sweep values bit-identical (SHA-256 of the raw doubles); the panel's predictions equal the API's | ✅ |
| T3 | The warning appears exactly when the API flags an input | 6 of 6 cases (including 37.11 not flagged, 37.12 flagged, two inputs at once) | ✅ |
| T4 | A renamed response field fails the TypeScript build | A renamed field, a renamed path and a removed field each fail the build at the lines that use them | ✅ |
| T5 | A 200-point sweep updates in under 100 ms and equals E23's values exactly | Bit-identical to the serving code; median 27.5 ms, 95th percentile 35 ms, 1 of 20 at 125 ms (the requests) | ✅ exact; ⚠️ speed: 19 of 20 |
| T6 | The built dashboard contains no data file and gets every number from the API | No data in the bundle; no numbers on the page without the API; a source scan with a positive control | ✅ |

Five confirmed outright; T5's speed claim held for 19 of 20 updates, with the one slow update caused by the requests rather than rendering. **T1 taught the most:** the API answered every blocked request; CORS is enforced by the browser, which decides what a page may *read*. It isn't access control.

### Main findings

1. **One source of truth, enforced by tests rather than trust.** The dashboard holds no data (T6); the leaderboard must equal the research notes table; the published input limits must equal the enforced ones; the committed schema must equal the app's. Each of these catches a specific way two copies could drift apart, and each was shown to fail when it should.
2. **Exactness carries all the way to the screen.** The numbers in the browser are the serving code's 64-bit values, bit for bit (T2, T5). The differences seen in Phase 5 (10⁻¹³ MW) came from the order of arithmetic, never from transport.
3. **The contract between API and dashboard is now checked at build time.** Generated types turn an API change into a compile error at the exact line (T4), and writing them exposed loose spots on both sides: two untyped endpoints, and model names treated as plain strings.
4. **Testing in a real browser found bugs that unit tests didn't:**
   - a stale error message left from earlier inputs (E28);
   - a sweep grid whose last point rounded to 100.20000000000002, just over the API's limit, so every RH sweep failed (E30);
   - a timing method distorted by a hidden page (E30);
   - and smaller layout issues: misaligned sliders, a disproportionate bar, a tooltip overflowing its card.
5. **The dashboard makes the main modelling lesson visible.** Inside the training range the three models agree within a few MW; outside it they spread by tens of MW. The warning says so, and the side-by-side values and the sweep chart show it.
6. **A toolchain choice can rule out a standard tool.** TypeScript 7 has no JavaScript API, so the usual type generator can't run; a small generator that rejects anything it doesn't understand replaced it.

### Limitations of Phase 6

- **The browser checks were scripted by hand** (T3, T5, layout), not run by a test runner such as Playwright. They can't be repeated with one command, and they aren't in the 112 tests.
- **Development server only:** the dashboard wasn't deployed, so the production build was checked for content (T6) but not served and timed.
- **Timings come from one machine, over localhost, with the browser pane hidden.**
- **Accessibility was considered but not audited:** there are labels, an ARIA role for the radio group, and direct labels on the chart, but no screen-reader or keyboard-only test.
- **On a phone**, the leaderboard and served-model tables scroll sideways inside their cards.
- **The type generator** covers only the JSON Schema features this API uses; anything else raises an error by design.
- **Still not production-ready** (from Phase 5): no authentication, rate limiting or monitoring; CORS only restricts browsers.

### Reproducibility

`npm --prefix frontend ci` installs the exact pinned versions from `package-lock.json`; `npm --prefix frontend run build` type-checks and builds; `python scripts/export_openapi.py` regenerates the schema and types, and `tests/test_openapi.py` fails if they're out of date. `python -m pytest` runs all 112 tests in about 5 s. The browser checks are described step by step in E26–E31 but would need to be rerun by hand.

### Predictions for Phase 7 (recorded before the test set is used)

Phase 7 writes the technical report and makes **the single final evaluation on the test set** (1,435 rows, never used so far). Every model is evaluated once, with the settings chosen in Phases 2–4, trained on the training set only. Nothing is tuned afterwards.

| # | Prediction | Basis |
|---|---|---|
| U1 | **The mean baseline scores about 17 MW** on the test set (P1 from Phase 1, still pending). | Std of PE = 17.07 MW; validation 16.99 MW. |
| U2 | **XGBoost's test RMSE is between 2.9 and 3.8 MW.** | CV 3.085 (folds 2.99–3.17), validation 3.422; the test set is the same size as validation and drawn the same way. |
| U3 | **The ranking holds on the test set:** XGBoost best, then the Random Forest, then the network average, then kernel ridge and SVR (in either order), then the degree-5 polynomial, with the linear model last. | Gaps of 0.2–0.5 MW between families held on 5/5 CV folds and on validation. |
| U4 | **Every model misses at least one test hour by more than 25 MW** (a large negative residual: actual far below predicted). | The cold-hour error floor appeared in every model family on validation (R6). |
| U5 | **About 2 test rows (0–5) are flagged as outside the training range.** | On validation, 3 rows; chance alone predicts about 1.7. |
| U6 | **The served models' test predictions through `/predict/batch` equal the serving code's exactly.** | E24 and E30: the API adds nothing to the numbers. |

Each prediction will be marked as confirmed or refuted in the Phase 7 notes.

---

## Phase 7 — Final evaluation and report

**Code:** `scripts/final_evaluation.py` · **Results:** `reports/final_test_results.json` · **Full results:** [experiment_log.md](experiment_log.md), E32
**Data:** the test set (1,435 rows) was used here, **once**, after a dry run on validation reproduced every logged score. Nothing was tuned afterwards.

### Verdicts on predictions U1–U6 (recorded at the end of Phase 6)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| U1 | Mean baseline about 17 MW | 16.938 MW | ✅ (also closes **P1**, pending since Phase 1) |
| U2 | XGBoost's test RMSE between 2.9 and 3.8 MW | **2.926 MW** (95% CI 2.73–3.14) | ✅ |
| U3 | The ranking holds | XGBoost < RF < network average < SVR ≈ kernel ridge < polynomial < linear; every gap clear of zero except SVR vs kernel ridge | ✅ |
| U4 | Every model misses at least one test hour by more than 25 MW | No model does (worst −24.65 MW) | ❌ Refuted |
| U5 | About 2 rows flagged as outside the training range | 1 | ✅ |
| U6 | The API's predictions equal the serving code's | Identical, all 3 served models | ✅ |

Five confirmed, one refuted. **U4's refutation is the informative one:** the "error floor" seen in every model family came from three unusual cold hours in the validation set, not from the models. The test set has no such hours, which is also why every model scored better on test than on validation (by 0.26–0.50 MW). Cross-validation was the closer guide (every model within 0.05–0.18 MW of its test score).

### Final test leaderboard

| Model | Test RMSE (95% CI) | Test MAE | Test R² | CV RMSE | Val RMSE |
|---|---|---|---|---|---|
| **XGBoost** | **2.926** (2.73–3.14) | **2.160** | **0.970** | 3.085 | 3.422 |
| Random Forest | 3.158 (2.98–3.36) | 2.367 | 0.965 | 3.331 | 3.544 |
| Network, 64 × 64 tanh, average of 5 | 3.543 (3.36–3.74) | 2.676 | 0.956 | 3.678 | 3.953 |
| SVR (RBF) | 3.675 (3.49–3.87) | 2.749 | 0.953 | 3.854 | 4.108 |
| Kernel ridge (RBF) | 3.678 (3.51–3.86) | 2.845 | 0.953 | 3.850 | 4.094 |
| Network, single (5-seed mean) | 3.791 | — | — | 3.930 | 4.183 |
| Polynomial, degree 5 | 3.962 (3.78–4.15) | 3.109 | 0.945 | 4.029 | 4.267 |
| Linear, 4 inputs | 4.483 (4.31–4.67) | 3.612 | 0.930 | 4.536 | 4.739 |
| Mean baseline | 16.938 (16.48–17.34) | 14.663 | −0.002 | — | 16.990 |

### The technical report

**File:** [report/thermopredict_report.pdf](../report/thermopredict_report.pdf) (13 pages, A4) · **Source:** `report/thermopredict_report.typ` (Typst 0.15.1) · **Generated inputs:** `report/make_figures.py` (three new figures and two cropped ones, from the committed results files) and `report/make_tables.py` (the 39 predictions and their counts, read from these notes).

Written for technical reviewers: the problem and data, the evaluation protocol, what the data shows, the four model families with a table of every from-scratch check, the final results with intervals and paired differences, behaviour outside the data, the served system, the prediction record, limitations and reproducibility. Seven references, each checked against its source; one candidate (Kaya et al. 2012) was left out because its details couldn't be confirmed.

**How it was kept honest**
- Every number came from the experiment log, the results files or these notes, never from memory. Checking drafts against those sources caught and corrected, before publication: an overstated ranking claim ("exactly" the CV order, when SVR and kernel ridge swap), a miss range (30–49 → 31–49 MW), a misdescribed request count, a misquoted formula, a claim that all four consistency tests had been broken on purpose (three had), a wrong model-family count and an unchecked correlation.
- The figures and the prediction table are generated from committed files, so the report cannot drift from the evaluation. Each crop of an existing figure is guarded: the cut must pass through a blank band of pixels.
- A final scan of the source found no drafting words, no reference to a missing section, no unused label and no uncited reference.
- The build is reproducible: the document date is fixed, so two builds of the same commit are byte-identical (they weren't at first: Typst embeds the build time). The PDF's cover names the commit it was built from.

### Limitations of Phase 7

- The test evaluation is a single split of 1,435 hours; its intervals (about ±0.2 MW for XGBoost) are the honest limit on how precisely the final scores are known.
- While checking the evaluation file's format before the dry run, 4 test rows were printed to the terminal (disclosed in E32); no setting depended on them.
- The report summarises; derivations and every experiment remain in the documentation it cites (E01–E32).

### Project summary

ThermoPredict-AI set out to predict a combined cycle power plant's output from four ambient measurements, and to do it in a way that could be trusted. The final model, XGBoost, predicts held-out hours with an RMSE of 2.926 MW (R² 0.970), against 16.94 MW for the mean, and the ranking of eight models chosen by cross-validation held on a test set used once. Along the way, the key algorithms were built from scratch and verified, 39 predictions were recorded before their results (29 confirmed, 5 with qualifications, 2 partly refuted, 2 refuted, 1 untested), and the chosen models were served through a tested API and dashboard shown to reproduce the evaluated numbers exactly.

The refuted predictions were the most instructive: a single validation split cannot rank close models (Q7); one flexible model is not automatically better than a good smooth one (R3); robust validation must cover the error path, not just the inputs (S5); and a pattern seen in three unusual hours says little about the next thousand (U4).
