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
