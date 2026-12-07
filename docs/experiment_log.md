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
