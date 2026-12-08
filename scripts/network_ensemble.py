"""Step 4.4 — Early stopping and averaging networks, judged by 5-fold cross-validation.

Network: 64 x 64 tanh (best size in E18), Adam alpha 0.003, batch 64, up to 500 epochs.

  fixed   train on all of the fold's fitting rows for 500 epochs
  early   hold back 10 % of the fitting rows as a STOPPING set; train on the
          other 90 % and keep the weights from the epoch with the lowest
          stopping-set error. The fold's held-out rows are only used to score.

Each is run with 5 seeds (initial weights + batch order); "average of 5" means
averaging the 5 networks' predictions. Also: 128 x 128 with early stopping
(the E18 limitation). Same folds as E11. The validation set is used once, for
the chosen configuration. The test set is not touched.
Theory: docs/mathematical_foundations.md, section 13.

Run from anywhere (about 13 minutes):
    python scripts/network_ensemble.py
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from cross_validation import cross_val_rmse, kfold_indices
from kernel_methods import XGB_PARAMS, XGB_ROUNDS, KernelRidgeScratch
from neural_network import forward, init_params
from optimisers import Adam, scale_fold, train_minibatch
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
SEED = 42
ALPHA = 0.003
EPOCHS = 500
STOP_SHARE = 0.10
SEEDS = [42, 1, 2, 3, 4]
COLD_HOURS = [7664, 3383, 7398]


def fit_network(hidden, X_fit, y_fit, X_evals, seed, early_stop):
    """Train one network; return predictions (MW) for each X in X_evals and the epoch used.

    early_stop=True: 10 % of the fitting rows (a fixed split, seed 42) are held
    back; the returned predictions come from the epoch with the lowest error on them.
    """
    if early_stop:
        order = np.random.default_rng(SEED).permutation(len(y_fit))
        n_stop = int(round(STOP_SHARE * len(y_fit)))
        stop, train_idx = order[:n_stop], order[n_stop:]
        X_tr_raw, y_tr = X_fit[train_idx], y_fit[train_idx]
        X_stop_raw, y_stop = X_fit[stop], y_fit[stop]
    else:
        X_tr_raw, y_tr = X_fit, y_fit
        X_stop_raw = y_stop = None

    others = list(X_evals) + ([X_stop_raw] if early_stop else [])
    X_tr, t_tr, scaled, y_mu, y_sd = scale_fold(X_tr_raw, y_tr, *others)
    to_mw = lambda t: t * y_sd + y_mu
    X_ev = scaled[:len(X_evals)]

    best = {"err": np.inf, "epoch": EPOCHS, "preds": None}
    epoch = [0]

    def monitor(p):
        epoch[0] += 1
        if early_stop:
            err = rmse(y_stop, to_mw(forward(p, scaled[-1])[0]))
            if err < best["err"]:
                best.update(err=err, epoch=epoch[0],
                            preds=[to_mw(forward(p, X)[0]) for X in X_ev])
        return 0.0

    params, _, _ = train_minibatch(init_params([4, *hidden, 1], seed), Adam(ALPHA),
                                   X_tr, t_tr, EPOCHS, seed=seed, monitor=monitor)
    if early_stop:
        return best["preds"], best["epoch"]
    return [to_mw(forward(params, X)[0]) for X in X_ev], EPOCHS


def summary(scores):
    s = np.asarray(scores)
    return s.mean(), s.std(ddof=1) / np.sqrt(len(s))


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int(np.sum(d < 0))


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y))
    splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i])
              for i in range(len(folds))]

    print("Step 4.4 — Early stopping and averaging networks (5-fold CV, from scratch)")
    print("=" * 78)
    print(f"64 × 64 tanh, Adam α {ALPHA}, batch 64, up to {EPOCHS} epochs. "
          f"Seeds {SEEDS}. Stopping set: {STOP_SHARE:.0%} of each fold's fitting rows.")
    print()

    # --------------------------------------------- references, same folds
    ref = {"Polynomial d5": cross_val_rmse(X, y, 5, folds)}
    krr, xgbs = [], []
    for fit, hold in splits:
        krr.append(rmse(y[hold], KernelRidgeScratch().fit(X[fit], y[fit], 1.0, 0.1).predict(X[hold])))
        bst = xgb.train(XGB_PARAMS, xgb.DMatrix(X[fit], label=y[fit]), XGB_ROUNDS)
        xgbs.append(rmse(y[hold], bst.predict(xgb.DMatrix(X[hold]))))
    ref["Kernel ridge"], ref["XGBoost"] = np.array(krr), np.array(xgbs)

    # --------------------------------------------- 64 x 64: fixed vs early, 5 seeds
    preds = {"fixed": [], "early": []}          # [fold][seed] -> held-out predictions
    stop_epochs = []
    for mode in ("fixed", "early"):
        start = time.perf_counter()
        for fit, hold in splits:
            fold_preds = []
            for s in SEEDS:
                (p,), ep = fit_network([64, 64], X[fit], y[fit], [X[hold]], s, mode == "early")
                fold_preds.append(p)
                if mode == "early":
                    stop_epochs.append(ep)
            preds[mode].append(np.array(fold_preds))
        print(f"   ({mode}: {time.perf_counter() - start:.0f} s)")

    # ensemble curves: CV RMSE of the average of the first M seeds
    def cv_scores(mode, m):
        return np.array([rmse(y[hold], preds[mode][i][:m].mean(axis=0))
                         for i, (_, hold) in enumerate(splits)])

    def single_mean(mode):        # each seed scored alone, then averaged over seeds
        return np.mean([[rmse(y[hold], preds[mode][i][k]) for i, (_, hold) in enumerate(splits)]
                        for k in range(len(SEEDS))], axis=0)

    # --------------------------------------------- 128 x 128, early stopping, seed 42
    start = time.perf_counter()
    big, big_eps = [], []
    for fit, hold in splits:
        (p,), ep = fit_network([128, 128], X[fit], y[fit], [X[hold]], SEED, True)
        big.append(rmse(y[hold], p))
        big_eps.append(ep)
    print(f"   (128 × 128 early stopping: {time.perf_counter() - start:.0f} s)")
    print()

    rows = {
        "64×64 fixed, seed 42": cv_scores("fixed", 1),
        "64×64 fixed, single (5-seed mean)": single_mean("fixed"),
        "64×64 early stop, seed 42": cv_scores("early", 1),
        "64×64 early stop, single (5-seed mean)": single_mean("early"),
        "128×128 early stop, seed 42": np.array(big),
        "64×64 fixed, average of 5": cv_scores("fixed", 5),
        "64×64 early stop, average of 5": cv_scores("early", 5),
        **ref,
    }
    print("1. Cross-validated RMSE (MW)")
    print(f"   {'model':40s}" + "".join(f"{'fold ' + str(i + 1):>8s}" for i in range(5)) + f"{'mean':>8s}{'SE':>7s}")
    for label, scores in rows.items():
        m, se = summary(scores)
        print(f"   {label:40s}" + "".join(f"{s:8.3f}" for s in scores) + f"{m:8.3f}{se:7.3f}")
    print()
    print(f"   Early-stopping epochs, 64×64 (25 runs): median {int(np.median(stop_epochs))}, "
          f"range {min(stop_epochs)}–{max(stop_epochs)}; 128×128: {big_eps}")
    print()

    print("2. Paired CV differences (row − reference): mean (SE), folds where row is better")
    for label in ["64×64 fixed, average of 5", "64×64 early stop, average of 5"]:
        for r in ["Kernel ridge", "XGBoost"]:
            m, se, wins = paired(rows[label], rows[r])
            print(f"   {label:32s} − {r:12s}: {m:+.3f} ({se:.3f}), {wins}/5")
    m, se, wins = paired(rows["64×64 early stop, average of 5"], rows["64×64 fixed, average of 5"])
    print(f"   early-stop average − fixed average            : {m:+.3f} ({se:.3f}), {wins}/5")
    print()

    print("3. CV RMSE of the average of the first M seeds")
    print(f"   {'M':>3s}{'fixed':>9s}{'early':>9s}")
    curve = {mode: [summary(cv_scores(mode, m))[0] for m in range(1, len(SEEDS) + 1)]
             for mode in ("fixed", "early")}
    for m in range(len(SEEDS)):
        print(f"   {m + 1:3d}{curve['fixed'][m]:9.3f}{curve['early'][m]:9.3f}")
    print()

    # --------------------------------------------- validation: the chosen configuration
    chosen = min(["fixed", "early"], key=lambda k: summary(cv_scores(k, 5))[0])
    print(f"4. Chosen by CV: 64×64, {chosen}, average of {len(SEEDS)} seeds — refitted on the "
          f"full training set, scored once on validation")
    start = time.perf_counter()
    val_preds = []
    for s in SEEDS:
        (p,), ep = fit_network([64, 64], X, y, [X_va], s, chosen == "early")
        val_preds.append(p)
        print(f"   seed {s:2d}: val RMSE {rmse(y_va, p):.3f} (epoch {ep})")
    ens = np.mean(val_preds, axis=0)
    print(f"   average of {len(SEEDS)}: val RMSE {rmse(y_va, ens):.3f} | MAE {mae(y_va, ens):.3f} | "
          f"R² {r2(y_va, ens):.4f}   ({time.perf_counter() - start:.0f} s)")
    cold = val["row_id"].isin(COLD_HOURS).to_numpy()
    print("   cold hours (actual − predicted): " + ", ".join(
        f"{rid} {a - p:+.2f}" for rid, a, p in zip(val.loc[cold, "row_id"], y_va[cold], ens[cold])) + " MW")
    print("   (validation references: kernel ridge 4.094, XGBoost 3.422)")

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ax = axes[0]
    labels = [k for k in rows if k not in ref]
    ms = [summary(rows[k])[0] for k in labels]
    ses = [summary(rows[k])[1] for k in labels]
    ax.errorbar(ms, range(len(labels)), xerr=ses, fmt="o", capsize=4, color="C2")
    for (label, c) in zip(["Polynomial d5", "Kernel ridge", "XGBoost"], ["C0", "C1", "C3"]):
        ax.axvline(summary(ref[label])[0], color=c, ls="--", lw=1,
                   label=f"{label} ({summary(ref[label])[0]:.3f})")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("5-fold CV RMSE (MW), mean ± SE")
    ax.set_title("Early stopping and averaging")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    m = np.arange(1, len(SEEDS) + 1)
    ax.plot(m, curve["fixed"], "o-", label="64×64, fixed 500 epochs")
    ax.plot(m, curve["early"], "o-", label="64×64, early stopping")
    ax.axhline(summary(ref["Kernel ridge"])[0], color="C1", ls="--", lw=1, label="kernel ridge")
    ax.set_xticks(m)
    ax.set_xlabel("number of networks averaged (M)")
    ax.set_ylabel("5-fold CV RMSE (MW)")
    ax.set_title("Averaging networks trained with different seeds")
    ax.legend()

    fig.tight_layout()
    out = FIG_DIR / "19_network_ensemble.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
