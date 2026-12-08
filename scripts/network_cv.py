"""Step 4.3 — Choosing the network's size by 5-fold cross-validation.

Uses the from-scratch network (Step 4.1) and Adam (Step 4.2: alpha 0.003,
mini-batches of 64). Tests three Phase 4 predictions:

  R3  the best network beats kernel ridge (CV 3.850) but not XGBoost (3.085)
  R4  a large network trained long, without early stopping or weight decay,
      reaches a held-out minimum and then gets worse
  R5  validation RMSE varies by >= 0.03 MW across random seeds

Everything is chosen on the training set (the same 5 folds as E11). The
validation set is used only to report the chosen model. The test set is not touched.

Run from anywhere (about 8–9 minutes):
    python scripts/network_cv.py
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
LAST = 10                      # score = mean held-out RMSE over the last 10 epochs
ARCHS = [[8], [16], [32], [64], [16, 16], [32, 32], [64, 64]]
SEEDS = [42, 1, 2, 3, 4]
COLD_HOURS = [7664, 3383, 7398]


def name(hidden):
    return " × ".join(str(h) for h in hidden) + " tanh"


def n_params(hidden):
    sizes = [4, *hidden, 1]
    return sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))


def fold_curve(hidden, X, y, fit, hold, epochs=EPOCHS, seed=SEED, with_train=False):
    """Train on `fit`, return held-out RMSE (MW) after every epoch."""
    X_fit, t_fit, (X_hold,), y_mu, y_sd = scale_fold(X[fit], y[fit], X[hold])
    to_mw = lambda t: t * y_sd + y_mu

    def monitor(p):
        held = rmse(y[hold], to_mw(forward(p, X_hold)[0]))
        if not with_train:
            return held
        return rmse(y[fit], to_mw(forward(p, X_fit)[0])), held

    _, values, secs = train_minibatch(init_params([4, *hidden, 1], seed), Adam(ALPHA),
                                      X_fit, t_fit, epochs, seed=seed, monitor=monitor)
    return values, secs[-1]


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int(np.sum(d < 0))


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va_raw, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y))
    splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i])
              for i in range(len(folds))]

    print("Step 4.3 — Network size by 5-fold cross-validation (Adam, from scratch)")
    print("=" * 78)
    print(f"Adam α {ALPHA}, batch 64, {EPOCHS} epochs, seed {SEED}. "
          f"Fold score = mean held-out RMSE over the last {LAST} epochs.")
    print()

    # --------------------------------------------- reference models, same folds
    ref = {"Polynomial d5": cross_val_rmse(X, y, 5, folds)}
    krr, xgbs = [], []
    for fit, hold in splits:
        krr.append(rmse(y[hold], KernelRidgeScratch().fit(X[fit], y[fit], 1.0, 0.1).predict(X[hold])))
        bst = xgb.train(XGB_PARAMS, xgb.DMatrix(X[fit], label=y[fit]), XGB_ROUNDS)
        xgbs.append(rmse(y[hold], bst.predict(xgb.DMatrix(X[hold]))))
    ref["Kernel ridge"], ref["XGBoost"] = np.array(krr), np.array(xgbs)

    # --------------------------------------------- 1. architecture search
    print("1. Cross-validated RMSE by architecture (MW)")
    print(f"   {'architecture':16s}{'params':>7s}" + "".join(f"{'fold ' + str(i + 1):>8s}" for i in range(5))
          + f"{'mean':>8s}{'SE':>7s}{'best ep':>9s}{'time':>7s}")
    cv, curves = {}, {}
    for hidden in ARCHS:
        start = time.perf_counter()
        runs = [fold_curve(hidden, X, y, fit, hold)[0] for fit, hold in splits]
        secs = time.perf_counter() - start
        curves[name(hidden)] = np.array(runs)                 # (5 folds, EPOCHS)
        scores = curves[name(hidden)][:, -LAST:].mean(axis=1)
        cv[name(hidden)] = scores
        best_ep = curves[name(hidden)].mean(axis=0).argmin() + 1
        print(f"   {name(hidden):16s}{n_params(hidden):7d}" + "".join(f"{s:8.3f}" for s in scores)
              + f"{scores.mean():8.3f}{scores.std(ddof=1) / np.sqrt(5):7.3f}{best_ep:9d}{secs:6.0f}s")
    print("   " + "-" * 75)
    for label, scores in ref.items():
        print(f"   {label:16s}{'':7s}" + "".join(f"{s:8.3f}" for s in scores)
              + f"{scores.mean():8.3f}{scores.std(ddof=1) / np.sqrt(5):7.3f}")
    print()

    best = min(cv, key=lambda k: cv[k].mean())
    best_hidden = next(h for h in ARCHS if name(h) == best)
    print(f"   Lowest CV RMSE: {best} ({cv[best].mean():.3f} MW)")
    for label in ref:
        m, se, wins = paired(cv[best], ref[label])
        print(f"   {best} − {label:13s}: {m:+.3f} MW (SE {se:.3f}), network better on {wins}/5 folds")
    print()

    # --------------------------------------------- 2. R5: seeds, on validation
    print(f"2. Prediction R5: {best} refitted on the full training set with {len(SEEDS)} seeds")
    X_tr, t_tr, (X_va,), y_mu, y_sd = scale_fold(X, y, X_va_raw)
    to_mw = lambda t: t * y_sd + y_mu
    preds, rows = [], []
    for s in SEEDS:
        net, _, secs = train_minibatch(init_params([4, *best_hidden, 1], s), Adam(ALPHA),
                                       X_tr, t_tr, EPOCHS, seed=s)
        p_tr, p_va = to_mw(forward(net, X_tr)[0]), to_mw(forward(net, X_va)[0])
        preds.append(p_va)
        rows.append((s, rmse(y, p_tr), rmse(y_va, p_va), mae(y_va, p_va), r2(y_va, p_va)))
        print(f"   seed {s:2d}: train {rows[-1][1]:.3f} | val RMSE {rows[-1][2]:.3f} | "
              f"MAE {rows[-1][3]:.3f} | R² {rows[-1][4]:.4f}   ({secs[-1]:.0f} s)")
    vals = np.array([r[2] for r in rows])
    print(f"   val RMSE across seeds: mean {vals.mean():.3f}, std {vals.std(ddof=1):.3f}, "
          f"range {vals.min():.3f}–{vals.max():.3f}")
    ens = np.mean(preds, axis=0)
    print(f"   average of the {len(SEEDS)} networks' predictions: val RMSE {rmse(y_va, ens):.3f}, "
          f"MAE {mae(y_va, ens):.3f}, R² {r2(y_va, ens):.4f}")
    cold = val["row_id"].isin(COLD_HOURS).to_numpy()
    print("   cold hours, averaged network (actual − predicted): " + ", ".join(
        f"{rid} {a - p:+.2f}" for rid, a, p in zip(val.loc[cold, "row_id"], y_va[cold], ens[cold])) + " MW")
    print("   (validation references: polynomial d5 4.267, kernel ridge 4.094, XGBoost 3.422)")
    print()

    # --------------------------------------------- 3. R4: a large network, trained long
    big, long_epochs = [128, 128], 2000
    print(f"3. Prediction R4: {name(big)} ({n_params(big):,} params), {long_epochs} epochs, "
          "no early stopping, fold 1 held out")
    fit, hold = splits[0]
    start = time.perf_counter()
    big_curve, _ = fold_curve(big, X, y, fit, hold, epochs=long_epochs, with_train=True)
    tr_c, ho_c = big_curve[:, 0], big_curve[:, 1]
    smooth = np.convolve(ho_c, np.ones(25) / 25, mode="valid")          # 25-epoch moving average
    m_ep = smooth.argmin() + 13
    print(f"   ({time.perf_counter() - start:.0f} s)")
    for ep in (10, 50, 100, 250, 500, 1000, 1500, 2000):
        print(f"   epoch {ep:5d}: train {tr_c[ep - 1]:.3f}   held-out {ho_c[ep - 1]:.3f}")
    print(f"   held-out minimum of the 25-epoch moving average: {smooth.min():.3f} MW near epoch {m_ep}; "
          f"mean of the last 25 epochs: {ho_c[-25:].mean():.3f} MW")

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    ax = axes[0]
    labels = list(cv)
    means = [cv[k].mean() for k in labels]
    ses = [cv[k].std(ddof=1) / np.sqrt(5) for k in labels]
    ax.errorbar(range(len(labels)), means, yerr=ses, fmt="o", capsize=4, color="C2")
    for (label, scores), c in zip(ref.items(), ["C0", "C1", "C3"]):
        ax.axhline(scores.mean(), color=c, ls="--", lw=1, label=f"{label} ({scores.mean():.3f})")
    ax.set_xticks(range(len(labels)), [k.replace(" tanh", "") for k in labels])
    ax.set_xlabel("hidden layers (units)")
    ax.set_ylabel("5-fold CV RMSE (MW)")
    ax.set_title("Network size (mean ± SE over folds)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for k in ["16 tanh", best] if best != "16 tanh" else ["16 tanh"]:
        ax.plot(np.arange(1, EPOCHS + 1), curves[k].mean(axis=0), label=k)
    ax.axhline(ref["Kernel ridge"].mean(), color="C1", ls="--", lw=1, label="kernel ridge")
    ax.set_ylim(3.7, 4.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel("held-out RMSE, mean of 5 folds (MW)")
    ax.set_title("Cross-validated training curves")
    ax.legend()

    ax = axes[2]
    ep = np.arange(1, long_epochs + 1)
    ax.plot(ep, tr_c, label="training rows (folds 2–5)", color="C0", alpha=0.8)
    ax.plot(ep, ho_c, label="held-out fold 1", color="C3", alpha=0.35)
    ax.plot(ep[12:12 + len(smooth)], smooth, color="C3", label="held-out, 25-epoch average")
    ax.set_ylim(1.9, 4.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title(f"R4: {name(big)}, {n_params(big):,} parameters")
    ax.legend()

    fig.tight_layout()
    out = FIG_DIR / "18_network_cv.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
