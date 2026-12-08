"""Step 4.2 — Optimisers for the from-scratch network: mini-batch SGD, momentum, Adam.

    SGD:       theta <- theta - alpha * g_B
    momentum:  v <- beta v + g_B;                        theta <- theta - alpha * v
    Adam:      m <- b1 m + (1-b1) g;  s <- b2 s + (1-b2) g^2
               theta <- theta - alpha * m_hat / (sqrt(s_hat) + eps)

Same network as Step 4.1 (4 -> 16 tanh -> 1), same initial weights for every run.
Optimisers and learning rates are compared on the TRAINING set only:
fit on CV folds 2-5, score on held-out fold 1 (the same folds as E11).
The chosen setting is then refitted on the full training set and scored once
on validation, for reporting. The test set is not touched.
Theory: docs/mathematical_foundations.md, section 12.

Run from anywhere:
    python scripts/optimisers.py
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cross_validation import kfold_indices
from gradient_descent import fit_standardiser, standardise
from neural_network import backward, forward, init_params, train_gd
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
SEED = 42
LAYERS = [4, 16, 1]
BATCH = 64
EPOCHS = 300


# ------------------------------------------------------------ optimisers

class SGD:
    def __init__(self, alpha):
        self.alpha = alpha

    def step(self, params, grads):
        return [(W - self.alpha * gW, b - self.alpha * gb)
                for (W, b), (gW, gb) in zip(params, grads)]


class Momentum:
    def __init__(self, alpha, beta=0.9):
        self.alpha, self.beta, self.v = alpha, beta, None

    def step(self, params, grads):
        if self.v is None:
            self.v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
        self.v = [(self.beta * vW + gW, self.beta * vb + gb)
                  for (vW, vb), (gW, gb) in zip(self.v, grads)]
        return [(W - self.alpha * vW, b - self.alpha * vb)
                for (W, b), (vW, vb) in zip(params, self.v)]


class Adam:
    def __init__(self, alpha, beta1=0.9, beta2=0.999, eps=1e-8):
        self.alpha, self.b1, self.b2, self.eps = alpha, beta1, beta2, eps
        self.m = self.s = None
        self.t = 0

    def _update(self, p, g, m, s):
        m = self.b1 * m + (1 - self.b1) * g
        s = self.b2 * s + (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        s_hat = s / (1 - self.b2 ** self.t)
        return p - self.alpha * m_hat / (np.sqrt(s_hat) + self.eps), m, s

    def step(self, params, grads):
        if self.m is None:
            self.m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
            self.s = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
        self.t += 1
        new_params, new_m, new_s = [], [], []
        for (W, b), (gW, gb), (mW, mb), (sW, sb) in zip(params, grads, self.m, self.s):
            W, mW, sW = self._update(W, gW, mW, sW)
            b, mb, sb = self._update(b, gb, mb, sb)
            new_params.append((W, b)); new_m.append((mW, mb)); new_s.append((sW, sb))
        self.m, self.s = new_m, new_s
        return new_params


OPTIMISERS = {
    "SGD": (SGD, [0.01, 0.03, 0.1, 0.3]),
    "momentum": (Momentum, [0.003, 0.01, 0.03, 0.1]),
    "Adam": (Adam, [0.0003, 0.001, 0.003, 0.01]),
}


# -------------------------------------------------------------- training

def train_minibatch(params, opt, X, y, epochs, batch=BATCH, seed=SEED, monitor=None):
    """Shuffle each epoch, one optimiser step per batch.

    monitor(params) -> value is called after every epoch; returns params,
    the per-epoch monitor values, and cumulative wall-clock seconds.
    """
    rng = np.random.default_rng(seed)
    params = [(W.copy(), b.copy()) for W, b in params]
    values, seconds, elapsed = [], [], 0.0
    for _ in range(epochs):
        start = time.perf_counter()
        order = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            idx = order[i:i + batch]
            y_hat, cache = forward(params, X[idx])
            params = opt.step(params, backward(params, cache, y_hat, y[idx]))
        elapsed += time.perf_counter() - start
        seconds.append(elapsed)
        if monitor is not None:
            values.append(monitor(params))
    return params, np.array(values), np.array(seconds)


def scale_fold(X_fit, y_fit, *others):
    mu, sigma = fit_standardiser(X_fit)
    y_mu, y_sd = y_fit.mean(), y_fit.std()
    return (standardise(X_fit, mu, sigma), (y_fit - y_mu) / y_sd,
            [standardise(X, mu, sigma) for X in others], y_mu, y_sd)


# ------------------------------------------------------------------ main

def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_all, y_all = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va_raw, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()

    folds = kfold_indices(len(y_all))
    hold = folds[0]
    fit = np.concatenate(folds[1:])
    X_fit, t_fit, (X_hold,), y_mu, y_sd = scale_fold(X_all[fit], y_all[fit], X_all[hold])
    y_hold = y_all[hold]
    to_mw = lambda t: t * y_sd + y_mu
    held_rmse = lambda p: rmse(y_hold, to_mw(forward(p, X_hold)[0]))
    p0 = init_params(LAYERS)                     # identical start for every run

    print("Step 4.2 — Optimisers: mini-batch SGD, momentum, Adam (from scratch)")
    print("=" * 74)
    print(f"Network {LAYERS}, tanh, seed {SEED}. Fit on folds 2–5 ({len(fit)} rows), "
          f"held-out fold 1 ({len(hold)} rows).")
    print(f"Mini-batch {BATCH} rows → {int(np.ceil(len(fit) / BATCH))} steps per epoch, "
          f"{EPOCHS} epochs.")
    print()

    # ------------------------------- 0. baseline: full-batch GD (as in E16)
    gd_steps = 20_000
    start = time.perf_counter()
    gd_curve = []
    p = p0
    for chunk in range(gd_steps // 100):
        p, _ = train_gd(p, X_fit, t_fit, alpha=0.1, n_iter=100, record_every=100)
        gd_curve.append(held_rmse(p))
    gd_secs = time.perf_counter() - start
    gd_curve = np.array(gd_curve)
    gd_epochs = np.arange(1, len(gd_curve) + 1) * 100
    print(f"Full-batch GD (α 0.1, {gd_steps:,} steps = {gd_steps:,} epochs): "
          f"held-out RMSE {gd_curve[-1]:.3f} MW, {gd_secs:.1f} s")
    print()

    # ------------------------------- 1. learning-rate sweep per optimiser
    print("1. Held-out fold-1 RMSE (MW): mean of the last 10 epochs (best epoch in brackets)")
    print(f"   {'optimiser':10s}{'α':>8s}{'final':>9s}{'best':>16s}{'time':>8s}")
    results = {}
    for name, (cls, alphas) in OPTIMISERS.items():
        for a in alphas:
            _, curve, secs = train_minibatch(p0, cls(a), X_fit, t_fit, EPOCHS, monitor=held_rmse)
            final = curve[-10:].mean()
            results[(name, a)] = (final, curve, secs)
            print(f"   {name:10s}{a:8g}{final:9.3f}{curve.min():9.3f} (ep {curve.argmin() + 1:3d})"
                  f"{secs[-1]:7.1f}s")
    best = {name: min((k for k in results if k[0] == name), key=lambda k: results[k][0])
            for name in OPTIMISERS}
    print()
    print("   Best α per optimiser: " + ", ".join(f"{n} {a:g}" for n, a in best.values()))

    # epochs needed to beat the full-batch GD end point
    print()
    print(f"2. Epochs (and seconds) to reach the full-batch end point, {gd_curve[-1]:.3f} MW:")
    for name, key in best.items():
        _, curve, secs = results[key]
        hit = np.nonzero(curve <= gd_curve[-1])[0]
        when = f"epoch {hit[0] + 1:4d} ({secs[hit[0]]:5.1f} s)" if len(hit) else "not reached"
        print(f"   {name:10s} α {key[1]:<7g} {when}")
    print(f"   {'full-batch':10s} α 0.1     epoch {gd_steps:5d} ({gd_secs:5.1f} s)")
    print()

    # ------------------------------- 3. refit the best on full train, score on validation
    adam_alpha = best["Adam"][1]
    X_tr, t_tr, (X_va,), y_mu, y_sd = scale_fold(X_all, y_all, X_va_raw)
    to_mw = lambda t: t * y_sd + y_mu
    net, _, secs = train_minibatch(init_params(LAYERS), Adam(adam_alpha), X_tr, t_tr, EPOCHS)
    tr_pred, va_pred = to_mw(forward(net, X_tr)[0]), to_mw(forward(net, X_va)[0])
    print(f"3. Adam (α {adam_alpha:g}, {EPOCHS} epochs) refitted on the full training set "
          f"({secs[-1]:.1f} s)")
    print(f"   train RMSE {rmse(y_all, tr_pred):.3f} | val RMSE {rmse(y_va, va_pred):.3f}"
          f" | val MAE {mae(y_va, va_pred):.3f} | val R² {r2(y_va, va_pred):.4f}")
    print("   (E16, full-batch GD, same network: val 4.351; polynomial d5 4.267; "
          "kernel ridge 4.094; XGBoost 3.422)")
    cold = val["row_id"].isin([7664, 3383, 7398]).to_numpy()
    print("   Cold hours (actual − predicted): " + ", ".join(
        f"{rid} {a - p:+.2f}" for rid, a, p in
        zip(val.loc[cold, "row_id"], y_va[cold], va_pred[cold])) + " MW")

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colours = {"SGD": "C0", "momentum": "C1", "Adam": "C2"}
    for name, key in best.items():
        _, curve, secs = results[key]
        label = f"{name} (α {key[1]:g})"
        axes[0].plot(np.arange(1, EPOCHS + 1), curve, color=colours[name], label=label)
        axes[1].plot(secs, curve, color=colours[name], label=label)
    gd_secs_axis = np.linspace(gd_secs / len(gd_curve), gd_secs, len(gd_curve))
    axes[0].plot(gd_epochs, gd_curve, color="grey", label="full-batch GD (α 0.1)")
    axes[1].plot(gd_secs_axis, gd_curve, color="grey", label="full-batch GD (α 0.1)")
    for ax, xl in zip(axes, ["epoch (log scale)", "wall-clock seconds (log scale)"]):
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylim(3.8, 5.0)
        ax.legend()
    axes[0].set_ylabel("held-out fold-1 RMSE (MW)")
    axes[0].set_title("Per epoch (one pass over 5,358 rows)")
    axes[1].set_title("Per second of computing")
    fig.tight_layout()
    out = FIG_DIR / "17_optimisers.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
