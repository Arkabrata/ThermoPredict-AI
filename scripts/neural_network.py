"""Step 4.1 — A feed-forward neural network (MLP) written from scratch in NumPy.

    forward:   Z = A_prev W + b,   A = tanh(Z)   (no activation on the output)
    loss:      J = (1/2n) sum (y_hat - y)^2
    backward:  dJ/dW = A_prev^T Delta,  dJ/db = sum(Delta),
               Delta_prev = (Delta W^T) * (1 - tanh^2(Z_prev))

This step builds and CHECKS the machinery; tuning comes later:
  1. gradient check: backprop vs central finite differences
  2. prediction R1: a network with NO hidden layer, trained by gradient
     descent, must reproduce the normal-equation linear regression (E03)
  3. a first network with one hidden layer of tanh units, to confirm that
     training works and the network learns curvature (not tuned)

Inputs AND target are standardised with training-set statistics; predictions
are converted back to MW before scoring. Fitted on the training set only;
the validation set is used only to report. The test set is not touched.
Theory: docs/mathematical_foundations.md, section 11.

Run from anywhere:
    python scripts/neural_network.py
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradient_descent import fit_standardiser, standardise
from linear_regression import fit_normal_equation, predict
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
SEED = 42


# ------------------------------------------------------------ the network

def init_params(layer_sizes, seed=SEED):
    """Xavier-style init: W ~ N(0, 1/d_in), b = 0. Returns a list of (W, b)."""
    rng = np.random.default_rng(seed)
    return [
        (rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, d_out)), np.zeros(d_out))
        for d_in, d_out in zip(layer_sizes[:-1], layer_sizes[1:])
    ]


def forward(params, X):
    """Return the prediction and the cache of each layer's (input A, pre-activation Z)."""
    A, cache = X, []
    for i, (W, b) in enumerate(params):
        Z = A @ W + b
        cache.append((A, Z))
        A = Z if i == len(params) - 1 else np.tanh(Z)   # linear output layer
    return A.ravel(), cache


def loss(y_hat, y):
    return 0.5 * np.mean((y_hat - y) ** 2)


def backward(params, cache, y_hat, y):
    """Backpropagation: gradients of J for every (W, b), output layer first."""
    n = len(y)
    delta = ((y_hat - y) / n)[:, None]                  # dJ/dZ at the output
    grads = [None] * len(params)
    for i in reversed(range(len(params))):
        A_prev, _ = cache[i]
        W, _ = params[i]
        grads[i] = (A_prev.T @ delta, delta.sum(axis=0))
        if i > 0:
            Z_prev = cache[i - 1][1]
            delta = (delta @ W.T) * (1.0 - np.tanh(Z_prev) ** 2)
    return grads


def train_gd(params, X, y, alpha, n_iter, record_every=1):
    """Full-batch gradient descent. Returns params and the training-loss history."""
    params = [(W.copy(), b.copy()) for W, b in params]
    history = []
    for t in range(n_iter):
        y_hat, cache = forward(params, X)
        if t % record_every == 0:
            history.append((t, loss(y_hat, y)))
        grads = backward(params, cache, y_hat, y)
        params = [(W - alpha * gW, b - alpha * gb) for (W, b), (gW, gb) in zip(params, grads)]
    history.append((n_iter, loss(forward(params, X)[0], y)))
    return params, np.array(history)


# ------------------------------------------------------- gradient check

def flatten(params):
    return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in params])


def unflatten(theta, like):
    out, k = [], 0
    for W, b in like:
        W_new = theta[k:k + W.size].reshape(W.shape); k += W.size
        b_new = theta[k:k + b.size]; k += b.size
        out.append((W_new, b_new))
    return out


def gradient_check(layer_sizes, X, y, h=1e-5, seed=SEED):
    """Relative error between backprop and central finite differences."""
    params = init_params(layer_sizes, seed)
    y_hat, cache = forward(params, X)
    g_bp = flatten(backward(params, cache, y_hat, y))
    theta = flatten(params)
    g_num = np.empty_like(theta)
    for j in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        g_num[j] = (loss(forward(unflatten(tp, params), X)[0], y)
                    - loss(forward(unflatten(tm, params), X)[0], y)) / (2 * h)
    rel = np.linalg.norm(g_bp - g_num) / (np.linalg.norm(g_bp) + np.linalg.norm(g_num))
    return theta.size, rel, np.max(np.abs(g_bp - g_num))


# ------------------------------------------------------------------ main

def scores(y, y_hat):
    return rmse(y, y_hat), mae(y, y_hat), r2(y, y_hat)


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr_raw, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va_raw, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()

    mu, sigma = fit_standardiser(X_tr_raw)
    X_tr, X_va = standardise(X_tr_raw, mu, sigma), standardise(X_va_raw, mu, sigma)
    y_mu, y_sd = y_tr.mean(), y_tr.std()
    t_tr = (y_tr - y_mu) / y_sd                         # standardised target
    to_mw = lambda t: t * y_sd + y_mu

    print("Step 4.1 — Neural network from scratch (NumPy)")
    print("=" * 72)
    print(f"Train {len(y_tr)} rows, validation {len(y_va)} rows. "
          f"Target standardised: mean {y_mu:.3f} MW, std {y_sd:.3f} MW")
    print()

    # --------------------------------------------- 1. gradient check
    print("1. Gradient check (backprop vs central differences, h = 1e-5, 50 rows)")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_tr), 50, replace=False)
    for sizes in ([4, 1], [4, 8, 1], [4, 8, 6, 1]):
        n_par, rel, max_abs = gradient_check(sizes, X_tr[idx], t_tr[idx])
        print(f"   layers {str(sizes):14s} {n_par:4d} params   "
              f"relative error {rel:.1e}   max |diff| {max_abs:.1e}")
    print()

    # --------------------------------- 2. R1: no hidden layer = linear regression
    print("2. Prediction R1: no hidden layer, full-batch gradient descent")
    theta_ne = fit_normal_equation(X_tr_raw, y_tr)
    ne_val = predict(X_va_raw, theta_ne)

    lin, lin_hist = train_gd(init_params([4, 1]), X_tr, t_tr, alpha=0.5, n_iter=2000)
    lin_val = to_mw(forward(lin, X_va)[0])
    # weights back to original units: PE = y_mu + y_sd * (b + sum w_j (x_j - mu_j)/sigma_j)
    W, b = lin[0]
    w_orig = y_sd * W.ravel() / sigma
    b_orig = y_mu + y_sd * (b[0] - np.sum(W.ravel() * mu / sigma))
    print(f"   {'':22s}{'intercept':>11s}" + "".join(f"{f:>9s}" for f in FEATURES))
    print(f"   {'normal equation (E03)':22s}{theta_ne[0]:11.4f}"
          + "".join(f"{v:9.4f}" for v in theta_ne[1:]))
    print(f"   {'network, 2000 GD steps':22s}{b_orig:11.4f}"
          + "".join(f"{v:9.4f}" for v in w_orig))
    print(f"   max |weight difference| (original units): "
          f"{np.max(np.abs(np.r_[b_orig, w_orig] - theta_ne)):.1e}")
    print(f"   max |validation prediction difference|: {np.max(np.abs(lin_val - ne_val)):.1e} MW")
    r_ne, r_nn = rmse(y_va, ne_val), rmse(y_va, lin_val)
    print(f"   val RMSE: normal equation {r_ne:.4f}, network {r_nn:.4f} "
          f"(difference {r_nn - r_ne:+.1e} MW)")
    print()

    # --------------------------------- 3. first network with a hidden layer
    print("3. One hidden layer of tanh units, full-batch gradient descent (not tuned)")
    n_iter, alpha = 20_000, 0.1
    print(f"   alpha {alpha}, {n_iter:,} steps, seed {SEED}")
    print(f"   {'model':26s}{'params':>7s}{'train RMSE':>12s}{'val RMSE':>10s}"
          f"{'val MAE':>9s}{'val R²':>8s}{'time':>7s}")
    print(f"   {'linear (normal equation)':26s}{5:7d}"
          f"{rmse(y_tr, predict(X_tr_raw, theta_ne)):12.3f}"
          f"{r_ne:10.3f}{mae(y_va, ne_val):9.3f}{r2(y_va, ne_val):8.4f}")
    curves, nets = {}, {}
    for h in (4, 16):
        sizes = [4, h, 1]
        start = time.perf_counter()
        net, hist = train_gd(init_params(sizes), X_tr, t_tr, alpha, n_iter)
        secs = time.perf_counter() - start
        tr_pred, va_pred = to_mw(forward(net, X_tr)[0]), to_mw(forward(net, X_va)[0])
        n_par = sum(W.size + b.size for W, b in net)
        rv, mv, r2v = scores(y_va, va_pred)
        print(f"   {f'tanh, {h} hidden units':26s}{n_par:7d}{rmse(y_tr, tr_pred):12.3f}"
              f"{rv:10.3f}{mv:9.3f}{r2v:8.4f}{secs:6.1f}s")
        curves[h], nets[h] = hist, net
    print("   (reference: polynomial d5 val 4.267, kernel ridge 4.094, XGBoost 3.422)")
    print()

    # three cold hours, as in every earlier step
    cold = val["row_id"].isin([7664, 3383, 7398]).to_numpy()
    va16 = to_mw(forward(nets[16], X_va)[0])
    print("   Cold hours (error = actual − predicted, MW), 16 hidden units:")
    for rid, actual, pred in zip(val.loc[cold, "row_id"], y_va[cold], va16[cold]):
        print(f"     row_id {rid}: actual {actual:.2f}, error {actual - pred:+.2f}")

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    to_rmse_mw = lambda J: np.sqrt(2 * J) * y_sd          # J = MSE/2 in standardised units
    ax.plot(lin_hist[:, 0] + 1, to_rmse_mw(lin_hist[:, 1]), label="no hidden layer (linear)")
    for h, hist in curves.items():
        ax.plot(hist[:, 0] + 1, to_rmse_mw(hist[:, 1]), label=f"tanh, {h} hidden units")
    ax.axhline(rmse(y_tr, predict(X_tr_raw, theta_ne)), color="grey",
               ls="--", lw=1, label="normal equation (train)")
    ax.set_xscale("log")
    ax.set_ylim(3.5, 8)
    ax.set_xlabel("gradient-descent step (+1, log scale)")
    ax.set_ylabel("training RMSE (MW)")
    ax.set_title("Training curves (full batch)")
    ax.legend()

    ax = axes[1]
    at = np.linspace(X_tr_raw[:, 0].min(), X_tr_raw[:, 0].max(), 200)
    grid = np.tile(np.median(X_tr_raw, axis=0), (len(at), 1))
    grid[:, 0] = at
    ax.scatter(X_va_raw[:, 0], y_va, s=4, alpha=0.25, color="grey", label="validation hours")
    ax.plot(at, predict(grid, theta_ne), label="linear")
    ax.plot(at, to_mw(forward(nets[16], standardise(grid, mu, sigma))[0]),
            label="tanh, 16 hidden units")
    ax.set_xlabel("AT (°C)  [V, AP, RH held at training medians]")
    ax.set_ylabel("PE (MW)")
    ax.set_title("Prediction along AT")
    ax.legend()

    fig.tight_layout()
    out = FIG_DIR / "16_neural_network_scratch.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
