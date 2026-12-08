"""Step 4.5 — The same network in PyTorch, checked against the NumPy version.

  1. Prediction R7: with the same weights and the same batch, PyTorch's autograd
     gradients match the hand-written backpropagation (Step 4.1), in 64-bit and 32-bit.
  2. Exact replay: PyTorch (64-bit, torch.optim.Adam) trained from the same weights
     on the same batches stays identical to the NumPy training (Step 4.2).
  3. Idiomatic PyTorch (32-bit, PyTorch's default initialisation, its own shuffling):
     the E19 configuration (64 x 64 tanh, Adam 0.003, 500 epochs, average of 5 seeds)
     re-run by 5-fold CV next to the NumPy version, then scored once on validation.

Same folds as E11. The test set is not touched.
Theory: docs/mathematical_foundations.md, section 14.

Run from anywhere (about 15–20 minutes):
    python scripts/pytorch_network.py
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from cross_validation import kfold_indices
from network_ensemble import fit_network
from neural_network import backward, forward, init_params
from optimisers import Adam, scale_fold, train_minibatch
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
SEED = 42
HIDDEN = [64, 64]
ALPHA = 0.003
BATCH = 64
EPOCHS = 500
SEEDS = [42, 1, 2, 3, 4]
COLD_HOURS = [7664, 3383, 7398]

torch.set_num_threads(1)          # tiny matrices: one thread is fastest and deterministic


# ------------------------------------------------------------ PyTorch model

def make_model(hidden, dtype=torch.float32):
    layers, d_in = [], 4
    for h in hidden:
        layers += [nn.Linear(d_in, h), nn.Tanh()]
        d_in = h
    layers.append(nn.Linear(d_in, 1))
    return nn.Sequential(*layers).to(dtype)


def load_numpy_weights(model, params):
    """Copy NumPy (W: d_in x d_out, b) into nn.Linear (weight: d_out x d_in)."""
    linears = [m for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, (W, b) in zip(linears, params):
            lin.weight.copy_(torch.as_tensor(W.T))
            lin.bias.copy_(torch.as_tensor(b))


def torch_grads_as_numpy(model):
    return [(lin.weight.grad.T.double().numpy(), lin.bias.grad.double().numpy())
            for lin in model if isinstance(lin, nn.Linear)]


def torch_weights_as_numpy(model):
    """Current weights of the PyTorch model in the NumPy (W: d_in x d_out, b) layout."""
    return [(lin.weight.detach().T.double().numpy(), lin.bias.detach().double().numpy())
            for lin in model if isinstance(lin, nn.Linear)]


def half_mse(out, y):
    return 0.5 * torch.mean((out.squeeze(1) - y) ** 2)


def torch_fit(hidden, X_fit, y_fit, X_evals, seed):
    """Idiomatic PyTorch: 32-bit, default init, torch shuffling. Predictions in MW."""
    X_tr, t_tr, X_ev, y_mu, y_sd = scale_fold(X_fit, y_fit, *X_evals)
    torch.manual_seed(seed)
    model = make_model(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=ALPHA)
    Xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor(t_tr, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        order = torch.randperm(len(yt), generator=gen)
        for i in range(0, len(yt), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad()
            half_mse(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    with torch.no_grad():
        return [model(torch.as_tensor(X, dtype=torch.float32)).squeeze(1).double().numpy() * y_sd + y_mu
                for X in X_ev]


def rel_err(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))


# ------------------------------------------------------------------ main

def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()
    folds = kfold_indices(len(y))
    splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i])
              for i in range(len(folds))]
    fit, hold = splits[0]
    X_fit, t_fit, (X_hold,), y_mu, y_sd = scale_fold(X[fit], y[fit], X[hold])

    print(f"Step 4.5 — PyTorch {torch.__version__} vs the NumPy network "
          f"({' × '.join(map(str, HIDDEN))} tanh)")
    print("=" * 78)
    print()

    # --------------------------------------------- 1. R7: gradients
    print(f"1. Prediction R7: gradients on one batch of {BATCH} rows, identical weights")
    params = init_params([4, *HIDDEN, 1], SEED)
    batch = np.random.default_rng(SEED).choice(len(t_fit), BATCH, replace=False)
    y_hat, cache = forward(params, X_fit[batch])
    g_np = backward(params, cache, y_hat, t_fit[batch])
    names = [f"layer {i + 1} {k}" for i in range(len(params)) for k in ("W", "b")]
    grad_table = {}
    for dtype, label in [(torch.float64, "64-bit"), (torch.float32, "32-bit")]:
        model = make_model(HIDDEN, dtype)
        load_numpy_weights(model, params)
        half_mse(model(torch.as_tensor(X_fit[batch], dtype=dtype)),
                 torch.as_tensor(t_fit[batch], dtype=dtype)).backward()
        g_t = torch_grads_as_numpy(model)
        per = [rel_err(a, b) for (aW, ab), (bW, bb) in zip(g_np, g_t) for a, b in ((aW, bW), (ab, bb))]
        flat = lambda g: np.concatenate([np.concatenate([W.ravel(), b]) for W, b in g])
        grad_table[label] = per
        print(f"   {label}: overall relative error {rel_err(flat(g_np), flat(g_t)):.1e}, "
              f"max |difference| {np.max(np.abs(flat(g_np) - flat(g_t))):.1e}")
    print(f"   per tensor (64-bit / 32-bit): " + "; ".join(
        f"{n} {a:.0e}/{b:.0e}" for n, a, b in zip(names, grad_table["64-bit"], grad_table["32-bit"])))
    print()

    # --------------------------------------------- 2. exact replay of training
    print("2. Exact replay: same weights, same batches, Adam α 0.003, 64-bit; fit folds 2–5")
    model = make_model(HIDDEN, torch.float64)
    load_numpy_weights(model, params)
    opt = torch.optim.Adam(model.parameters(), lr=ALPHA)
    Xt, yt = torch.as_tensor(X_fit), torch.as_tensor(t_fit)
    rng = np.random.default_rng(SEED)                    # same order as train_minibatch
    for ep in (1, 10, 50):
        np_params, _, _ = train_minibatch(params, Adam(ALPHA), X_fit, t_fit, ep, seed=SEED)
        while getattr(model, "_epochs", 0) < ep:
            order = rng.permutation(len(t_fit))
            for i in range(0, len(t_fit), BATCH):
                idx = torch.as_tensor(order[i:i + BATCH])
                opt.zero_grad()
                half_mse(model(Xt[idx]), yt[idx]).backward()
                opt.step()
            model._epochs = getattr(model, "_epochs", 0) + 1
        with torch.no_grad():
            p_t = model(torch.as_tensor(X_hold)).squeeze(1).numpy() * y_sd + y_mu
        p_n = forward(np_params, X_hold)[0] * y_sd + y_mu
        w_diff = max(np.max(np.abs(a - b)) for (aW, ab), (bW, bb)
                     in zip(np_params, torch_weights_as_numpy(model)) for a, b in ((aW, bW), (ab, bb)))
        print(f"   after {ep:3d} epochs ({ep * int(np.ceil(len(t_fit) / BATCH)):5d} steps): "
              f"max |weight diff| {w_diff:.1e}, max |held-out prediction diff| "
              f"{np.max(np.abs(p_t - p_n)):.1e} MW, held-out RMSE NumPy {rmse(y[hold], p_n):.4f} / "
              f"PyTorch {rmse(y[hold], p_t):.4f}")
    print()

    # --------------------------------------------- 3. idiomatic PyTorch vs NumPy, by CV
    print(f"3. E19 configuration by 5-fold CV: NumPy (64-bit, Xavier-style init) vs "
          f"idiomatic PyTorch (32-bit, default init), seeds {SEEDS}")
    preds = {"NumPy": [], "PyTorch": []}
    secs = {}
    for impl in preds:
        start = time.perf_counter()
        for f_idx, h_idx in splits:
            if impl == "NumPy":
                runs = [fit_network(HIDDEN, X[f_idx], y[f_idx], [X[h_idx]], s, False)[0][0] for s in SEEDS]
            else:
                runs = [torch_fit(HIDDEN, X[f_idx], y[f_idx], [X[h_idx]], s)[0] for s in SEEDS]
            preds[impl].append(np.array(runs))
        secs[impl] = time.perf_counter() - start

    cv = {}
    print(f"   {'':34s}" + "".join(f"{'fold ' + str(i + 1):>8s}" for i in range(5)) + f"{'mean':>8s}{'SE':>7s}")
    for impl in preds:
        single = np.array([[rmse(y[h], preds[impl][i][k]) for i, (_, h) in enumerate(splits)]
                           for k in range(len(SEEDS))])            # (seeds, folds)
        avg = np.array([rmse(y[h], preds[impl][i].mean(axis=0)) for i, (_, h) in enumerate(splits)])
        cv[impl] = (single, avg)
        for label, s in [(f"{impl}, one network (seed mean)", single.mean(axis=0)),
                         (f"{impl}, average of {len(SEEDS)}", avg)]:
            print(f"   {label:34s}" + "".join(f"{v:8.3f}" for v in s)
                  + f"{s.mean():8.3f}{s.std(ddof=1) / np.sqrt(5):7.3f}")
    for impl in preds:
        sd = cv[impl][0].mean(axis=1).std(ddof=1)
        print(f"   {impl}: seed-to-seed std of single-network CV RMSE {sd:.3f} MW; "
              f"time for {5 * len(SEEDS)} networks {secs[impl]:.0f} s")
    d = cv["PyTorch"][1] - cv["NumPy"][1]
    print(f"   PyTorch − NumPy (average of {len(SEEDS)}): {d.mean():+.3f} MW (SE {d.std(ddof=1) / np.sqrt(5):.3f}), "
          f"PyTorch better on {int(np.sum(d < 0))}/5 folds")
    agree = np.mean([np.corrcoef(preds['NumPy'][i].mean(0), preds['PyTorch'][i].mean(0))[0, 1]
                     for i in range(5)])
    print(f"   correlation between the two averaged predictions on held-out rows: {agree:.4f}")
    print()

    # --------------------------------------------- 4. validation, idiomatic PyTorch
    print(f"4. Idiomatic PyTorch, average of {len(SEEDS)}, refitted on the full training set")
    val_preds = [torch_fit(HIDDEN, X, y, [X_va], s)[0] for s in SEEDS]
    for s, p in zip(SEEDS, val_preds):
        print(f"   seed {s:2d}: val RMSE {rmse(y_va, p):.3f}")
    ens = np.mean(val_preds, axis=0)
    print(f"   average of {len(SEEDS)}: val RMSE {rmse(y_va, ens):.3f} | MAE {mae(y_va, ens):.3f} | "
          f"R² {r2(y_va, ens):.4f}   (NumPy average, E19: 3.953)")
    cold = val["row_id"].isin(COLD_HOURS).to_numpy()
    print("   cold hours (actual − predicted): " + ", ".join(
        f"{rid} {a - p:+.2f}" for rid, a, p in zip(val.loc[cold, "row_id"], y_va[cold], ens[cold])) + " MW")

    # ------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ax = axes[0]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, grad_table["64-bit"], 0.4, label="64-bit")
    ax.bar(xs + 0.2, grad_table["32-bit"], 0.4, label="32-bit")
    ax.axhline(1e-6, color="grey", ls="--", lw=1, label="R7 threshold (10⁻⁶)")
    ax.set_yscale("log")
    ax.set_xticks(xs, names, rotation=30, ha="right")
    ax.set_ylabel("relative difference, NumPy vs PyTorch")
    ax.set_ylim(1e-17, 1e-2)
    ax.set_title("R7: gradients on one batch, same weights")
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    ax = axes[1]
    for k, impl in enumerate(preds):
        single, avg = cv[impl]
        fold_x = np.arange(5) + 1 + (k - 0.5) * 0.25
        ax.scatter(np.tile(fold_x, len(SEEDS)), single.ravel(),     # single is (seeds, folds)
                   s=12, alpha=0.4, color=f"C{k}")
        ax.plot(fold_x, avg, "o-", color=f"C{k}",
                label=f"{impl}: single networks (dots), average of 5 (line)")
    ax.set_xticks(np.arange(5) + 1, [f"fold {i}" for i in range(1, 6)])
    ax.set_ylabel("held-out RMSE (MW)")
    ax.set_title("E19 configuration: NumPy vs idiomatic PyTorch")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = FIG_DIR / "20_pytorch_network.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out.relative_to(PROJECT_ROOT)}")



if __name__ == "__main__":
    main()
