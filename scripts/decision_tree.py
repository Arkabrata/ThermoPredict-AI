"""Step 3.2 — Regression tree from scratch, checked against scikit-learn; depth by CV.

  - Build a regression tree from scratch (SSE splits, running sums).
  - Check it against sklearn.tree.DecisionTreeRegressor.
  - Choose max_depth by 5-fold CV on the training set (same folds as E11).
  - Score the chosen tree on validation and compare with the polynomial (Q1).

Validation is used only for the final comparison; the test set is not touched.
Theory: docs/mathematical_foundations.md, section 7.

Run from anywhere:
    python scripts/decision_tree.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor, plot_tree

from cross_validation import fit_poly, kfold_indices, predict_poly
from split_data import mae, r2, rmse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
K = 5


# ------------------------------------------------ the tree, from scratch

def best_split(X, y, min_leaf):
    """Best (feature, threshold, SSE reduction) over all features and thresholds."""
    n = len(y)
    total_sse = np.sum((y - y.mean()) ** 2)
    best = (None, None, 0.0)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        # Left side = first k rows (k = 1..n-1). Running sums give SSE in one pass.
        cs, cs2 = np.cumsum(ys), np.cumsum(ys ** 2)
        k = np.arange(1, n)
        sse_left = cs2[:-1] - cs[:-1] ** 2 / k
        sse_right = (cs2[-1] - cs2[:-1]) - (cs[-1] - cs[:-1]) ** 2 / (n - k)
        gain = total_sse - (sse_left + sse_right)
        # Valid only between two different x values, and with enough rows each side.
        valid = (xs[1:] != xs[:-1]) & (k >= min_leaf) & (n - k >= min_leaf)
        if not valid.any():
            continue
        gain = np.where(valid, gain, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best[2] + 1e-12:
            best = (j, (xs[i] + xs[i + 1]) / 2, float(gain[i]))
    return best


def grow(X, y, depth, max_depth, min_leaf, importance):
    """Recursively build the tree as nested dicts."""
    node = {"value": float(y.mean()), "n": len(y)}
    if depth >= max_depth or len(y) < 2 * min_leaf:
        return node
    j, t, gain = best_split(X, y, min_leaf)
    if j is None:
        return node
    importance[j] += gain
    left = X[:, j] <= t
    node.update(feature=j, threshold=t,
                left=grow(X[left], y[left], depth + 1, max_depth, min_leaf, importance),
                right=grow(X[~left], y[~left], depth + 1, max_depth, min_leaf, importance))
    return node


def fit_tree(X, y, max_depth, min_leaf=1):
    importance = np.zeros(X.shape[1])
    root = grow(X, y, 0, max_depth, min_leaf, importance)
    return root, importance / importance.sum()


def predict_tree(root, X):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        node = root
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        out[i] = node["value"]
    return out


def count_leaves(node):
    return 1 if "feature" not in node else count_leaves(node["left"]) + count_leaves(node["right"])


def main():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    X_tr, y_tr = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES].to_numpy(), val[TARGET].to_numpy()

    print("Step 3.2 — Regression trees")
    print("=" * 74)

    # ----------------------------------- 1. from scratch vs scikit-learn
    print("From-scratch tree vs scikit-learn DecisionTreeRegressor (fit on train):")
    print(f"  {'depth':>5}{'leaves':>8}{'ours val RMSE':>15}{'sklearn val RMSE':>18}"
          f"{'max |pred diff|':>17}{'fit time':>10}")
    for d in [1, 2, 3, 5, 8, 12]:
        t0 = time.time()
        root, _ = fit_tree(X_tr, y_tr, d)
        elapsed = time.time() - t0
        ours = predict_tree(root, X_va)
        sk = DecisionTreeRegressor(max_depth=d, random_state=0).fit(X_tr, y_tr)
        theirs = sk.predict(X_va)
        print(f"  {d:>5}{count_leaves(root):>8}{rmse(y_va, ours):>15.4f}{rmse(y_va, theirs):>18.4f}"
              f"{np.max(np.abs(ours - theirs)):>17.1e}{elapsed:>9.2f}s")
    print()

    root3, _ = fit_tree(X_tr, y_tr, 3)
    names = FEATURES

    def show(node, indent=""):
        if "feature" not in node:
            print(f"{indent}-> {node['value']:.1f} MW  (n = {node['n']})")
            return
        print(f"{indent}{names[node['feature']]} <= {node['threshold']:.2f}?  (n = {node['n']})")
        show(node["left"], indent + "   yes: ")
        show(node["right"], indent + "   no:  ")

    print("Depth-3 tree (from scratch):")
    show(root3, "  ")
    print()

    # ------------------------------------ 2. choose depth by 5-fold CV
    folds = kfold_indices(len(y_tr))
    cv_splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(K)]
    depths = list(range(1, 21))
    rows = []
    for d in depths:
        tree = DecisionTreeRegressor(max_depth=d, random_state=0)
        cv = -cross_val_score(tree, X_tr, y_tr, cv=cv_splits, scoring="neg_root_mean_squared_error")
        train_rmse = rmse(y_tr, tree.fit(X_tr, y_tr).predict(X_tr))
        rows.append({"depth": d, "leaves": tree.get_n_leaves(), "train_rmse": train_rmse,
                     "cv_mean": cv.mean(), "cv_se": cv.std(ddof=1) / np.sqrt(K), "cv": cv})
    tab = pd.DataFrame(rows)

    print(f"Depth chosen by {K}-fold CV on the training set (same folds as E11):")
    print(f"  {'depth':>5}{'leaves':>8}{'train RMSE':>12}{'CV RMSE':>10}{'CV SE':>8}")
    for _, r in tab.iterrows():
        print(f"  {int(r['depth']):>5}{int(r['leaves']):>8}{r['train_rmse']:>12.3f}"
              f"{r['cv_mean']:>10.3f}{r['cv_se']:>8.3f}")
    best = tab.loc[tab["cv_mean"].idxmin()]
    d_best = int(best["depth"])
    print(f"  Best depth: {d_best}  (CV RMSE {best['cv_mean']:.3f} ± {best['cv_se']:.3f})")
    print()

    # Also tune min_samples_leaf at a generous depth.
    print("Alternative control: minimum leaf size (max_depth = None):")
    print(f"  {'min_leaf':>8}{'leaves':>8}{'train RMSE':>12}{'CV RMSE':>10}")
    leaf_rows = []
    for m in [1, 2, 5, 10, 20, 40, 80]:
        tree = DecisionTreeRegressor(min_samples_leaf=m, random_state=0)
        cv = -cross_val_score(tree, X_tr, y_tr, cv=cv_splits, scoring="neg_root_mean_squared_error")
        tree.fit(X_tr, y_tr)
        leaf_rows.append((m, cv.mean()))
        print(f"  {m:>8}{tree.get_n_leaves():>8}{rmse(y_tr, tree.predict(X_tr)):>12.3f}{cv.mean():>10.3f}")
    m_best = min(leaf_rows, key=lambda t: t[1])
    print(f"  Best min_samples_leaf: {m_best[0]}  (CV RMSE {m_best[1]:.3f})")
    print()

    # ---------------------------- 3. Q1: compare with the polynomial
    poly_cv = []
    for i in range(K):
        fit_idx, test_idx = cv_splits[i]
        model = fit_poly(X_tr[fit_idx], y_tr[fit_idx], 5)
        poly_cv.append(rmse(y_tr[test_idx], predict_poly(model, X_tr[test_idx], 5)))
    poly_cv = np.array(poly_cv)
    delta = best["cv"] - poly_cv

    final = DecisionTreeRegressor(max_depth=d_best, random_state=0).fit(X_tr, y_tr)
    yhat = final.predict(X_va)
    poly_model = fit_poly(X_tr, y_tr, 5)
    yhat_poly = predict_poly(poly_model, X_va, 5)

    print("Q1 — best single tree vs degree-5 polynomial")
    print(f"  {'':<26}{'CV RMSE':>10}{'val RMSE':>10}{'val MAE':>9}{'val R2':>9}")
    print(f"  {'tree, depth ' + str(d_best):<26}{best['cv_mean']:>10.3f}{rmse(y_va, yhat):>10.3f}"
          f"{mae(y_va, yhat):>9.3f}{r2(y_va, yhat):>9.4f}")
    print(f"  {'polynomial, degree 5':<26}{poly_cv.mean():>10.3f}{rmse(y_va, yhat_poly):>10.3f}"
          f"{mae(y_va, yhat_poly):>9.3f}{r2(y_va, yhat_poly):>9.4f}")
    print(f"  Paired CV difference (tree - poly): {delta.mean():+.3f} MW, "
          f"SE {delta.std(ddof=1) / np.sqrt(K):.3f}, tree better on {int(np.sum(delta < 0))} of {K} folds")
    print()

    print(f"Feature importance (depth-{d_best} tree, share of SSE reduction on train):")
    for f, imp in sorted(zip(FEATURES, final.feature_importances_), key=lambda t: -t[1]):
        print(f"  {f:>2}: {imp:6.1%}")
    print()

    # ------------------------------------------------------------ figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ax = axes[0]
    ax.plot(tab["depth"], tab["train_rmse"], "o-", color="#4C72B0", linewidth=2, label="train")
    ax.errorbar(tab["depth"], tab["cv_mean"], yerr=tab["cv_se"], fmt="o-", color="#C44E52",
                linewidth=2, capsize=3, label="5-fold CV (mean ± SE)")
    ax.axhline(poly_cv.mean(), color="#55A868", linestyle="--", label="polynomial d = 5 (CV)")
    ax.axvline(d_best, color="grey", linestyle=":", label=f"best depth = {d_best}")
    ax.set_ylim(0, 8)
    ax.set_xticks(depths)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title("Tree depth: training error → 0, CV error has a minimum")
    ax.legend()

    ax = axes[1]
    order = np.argsort(X_tr[:, 0])
    at = X_tr[order, 0:1]
    ax.scatter(X_tr[:, 0], y_tr, s=3, alpha=0.15, color="#999999", label="training hours")
    grid = np.linspace(X_tr[:, 0].min(), X_tr[:, 0].max(), 800).reshape(-1, 1)
    for d, c in [(2, "#8172B3"), (4, "#4C72B0"), (10, "#C44E52")]:
        t = DecisionTreeRegressor(max_depth=d, random_state=0).fit(at, y_tr[order])
        ax.plot(grid, t.predict(grid), color=c, linewidth=2, label=f"tree on AT only, depth {d}")
    coef = np.polyfit(X_tr[:, 0], y_tr, 2)
    ax.plot(grid, np.polyval(coef, grid), color="#55A868", linewidth=2, linestyle="--",
            label="quadratic in AT")
    ax.set_xlabel("Ambient temperature AT (°C)")
    ax.set_ylabel("PE (MW)")
    ax.set_title("A tree predicts in steps; a polynomial is smooth")
    ax.legend(fontsize=9)

    fig.suptitle("Regression trees (CV on training set; test set untouched)", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "11_decision_tree.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))

    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_tr, y_tr),
              feature_names=FEATURES, filled=True, rounded=True, precision=1, fontsize=10,
              impurity=False, ax=ax)
    ax.set_title("Depth-3 regression tree fitted on the training set (value = mean PE in MW)", fontsize=13)
    out = FIG_DIR / "12_tree_depth3.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
