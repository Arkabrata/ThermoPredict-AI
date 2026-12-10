"""Figures made for the report (Phase 7). Run from anywhere:
    python report/make_figures.py

Writes to report/figures/ (committed with the report). Inputs are the project's
own figures and results files; no model is refitted and no data file is read.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES = PROJECT_ROOT / "reports" / "figures"
OUT = PROJECT_ROOT / "report" / "figures"
RESULTS = PROJECT_ROOT / "reports" / "final_test_results.json"
LEADERBOARD = PROJECT_ROOT / "src" / "thermopredict" / "leaderboard.json"

# Reference palette (dataviz skill), categorical slots 1-3, light mode; validated
# all-pairs. Slot 3's low contrast on white (2.82:1) is relieved by marker shapes,
# a legend and the numbers in the report's tables.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#1c1917", "#57534e", "#e7e5e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


def extrapolation_without_title():
    """Figure 21 without its built-in title ("Fig. 21 — ..."), which would clash with the
    report's own figure numbering; the report's caption replaces it."""
    im = Image.open(FIGURES / "21_extrapolation.png")
    cut = 94                                    # in the white band between the title and the panels
    assert im.size == (1800, 1275), f"figure 21 changed size: {im.size}"
    band = np.asarray(im.convert("L"))[cut - 5:cut + 6, :]
    assert (band > 250).all(), "the cut would pass through figure content"
    im.crop((0, cut, im.size[0], im.size[1])).save(OUT / "extrapolation.png")


def load():
    results = json.loads(RESULTS.read_text())
    board = {m["name"]: m for m in json.loads(LEADERBOARD.read_text())["models"]}
    models = [m for m in results["models"] if m["name"] in board]     # the leaderboard models, best first
    return results, board, models


def test_rmse_with_intervals():
    """Figure A: test RMSE with 95% bootstrap intervals, best model at the top."""
    _, _, models = load()
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    y = np.arange(len(models))[::-1]
    for yi, m in zip(y, models):
        lo, hi = m["rmse_ci95"]
        ax.plot([lo, hi], [yi, yi], color=SLOT[0], lw=2, solid_capstyle="round")
        ax.plot(m["rmse"], yi, "o", ms=7, color=SLOT[0], mec="white", mew=1.5, zorder=3)
        ax.text(hi + 0.05, yi, f"{m['rmse']:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [m["name"] for m in models])
    ax.set_xlabel("Test RMSE (MW), with 95% bootstrap interval")
    ax.set_xlim(2.5, 5.0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "test_rmse.png")
    plt.close(fig)


def cv_val_test():
    """Figure B: each model's CV, validation and test RMSE side by side."""
    _, board, models = load()
    sets = [("5-fold CV (training set)", "o", lambda m: board[m["name"]]["cv_rmse"]),
            ("Validation", "s", lambda m: board[m["name"]]["val_rmse"]),
            ("Test (used once)", "^", lambda m: m["rmse"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    y = np.arange(len(models))[::-1]
    for yi, m in zip(y, models):
        vals = [f(m) for _, _, f in sets]
        ax.plot([min(vals), max(vals)], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    for (label, marker, f), colour in zip(sets, SLOT):
        ax.plot([f(m) for m in models], y, marker, ms=6.5, color=colour, mec="white", mew=1,
                label=label, zorder=3, linestyle="none")
    ax.set_yticks(y, [m["name"] for m in models])
    ax.set_xlabel("RMSE (MW)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
              handletextpad=0.3, columnspacing=1.4)     # above the plot: never over the data
    fig.savefig(OUT / "cv_val_test.png")
    plt.close(fig)


def boosting_two_panels():
    """Figure 14 without its right panel (a leaderboard that Section 5 replaces),
    so the two remaining panels are readable at text width."""
    im = Image.open(FIGURES / "14_gradient_boosting.png")
    cut = 1380                                  # in the white gap between the middle and right panels
    assert im.size == (2090, 605), f"figure 14 changed size: {im.size}"
    column = np.asarray(im.convert("L"))[:, cut - 5:cut + 6]
    assert (column > 250).all(), "the cut would pass through figure content"
    im.crop((0, 0, cut, im.size[1])).save(OUT / "boosting.png")


def main():
    OUT.mkdir(exist_ok=True)
    boosting_two_panels()
    extrapolation_without_title()
    test_rmse_with_intervals()
    cv_val_test()
    for path in sorted(OUT.iterdir()):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
