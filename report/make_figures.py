"""Figures made for the report (Phase 7). Run from anywhere:
    python report/make_figures.py

Writes to report/figures/ (committed with the report). Inputs are the project's
own figures and results files; no model is refitted and no data file is read.
"""

from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES = PROJECT_ROOT / "reports" / "figures"
OUT = PROJECT_ROOT / "report" / "figures"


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
    for path in sorted(OUT.iterdir()):
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
