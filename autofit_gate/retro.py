"""Figure style: the print-era look of the author's papers.

Computer Modern type, pure colours with a fixed marker per entity (so a figure still reads in grey),
framed legends, full axis boxes, hatching for the secondary series, black ink only: no grid, no grey.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

LATIN_MODERN = Path("/usr/share/texmf/fonts/opentype/public/lm")

RED, BLUE, GREEN, MAGENTA, CYAN, BLACK = "red", "blue", "green", "magenta", "c", "black"

# One look per validation design, the same in every figure.
DESIGN = {
    "holdout": dict(color=BLUE, marker="s", label="D1 holdout (latest 20%)"),
    "years": dict(color=MAGENTA, marker="^", label="D2 one fold per year"),
    "forward": dict(color=RED, marker="o", label="D3 forward (past only)"),
}


def use() -> None:
    family = "cmr10"
    for name in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
        if (LATIN_MODERN / name).exists():
            font_manager.fontManager.addfont(str(LATIN_MODERN / name))
            family = "Latin Modern Roman"
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": [family, "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": family != "cmr10",
        "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
        "lines.linewidth": 1.2, "lines.markersize": 5, "errorbar.capsize": 2.5,
        "legend.frameon": True, "legend.edgecolor": BLACK, "legend.fancybox": False,
        "legend.framealpha": 1.0, "legend.borderpad": 0.5, "patch.linewidth": 0.8, "hatch.linewidth": 0.6,
        "text.color": BLACK, "axes.edgecolor": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK,
        "ytick.color": BLACK, "axes.facecolor": "white", "figure.facecolor": "white",
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "image.cmap": "viridis",
    })


def title(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}")


def legend(ax, **kw):
    return ax.legend(**{"loc": "best", "handlelength": 2.2, **kw})
