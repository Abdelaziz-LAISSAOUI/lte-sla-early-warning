"""Shared matplotlib style. Palette = the dataviz skill's validated reference palette
(light surface). Categorical slots are assigned in fixed order, never cycled."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from lte.config import FIGURES

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BAND_COLOR = {"B1": SERIES[0], "B3": SERIES[1]}

# Sequential blue ramp (steps 100 -> 700) and ordinal subset (starts at step 250).
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORDINAL_4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#a32526"]
)
SHADE = "#f2f2f2"  # neutral band for Ramadan periods (not a series color)


def setup() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.5, "legend.frameon": False, "legend.labelcolor": INK_2,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
