"""Shared figure style for static PNG figures (light surface).

Colours: the validated categorical palette (fixed slot order), a one-hue blue
sequential ramp for magnitudes, and blue/red with a gray midpoint for signed values.
Each method keeps the same colour in every figure.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = {"FedAvg": CATEGORICAL[0], "FedProx": CATEGORICAL[1], "Pooled": CATEGORICAL[2],
                 "Local": CATEGORICAL[3]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced",
                                                            "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef",
                                                               "#f09a9a", "#c42f30"])


def apply():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "legend.frameon": False, "text.color": TEXT,
    })


def bar_style():
    """Thin bars with a 2px-equivalent surface gap between adjacent fills."""
    return {"edgecolor": "white", "linewidth": 1.2}
