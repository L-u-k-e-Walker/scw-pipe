"""Shared plot style: categorical slots, a single-hue sequential ramp, neutral reference ink."""
from __future__ import annotations

C_S1 = "#257de0"   # categorical slot 1 (blue)   - simulation / primary series
C_S2 = "#f47230"   # categorical slot 2 (orange) - Dittus-Boelter / wall
C_S3 = "#00b894"   # categorical slot 3 (aqua)   - Jackson / third series
C_REF = "#666666"  # reference lines (T_pc), text-secondary ink
TEXT = "#191919"

BLUE_SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
            "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
# ordinal subset (all clear 2:1 on white), light -> dark
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
             "#0e3d7e"]


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ)


def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "axes.titlesize": 11,
        "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8, "xtick.color": "#666666", "ytick.color": "#666666",
        "lines.linewidth": 2.0, "legend.frameon": False, "font.size": 10,
        "text.color": TEXT,
    })
