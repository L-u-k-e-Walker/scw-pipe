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


# second sequential context (temperature maps): single orange hue built around slot 2
ORANGE_SEQ = ["#fde6d8", "#fbcfb4", "#f9b48b", "#f69561", "#f47230", "#dc5a19", "#b94612",
              "#90350d", "#662508"]


# section heatmaps (low -> high value)
RHO_SEQ = ["#f9c6da", "#ee7fac", "#c97fc4", "#8f86dc", "#4f86e6", "#257de0", "#1757ac",
           "#0e3d7e"]                      # pink (light, low density) -> blue (dense)
TEMP_SEQ = ["#0b7a34", "#3f9a3a", "#8cb43a", "#d6b01f", "#f2a600", "#f47230", "#dc5a19",
            "#b94612"]                     # green (cool) -> dark orange (hot)


def seq_cmap(hue="blue"):
    from matplotlib.colors import LinearSegmentedColormap
    ramp = {"blue": BLUE_SEQ, "orange": ORANGE_SEQ, "rho": RHO_SEQ, "temp": TEMP_SEQ}[hue]
    return LinearSegmentedColormap.from_list(f"{hue}_seq", ramp)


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
