"""Shared figure style for the benchmark plots: rcParams and Paul Tol colors."""

from __future__ import annotations

import matplotlib as mpl

#: Paul Tol "bright" qualitative palette.
TOL_BRIGHT = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]

#: Fixed color per condition across all benchmark figures.
COLORS = {
    "psi=0.001": TOL_BRIGHT[0],
    "psi=0.01": TOL_BRIGHT[1],
    "psi=0.1": TOL_BRIGHT[2],
    "psi=0.5": TOL_BRIGHT[3],
    "sort": "#000000",
}


def apply_style() -> None:
    """Set rcParams for print-size figures: 8 pt fonts, thin axes, 300 dpi."""
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
