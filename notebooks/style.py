"""Figure style and helpers shared by the notebooks.

Conventions: solid lw=1.5 data, dashed lw=0.8 references and fits, dotted
lw=0.7 benchmark levels, grid alpha=0.3 lw=0.5, no markers, frameless
legends, axis labels at 13 pt and panel titles at 9 pt.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mcl import COLORS, LABELS, MODELS  # noqa: F401  (re-exported for the notebooks)

ROOT = Path(__file__).resolve().parent.parent
DATA, FIGS = ROOT / "data", ROOT / "figures"
DPI = 350
plt.rcParams["figure.dpi"] = 140

PANEL = (3.5, 3.0)  # one panel
PAIR = (3.6, 3.0)   # half of WIDE
WIDE = (7.2, 3.0)   # full width
GRID = (7.2, 4.4)   # 2 x 3 tiles


def load(name):
    with open(DATA / name, "rb") as f:
        return pickle.load(f)


def new_fig(figsize=PANEL, **kw):
    return plt.subplots(figsize=figsize, layout="constrained", **kw)


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / name, dpi=DPI)


def kcolors(n):
    """Viridis from the blue end; the dark foot is used only for more than five curves."""
    lo = 0.30 if n <= 5 else 0.05
    return plt.cm.viridis(np.linspace(lo, 0.90, n))


def haar_ipr(N):
    """E_Haar[I_2] = 2 / (2^N + 1)."""
    return 2.0 / (2**N + 1)


def haar_annealed_pe(N):
    """Annealed Haar reference, -ln E_Haar[I_2]."""
    return -np.log(haar_ipr(N))


def finish(ax, xlabel, ylabel, legend_loc=None, log=False):
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.grid(True, which="both" if log else "major", alpha=0.3, lw=0.5)
    if legend_loc:
        ax.legend(fontsize=9, frameon=False, loc=legend_loc)


def plot_dist_grid(hist, edges, t_show, color, ymax=1.05, yscale="linear", ymin=None):
    """2 x 3 tiles of P(x) against x = D p(z), one per depth, with Porter-Thomas e^{-x} dashed."""
    fig, axes = plt.subplots(2, 3, figsize=GRID, layout="constrained", sharex=True, sharey=True)
    mid = 0.5 * (edges[:-1] + edges[1:])
    baseline = ymin if yscale == "log" else 0
    for ax, t in zip(axes.flat, t_show):
        ax.stairs(hist[t], edges, fill=True, baseline=baseline, color=color, alpha=0.9, lw=0)
        ax.plot(mid, np.exp(-mid), "--", color="k", lw=0.8, alpha=0.6)
        ax.set_title(f"$t={t}$", fontsize=9)
        ax.grid(True, alpha=0.3, lw=0.5)
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = D\,p(z)$", fontsize=13)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$P(x)$", fontsize=13)
    axes[0, 0].set_xlim(0, edges[-1])
    axes[0, 0].set_yscale(yscale)
    axes[0, 0].set_ylim(0 if ymin is None else ymin, ymax)
    return fig
