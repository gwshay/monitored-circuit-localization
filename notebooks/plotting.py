"""Shared figure style and data loading for the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(name):
    """Load a flattened .npz from data/ into a lookup function, e.g. d('curves/haar/ipr')."""
    archive = np.load(ROOT / "data" / name)

    def get(key):
        value = archive[key]
        return value.item() if value.ndim == 0 else value

    get.keys = list(archive.keys())
    return get


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")


def ramp(n, cmap="viridis"):
    """n colors from a sequential map, skipping its darkest end."""
    return plt.get_cmap(cmap)(np.linspace(0.15, 0.9, n))
