"""Shared helpers for the compute scripts."""

import pickle
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# --quick runs a small version of a script to check that it works.
QUICK = "--quick" in sys.argv


def dump(obj, name):
    """Save a dict carrying 'params' and results to data/<name>."""
    if QUICK:
        name = "quick_" + name
    DATA.mkdir(exist_ok=True)
    with open(DATA / name, "wb") as f:
        pickle.dump(obj, f)
    print("saved", DATA / name, flush=True)
