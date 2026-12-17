"""Shared helpers for the compute scripts."""

import sys
from pathlib import Path

from mcl import io

DATA = Path(__file__).resolve().parent.parent / "data"

# --quick runs a small version of a script to check that it works.
QUICK = "--quick" in sys.argv


def dump(obj, name):
    """Save a dict carrying 'params' and results to data/<name> as .npz."""
    if QUICK:
        name = "quick_" + name
    DATA.mkdir(exist_ok=True)
    io.save(DATA / name, obj)
    print("saved", DATA / name, flush=True)
