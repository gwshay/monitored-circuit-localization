"""Shared helpers for the compute scripts: data paths and flat .npz storage."""

import sys
from pathlib import Path

import numpy as np

# --quick runs smaller sizes and fewer samples, for a fast draft of every figure.
QUICK = "--quick" in sys.argv

DATA = Path(__file__).resolve().parent.parent / "data"


def save(name: str, data: dict) -> None:
    """Save a dict of arrays; nested keys are flattened as 'a/b/c'."""
    flat = {}

    def walk(prefix, obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                walk(f"{prefix}/{key}" if prefix else str(key), value)
        else:
            flat[prefix] = np.asarray(obj)

    walk("", data)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / name, **flat)
    print("saved", DATA / name)
