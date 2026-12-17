"""Save and load nested results as NumPy .npz files.

Results are dicts of arrays, numbers and strings, possibly nested, with keys
that may be strings, integers (system sizes, depths) or floats (rates). They
are stored flat, with nested keys joined by '/', and rebuilt on loading.
Nothing is pickled, so files load with allow_pickle=False.
"""

from pathlib import Path

import numpy as np

SEP = "/"


def _flatten(obj, prefix, out):
    for key, value in obj.items():
        name = f"{prefix}{SEP}{key}" if prefix else str(key)
        if SEP in str(key):
            raise ValueError(f"key {key!r} contains {SEP!r}")
        if isinstance(value, dict):
            _flatten(value, name, out)
        else:
            array = np.asarray(value)
            if array.dtype == object:
                raise TypeError(f"{name}: cannot store {type(value).__name__} without pickling")
            out[name] = array


def _parse_key(key):
    for cast in (int, float):
        try:
            return cast(key)
        except ValueError:
            pass
    return key


def save(path, data):
    """Write a (nested) dict of arrays, numbers and strings to an .npz file."""
    flat = {}
    _flatten(data, "", flat)
    np.savez_compressed(Path(path), **flat)


def load(path):
    """Read an .npz file written by save() back into a nested dict."""
    out = {}
    with np.load(Path(path), allow_pickle=False) as archive:
        for name in archive.files:
            *parents, leaf = [_parse_key(k) for k in name.split(SEP)]
            node = out
            for key in parents:
                node = node.setdefault(key, {})
            value = archive[name]
            node[leaf] = value.item() if value.ndim == 0 else value
    return out
