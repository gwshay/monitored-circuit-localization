"""Stabilizer simulation of the Clifford models at large N with stim.

A stabilizer state is uniform on an affine subspace K of {0,1}^N with
|K| = 2**k, so I_q = 2**(-k(q-1)) and S_2 = k ln 2 exactly. Tracking the
support dimension k is enough for every diagnostic used here.
"""

from functools import lru_cache

import numpy as np
import stim

from .gates import clifford_2q_group

STABILIZER_MODELS = ("clifford", "crystalline")


def _gf2_rank(rows):
    """Rank over GF(2) of bit rows packed into Python ints."""
    rows, rank = list(rows), 0
    width = max((r.bit_length() for r in rows), default=0)
    for col in range(width):
        mask = 1 << col
        pivot = next((i for i in range(rank, len(rows)) if rows[i] & mask), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i] & mask:
                rows[i] ^= rows[rank]
        rank += 1
    return rank


def support_dimension(sim: stim.TableauSimulator) -> int:
    """k = log2 |K| for the simulator's current state.

    The support is a coset of the space spanned by the X-parts of the
    stabilizer generators, so k is the GF(2) rank of those X-parts.
    """
    rows = []
    for generator in sim.canonical_stabilizers():
        xs, _ = generator.to_numpy()
        rows.append(int.from_bytes(np.packbits(xs, bitorder="little").tobytes(), "little"))
    return _gf2_rank(rows)


@lru_cache(maxsize=1)
def _clifford_tableaux():
    """The same 11520 gates as the state-vector model, as stim tableaux."""
    return [stim.Tableau.from_unitary_matrix(U, endian="big") for U in clifford_2q_group()]


def step(sim, N, model, rng):
    """One full time step (even then odd sublayer) of a Clifford model."""
    if model == "clifford":
        tableaux = _clifford_tableaux()
        for parity in (0, 1):
            for i in range(parity, N - 1, 2):
                sim.do_tableau(tableaux[rng.integers(len(tableaux))], [i, i + 1])
    elif model == "crystalline":
        for parity in (0, 1):
            sim.iswap(*[q for i in range(parity, N - 1, 2) for q in (i, i + 1)])
            sim.sqrt_x(*range(N))
    else:
        raise ValueError(f"{model!r} is not a Clifford model")


def measure_layer(sim, N, p_M, rng):
    """Measure each qubit in the Z basis with probability p_M."""
    for j in np.nonzero(rng.random(N) < p_M)[0]:
        sim.measure(int(j))
