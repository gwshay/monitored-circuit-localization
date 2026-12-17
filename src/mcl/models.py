"""The four circuit models. Each `step` applies one full time step.

For the brickwork models, one time step is an even sublayer followed by an odd
sublayer.

haar         two-qubit Haar-random gates, drawn independently for every bond,
             step and trajectory
clifford     the same, with uniformly random two-qubit Clifford gates
crystalline  a fixed Clifford circuit: iSWAP on every bond of the sublayer,
             then exp(-i pi/4 X) on every qubit; no randomness in the unitaries
dukim        the kicked Ising Floquet circuit at the self-dual point
             J = b = pi/4, with a homogeneous longitudinal field h
"""

from functools import lru_cache

import numpy as np

from .gates import ISWAP, SQRT_X, clifford_2q, haar_2q
from .statevector import apply_1q, bits, brickwork_sublayer

MODELS = ("haar", "clifford", "crystalline", "dukim")
LABELS = {"haar": "Haar", "clifford": "Clifford", "crystalline": "Crystalline", "dukim": "DUKIM"}
COLORS = {"haar": "#4f46e5", "clifford": "#0d9488", "crystalline": "#d97706", "dukim": "#65a30d"}

# Generic, non-integrable longitudinal field for the DUKIM. The
# thermodynamic-limit IPR does not depend on h, but finite-N corrections do;
# at h = 1.1 they are about 1% by N = 16 (see tests/test_benchmarks.py).
DUKIM_H = 1.1


def _random_brickwork(sampler):
    def step(states, N, rng):
        M = states.shape[0]
        for parity in (0, 1):
            states = brickwork_sublayer(states, N, parity, lambda: sampler(M, rng))
        return states

    return step


def crystalline_step(states, N, rng=None):
    for parity in (0, 1):
        states = brickwork_sublayer(states, N, parity, lambda: ISWAP)
        for j in range(N):
            states = apply_1q(states, N, j, SQRT_X)
    return states


@lru_cache(maxsize=16)
def _dukim_diagonal(N, J, h):
    """exp(-i J sum Z_i Z_{i+1} - i h sum Z_i) as a diagonal, open boundary."""
    spins = 1.0 - 2.0 * bits(N)
    zz = np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    z = np.sum(spins, axis=1)
    return np.exp(-1j * (J * zz + h * z))


def dukim_step(states, N, rng=None, J=np.pi / 4, b=np.pi / 4, h=None):
    h = DUKIM_H if h is None else h
    states = states * _dukim_diagonal(N, J, h)[None, :]
    kick = np.array([[np.cos(b), -1j * np.sin(b)], [-1j * np.sin(b), np.cos(b)]])
    for j in range(N):
        states = apply_1q(states, N, j, kick)
    return states


STEP = {
    "haar": _random_brickwork(haar_2q),
    "clifford": _random_brickwork(clifford_2q),
    "crystalline": crystalline_step,
    "dukim": dukim_step,
}

# Models whose unitary part is the same for every trajectory. Without
# measurements or T gates, one trajectory describes the whole ensemble.
DETERMINISTIC = {"crystalline", "dukim"}
