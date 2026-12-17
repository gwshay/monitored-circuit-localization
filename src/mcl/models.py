"""The three circuit models. Each `step` applies one full time step.

For the brickwork models, one time step is an even sublayer followed by an odd
sublayer.

haar         two-qubit Haar-random gates, drawn independently for every bond,
             step and trajectory
clifford     the same, with uniformly random two-qubit Clifford gates
dukim        the kicked Ising Floquet circuit at the self-dual point
             J = b = pi/4, with longitudinal fields h drawn uniformly from
             [0, 2 pi) independently for every site, step and trajectory
"""

from functools import lru_cache

import numpy as np

from .gates import clifford_2q, haar_2q
from .statevector import apply_1q, bits, brickwork_sublayer

MODELS = ("haar", "clifford", "dukim")
LABELS = {"haar": "Haar", "clifford": "Clifford", "dukim": "DUKIM"}
COLORS = {"haar": "#6366f1", "clifford": "#14b8a6", "dukim": "#a3e635"}


def _random_brickwork(sampler):
    def step(states, N, rng):
        M = states.shape[0]
        for parity in (0, 1):
            states = brickwork_sublayer(states, N, parity, lambda: sampler(M, rng))
        return states

    return step


@lru_cache(maxsize=16)
def _zz_phases(N, J):
    """exp(-i J sum Z_i Z_{i+1}) as a diagonal, open boundary."""
    spins = 1.0 - 2.0 * bits(N)
    return np.exp(-1j * J * np.sum(spins[:, :-1] * spins[:, 1:], axis=1))


def dukim_step(states, N, rng, J=np.pi / 4, b=np.pi / 4, h=None):
    """One DUKIM step: ZZ layer, longitudinal fields, then the X kick.

    By default every site of every trajectory gets a fresh field h ~ U[0, 2 pi).
    Pass a number for a homogeneous field instead.
    """
    states = states * _zz_phases(N, J)[None, :]
    spins = 1.0 - 2.0 * bits(N)
    if h is None:
        fields = rng.uniform(0.0, 2 * np.pi, size=(states.shape[0], N))
        states = states * np.exp(-1j * fields @ spins.T)
    else:
        states = states * np.exp(-1j * h * spins.sum(axis=1))[None, :]
    kick = np.array([[np.cos(b), -1j * np.sin(b)], [-1j * np.sin(b), np.cos(b)]])
    for j in range(N):
        states = apply_1q(states, N, j, kick)
    return states


STEP = {
    "haar": _random_brickwork(haar_2q),
    "clifford": _random_brickwork(clifford_2q),
    "dukim": dukim_step,
}
