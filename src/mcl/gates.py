"""Gate sets: Haar-random and random Clifford two-qubit gates, and fixed gates."""

from functools import lru_cache

import numpy as np

from .statevector import DTYPE

T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(DTYPE)

# exp(-i pi/4 X), equal to stim's SQRT_X up to a global phase.
SQRT_X = (np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2)).astype(DTYPE)

ISWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=DTYPE
)


def haar_2q(M: int, rng: np.random.Generator) -> np.ndarray:
    """M independent Haar-random U(4) gates (QR with the diagonal phase fix)."""
    Z = (rng.standard_normal((M, 4, 4)) + 1j * rng.standard_normal((M, 4, 4))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    phases = np.einsum("mii->mi", R)
    phases = phases / np.abs(phases)
    return (Q * phases.conj()[:, None, :]).astype(DTYPE)


def _canonical(U: np.ndarray) -> bytes:
    """Key identifying U up to global phase."""
    flat = U.flatten()
    k = int(np.argmax(np.abs(flat) > 1e-9))
    V = np.round(U * np.conj(flat[k]) / abs(flat[k]), 5)
    V.real[V.real == 0] = 0.0  # merge +0.0 and -0.0
    V.imag[V.imag == 0] = 0.0
    return V.tobytes()


@lru_cache(maxsize=1)
def clifford_2q_group() -> np.ndarray:
    """All 11520 two-qubit Clifford unitaries modulo global phase.

    Built by breadth-first closure under H and S on each qubit and CNOT.
    """
    I = np.eye(2, dtype=complex)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    S = np.diag([1, 1j])
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    generators = [np.kron(H, I), np.kron(I, H), np.kron(S, I), np.kron(I, S), CNOT]
    start = np.eye(4, dtype=complex)
    seen = {_canonical(start): start}
    frontier = [start]
    while frontier:
        new = []
        for U in frontier:
            for g in generators:
                V = g @ U
                key = _canonical(V)
                if key not in seen:
                    seen[key] = V
                    new.append(V)
        frontier = new
    return np.stack(list(seen.values())).astype(DTYPE)


def clifford_2q(M: int, rng: np.random.Generator) -> np.ndarray:
    """M independent uniformly random two-qubit Clifford gates."""
    group = clifford_2q_group()
    return group[rng.integers(0, len(group), M)]
