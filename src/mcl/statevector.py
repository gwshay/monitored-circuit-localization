"""Batched state-vector kernels.

A batch of M trajectories on N qubits is stored as one complex array of shape
(M, 2**N). Qubit 0 is the most significant bit of the basis index, so a
two-qubit gate on bond (i, i+1) acts on the basis |b_i b_{i+1}> with b_i as the
first tensor factor.
"""

from functools import lru_cache

import numpy as np

DTYPE = np.complex128


def zero_states(M: int, N: int) -> np.ndarray:
    """M copies of |0...0>."""
    states = np.zeros((M, 2**N), dtype=DTYPE)
    states[:, 0] = 1.0
    return states


@lru_cache(maxsize=16)
def bits(N: int) -> np.ndarray:
    """bits(N)[z, j] = value of qubit j in basis state z, shape (2**N, N)."""
    z = np.arange(2**N)[:, None]
    return ((z >> np.arange(N - 1, -1, -1)) & 1).astype(np.int8)


def apply_1q(states: np.ndarray, N: int, j: int, u: np.ndarray) -> np.ndarray:
    """Apply the single-qubit gate u (2, 2) to qubit j of every trajectory, in place."""
    v = states.reshape(-1, 2**j, 2, 2 ** (N - 1 - j))
    a = v[:, :, 0, :].copy()
    b = v[:, :, 1, :].copy()
    v[:, :, 0, :] = u[0, 0] * a + u[0, 1] * b
    v[:, :, 1, :] = u[1, 0] * a + u[1, 1] * b
    return states


def apply_bond(states: np.ndarray, N: int, i: int, U: np.ndarray) -> np.ndarray:
    """Apply a two-qubit gate to bond (i, i+1).

    U is either one gate of shape (4, 4), shared by all trajectories, or one
    gate per trajectory with shape (M, 4, 4).
    """
    M = states.shape[0]
    left, right = 2**i, 2 ** (N - i - 2)
    psi = states.reshape(M, left, 4, right).transpose(0, 1, 3, 2).reshape(M, left * right, 4)
    if U.ndim == 2:
        psi = psi @ U.T
    else:
        psi = psi @ U.transpose(0, 2, 1)
    return psi.reshape(M, left, right, 4).transpose(0, 1, 3, 2).reshape(M, -1)


def brickwork_sublayer(states, N, parity, gates):
    """Apply gates to bonds (parity, parity+1), (parity+2, parity+3), ...

    `gates` is called once per bond and returns a gate in either form accepted
    by apply_bond. Boundaries are open.
    """
    for i in range(parity, N - 1, 2):
        states = apply_bond(states, N, i, gates())
    return states
