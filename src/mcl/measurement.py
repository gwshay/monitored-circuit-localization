"""Mid-circuit Z-basis measurements and T-gate doping, independently per trajectory."""

import numpy as np

from .statevector import bits


def measure_layer(states, N, p_M, rng):
    """Measure each qubit of each trajectory in the Z basis with probability p_M.

    Outcomes are sampled from the Born rule and the state is projected and
    renormalized. Works on a reshaped view of `states`, without a full copy.
    """
    if p_M <= 0.0:
        return states
    M = states.shape[0]
    for j in range(N):
        rows = np.nonzero(rng.random(M) < p_M)[0]
        if rows.size == 0:
            continue
        v = states.reshape(M, 2**j, 2, 2 ** (N - 1 - j))
        p1 = np.clip(np.sum(np.abs(v[rows, :, 1, :]) ** 2, axis=(1, 2)), 0.0, 1.0)
        outcome_one = rng.random(rows.size) < p1
        norm = np.where(outcome_one, p1, 1.0 - p1)
        # Guard against a numerically empty branch.
        empty = norm < 1e-14
        outcome_one = np.where(empty, ~outcome_one, outcome_one)
        norm = np.where(empty, 1.0 - norm, norm)
        v[rows, :, np.where(outcome_one, 0, 1), :] = 0.0
        states[rows] /= np.sqrt(norm)[:, None]
    return states


def t_layer(states, N, p_T, rng):
    """Apply T to each qubit of each trajectory independently with probability p_T.

    T is diagonal, so the whole layer is one phase per basis state:
    exp(i pi/4 * number of T-dressed qubits that are in state 1).
    """
    if p_T <= 0.0:
        return states
    M = states.shape[0]
    mask = (rng.random((M, N)) < p_T).astype(np.float64)
    count = mask @ bits(N).T.astype(np.float64)
    return states * np.exp(1j * np.pi / 4 * count)
