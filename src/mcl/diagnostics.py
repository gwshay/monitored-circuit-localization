"""Delocalization diagnostics and their Haar benchmarks.

For a state |psi> on N qubits with D = 2**N and p(z) = |<z|psi>|^2:

    I_q = sum_z p(z)^q                  generalized inverse participation ratio
    S_2 = -ln I_2                        participation entropy
    r_2 = D E[I_2]                       rescaled mean IPR; Haar value -> 2
    x   = D p(z)                         rescaled output probability; Haar
                                         density -> Porter-Thomas, exp(-x)
"""

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom


def ipr(states: np.ndarray, q: int = 2, chunk: int = 64) -> np.ndarray:
    """I_q for each trajectory, computed in chunks to bound memory."""
    out = np.empty(states.shape[0])
    for s in range(0, states.shape[0], chunk):
        p = np.abs(states[s : s + chunk]) ** 2
        out[s : s + chunk] = np.sum(p**q, axis=1)
    return out


def haar_ipr(N: int) -> float:
    """E_Haar[I_2] = 2 / (D + 1)."""
    return 2.0 / (2**N + 1)


def haar_moment(N: int, q: float) -> float:
    """E_Haar[I_q] = Gamma(q+1) Gamma(D+1) / Gamma(D+q), from the Dirichlet distribution."""
    D = 2**N
    return float(np.exp(gammaln(q + 1) + gammaln(D + 1) - gammaln(D + q)))


def haar_input_ipr(N: int, p_M: float) -> float:
    """E[I_2] of a Haar-random state after one measurement round at rate p_M.

    If m qubits are measured, the rest is Haar-random in dimension 2**(N-m),
    and m ~ Binomial(N, p_M):
        E[I_2] = sum_m C(N, m) p_M^m (1 - p_M)^(N-m) * 2 / (2**(N-m) + 1).
    """
    m = np.arange(N + 1)
    return float(np.sum(binom.pmf(m, N, p_M) * 2.0 / (2.0 ** (N - m) + 1.0)))


def dukim_r2_limit(t: int) -> float:
    """Thermodynamic-limit D * I_2 after t DUKIM steps from |0...0>.

    With tau = t - 1: 2 / (1 + 2**-tau) (Claeys and De Tomasi). Equals 1 at t = 1,
    where the state is uniform, and approaches the Haar value 2.
    """
    tau = t - 1
    return 2.0 / (1.0 + 2.0**-tau)


def porter_thomas(x):
    """Porter-Thomas density of the rescaled probability x = D p(z)."""
    return np.exp(-x)


def output_histogram(states, N, bins=50, x_max=5.0):
    """Density histogram of x = D p(z), pooled over trajectories."""
    x = (2**N) * np.abs(states) ** 2
    return np.histogram(x.ravel(), bins=bins, range=(0.0, x_max), density=True)


# Binning for the TV estimator, kept separate from the plotted histograms.
TV_BINS, TV_XMAX = 60, 6.0


def tv_to_porter_thomas(states, N, bins=TV_BINS, x_max=TV_XMAX):
    """Total-variation distance between the pooled histogram of x = D p(z) and exp(-x)."""
    density, edges = output_histogram(states, N, bins, x_max)
    mid = 0.5 * (edges[:-1] + edges[1:])
    return 0.5 * np.sum(np.abs(density - porter_thomas(mid)) * np.diff(edges))


def tv_floor(N, n_traj, rng):
    """The TV estimator applied to exact Haar-random states: its finite-sample
    bias at this sample size, below which no circuit can be resolved."""
    z = rng.standard_normal((n_traj, 2**N)) + 1j * rng.standard_normal((n_traj, 2**N))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return tv_to_porter_thomas(z, N)


def convergence_depth(I2, N, tol=0.05):
    """Per-trajectory convergence depth t*.

    I2 has shape (t_max + 1, n_traj). For each trajectory, t* is the first
    depth at which |I_2 - 2/(D+1)| / (2/(D+1)) < tol, or nan if never.
    """
    target = haar_ipr(N)
    below = np.abs(I2 - target) / target < tol
    return np.where(below.any(axis=0), below.argmax(axis=0), np.nan).astype(float)
