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


def tv_to_porter_thomas(density, edges):
    """Total-variation distance between a binned density and exp(-x) on its range."""
    mid = 0.5 * (edges[:-1] + edges[1:])
    return 0.5 * np.sum(np.abs(density - porter_thomas(mid)) * np.diff(edges))


def first_within(series, target, tol=0.05):
    """First index t with |series[t] - target| <= tol * target, else nan."""
    hit = np.nonzero(np.abs(np.asarray(series) - target) <= tol * target)[0]
    return float(hit[0]) if hit.size else np.nan
