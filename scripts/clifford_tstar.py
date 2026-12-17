"""Convergence depth of random Clifford brickwork for N = 16 to 192 (stabilizer simulation).

A stabilizer state has I_2 = 2^-k exactly, where 2^k is the size of its
support. This script stores the relative gap |E[I_2] - I_2^H| / I_2^H at every
full brickwork step, its standard error, and bootstrap resamples. The
convergence depth t* is extracted from these curves in the notebook.

The thesis run recorded every sublayer; data/clifford_gap_curves.npz keeps
every second one, which is one full step.

    uv run python scripts/clifford_tstar.py [--quick]      (about 30 minutes)
"""

import time

import numpy as np
import stim

from common import QUICK, dump
from mcl import haar_ipr, stabilizer

Ns = [16, 24, 32] if QUICK else [16, 24, 32, 48, 64, 96, 128, 192]
n_real, n_boot, seed = (200, 50, 2) if QUICK else (2000, 400, 2)
t_max_of = lambda N: int(3 * np.log2(N)) + 6  # full steps; t* grows like ln N

gap, gap_sem, gap_boot = {}, {}, {}
for N in Ns:
    start = time.time()
    rng = np.random.default_rng(seed)
    target, t_max = haar_ipr(N), t_max_of(N)
    I2 = np.empty((t_max, n_real))  # row t-1 is depth t
    for m in range(n_real):
        sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
        sim.set_num_qubits(N)
        for t in range(1, t_max + 1):
            stabilizer.step(sim, N, rng)
            I2[t - 1, m] = 2.0 ** -stabilizer.support_dimension(sim)
    gap[N] = np.abs(I2.mean(axis=1) - target) / target
    gap_sem[N] = I2.std(axis=1, ddof=1) / np.sqrt(n_real) / target
    gap_boot[N] = np.array(
        [np.abs(I2[:, rng.integers(0, n_real, n_real)].mean(axis=1) - target) / target for _ in range(n_boot)]
    )
    print(f"N={N}: t_max={t_max}, final gap {gap[N][-1]:.4f} +- {gap_sem[N][-1]:.4f} ({time.time() - start:.0f}s)", flush=True)

dump(
    {
        "params": dict(Ns=Ns, n_real=n_real, n_boot=n_boot, seed=seed, bc="open",
                       t_max={N: t_max_of(N) for N in Ns},
                       depth="full brickwork steps (even + odd sublayer)",
                       quantity="relative gap |E[I_2] - I_2^H| / I_2^H, rows = depth 1..t_max"),
        "gap": gap, "gap_sem": gap_sem, "gap_boot": gap_boot,
    },
    "clifford_gap_curves.npz",
)
