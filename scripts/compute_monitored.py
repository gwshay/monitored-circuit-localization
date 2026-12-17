"""Data for notebooks/02_measurement_localization.ipynb: monitored dynamics.

    uv run python scripts/compute_monitored.py [--quick]
"""

import time

import numpy as np

from common import QUICK, save
from mcl import MODELS, run, run_stabilizer

SEED = 2026
data = {}
start = time.time()

# 1. I_2(t) at N = 12 for several measurement rates.
N, t_max, n_traj = (10, 30, 100) if QUICK else (12, 40, 200)
rates = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
data["curves"] = {"N": N, "p_M": np.array(rates)}
for model in MODELS:
    data["curves"][model] = np.array(
        [run(model, N, t_max, n_traj, p_M=p, seed=SEED)["ipr"].mean(axis=1) for p in rates]
    )
print(f"curves done ({time.time() - start:.0f}s)")

# 2. Late-time rescaled IPR r_2 = D E[I_2] against p_M and N (state vector).
grid = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
Ns, t_max, window, n_traj = ((6, 8, 10), 30, 10, 100) if QUICK else ((6, 8, 10, 12), 40, 10, 200)
data["r2"] = {"p_M": grid, "N": np.array(Ns), "window": window}
for model in MODELS:
    r2 = np.empty((len(Ns), len(grid)))
    for a, N in enumerate(Ns):
        for b, p in enumerate(grid):
            I2 = run(model, N, t_max, n_traj, p_M=p, seed=SEED)["ipr"][-window:]
            r2[a, b] = 2**N * I2.mean()
    data["r2"][model] = r2
    print(f"r2 {model} done ({time.time() - start:.0f}s)")

# 3. Participation-entropy density S_2 / (N ln 2) = k / N for the Clifford
#    models at large N (stabilizer simulation, exact per trajectory).
Ns, t_max, window, n_traj = ((16, 32, 64), 40, 10, 20) if QUICK else ((16, 32, 64, 128), 60, 20, 50)
data["density"] = {"p_M": grid, "N": np.array(Ns), "window": window}
for model in ("clifford", "crystalline"):
    density = np.empty((len(Ns), len(grid)))
    for a, N in enumerate(Ns):
        for b, p in enumerate(grid):
            k = run_stabilizer(model, N, t_max, n_traj, p_M=p, seed=SEED, record_from=t_max - window + 1)
            density[a, b] = k.mean() / N
    data["density"][model] = density
    print(f"density {model} done ({time.time() - start:.0f}s)")

save("monitored.npz", data)
