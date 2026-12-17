"""Data for notebooks/03_magic_and_crystalline.ipynb: T-gate doping.

    uv run python scripts/compute_magic.py [--quick]
"""

import time

import numpy as np

from common import QUICK, save
from mcl import run
from mcl.diagnostics import tv_to_porter_thomas

SEED = 2026
data = {}
start = time.time()

# 1. Late-time r_2 over the (p_M, p_T) plane at N = 10.
N, t_max, window, n_traj = (8, 20, 5, 50) if QUICK else (10, 30, 10, 100)
grid = np.round(np.linspace(0, 1, 6 if QUICK else 11), 2)
data["plane"] = {"N": N, "p_M": grid, "p_T": grid}
for model in ("clifford", "crystalline"):
    r2 = np.empty((len(grid), len(grid)))  # rows p_T, columns p_M
    for a, p_T in enumerate(grid):
        for b, p_M in enumerate(grid):
            I2 = run(model, N, t_max, n_traj, p_M=p_M, p_T=p_T, seed=SEED)["ipr"][-window:]
            r2[a, b] = 2**N * I2.mean()
    data["plane"][model] = r2
    print(f"plane {model} done ({time.time() - start:.0f}s)")

# 2. Unmonitored crystalline circuit with sparse T doping: approach to Porter-Thomas.
N, t_max, n_traj = (10, 40, 50) if QUICK else (12, 60, 100)
doping = (0.0, 0.01, 0.03, 0.1, 0.3)
t_show = (1, 4, 16, t_max)
data["doping"] = {"N": N, "p_T": np.array(doping), "t_show": np.array(t_show)}
for p_T in doping:
    out = run("crystalline", N, t_max, 1 if p_T == 0 else n_traj, p_T=p_T, seed=SEED, hist_at=range(t_max + 1))
    data["doping"][str(p_T)] = {
        "ipr": out["ipr"].mean(axis=1),
        "tv": np.array([tv_to_porter_thomas(out["hist"][t], out["edges"]) for t in range(t_max + 1)]),
        "hist": np.array([out["hist"][t] for t in t_show]),
    }
    data["doping"]["edges"] = out["edges"]
print(f"doping done ({time.time() - start:.0f}s)")

save("magic.npz", data)
