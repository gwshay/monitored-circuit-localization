"""Data for notebooks/01_delocalization.ipynb: unmonitored dynamics.

    uv run python scripts/compute_unmonitored.py [--quick]
"""

import time

import numpy as np

from common import QUICK, save
from mcl import MODELS, haar_ipr, run, run_stabilizer
from mcl.diagnostics import first_within, tv_to_porter_thomas
from mcl.models import DETERMINISTIC

SEED = 2026
data = {}
start = time.time()

# 1. I_2(t) and the quenched participation entropy at N = 14.
N, t_max, n_traj = (12, 30, 50) if QUICK else (14, 30, 200)
data["curves"] = {"N": N}
for model in MODELS:
    I2 = run(model, N, t_max, 1 if model in DETERMINISTIC else n_traj, seed=SEED)["ipr"]
    data["curves"][model] = {"ipr": I2.mean(axis=1), "S2": np.mean(-np.log(I2), axis=1)}
print(f"curves done ({time.time() - start:.0f}s)")

# 2. Convergence depth t*: first step with E[I_2] within 5% of 2/(D+1).
data["tstar"] = {}
haar_Ns, n_haar = (range(6, 13, 2), 50) if QUICK else (range(6, 17, 2), 100)
for model, Ns, n in [("haar", haar_Ns, n_haar), ("dukim", range(6, 17 if QUICK else 19, 2), 1)]:
    tstar = []
    for N in Ns:
        I2 = run(model, N, 40, n, seed=SEED)["ipr"].mean(axis=1)
        tstar.append(first_within(I2, haar_ipr(N)))
    data["tstar"][model] = {"N": np.array(list(Ns)), "tstar": np.array(tstar)}
print(f"t* done ({time.time() - start:.0f}s)")

# 3. Support dimension k(t) of the Clifford models at large N (stabilizer simulation).
data["support"] = {}
for N in (32, 64) if QUICK else (32, 64, 128):
    t_max = 2 * N + 8
    data["support"][f"crystalline_{N}"] = run_stabilizer("crystalline", N, t_max, 1)[:, 0]
    data["support"][f"clifford_{N}"] = run_stabilizer("clifford", N, t_max, 10 if QUICK else 50, seed=SEED).mean(axis=1)
print(f"support done ({time.time() - start:.0f}s)")

# 4. Output distributions of x = D p(z) at N = 12, and TV distance to Porter-Thomas.
N, t_max, n_traj = (10, 40, 50) if QUICK else (12, 40, 200)
t_show = (1, 2, 4, 8, 16, 40)
data["dist"] = {"N": N, "t_show": np.array(t_show)}
for model in MODELS:
    n = 1 if model in DETERMINISTIC else n_traj
    out = run(model, N, t_max, n, seed=SEED, hist_at=range(t_max + 1))
    data["dist"][model] = {
        "hist": np.array([out["hist"][t] for t in t_show]),
        "tv": np.array([tv_to_porter_thomas(out["hist"][t], out["edges"]) for t in range(t_max + 1)]),
    }
    data["dist"]["edges"] = out["edges"]
print(f"distributions done ({time.time() - start:.0f}s)")

save("unmonitored.npz", data)
