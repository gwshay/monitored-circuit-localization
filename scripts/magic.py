"""Random Clifford brickwork with T-gate doping at N = 12.

After every Clifford step, each qubit of each trajectory receives a T gate with
probability p_T. Three runs: Clifford, Clifford + T, and Clifford + T with
measurements at p_M = 0.05.

    uv run python scripts/magic.py [--quick]      (about 5 minutes)
"""

import time

import numpy as np

from common import QUICK, dump
from mcl import run

N, n_traj, seed = 12, 200, 21
t_max = 100 if QUICK else 1000
t_show = [0, 1, 5, 20, 100, t_max] if not QUICK else [0, 1, 5, 20, 50, t_max]
RUNS = {"clifford": dict(p_T=0.0, p_M=0.0), "clifford_t": dict(p_T=0.1, p_M=0.0), "clifford_t_m": dict(p_T=0.1, p_M=0.05)}

ipr_t, pe_t, hist, edges = {}, {}, {}, None
for key, cfg in RUNS.items():
    start = time.time()
    out = run("clifford", N, t_max, n_traj, seed=seed, hist_at=t_show, **cfg)
    ipr_t[key] = out["ipr"].mean(axis=1)
    pe_t[key] = np.mean(-np.log(out["ipr"]), axis=1)
    hist[key], edges = out["hist"], out["edges"]
    print(f"{key}: r_2 = {2**N * ipr_t[key][-1]:.3f} ({time.time() - start:.0f}s)", flush=True)

dump(
    {
        "params": dict(N=N, t_max=t_max, n_traj=n_traj, seed=seed, runs=RUNS, t_show=t_show, bins=50, x_max=5.0,
                       bc="open", init="|0...0>", order="Clifford step, then T layer, then measurement layer",
                       t_placement="independent for every qubit, step and trajectory"),
        "ipr_t": ipr_t, "pe_t": pe_t, "hist": hist, "edges": edges,
    },
    "clifford_T_N12.pkl",
)
