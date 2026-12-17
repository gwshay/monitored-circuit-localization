"""Monitored circuits: I_2 against depth, steady-state I_2 against p_M, and output distributions.

Each time step applies the gates, then measures each qubit with probability p_M.

    uv run python scripts/monitored.py [--quick]      (several hours; N = 18 dominates)
"""

import numpy as np

from common import QUICK, dump
from mcl import MODELS, run
from mcl.diagnostics import haar_input_ipr

# I_2 against depth at several measurement rates, N = 12.
N, t_max, n_traj, seed = (8, 10, 20, 23) if QUICK else (12, 25, 400, 23)
pMs = np.array([0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 1.0])
ipr = {m: np.array([run(m, N, t_max, n_traj, p_M=p, seed=seed)["ipr"].mean(axis=1) for p in pMs]) for m in MODELS}
dump({"params": dict(N=N, pMs=pMs, t_max=t_max, n_traj=n_traj, seed=seed), "ipr": ipr}, "monitored_ipr_vs_t_N12.npz")


def steady_state(model, N, p_M, t_max, t_avg, n_traj, seed):
    """Trajectory-averaged I_2, averaged again over depths t_avg[0]..t_avg[1]."""
    I2 = run(model, N, t_max, n_traj, p_M=p_M, seed=seed)["ipr"].mean(axis=1)[t_avg[0] : t_avg[1] + 1]
    return I2.mean(), I2.std() / np.sqrt(I2.size)


# Steady-state I_2 against p_M for Haar brickwork, N = 8 to 18.
Ns = [6, 8] if QUICK else [8, 10, 12, 14, 16, 18]
pMs = np.round(np.linspace(0.0, 0.3, 13), 4)
t_max, t_avg, seed = (20, (10, 20), 10) if QUICK else (60, (40, 60), 10)
traj_for = lambda N: 20 if QUICK else (500 if N <= 12 else 200 if N <= 16 else 100)
ipr, ipr_err = {}, {}
for N in Ns:
    res = [steady_state("haar", N, p, t_max, t_avg, traj_for(N), seed) for p in pMs]
    ipr[N], ipr_err[N] = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    print(f"N={N} done", flush=True)
dump(
    {"params": dict(Ns=Ns, pMs=pMs, t_max=t_max, t_avg=t_avg, seed=seed, n_traj={N: traj_for(N) for N in Ns}),
     "ipr": ipr, "ipr_err": ipr_err},
    "haar_monitored_ipr_vs_pM.npz",
)

# Full range of p_M at N = 12: monitored circuit against one measurement round on a Haar state.
N, t_max, t_avg, n_traj, seed = (8, 20, (10, 20), 20, 13) if QUICK else (12, 60, (40, 60), 1000, 13)
pMs = np.round(np.linspace(0.0, 1.0, 21), 4)
res = [steady_state("haar", N, p, t_max, t_avg, n_traj, seed) for p in pMs]
dump(
    {"params": dict(N=N, pMs=pMs, t_max=t_max, t_avg=t_avg, n_traj=n_traj, seed=seed),
     "ipr_circuit": np.array([r[0] for r in res]), "ipr_circuit_err": np.array([r[1] for r in res]),
     "ipr_state": np.array([haar_input_ipr(N, p) for p in pMs])},
    "haar_state_vs_circuit_ipr_vs_pM_N12.npz",
)

# Output distributions at p_M = 0.05, N = 12, out to t = 1000.
N, p_M, n_traj, seed = (8, 0.05, 20, 11) if QUICK else (12, 0.05, 200, 11)
t_show = [0, 1, 5, 20, 100, 1000] if not QUICK else [0, 1, 5, 20, 50, 100]
hist, edges = {}, None
for model in MODELS:
    out = run(model, N, t_show[-1], n_traj, p_M=p_M, seed=seed, hist_at=t_show)
    hist[model], edges = out["hist"], out["edges"]
dump(
    {"params": dict(N=N, pM=p_M, n_traj=n_traj, seed=seed, t_show=t_show, bins=50, x_max=5.0,
                    distribution="total (measured bits kept as coordinates)"),
     "hist": hist, "edges": edges},
    "monitored_output_dist_pM005_N12.npz",
)
