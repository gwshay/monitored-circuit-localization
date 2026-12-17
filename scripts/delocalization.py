"""Unmonitored delocalization: I_2 and S_2 against depth, and the convergence depth t*.

    uv run python scripts/delocalization.py [--quick]      (about 10 minutes)
"""

import numpy as np

from common import QUICK, dump
from mcl import MODELS, run
from mcl.diagnostics import convergence_depth

# I_2 and the quenched S_2 = E[-ln I_2] against depth.
N, t_max, n_real, seed = (10, 20, 20, 0) if QUICK else (16, 40, 100, 0)
ipr, pe = {}, {}
for model in MODELS:
    I2 = run(model, N, t_max, n_real, seed=seed)["ipr"]
    ipr[model], pe[model] = I2.mean(axis=1), np.mean(-np.log(I2), axis=1)
dump(
    {"params": dict(N=N, t_max=t_max, n_real=n_real, seed=seed, models=list(MODELS), bc="open", init="|0...0>"),
     "ipr": ipr, "pe": pe},
    f"brickwork_deloc_N{N}.pkl",
)

# t*: first depth at which a trajectory's I_2 is within 5% of 2/(D+1).
Ns = [8, 10] if QUICK else [8, 10, 12, 14, 16, 18]
tol, t_max, n_real, seed = 0.05, 40, 60, 1
tstar, tstar_err = {}, {}
for model in ("haar", "dukim"):
    mean, err = [], []
    for N in Ns:
        ts = convergence_depth(run(model, N, t_max, n_real, seed=seed)["ipr"], N, tol)
        ts = ts[np.isfinite(ts)]
        mean.append(ts.mean())
        err.append(ts.std() / np.sqrt(ts.size))
        print(f"{model} N={N}: t* = {mean[-1]:.2f}", flush=True)
    tstar[model], tstar_err[model] = np.array(mean), np.array(err)
dump(
    {"params": dict(Ns=Ns, tol=tol, t_max=t_max, n_real=n_real, seed=seed, bc="open",
                    criterion="per trajectory, |I_2 - I_2^H| / I_2^H < tol"),
     "tstar": tstar, "tstar_err": tstar_err},
    "brickwork_tstar_N8_18.pkl",
)
