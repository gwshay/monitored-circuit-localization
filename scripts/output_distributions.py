"""Full output distributions and their TV distance to Porter-Thomas.

    uv run python scripts/output_distributions.py [--quick]      (about 1 hour; N = 24 dominates)
"""

import numpy as np

from common import QUICK, dump
from mcl import MODELS, run
from mcl.diagnostics import tv_floor

# Histograms of x = D p(z) at N = 12.
N, n_real = (8, 50) if QUICK else (12, 400)
T_SHOW = {"haar": [0, 1, 2, 3, 5, 20], "clifford": [0, 1, 2, 3, 5, 25], "dukim": [0, 1, 2, 3, 4, 10]}
SEEDS = {"haar": 3, "clifford": 5, "dukim": 6}
dist = {}
for model in MODELS:
    t_show = T_SHOW[model]
    out = run(model, N, t_show[-1], n_real, seed=SEEDS[model], hist_at=t_show)
    dist[model] = {"params": dict(N=N, n_real=n_real, seed=SEEDS[model], t_show=t_show, bins=50, x_max=5.0),
                   "hist": out["hist"], "edges": out["edges"]}
dump(dist, f"output_dist_N{N}.pkl")


# TV distance to Porter-Thomas against depth. The pooled sample count
# n_real * 2^N is held near 2^24 so the estimator floor is the same across N.
def n_real_for(N):
    return 2**14 if N == 10 else int(min(400, max(1, 2**24 // 2**N)))


Ns = [8, 10] if QUICK else [8, 10, 12, 14, 16, 18, 20, 22, 24]
t_max, SEEDS = 20, {"haar": 4, "dukim": 7, "clifford": 9}
tv = {model: {} for model in MODELS}
for N in Ns:
    for model in MODELS:
        M = n_real_for(N) if not QUICK else 20
        tv[model][N] = run(model, N, t_max, M, seed=SEEDS[model], tv=True)["tv"]
    print(f"N={N} done", flush=True)
floor = {N: float(tv_floor(N, n_real_for(N) if not QUICK else 20, np.random.default_rng(99))) for N in Ns}
dump(
    {"params": dict(Ns=Ns, n_reals={N: n_real_for(N) for N in Ns}, t_max=t_max, bins=60, x_max=6.0, seeds=SEEDS,
                    floor="TV estimator applied to exact Haar states at the same n_real"),
     "tv": tv, "floor": floor},
    "tv_vs_depth.pkl",
)
