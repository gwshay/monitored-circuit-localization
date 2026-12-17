"""Output distributions of unmonitored circuits.

    uv run python scripts/output_distributions.py [--quick]
"""

from common import QUICK, dump
from mcl import MODELS, run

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
dump(dist, f"output_dist_N{N}.npz")
