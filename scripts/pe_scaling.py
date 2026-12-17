"""Participation-entropy scaling of monitored random Clifford circuits (stabilizer simulation).

Fits S_2 = D_2 N ln 2 + c_2 in sliding three-size windows. Here a measurement
layer follows every brickwork sublayer, the convention in which the Clifford
entanglement transition sits at p_c = 0.160(2).

    uv run python scripts/pe_scaling.py [--quick]      (many hours; N = 384 dominates)
"""

import time

import numpy as np
import stim

from common import QUICK, dump
from mcl import stabilizer


def late_time_S2(N, p_M, n_traj, seed, burn=2, span=6, stride=2):
    """Mean of S_2 = k ln 2 over sublayers t in [burn N, (burn + span) N), sampled every `stride`."""
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_traj):
        sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
        sim.set_num_qubits(N)
        ks = []
        for t in range((burn + span) * N):
            stabilizer.sublayer(sim, N, t % 2, rng)
            stabilizer.measure_layer(sim, N, p_M, rng)
            if t >= burn * N and t % stride == 0:
                ks.append(stabilizer.support_dimension(sim))
        means.append(np.mean(ks))
    v = np.log(2) * np.array(means)
    return v.mean(), v.std(ddof=1) / np.sqrt(v.size)


Ns = [8, 12, 16, 24] if QUICK else [16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
pMs = np.round(np.linspace(0.0, 0.3, 4 if QUICK else 16), 4)
n_traj, seed = (10, 21) if QUICK else (200, 21)

S2, S2_err = {}, {}
for p in pMs:
    start = time.time()
    res = [late_time_S2(N, p, n_traj, seed) for N in Ns]
    S2[p], S2_err[p] = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    print(f"p_M={p:.2f} done ({time.time() - start:.0f}s)", flush=True)

centres = Ns[1:-1]
D2, c2 = {}, {}
for p in pMs:
    fits = [np.polyfit(np.array(Ns[i - 1 : i + 2]) * np.log(2), S2[p][i - 1 : i + 2], 1) for i in range(1, len(Ns) - 1)]
    D2[p], c2[p] = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])

dump(
    {"params": dict(Ns=Ns, centres=centres, pMs=pMs, n_traj=n_traj, seed=seed,
                    t_window="sublayers t in [2N, 8N), sampled every 2",
                    measurement="after every sublayer", fit="S_2 = D_2 N ln 2 + c_2, sliding 3-size window"),
     "S2": S2, "S2_err": S2_err, "D2": D2, "c2": c2},
    "monitored_pe_scaling_clifford.npz",
)
