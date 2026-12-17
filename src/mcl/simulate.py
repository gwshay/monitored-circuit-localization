"""Drivers that run trajectories and record diagnostics after every time step.

Each time step applies, in order: one unitary step of the model, a T layer at
rate p_T, and a measurement layer at rate p_M. All runs start from |0...0>.
"""

import numpy as np
import stim

from . import stabilizer
from .diagnostics import ipr, output_histogram, tv_to_porter_thomas
from .measurement import measure_layer, t_layer
from .models import STEP
from .statevector import zero_states


def run(model, N, t_max, n_traj, p_M=0.0, p_T=0.0, seed=0, hist_at=(), bins=50, x_max=5.0, tv=False):
    """State-vector simulation.

    Returns a dict with
        ipr     (t_max + 1, n_traj) array of I_2, row t = after t steps
        hist    {t: density} output histograms of x = D p(z) at the steps in hist_at
        edges   histogram bin edges
        tv      (t_max + 1,) TV distance to Porter-Thomas, if tv=True
    """
    rng = np.random.default_rng(seed)
    states = zero_states(n_traj, N)
    I2 = np.empty((t_max + 1, n_traj))
    I2[0] = ipr(states)
    hist, edges = {}, None
    tvs = [tv_to_porter_thomas(states, N)] if tv else None
    if 0 in hist_at:
        hist[0], edges = output_histogram(states, N, bins, x_max)
    for t in range(1, t_max + 1):
        states = STEP[model](states, N, rng)
        states = t_layer(states, N, p_T, rng)
        states = measure_layer(states, N, p_M, rng)
        I2[t] = ipr(states)
        if tv:
            tvs.append(tv_to_porter_thomas(states, N))
        if t in hist_at:
            hist[t], edges = output_histogram(states, N, bins, x_max)
    return {"ipr": I2, "hist": hist, "edges": edges, "tv": None if tvs is None else np.array(tvs)}


def run_stabilizer(N, t_max, n_traj, p_M=0.0, seed=0, record_from=0):
    """Stabilizer simulation of monitored random Clifford brickwork.

    Returns the support dimension k as a (t_max + 1 - record_from, n_traj)
    integer array; row i is after record_from + i steps. Computing k costs
    more than a time step at large N, so record only the window you need.
    """
    rng = np.random.default_rng(seed)
    k = np.zeros((t_max + 1 - record_from, n_traj), dtype=int)
    for m in range(n_traj):
        sim = stim.TableauSimulator(seed=int(rng.integers(2**31)))
        sim.set_num_qubits(N)
        for t in range(t_max + 1):
            if t > 0:
                stabilizer.step(sim, N, rng)
                stabilizer.measure_layer(sim, N, p_M, rng)
            if t >= record_from:
                k[t - record_from, m] = stabilizer.support_dimension(sim)
    return k
