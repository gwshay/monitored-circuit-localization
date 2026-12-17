"""The simulations must reproduce known results before they are used for new ones."""

import numpy as np
import pytest
import stim
from scipy.stats import unitary_group

from mcl import stabilizer
from mcl.diagnostics import dukim_r2_limit, haar_input_ipr, haar_ipr, haar_moment, ipr
from mcl.gates import clifford_2q, clifford_2q_group, haar_2q
from mcl.measurement import measure_layer, t_layer
from mcl.models import STEP
from mcl.simulate import run, run_stabilizer
from mcl.statevector import apply_bond, zero_states


def test_gates_are_unitary():
    rng = np.random.default_rng(0)
    for U in [*haar_2q(5, rng), *clifford_2q(5, rng)]:
        assert np.allclose(U.conj().T @ U, np.eye(4))


def test_two_qubit_clifford_group_has_11520_elements():
    assert len(clifford_2q_group()) == 11520


def test_haar_moment_matches_closed_form():
    for N in (1, 4, 10):
        assert haar_moment(N, 2) == pytest.approx(haar_ipr(N))


def test_haar_brickwork_reaches_haar_ipr():
    """Late-time E[I_2] of Haar brickwork matches 2/(D+1) within sampling error."""
    N = 6
    I2 = run("haar", N, t_max=20, n_traj=2000, seed=1)["ipr"][-1]
    assert abs(I2.mean() - haar_ipr(N)) < 4 * I2.std() / np.sqrt(len(I2))


def test_random_clifford_is_a_2_design_for_the_ipr():
    """Random Clifford brickwork also reaches 2/(D+1), with I_2 a power of 1/2."""
    N = 6
    I2 = run("clifford", N, t_max=20, n_traj=2000, seed=2)["ipr"][-1]
    k = -np.log2(I2)
    assert np.allclose(k, np.round(k))
    assert abs(I2.mean() - haar_ipr(N)) < 4 * I2.std() / np.sqrt(len(I2))


def test_dukim_approaches_thermodynamic_limit():
    """D E[I_2](t) for the random-field DUKIM matches 2/(1+2^-(t-1)) (Claeys and De Tomasi)."""
    N = 12
    I2 = run("dukim", N, t_max=4, n_traj=200, seed=8)["ipr"].mean(axis=1)
    assert 2**N * I2[1] == pytest.approx(1.0)  # uniform after one step
    for t in (2, 3, 4):
        assert 2**N * I2[t] == pytest.approx(dukim_r2_limit(t), rel=0.03)


def test_full_measurement_localizes_completely():
    for model in ("haar", "clifford", "dukim"):
        I2 = run(model, 6, t_max=5, n_traj=20, p_M=1.0, seed=3)["ipr"]
        assert np.allclose(I2[1:], 1.0)


def test_measured_haar_state_matches_binomial_formula():
    """One measurement round on Haar states gives the exact binomial average."""
    rng = np.random.default_rng(4)
    N, M, p_M = 6, 4000, 0.3
    states = np.array([unitary_group.rvs(2**N, random_state=rng)[:, 0] for _ in range(M)])
    I2 = ipr(measure_layer(states, N, p_M, rng))
    assert abs(I2.mean() - haar_input_ipr(N, p_M)) < 4 * I2.std() / np.sqrt(M)
    assert 2**N * I2.mean() >= (1 + p_M) ** N  # the lower bound on D E[I_2]


def test_t_layer_is_diagonal_and_phase_only():
    rng = np.random.default_rng(5)
    states = STEP["haar"](zero_states(10, 5), 5, rng)
    dressed = t_layer(states.copy(), 5, 0.5, rng)
    assert np.allclose(np.abs(dressed), np.abs(states))
    assert not np.allclose(dressed, states)


def test_stabilizer_and_statevector_agree():
    """The same Clifford gates in stim and in the state vector give I_2 = 2^-k exactly."""
    rng = np.random.default_rng(7)
    N = 7
    sim = stim.TableauSimulator()
    sim.set_num_qubits(N)
    states = zero_states(1, N)
    for _ in range(8):
        for parity in (0, 1):
            for i in range(parity, N - 1, 2):
                g = rng.integers(11520)
                states = apply_bond(states, N, i, clifford_2q_group()[g])
                sim.do_tableau(stabilizer._clifford_tableaux()[g], [i, i + 1])
        assert ipr(states)[0] == pytest.approx(2.0 ** -stabilizer.support_dimension(sim))


def test_stabilizer_driver_reaches_haar_ipr():
    N = 6
    k = run_stabilizer(N, t_max=20, n_traj=2000, seed=9)[-1]
    I2 = 2.0**-k
    assert abs(I2.mean() - haar_ipr(N)) < 4 * I2.std() / np.sqrt(len(I2))


def test_npz_round_trip(tmp_path):
    from mcl.io import load, save

    data = {"params": {"N": 12, "pMs": np.array([0.0, 0.05]), "note": "text", "t_avg": (40, 60)},
            "ipr": {16: np.arange(3.0), 0.05: np.ones(2)}, "hist": {"haar": {0: np.zeros(4)}}}
    save(tmp_path / "x.npz", data)
    back = load(tmp_path / "x.npz")
    assert back["params"]["N"] == 12 and back["params"]["note"] == "text"
    assert np.array_equal(back["ipr"][16], np.arange(3.0)) and np.array_equal(back["ipr"][0.05], np.ones(2))
    assert np.array_equal(back["hist"]["haar"][0], np.zeros(4))
