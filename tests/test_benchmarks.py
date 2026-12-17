"""The simulations must reproduce known results before they are used for new ones."""

import numpy as np
import pytest
import stim

from mcl import stabilizer
from mcl.diagnostics import dukim_r2_limit, haar_ipr, haar_moment, ipr
from mcl.gates import ISWAP, SQRT_X, clifford_2q, clifford_2q_group, haar_2q
from mcl.measurement import measure_layer, t_layer
from mcl.models import STEP
from mcl.simulate import run, run_stabilizer
from mcl.statevector import apply_bond, zero_states


def test_gates_are_unitary():
    rng = np.random.default_rng(0)
    for U in [*haar_2q(5, rng), *clifford_2q(5, rng), ISWAP]:
        assert np.allclose(U.conj().T @ U, np.eye(4))
    assert np.allclose(SQRT_X @ SQRT_X, -1j * np.array([[0, 1], [1, 0]]))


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
    """D I_2(t) for the homogeneous DUKIM is close to 2/(1+2^-(t-1)) at moderate N."""
    N = 16
    I2 = run("dukim", N, t_max=4, n_traj=1)["ipr"][:, 0]
    assert 2**N * I2[1] == pytest.approx(1.0)  # uniform after one step
    for t in (2, 3, 4):
        assert 2**N * I2[t] == pytest.approx(dukim_r2_limit(t), rel=0.02)


def test_full_measurement_localizes_completely():
    for model in ("haar", "crystalline", "dukim"):
        I2 = run(model, 6, t_max=5, n_traj=20, p_M=1.0, seed=3)["ipr"]
        assert np.allclose(I2[1:], 1.0)


def test_measurement_preserves_norm_and_follows_born_rule():
    rng = np.random.default_rng(4)
    N, M = 3, 20000
    states = zero_states(M, N)
    states = apply_bond(states, N, 0, np.kron(SQRT_X, SQRT_X))  # qubits 0, 1 in |+i>-like states
    states = measure_layer(states, N, 1.0, rng)
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0)
    p0 = np.mean(np.abs(states.reshape(M, 2, 4)[:, 0, :]).sum(axis=1) > 0.5)
    assert p0 == pytest.approx(0.5, abs=0.02)


def test_t_layer_is_diagonal_and_phase_only():
    rng = np.random.default_rng(5)
    states = STEP["haar"](zero_states(10, 5), 5, rng)
    dressed = t_layer(states.copy(), 5, 0.5, rng)
    assert np.allclose(np.abs(dressed), np.abs(states))
    assert not np.allclose(dressed, states)


@pytest.mark.parametrize("model", stabilizer.STABILIZER_MODELS)
def test_stabilizer_and_statevector_agree(model):
    """Same gate sequence in stim and in the state vector gives the same support size."""
    N, t_max = 7, 8
    sv = run(model, N, t_max, n_traj=1, seed=6)["ipr"][:, 0]
    k = run_stabilizer(model, N, t_max, n_traj=1, seed=6)[:, 0]
    if model == "clifford":
        # The two drivers draw gates from different streams, so compare the
        # deterministic first step only, and check consistency with I_2 = 2^-k.
        rng = np.random.default_rng(7)
        sim = stim.TableauSimulator()
        sim.set_num_qubits(N)
        states = zero_states(1, N)
        for _ in range(t_max):
            for parity in (0, 1):
                for i in range(parity, N - 1, 2):
                    g = rng.integers(11520)
                    states = apply_bond(states, N, i, clifford_2q_group()[g])
                    sim.do_tableau(stabilizer._clifford_tableaux()[g], [i, i + 1])
            assert ipr(states)[0] == pytest.approx(2.0 ** -stabilizer.support_dimension(sim))
    else:
        assert np.allclose(sv, 2.0**-k)
