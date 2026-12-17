# Monitored circuit localization

How do local quantum circuits spread a state over Hilbert space, and how do mid-circuit measurements pull it back?

Starting from $|0\dots0\rangle$, each circuit delocalizes the state over the computational basis, while projective measurements at rate $p_M$ localize it again. This repository compares four brickwork circuit models, from fully random to fully deterministic, using the inverse participation ratio $I_2 = \sum_z p(z)^2$, the participation entropy $S_2 = -\ln I_2$, and the full distribution of output probabilities, all measured against their Haar-random values.

> **Status: draft.** The figures come from small, fast runs (`--quick`). Full-size runs and finite-size analysis are in progress.

## Models

| Model | Gates | Randomness |
|---|---|---|
| Haar | two-qubit Haar-random unitaries | new gate for every bond and step |
| Clifford | uniformly random two-qubit Cliffords | new gate for every bond and step |
| Crystalline | iSWAP on every bond, then $e^{-i\pi X/4}$ on every qubit | none; same circuit every step |
| DUKIM | kicked Ising at the self-dual point $J = b = \pi/4$, field $h = 1.1$ | none; same circuit every step |

Optional layers after each step: Z-basis measurements on each qubit with probability $p_M$, and T gates with probability $p_T$, drawn independently in each trajectory.

## Results so far

**Delocalization without measurements.** The Haar, Clifford and DUKIM circuits reach the Haar value $D\,\mathbb{E}[I_2] = 2$, with the DUKIM fastest. The crystalline circuit returns periodically to a single basis state.

![Delocalization](figures/delocalization.png)

**Measurement-induced localization.** At every fixed $p_M > 0$, the rescaled IPR $r_2 = D\,\mathbb{E}[I_2]$ grows with system size, so monitored circuits cannot anticoncentrate in the thermodynamic limit. For the crystalline circuit, weak measurement first *increases* delocalization by breaking its recurrences.

![Localization against measurement rate](figures/localization_vs_rate.png)

**Large systems with stabilizer simulation.** For the Clifford models, $S_2 = k \ln 2$ exactly, where $2^k$ is the size of the state's support, so [stim](https://github.com/quantumlib/Stim) gives the participation-entropy density up to $N = 64$ here.

![Entropy density](figures/entropy_density.png)

## Notebooks

1. [Delocalization without measurements](notebooks/01_delocalization.ipynb): approach to Haar values, convergence depth against $N$, crystalline recurrences, full output distributions
2. [Measurement-induced localization](notebooks/02_measurement_localization.ipynb): steady states, $r_2$ against $p_M$ and $N$, entropy density at large $N$
3. [Magic and the crystalline circuit](notebooks/03_magic_and_crystalline.ipynb): the $(p_M, p_T)$ plane, and T-doped crystalline dynamics

## Checks against known results

[`tests/test_benchmarks.py`](tests/test_benchmarks.py) checks the simulations against exact results before they are used for anything new:

- Haar and random Clifford brickwork circuits reach $\mathbb{E}[I_2] = 2/(D+1)$.
- The DUKIM matches the thermodynamic-limit result $2^N I_2(t) = 2/(1 + 2^{-(t-1)})$ (Claeys and De Tomasi) to 2% at $N = 16$.
- The stabilizer and state-vector simulations agree step by step for the same gates.
- Measuring every qubit gives $I_2 = 1$, and measurements follow the Born rule.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest                                          # about 10 seconds
uv run python scripts/compute_unmonitored.py --quick   # data/ for notebook 1
uv run python scripts/compute_monitored.py --quick     # data/ for notebook 2
uv run python scripts/compute_magic.py --quick         # data/ for notebook 3
```

Drop `--quick` for the full-size runs. The simulation code is in [`src/mcl`](src/mcl).

## Background

This project grew out of my MSc thesis, *Making and Breaking Randomness in Quantum Many-Body Systems* (Freie Universität Berlin, 2026). Key references:

- X. Turkeshi and P. Sierant, Hilbert space delocalization under random unitary circuits, Entropy (2024), [arXiv:2404.10725](https://arxiv.org/abs/2404.10725)
- P. Sierant and X. Turkeshi, Universal behavior beyond multifractality of wave functions at measurement-induced phase transitions, [PRL 128, 130605 (2022)](https://doi.org/10.1103/PhysRevLett.128.130605)
- G. M. Sommers, D. A. Huse and M. J. Gullans, Crystalline quantum circuits, [arXiv:2210.10808](https://arxiv.org/abs/2210.10808)
- A. M. Dalzell, N. Hunter-Jones and F. G. S. L. Brandão, Random quantum circuits anti-concentrate in log depth, PRX Quantum (2022), [arXiv:2011.12277](https://arxiv.org/abs/2011.12277)
- P. W. Claeys and G. De Tomasi, Fock-space delocalization and the emergence of the Porter–Thomas distribution from dual-unitary dynamics, Phys. Rev. Lett. (2025), [arXiv:2408.02732](https://arxiv.org/abs/2408.02732)

Gemma W. Shay
