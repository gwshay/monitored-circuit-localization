# Monitored circuit localization

How do local quantum circuits spread a state over Hilbert space, and how do mid-circuit measurements re-localize it?

Starting from $|0\rangle^{\otimes N}$, we compare the output statistics of Haar-random brickwork circuits, random Clifford brickwork circuits and the dual-unitary kicked Ising model (DUKIM).

This is based on my MSc thesis, *Making and Breaking Randomness in Quantum Many-Body Systems* (Freie Universität Berlin, 2026).

| Model | One time step |
|---|---|
| Haar | two-qubit Haar-random gates on the even bonds, then the odd bonds |
| Clifford | uniformly random two-qubit Clifford gates on the even bonds, then the odd bonds |
| DUKIM | one Floquet step at $J = b = \pi/4$, with independent random longitudinal fields at each site and time |

## Results

**Delocalization.** We quantify delocalization in the computational basis using the inverse participation ratio (IPR) $I_2 = \sum_z p(z)^2$ and the participation entropy $S_2 = -\ln I_2$. In all three models, the mean IPR approaches the Haar value $2/(2^N+1)$. For Haar and Clifford circuits, the convergence depth grows approximately logarithmically with $N$. For the DUKIM, it remains roughly constant.

![Delocalization at N = 16](figures/delocalization_N16.png)

Although the mean IPRs agree at late times, the [full output distributions](notebooks/02_output_distributions.ipynb) differ. The rescaled probabilities $2^N p(z)$ approach Porter–Thomas statistics for Haar and DUKIM circuits, while the Clifford distribution remains discrete.

**Measurement-induced localization.** After each time step, we measure each qubit independently in the computational basis with probability $p_M$. We show that for any fixed $p_M > 0$, the full output distribution conditioned on the measurement outcomes fails to anticoncentrate in both the strong and weak senses as $N \to \infty$.

Both proofs use only the last round of measurements. For any input state, this gives $r_2 = 2^N\mathbb{E}[I_2] \ge (1+p_M)^N$. Below we compare the steady-state $r_2$ of monitored Haar circuits with the exact result for a single round of measurements on a Haar-random state.

![Rescaled IPR against measurement rate](figures/haar_monitored_r2_vs_pM.png)

**Localization near the entanglement transition (preliminary).** In random Clifford circuits with measurements after each sublayer ($N \leq 384$), the participation-entropy density $D_2$ decreases most rapidly near the [reported entanglement transition](https://doi.org/10.1103/PhysRevLett.128.130605). The steepest decrease occurs at $p_M=0.16$ in the three largest fit windows.

![D_2 against measurement rate](figures/clifford_D2_vs_pM.png)

## Notebooks

1. [Delocalization and its dependence on system size](notebooks/01_delocalization.ipynb)
2. [Full output distributions and Porter–Thomas statistics](notebooks/02_output_distributions.ipynb)
3. [Measurement-induced localization and the failure of anticoncentration](notebooks/03_measurement_localization.ipynb)
4. [Magic in Clifford + $T$ circuits with and without measurements](notebooks/04_magic.ipynb)
5. [Participation entropy near the entanglement transition](notebooks/05_participation_entropy_transition.ipynb) *(preliminary)*

## Code and data

We use [state-vector simulations](src/mcl) for all three models and [Stim](https://github.com/quantumlib/Stim) for larger Clifford circuits. The [tests](tests/test_benchmarks.py) compare the two methods and check the numerics against analytical results.

The notebooks reproduce the figures from the [saved data](data). To rerun the simulations, use the [scripts](scripts). The `--quick` option runs a smaller example and writes separate files prefixed with `quick_`. Full runs overwrite the corresponding files in `data/`.

```sh
uv sync
uv run pytest
uv run python scripts/magic.py --quick
uv run jupyter lab
```

## References

- X. Turkeshi and P. Sierant, Hilbert space delocalization under random unitary circuits, [Entropy 26, 471 (2024)](https://doi.org/10.3390/e26060471), [arXiv:2404.10725](https://arxiv.org/abs/2404.10725)
- A. M. Dalzell, N. Hunter-Jones and F. G. S. L. Brandão, Random quantum circuits anti-concentrate in log depth, [PRX Quantum 3, 010333 (2022)](https://doi.org/10.1103/PRXQuantum.3.010333), [arXiv:2011.12277](https://arxiv.org/abs/2011.12277)
- P. W. Claeys and G. De Tomasi, Fock-space delocalization and the emergence of the Porter–Thomas distribution from dual-unitary dynamics, [Phys. Rev. Lett. 134, 050405 (2025)](https://doi.org/10.1103/PhysRevLett.134.050405), [arXiv:2408.02732](https://arxiv.org/abs/2408.02732)
- P. Sierant and X. Turkeshi, Universal behavior beyond multifractality of wave functions at measurement-induced phase transitions, [Phys. Rev. Lett. 128, 130605 (2022)](https://doi.org/10.1103/PhysRevLett.128.130605), [arXiv:2109.06882](https://arxiv.org/abs/2109.06882)
- A. Zabalo, M. J. Gullans, J. H. Wilson, S. Gopalakrishnan, D. A. Huse and J. H. Pixley, Critical properties of the measurement-induced transition in random quantum circuits, [Phys. Rev. B 101, 060301 (2020)](https://doi.org/10.1103/PhysRevB.101.060301), [arXiv:1911.00008](https://arxiv.org/abs/1911.00008)

Gemma W. Shay

## Credits

Code and documentation written with assistance from Claude Opus 5.5.
