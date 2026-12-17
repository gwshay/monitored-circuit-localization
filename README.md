# Monitored circuit localization

How do local quantum circuits spread a state over Hilbert space, and how do mid-circuit measurements re-localize it?

Starting from $|0\rangle^{\otimes N}$, we compare three brickwork circuit models through their computational-basis output statistics: the inverse participation ratio $I_2 = \sum_z p(z)^2$, the participation entropy $S_2 = -\ln I_2$, and the full distribution of Born probabilities, each measured against its Haar-random value. Without measurements, all three models delocalize, but they differ in how fast and in their higher-moment statistics. With measurements at any fixed rate $p_M > 0$, the output distribution fails to anticoncentrate as $N \to \infty$.

This is based on my MSc thesis, *Making and Breaking Randomness in Quantum Many-Body Systems* (Freie Universität Berlin, 2026).

| Model | One time step |
|---|---|
| Haar | two-qubit Haar-random gates on the even bonds, then the odd bonds |
| Clifford | the same with uniformly random two-qubit Clifford gates |
| DUKIM | dual-unitary kicked Ising Floquet step at $J = b = \pi/4$, with random longitudinal fields |

## Results

**Delocalization.** All three models approach the Haar value $I_2^{\mathrm H} = 2/(D+1)$. The convergence depth grows with $N$ for Haar and Clifford circuits, consistent with $\log N$ out to $N = 192$ with stabilizer simulation, and is independent of $N$ for the DUKIM.

![Delocalization at N = 16](figures/delocalization_N16.png)

**Full distributions.** Agreement at the level of $I_2$ hides differences in the full distribution. Haar and DUKIM outputs converge to Porter–Thomas statistics, the DUKIM at a depth independent of $N$; Clifford outputs never do.

![TV distance to Porter–Thomas](figures/tv_vs_depth.png)

**Measurement-induced localization.** For any input state, one round of measurements at rate $p_M$ gives $D\mathbb{E}[I_2] \ge (1 + p_M)^N$, so monitored circuits fail strong (and weak) anticoncentration for every fixed $p_M > 0$. Numerically, the rescaled IPR grows with $N$ at every nonzero rate, above the single-round Haar-state prediction.

![Rescaled IPR against measurement rate](figures/haar_monitored_r2_vs_pM.png)

**Localization near the entanglement transition (preliminary).** In monitored random Clifford circuits up to $N = 384$, the participation-entropy density $D_2$ decreases fastest at $p_M = 0.16$, at the entanglement transition $p_c = 0.160(2)$.

![D_2 against measurement rate](figures/clifford_D2_vs_pM.png)

## Notebooks

1. [Delocalization](notebooks/01_delocalization.ipynb): $I_2$ and $S_2$ against depth; convergence depth against $N$
2. [Full output distributions](notebooks/02_output_distributions.ipynb): histograms against Porter–Thomas; TV distance against depth up to $N = 24$
3. [Measurement-induced localization](notebooks/03_measurement_localization.ipynb): steady states, the anticoncentration theorems, $r_2$ against $p_M$ and $N$
4. [Magic](notebooks/04_magic.ipynb): $T$ gates restore Porter–Thomas statistics in Clifford circuits, but not under monitoring
5. [Participation entropy and the transition](notebooks/05_participation_entropy_transition.ipynb) *(preliminary)*: $D_2$ and $c_2$ for monitored Clifford circuits

## Code and data

- [`src/mcl`](src/mcl): batched state-vector simulation of the three models with measurements and $T$ gates; stabilizer simulation of Clifford circuits with [stim](https://github.com/quantumlib/Stim), where $I_2 = 2^{-k}$ exactly for support size $2^k$
- [`tests`](tests/test_benchmarks.py): checks against exact results, including the Haar value $2/(D+1)$, the Clifford 2-design property, the DUKIM thermodynamic limit $2^N I_2(t) \to 2/(1 + 2^{-(t-1)})$, the measured-Haar-state formula, and agreement between the stabilizer and state-vector simulations
- [`scripts`](scripts): one script per dataset in `data/`; each runs a small version with `--quick`

The scripts regenerate each dataset in `data/` with this package.

```sh
uv sync
uv run pytest
uv run python scripts/magic.py --quick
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
