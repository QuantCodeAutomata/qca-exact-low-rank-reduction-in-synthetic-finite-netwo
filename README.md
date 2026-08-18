# Exact Low-Rank Reduction in Occupation-Time Contagion Networks

A Python research repository implementing the numerical experiments from the paper on
low-rank reduction of finite occupation-time contagion networks. The framework collapses
an N-institution system to a K-factor feedback system when the exposure matrix admits an
exact rank-K factorization, and studies graphon (continuum) limits under various loss functions.

## Overview

The repository reproduces eight numerical experiments:

| # | Title |
|---|-------|
| 1 | Exact low-rank reduction in synthetic finite networks |
| 2 | Directed imbalance illustration in a two-group rank-one network |
| 3 | Bounded-Lipschitz graphon truncation with smooth directed kernel |
| 4 | Hard-threshold graphon dynamics vs positive-side ramp regularization |
| 5 | Structure-preserving truncation bridge for the indicator graphon |
| 6 | Osgood boundary experiment and ramp-selection mechanism |
| 7 | EBA six-bank empirical sovereign-factor construction |
| 8 | EBA 116-institution full-sample study and resampling convergence |

## Repository Structure

```
├── src/                 Core library
│   ├── loss.py          hard_threshold, positive_side_ramp, negative_side_ramp
│   ├── solvers.py       DirectSolver, ReducedSolver, GraphonSolver (explicit Euler)
│   ├── deterministic.py Grouped-Gaussian deterministic limit ODE + quantile matching
│   ├── kernels.py       Factorized, graphon, block+smooth kernel builders
│   ├── metrics.py       sup-norm, L1, kernel norms, 1D Wasserstein
│   └── eba_data.py      EBA data loader with synthetic fallback
├── exp/                 Runnable experiment scripts
│   ├── exp1_low_rank_reduction.py
│   ├── exp2_directed_imbalance.py
│   ├── exp3_graphon_truncation.py
│   ├── exp4_hard_threshold.py
│   ├── exp5_structure_preserving.py
│   ├── exp6_osgood_boundary.py
│   ├── exp7_eba_six_bank.py
│   └── exp8_eba_full_sample.py
├── tests/               43 pytest tests (all passing)
├── data/                Data directory (EBA files go here)
├── results/             Output plots, JSON metrics, RESULTS.md
└── AGENTS.md            Developer notes for AI agents
```

## Installation

```bash
pip install numpy scipy pandas matplotlib seaborn
# Optional for performance:
pip install numba
```

All required packages (numpy, scipy, pandas, matplotlib, seaborn) are standard
scientific Python and should already be present in most environments.

## Running Experiments

```bash
# Run individual experiments
python exp/exp1_low_rank_reduction.py
python exp/exp2_directed_imbalance.py
python exp/exp3_graphon_truncation.py
python exp/exp4_hard_threshold.py
python exp/exp5_structure_preserving.py
python exp/exp6_osgood_boundary.py
python exp/exp7_eba_six_bank.py
python exp/exp8_eba_full_sample.py

# Run all tests
pytest tests/ -v
```

## EBA Data (Experiments 7 & 8)

Experiments 7 and 8 use EBA 2025 transparency exercise sovereign exposure data
(item 2520810, reference date 30 June 2025). Place the raw EBA file in `data/`.
The module `src/eba_data.py` will attempt to load it from `data/` and falls back
to representative synthetic data if the file is not found.

To use real EBA data, set the path in `src/eba_data.py` or pass it via the
`data_path` argument of `load_eba_six_bank()` / `load_eba_full_sample()`.

## Key Scientific Results

- **Machine-precision equivalence:** Direct N-dimensional and K-factor reduced solvers
  agree to ≤ 10⁻¹³ in all tested scenarios.
- **Exp 4 terminal thresholds match paper exactly:** hard≈0.2195, ε=0.04→0.2255,
  ε=0.02→0.2225, ε=0.01→0.2210.
- **Exp 5 M=16 Fourier modes:** kernel L∞ error 5.76×10⁻¹¹, state L1 error 6.15×10⁻¹³.
- **Exp 6 convergence slopes:** linear=1.000, log≈0.357, sqrt≈0.499 (paper: 1.0, 0.365, 0.500).

See `results/RESULTS.md` for full tables and figures.

## License

MIT
