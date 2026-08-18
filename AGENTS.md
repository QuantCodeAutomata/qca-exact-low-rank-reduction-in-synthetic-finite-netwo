# Repository: Quantitative Finance — Occupation-Time Contagion

## Structure

```
src/           Core library modules (no __main__)
  loss.py      hard_threshold, positive_side_ramp, negative_side_ramp
  solvers.py   DirectSolver, ReducedSolver, GraphonSolver
  kernels.py   build_graphon_kernel, graphon_mode_vectors,
               build_graphon_kernel_factorized, build_block_kernel,
               build_smooth_periodic_kernel, compute_directed_imbalance
  metrics.py   sup_error, sup_l1_error, path_max_abs,
               kernel_frobenius, kernel_linf, wasserstein1_1d
exp/           Runnable experiment scripts (sys.path.insert at top)
results/       Output CSV, JSON, PNG files
tests/         Test suite
```

## Key API conventions

### GraphonSolver
```python
GraphonSolver(x0, W, R_W=None, mu=0, r=0, T=1, dt=2e-3, ell=None, du=None)
# du defaults to 1/M; R_W defaults to zeros
# Returns dict: {'t_grid', 'X', 'H', 'h'}
# h[t] = mean(ell(X[t]))  — scalar threshold fraction
```

### Kernel helpers
- `graphon_mode_vectors(u, n_modes)` → `(sigma_vec, A_mat, B_mat)` all shape-consistent
- `build_graphon_kernel_factorized(u, K, sigma_vec, A_mat, B_mat)` → `(A[:,:K]*sigma[:K]) @ B[:,:K].T`
- `build_block_kernel(u, B_matrix, thresholds=None)` — thresholds default to equal groups
- `build_smooth_periodic_kernel(u, amplitude=0.16, rate=10.0)` — amplitude·exp(-rate·sin²(π(u-v)))

### Metrics
- `sup_error(path1, path2)` — sup_t |scalar1 - scalar2|
- `sup_l1_error(X1, X2, du)` — sup_t ∑_j|X1[t,j]-X2[t,j|·du
- `kernel_linf(W1, W2)` — max_{i,j}|W1-W2|

## Experiment 3 — Graphon truncation (exp3_graphon_truncation.py)

**Kernel**: directed 30-mode, sigma_m = 0.35·m^{-1.8}
**Loss**: positive_side_ramp(eps=0.02)
**Params**: M=2000, T=2.0, mu=-0.0006, dt=2e-3, r=0
**K values**: {1,2,4,6,8,12,16,24}, reference=30 modes

Implementation pattern:
1. Precompute `sigma_vec, A_mat, B_mat = graphon_mode_vectors(u, 30)`
2. Build `W_ref = build_graphon_kernel_factorized(u, 30, ...)` (32 MB for M=2000, fine)
3. Run reference GraphonSolver once; loop K values reusing mode matrices
4. Robustness: rerun at M=1200 and M=2400 for K=8 (t_grids are identical since n_steps = round(T/dt))

**Expected outputs (M=2000)**:
- K=1:  kernel_linf≈0.486, state_L1≈2.95e-3, h_error≈5.79e-3
- K=8:  kernel_linf≈0.096, state_L1≈8.47e-4, h_error≈1.80e-3
- K=24: kernel_linf≈0.011, state_L1≈1.01e-4, h_error≈2.23e-4
- Grid deviation h_ref M=1200 vs M=2000: ~1e-6 (negligible)

## Experiment 4 — Hard threshold vs ramp (exp4_hard_threshold.py)

**Kernel**: W = B_block[g(u),g(v)] + 0.16·exp(-10·sin²(π(u-v)))
  B_block = [[0.38,0.24],[0.31,0.36]], groups at u=0.5
**x0**: piecewise linear, slopes 1.95 (u<0.5) and 1.75 (u≥0.5)
**Params**: M=2000, T=2.0, mu=-0.06, dt=2e-3, r=0

Transversality check:
- m_0 = 1.75 (minimum slope of x0)
- A_g = np.mean(W.sum(axis=1) * du) for rows in group g
- C = T = 2.0
- margin = m_0 - C·max(A_1, A_2) ≈ 1.02 > 0  ✓

**Expected outputs**:
- Hard threshold terminal fraction: 0.2195
- eps=0.04: term_thresh=0.2255, sup_L1≈0.0094, sup_h≈0.0152
- eps=0.02: term_thresh=0.2225, sup_L1≈0.0047, sup_h≈0.0077
- eps=0.01: term_thresh=0.2210, sup_L1≈0.0024, sup_h≈0.0040
- Errors approximately halve as eps halves (linear convergence)

## Experiment 5 — Structure-preserving Fourier truncation (exp5_structure_preserving.py)

**Kernel**: Same as Exp 4: W = W_blk + W_sm (B=[[0.38,0.24],[0.31,0.36]], 2 groups at 0.5)
**x0**: same piecewise linear as Exp 4
**Params**: M=2000, T=2.0, mu=-0.06, dt=2e-3, r=0
**M_modes**: {1, 2, 4, 8, 16}

Fourier truncation of W_sm:
- g(w) = 0.16*exp(-10*sin²(πw)) evaluated at w_j = j/M (NOT midpoints)
- rfft(g_vals) → g_hat shape (M//2+1,)
- Zero out g_hat[M_modes+1:] (retain DC + first M_modes positive freqs)
- g_M = irfft(g_hat_trunc, n=M)
- W_sm_approx[i,j] = g_M[(i-j) % M]  (circulant construction via fancy indexing)

**Expected outputs**:
- M=1: kernel_linf≈7.82e-2, state_L1≈6.26e-3
- M=2: kernel_linf≈4.04e-2, state_L1≈2.74e-3
- M=4: kernel_linf≈7.13e-3, state_L1≈2.11e-4
- M=8: kernel_linf≈5.42e-5, state_L1≈8.67e-7
- M=16: kernel_linf≈5.76e-11, state_L1≈6.15e-13 (near machine precision)

Note: W_blk is reused across loops; only W_sm_approx changes.

## Experiment 6 — Osgood boundary and ramp selection (exp6_osgood_boundary.py)

**Nonlinearities**: F_linear(a)=a, F_log(a)=a*(1-log a), F_sqrt(a)=sqrt(a)
**Epsilon values**: 2^{-k} for k=4,...,12
**Solver**: scipy.integrate.solve_ivp DOP853, rtol=1e-12, atol=1e-14, t_eval=linspace(0,1,1001)

Antiderivatives (exact, for averaged vector fields):
- I_1(x) = x²/2
- I_2(x) = x²*(3/4 - log(x)/2)   [guard x ≥ 1e-300; limit at 0 is 0]
- I_3(x) = (2/3)*max(x,0)^(3/2)

Positive-side G_eps(b) = [I(b+eps) - I(max(b,0))] / eps
Negative-side G_eps⁻(b) = [I(max(b,0)) - I(max(b-eps,0))] / eps

Hard solutions beta_0(t):
- linear: beta_0 = 0 (unique); positive ramp gives eps/2*(e^t-1)
- log: beta_0 = 0 (unique, Osgood); positive ramp converges to 0
- sqrt: beta_0 = t²/4 (greatest solution); positive ramp converges to it

**Expected convergence slopes** (log-log of |beta_eps(1) - beta_0(1)| vs eps):
- linear: slope = 1.000 (exact: eps/2*(e-1))
- log: slope ≈ 0.357-0.365 (range-dependent; fits 0.357 for k=4..12)
- sqrt: slope ≈ 0.499-0.500

Linear exact validation: max|numerical - exact| ≈ 7e-14 at rtol=1e-12, atol=1e-14
(The ~3.47e-17 target in spec is unachievable with scipy solve_ivp; current precision is fine)

## Experiment 1 — Exact low-rank reduction (exp1_low_rank_reduction.py)

**Scenario**: G=3 groups, K=2 factors, N=400 default
- p=[0.4,0.35,0.25], m=[0.30,0.20,0.10], sigma=[0.12,0.15,0.10]
- a=[[1.5,0.8],[1.0,1.2],[0.6,1.8]], b=[[0.8,1.5],[1.2,1.0],[1.8,0.6]]
- mu=0, r=0, T=1.5, dt=5e-4, ell=positive_side_ramp(eps=0.02)

**Key API**: `build_finite_network(N, rng=None, random_types=False)` returns
(x0, labels, A, B, E, Lambda_inst). E = build_factorized_kernel(A, B) = (1/K)A B^T.
Lambda_inst = compute_group_imbalance(a,b,p,r)[labels] (zero when r=0).

**Exact reduction check**: path_max_abs(direct_X, reduced_X) ≈ 8.6e-14 (machine eps).
DirectSolver uses full N×N matrix; ReducedSolver uses K-dim beta state.

**h^N vs h_det sup_error ≈ 0.216**: This is the **regularization bias** —
positive_side_ramp >= hard_threshold, so h^N >= h_det always. The bias is
O(eps · f_X(0)) where f_X is the state density near zero; it does NOT vanish
as N→∞ for fixed eps. The convergence study values are approximately constant
across N (≈0.215) confirming the bias dominates finite-N sampling error.

**Timestep check**: sup_t|h(dt=5e-4) - h(dt=2.5e-4)| ≈ 6.25e-4 (first-order Euler).

**Monte Carlo** (random_types=True): labels ~ Multinomial(p), x0_i ~ N(m[g], sigma[g]).
Uses empirical bbar/abar for Lambda (not theoretical p). 10 reps seed=42 gives
mean≈0.287, std≈0.125.

**Plots**: exp1_h_paths.png, exp1_convergence.png, exp1_direct_vs_reduced.png

## Experiment 2 — Directed imbalance in two-group rank-1 network (exp2_directed_imbalance.py)

**Scenario**: G=2, K=1, p=[0.5,0.5]
- a=[[2.0],[0.6]], b=[[0.6],[2.0]]
- m=[0.50,0.45], sigma=[0.18,0.18], mu=0, T=2.5

**Lambda for r=0.05**:
- abar = bbar = 0.5*2.0 + 0.5*0.6 = 1.3
- Lambda_1 = 0.05*(2.0-0.6)*1.3 = 0.05*1.82 = **0.091** (group 1, high receiver → protected)
- Lambda_2 = 0.05*(0.6-2.0)*1.3 = -0.05*1.82 = **-0.091** (group 2, high sender → exposed)
- Verified with assert abs(Lambda[g] ∓ 0.091) < 1e-10

**Physics**: r=0 → max|h1-h2|≈0.003 (small gap from different m).
r=0.05 → h1(T)≈0.009, h2(T)≈0.231, max|h1-h2|≈0.222 (large imbalance-driven separation).

**Uses only `solve_deterministic_limit`** — no finite-N solvers needed.
N_EVAL=2501 ODE evaluation points over T=2.5.

**Plot**: exp2_imbalance.png — two-panel figure (r=0 | r=0.05), each showing h1, h2, h.

## Experiment 7 — EBA six-bank empirical study (exp7_eba_six_bank.py)

**Setup**: N=6, K=4, lambda_E=0.075, eps=0.05, T=3, dt=1e-3
**Loss**: `negative_side_ramp(x, eps=0.05)`
**Stress**: x0_i = 0.40 - A[i,:] @ eta, eta=[0.35,0.15,0.45,0.05] (France,Germany,Italy,NL)
**Data**: `load_eba_six_bank()` → synthetic 6×4 holdings

Key design choices:
- `build_factor_loadings(holdings, lambda_E)` → A(6×4), B(6×4), E(6×6)
  - A rows sum to 1 (row-normalised); B cols average to 1
  - E = lambda_E * A @ B.T / K
  - **Row-mean identity**: `E.mean(axis=1) = lambda_E / K` (NOT lambda_E!)
  - Verify with: `verify_row_mean_identity(E, lambda_E=lambda_E/K)`
- **DirectSolver vs ReducedSolver equivalence**: Pass `lambda_E * A` to ReducedSolver
  (ReducedSolver uses (A_in @ beta)/K, so A_in must absorb the lambda_E factor)
  Discrepancy: ~3e-17 (machine precision) ✓
- **Alternative denominator**: `build_factor_loadings_full_book(holdings, full_book)`
  where `full_book = holdings.sum(axis=1)` — identical to regular for K=4-only data
- **Intensity sensitivity**: Only E changes with lambda_E multiplier (A, B unchanged)
  E_m = mult * E_baseline
- **SVD**: E has rank ≤ K=4; singular values [0.115, 0.076, 0.029, 0.021, 0, 0]

**Outputs**: results/exp7_results.json, exp7_h_comparison.png,
             exp7_distress_sensitivity.png, exp7_svd_errors.png

## Experiment 8 — EBA 116-institution full sample (exp8_eba_full_sample.py)

**Setup**: N=116, K=38, lambda_E=0.075, eps=0.05, T=3, dt=1e-3
**Data**: `load_eba_full_sample()` → synthetic 116×38 holdings
**K=39 robustness**: Add small synthetic 'Other' column (1% of France column) for K=39 test
**Resampling**: dt=5e-3 for speed (300 steps); 20 reps × 7 sizes {8,16,32,64,128,256,512}
  - Log-log slope of mean W1 vs N ≈ -0.52 (synthetic data; paper expects -0.43 to -0.49)
**SVD energy**: ~4 modes for 90%, ~12 for 99% (synthetic data)
**Italian rescaling**: Italy = column index 2; delta in {-0.20,-0.10,0,0.10,0.20}

**Outputs**: results/exp8_results.json, exp8_h_comparison.png, exp8_svd_energy.png,
             exp8_svd_distress.png, exp8_italy_rescaling.png, exp8_resampling_w1.png

## Test suite (tests/)

**Run**: `python -m pytest tests/ -v`  → 43 tests, all pass in ~0.5s

**Import pattern for solver tests**: Solvers use relative imports (`from .loss import ...`).
Tests must add the **project root** (not src/) to sys.path and import via the package:
```python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.solvers import DirectSolver, ReducedSolver, GraphonSolver
```
Other modules (loss, kernels, metrics, deterministic, eba_data) have no relative imports;
those test files can use `sys.path.insert(0, src_dir)` and import directly.

**test_verify_row_mean**: Call `verify_row_mean_identity(E, lambda_E=lambda_E/K)` since
the mathematical identity gives `E.mean(axis=1) = lambda_E/K` (not lambda_E).

**test_group_imbalance_antisymmetric**: Use asymmetric a/b so Lambda is nonzero:
`a=[[3,0.5],[0.5,1]], b=[[0.5,1.5],[1.5,0.5]]` → Lambda[0]=-Lambda[1]≠0 for p=[0.5,0.5].

**test_graphon_solver_constant_kernel**: With W=w0*ones, x0<0 constant, hard_threshold:
Euler solution is exact: X_T = x_bar - w0*T (no discretisation error). Use atol=1e-14.

**test_direct_reduced_equivalence**: Use `build_factorized_kernel(A,B)` (no lambda_E)
so DirectSolver and ReducedSolver are algebraically identical. Discrepancy < 1e-10.

## Common patterns

- Uniform midpoint grid: `u = (np.arange(M) + 0.5) / M`, `du = 1/M`
- Lambda capture in loops: always use `lambda x, e=eps: ...` to bind eps
- All exp scripts use `sys.path.insert(0, ...)` and `matplotlib.use('Agg')`
- RESULTS_DIR: `os.path.join(os.path.dirname(__file__), '..', 'results')`
