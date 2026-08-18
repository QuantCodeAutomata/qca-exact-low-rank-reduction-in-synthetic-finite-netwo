#!/usr/bin/env python3
"""
Experiment 3: Bounded-Lipschitz graphon truncation with smooth directed kernel.

Tests rank-K truncation convergence of a 30-mode directed graphon kernel.
The loss function is the positive-side ramp with eps=0.02.

Metrics computed for each retained rank K in {1,2,4,6,8,12,16,24}:
  - kernel_linf  : max_{i,j} |W_K(u_i,u_j) - W_ref(u_i,u_j)|
  - state_sup_L1 : sup_t  ||X_K(t) - X_ref(t)||_{L^1}
  - h_error      : sup_t  |h_K(t) - h_ref(t)|

Grid robustness: K=8 errors repeated for M in {1200, 2400}.

Outputs
-------
results/exp3_errors.csv
results/exp3_errors_vs_K.png
results/exp3_h_paths.png
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.kernels import build_graphon_kernel_factorized, graphon_mode_vectors
from src.loss import positive_side_ramp
from src.metrics import kernel_linf, sup_error, sup_l1_error
from src.solvers import GraphonSolver

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
M_MAIN = 2000
T = 2.0
MU = -0.0006
EPS = 0.02
DT = 2e-3
N_MODES_REF = 30
K_VALUES = [1, 2, 4, 6, 8, 12, 16, 24]
M_ROBUST = [1200, 2400]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_grid(M: int) -> np.ndarray:
    """Uniform midpoint grid on [0, 1] with M points."""
    return (np.arange(M) + 0.5) / M


def make_x0(u: np.ndarray) -> np.ndarray:
    """Initial state profile x0(u) = 0.13 + 0.08*sin(2pi*u) - 0.04*cos(6pi*u)."""
    return 0.13 + 0.08 * np.sin(2 * np.pi * u) - 0.04 * np.cos(6 * np.pi * u)


def run_experiment(M: int, K_values: list) -> tuple:
    """Build kernels, run reference (K=30) and K-truncated solvers on a grid of size M.

    Returns:
        res_ref     : solution dict from GraphonSolver for the reference run.
        rank_results: dict  K -> {'kernel_linf', 'state_l1', 'h_error', 'h', 't_grid'}.
        W_ref       : reference kernel matrix, shape (M, M).
    """
    u = make_grid(M)
    du = 1.0 / M
    x0 = make_x0(u)
    ell = lambda x: positive_side_ramp(x, EPS)

    # Precompute mode matrices (reused for all K values)
    sigma_vec, A_mat, B_mat = graphon_mode_vectors(u, n_modes=N_MODES_REF)

    # Reference kernel: full 30-mode factorized build (M x M, ~32 MB for M=2000)
    W_ref = build_graphon_kernel_factorized(u, N_MODES_REF, sigma_vec, A_mat, B_mat)

    solver_ref = GraphonSolver(x0=x0, W=W_ref, mu=MU, r=0, T=T, dt=DT, ell=ell, du=du)
    res_ref = solver_ref.solve()

    rank_results = {}
    for K in K_values:
        W_K = build_graphon_kernel_factorized(u, K, sigma_vec, A_mat, B_mat)
        solver_K = GraphonSolver(x0=x0, W=W_K, mu=MU, r=0, T=T, dt=DT, ell=ell, du=du)
        res_K = solver_K.solve()
        rank_results[K] = {
            'kernel_linf': kernel_linf(W_K, W_ref),
            'state_l1'   : sup_l1_error(res_K['X'], res_ref['X'], du=du),
            'h_error'    : sup_error(res_K['h'], res_ref['h']),
            'h'          : res_K['h'],
            't_grid'     : res_K['t_grid'],
        }

    return res_ref, rank_results, W_ref


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 62)
    print("Experiment 3: Graphon Truncation Convergence")
    print("=" * 62)
    print(f"M={M_MAIN}, T={T}, mu={MU}, eps={EPS}, dt={DT}")
    print(f"Reference modes: {N_MODES_REF},  K values: {K_VALUES}")
    print()

    # ------------------------------------------------------------------
    # Main run (M = M_MAIN = 2000)
    # ------------------------------------------------------------------
    print(f"Building {N_MODES_REF}-mode kernel and running solvers on M={M_MAIN} grid ...")
    res_ref, rank_results, _ = run_experiment(M_MAIN, K_VALUES)
    t_ref = res_ref['t_grid']
    h_ref = res_ref['h']

    # Print and collect error table
    print(f"\n{'K':>4}  {'kernel_L-inf':>14}  {'state_sup_L1':>14}  {'h_sup_error':>12}")
    print("-" * 50)
    csv_rows = []
    for K in K_VALUES:
        r = rank_results[K]
        print(f"{K:>4}  {r['kernel_linf']:>14.6e}  {r['state_l1']:>14.6e}  {r['h_error']:>12.6e}")
        csv_rows.append({
            'K'           : K,
            'kernel_linf' : r['kernel_linf'],
            'state_l1'    : r['state_l1'],
            'h_error'     : r['h_error'],
        })

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, 'exp3_errors.csv')
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['K', 'kernel_linf', 'state_l1', 'h_error'])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nError table saved to {csv_path}")

    # ------------------------------------------------------------------
    # Grid robustness: K = 8 at M in {1200, 2400}
    # ------------------------------------------------------------------
    print(f"\nGrid robustness check (K=8, M in {M_ROBUST}) ...")
    for M_rob in M_ROBUST:
        res_ref_r, rank_r, _ = run_experiment(M_rob, [8])
        r8 = rank_r[8]
        # h_ref deviation: t_grid is identical (n_steps = round(T/dt) = 1000 for all M)
        h_ref_dev = sup_error(res_ref_r['h'], h_ref)
        print(f"  M={M_rob:4d}:  kernel_linf={r8['kernel_linf']:.4e}  "
              f"state_L1={r8['state_l1']:.4e}  h_error={r8['h_error']:.4e}  "
              f"h_ref_vs_M{M_MAIN}={h_ref_dev:.4e}")

    # ------------------------------------------------------------------
    # Plot 1: Error vs K on log scale (three panels)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    ax = axes[0]
    ax.semilogy(K_VALUES, [rank_results[K]['kernel_linf'] for K in K_VALUES],
                'o-', color='steelblue', lw=1.6, ms=6)
    ax.set_xlabel('Retained modes $K$')
    ax.set_ylabel('Kernel $L^\\infty$ error')
    ax.set_title('Kernel truncation error')
    ax.grid(True, which='both', ls='--', alpha=0.5)
    ax.set_xticks(K_VALUES)

    ax = axes[1]
    ax.semilogy(K_VALUES, [rank_results[K]['state_l1'] for K in K_VALUES],
                's-', color='darkorange', lw=1.6, ms=6)
    ax.set_xlabel('Retained modes $K$')
    ax.set_ylabel('$\\sup_t \\|X_K - X_{\\rm ref}\\|_{L^1}$')
    ax.set_title('State path error')
    ax.grid(True, which='both', ls='--', alpha=0.5)
    ax.set_xticks(K_VALUES)

    ax = axes[2]
    ax.semilogy(K_VALUES, [rank_results[K]['h_error'] for K in K_VALUES],
                'D-', color='forestgreen', lw=1.6, ms=6)
    ax.set_xlabel('Retained modes $K$')
    ax.set_ylabel('$\\sup_t |h_K - h_{\\rm ref}|$')
    ax.set_title('$h(t)$ path error')
    ax.grid(True, which='both', ls='--', alpha=0.5)
    ax.set_xticks(K_VALUES)

    plt.suptitle('Exp 3 — Graphon truncation convergence  '
                 f'(M={M_MAIN}, T={T}, eps={EPS})', fontweight='bold')
    plt.tight_layout()
    plot1_path = os.path.join(RESULTS_DIR, 'exp3_errors_vs_K.png')
    fig.savefig(plot1_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: h(t) paths for reference and selected K values
    # ------------------------------------------------------------------
    selected_K = [1, 4, 8, 16, 24]
    palette = plt.cm.plasma(np.linspace(0.10, 0.85, len(selected_K)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_ref, h_ref, 'k-', lw=2.5, label=f'Reference ($K={N_MODES_REF}$)')
    for K, c in zip(selected_K, palette):
        ax.plot(rank_results[K]['t_grid'], rank_results[K]['h'],
                '--', color=c, lw=1.4, label=f'$K={K}$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('$h(t)$')
    ax.set_title('Exp 3 — $h(t)$ paths: reference vs rank-$K$ truncations')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, ls='--', alpha=0.4)
    plt.tight_layout()
    plot2_path = os.path.join(RESULTS_DIR, 'exp3_h_paths.png')
    fig.savefig(plot2_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\nPlots saved:")
    print(f"  {plot1_path}")
    print(f"  {plot2_path}")
    print("\nExperiment 3 complete.")


if __name__ == '__main__':
    main()
