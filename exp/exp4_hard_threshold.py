#!/usr/bin/env python3
"""
Experiment 4: Hard-threshold graphon dynamics vs positive-side ramp regularization.

Kernel: block (2-group) + smooth periodic component.
  W(u,v) = B_block[g(u), g(v)] + 0.16 * exp(-10 * sin^2(pi*(u-v)))
  B_block = [[0.38, 0.24], [0.31, 0.36]]
  g(u) = 0 if u < 0.5, else 1.

Loss functions compared:
  - hard_threshold (baseline)
  - positive_side_ramp for eps in {0.04, 0.02, 0.01}

Transversality condition verified numerically:
  margin = m_0 - T * max(A_1, A_2)  > 0
  where A_g is the group-averaged row integral of W,
  m_0 is the minimum slope of x0, and T is the time horizon.

Outputs
-------
results/exp4_results.json
results/exp4_h_paths.png
results/exp4_smoothing_errors.png
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.kernels import build_block_kernel, build_smooth_periodic_kernel
from src.loss import hard_threshold, positive_side_ramp
from src.metrics import sup_error, sup_l1_error
from src.solvers import GraphonSolver

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
M = 2000
T = 2.0
MU = -0.06
DT = 2e-3
EPS_VALUES = [0.04, 0.02, 0.01]

B_BLOCK = np.array([[0.38, 0.24],
                    [0.31, 0.36]])

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 62)
    print("Experiment 4: Hard-threshold vs ramp regularization")
    print("=" * 62)
    print(f"M={M}, T={T}, mu={MU}, dt={DT}")
    print(f"eps values: {EPS_VALUES}")
    print()

    # ------------------------------------------------------------------
    # Grid and initial profile
    # ------------------------------------------------------------------
    u = (np.arange(M) + 0.5) / M
    du = 1.0 / M

    # x0(u) = -0.18 + 1.95*u  for u < 0.5
    #        =  0.82 + 1.75*(u-0.5)  for u >= 0.5
    x0 = np.where(u < 0.5,
                  -0.18 + 1.95 * u,
                   0.82 + 1.75 * (u - 0.5))

    # ------------------------------------------------------------------
    # Kernel: block + smooth periodic
    # ------------------------------------------------------------------
    W_blk = build_block_kernel(u, B_BLOCK)
    W_sm  = build_smooth_periodic_kernel(u)
    W = W_blk + W_sm

    # ------------------------------------------------------------------
    # Transversality check
    # ------------------------------------------------------------------
    m_0 = min(1.95, 1.75)       # minimum slope of x0 across both linear pieces

    mask1 = u < 0.5
    mask2 = u >= 0.5
    # row_sums[i] = integral_0^1 W(u_i, v) dv  (quadrature with weight du)
    row_sums = W.sum(axis=1) * du
    A_1 = float(np.mean(row_sums[mask1]))   # group-1 average row integral
    A_2 = float(np.mean(row_sums[mask2]))   # group-2 average row integral
    C = T                                    # time-horizon factor in paper bound
    margin = m_0 - C * max(A_1, A_2)

    print("Transversality check:")
    print(f"  m_0 = {m_0:.4f}")
    print(f"  A_1 = {A_1:.4f},  A_2 = {A_2:.4f}")
    print(f"  C * max(A_1, A_2) = {C:.2f} * {max(A_1, A_2):.4f}"
          f" = {C * max(A_1, A_2):.4f}")
    print(f"  Transversality margin: m_0 - C*max(A_1,A_2) = {margin:.4f}")
    if margin > 0:
        print("  -> Condition satisfied (margin > 0).")
    else:
        print("  -> WARNING: condition NOT satisfied.")
    print()

    # ------------------------------------------------------------------
    # Hard-threshold solver
    # ------------------------------------------------------------------
    print("Running hard-threshold solver ...")
    solver_hard = GraphonSolver(
        x0=x0, W=W, mu=MU, r=0, T=T, dt=DT, ell=hard_threshold, du=du,
    )
    res_hard = solver_hard.solve()
    X_hard  = res_hard['X']
    h_hard  = res_hard['h']
    t_grid  = res_hard['t_grid']

    term_thresh_hard = float(np.mean(X_hard[-1] <= 0))
    print(f"  Terminal threshold fraction (hard): {term_thresh_hard:.4f}")

    # ------------------------------------------------------------------
    # Regularized (eps-ramp) solvers
    # ------------------------------------------------------------------
    rows     = []
    eps_sols = {}      # eps -> {'h': array, metrics...}

    for eps in EPS_VALUES:
        print(f"\nRunning eps={eps} ramp solver ...")
        ell_eps = lambda x, e=eps: positive_side_ramp(x, e)
        solver_eps = GraphonSolver(
            x0=x0, W=W, mu=MU, r=0, T=T, dt=DT, ell=ell_eps, du=du,
        )
        res_eps = solver_eps.solve()
        X_eps = res_eps['X']
        h_eps = res_eps['h']

        err_l1       = sup_l1_error(X_eps, X_hard, du=du)
        err_h        = sup_error(h_eps, h_hard)
        term_thresh  = float(np.mean(X_eps[-1] <= 0))
        term_distress = float(np.mean(positive_side_ramp(X_eps[-1], eps)))

        print(f"  sup_L1={err_l1:.4f}  sup_h={err_h:.4f}  "
              f"term_thresh={term_thresh:.4f}  term_distress={term_distress:.4f}")

        rows.append({
            'eps'             : eps,
            'sup_L1'          : err_l1,
            'sup_h'           : err_h,
            'terminal_thresh' : term_thresh,
            'terminal_distress': term_distress,
        })
        eps_sols[eps] = {'h': h_eps, **rows[-1]}

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\nSummary table:")
    print("  Expected (approx): hard thresh ~ 0.2195; "
          "eps=0.04 ~ 0.2255, eps=0.02 ~ 0.2225, eps=0.01 ~ 0.2210")
    hdr = f"  {'eps':>6}  {'sup_L1':>10}  {'sup_h':>10}  " \
          f"{'term_thresh':>12}  {'term_distress':>14}"
    print(hdr)
    print("  " + "-" * 58)
    for row in rows:
        print(f"  {row['eps']:>6.3f}  {row['sup_L1']:>10.4f}  {row['sup_h']:>10.4f}  "
              f"{row['terminal_thresh']:>12.4f}  {row['terminal_distress']:>14.4f}")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    output = {
        'parameters': {'M': M, 'T': T, 'mu': MU, 'r': 0, 'dt': DT},
        'transversality': {
            'm_0'   : m_0,
            'A_1'   : A_1,
            'A_2'   : A_2,
            'C'     : C,
            'margin': margin,
        },
        'hard_threshold': {
            'terminal_thresh': term_thresh_hard,
            'h'              : h_hard.tolist(),
        },
        'regularized': {
            str(eps): {
                'sup_L1'           : eps_sols[eps]['sup_L1'],
                'sup_h'            : eps_sols[eps]['sup_h'],
                'terminal_thresh'  : eps_sols[eps]['terminal_thresh'],
                'terminal_distress': eps_sols[eps]['terminal_distress'],
                'h'                : eps_sols[eps]['h'].tolist(),
            }
            for eps in EPS_VALUES
        },
        'table': rows,
    }
    json_path = os.path.join(RESULTS_DIR, 'exp4_results.json')
    with open(json_path, 'w') as fh:
        json.dump(output, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    # ------------------------------------------------------------------
    # Plot 1: h(t) paths
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_grid, h_hard, 'k-', lw=2.5, label='Hard threshold')
    colors_eps = ['royalblue', 'darkorange', 'crimson']
    for eps, c in zip(EPS_VALUES, colors_eps):
        ax.plot(t_grid, eps_sols[eps]['h'], '--', color=c, lw=1.5,
                label=f'$\\varepsilon={eps}$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('$h(t)$')
    ax.set_title('Exp 4 — $h(t)$: hard threshold vs ramp regularizations')
    ax.legend()
    ax.grid(True, ls='--', alpha=0.4)
    plt.tight_layout()
    plot1_path = os.path.join(RESULTS_DIR, 'exp4_h_paths.png')
    fig.savefig(plot1_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: Smoothing error vs eps (log-log)
    # ------------------------------------------------------------------
    eps_arr = [r['eps']    for r in rows]
    l1_arr  = [r['sup_L1'] for r in rows]
    h_arr   = [r['sup_h']  for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    ax.loglog(eps_arr, l1_arr, 'o-', color='steelblue', lw=1.6, ms=7)
    ax.set_xlabel('$\\varepsilon$')
    ax.set_ylabel('$\\sup_t \\|X^\\varepsilon - X^0\\|_{L^1}$')
    ax.set_title('State $L^1$ error vs $\\varepsilon$')
    ax.grid(True, which='both', ls='--', alpha=0.5)

    ax = axes[1]
    ax.loglog(eps_arr, h_arr, 's-', color='darkorange', lw=1.6, ms=7)
    ax.set_xlabel('$\\varepsilon$')
    ax.set_ylabel('$\\sup_t |h^\\varepsilon(t) - h^0(t)|$')
    ax.set_title('$h(t)$ error vs $\\varepsilon$')
    ax.grid(True, which='both', ls='--', alpha=0.5)

    plt.suptitle('Exp 4 — Smoothing error convergence', fontweight='bold')
    plt.tight_layout()
    plot2_path = os.path.join(RESULTS_DIR, 'exp4_smoothing_errors.png')
    fig.savefig(plot2_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\nPlots saved:")
    print(f"  {plot1_path}")
    print(f"  {plot2_path}")
    print("\nExperiment 4 complete.")


if __name__ == '__main__':
    main()
