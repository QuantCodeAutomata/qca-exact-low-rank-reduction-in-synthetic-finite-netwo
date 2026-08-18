#!/usr/bin/env python3
"""
Exp 5: Structure-preserving Fourier truncation of the smooth periodic kernel.

Kernel: W(u,v) = W_blk(u,v) + W_sm(u,v)
  W_blk: block kernel with B=[[0.38,0.24],[0.31,0.36]], groups [0,0.5) and [0.5,1]
  W_sm(u,v) = 0.16*exp(-10*sin^2(pi*(u-v)))   [circulant / translation-invariant]

The smooth part W_sm depends only on the difference u-v, so it is a circulant
convolution kernel on the discrete grid.  Its Fourier modes are obtained via
the DFT of g(w) = 0.16*exp(-10*sin^2(pi*w)).

Truncation convention:
  DC coefficient (k=0) + first M_modes positive frequencies (k=1,...,M_modes)
  + M_modes negative frequencies (k=M-M_modes,...,M-1) are retained.
  Total non-zero coefficients: 2*M_modes + 1.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.kernels import build_block_kernel, build_smooth_periodic_kernel
from src.loss import hard_threshold
from src.metrics import kernel_linf, sup_l1_error, sup_error
from src.solvers import GraphonSolver

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
M = 2000
r = 0.0
mu = -0.06
T = 2.0
dt = 2e-3
B_MATRIX = np.array([[0.38, 0.24], [0.31, 0.36]])
M_MODES_LIST = [1, 2, 4, 8, 16]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Grid and initial condition
# ---------------------------------------------------------------------------
def make_grid(M: int) -> np.ndarray:
    return (np.arange(M) + 0.5) / M  # midpoint rule on [0,1]


def make_x0(u: np.ndarray) -> np.ndarray:
    x0 = np.where(u < 0.5, -0.18 + 1.95 * u, 0.82 + 1.75 * (u - 0.5))
    return x0


# ---------------------------------------------------------------------------
# Fourier truncation of the smooth periodic kernel
# ---------------------------------------------------------------------------
def truncate_smooth_kernel(M: int, M_modes: int) -> np.ndarray:
    """Build the M-mode Fourier approximation of W_sm on the M-point grid.

    g(w) = 0.16 * exp(-10 * sin^2(pi*w)), evaluated at w_j = j/M.
    DFT coefficients g_hat via rfft (exploits real symmetry).

    Truncation convention: retain DC + first M_modes positive frequencies
    (2*M_modes + 1 coefficients total, symmetric in DFT).

    Returns:
        W_sm_approx: (M, M) circulant matrix with W[i,j] = g_M[(i-j) % M].
    """
    w = np.arange(M) / M
    g_vals = 0.16 * np.exp(-10.0 * np.sin(np.pi * w) ** 2)

    g_hat = np.fft.rfft(g_vals)            # shape (M//2 + 1,)
    g_hat_trunc = g_hat.copy()
    # Zero out all positive frequencies beyond M_modes
    # (DC at index 0; positive frequencies at indices 1 ... M//2)
    g_hat_trunc[M_modes + 1 :] = 0.0
    g_M = np.fft.irfft(g_hat_trunc, n=M)  # shape (M,)

    # Build circulant matrix: W[i,j] = g_M[(i - j) mod M]
    row_idx = np.arange(M)
    col_idx = np.arange(M)
    diff_idx = (row_idx[:, None] - col_idx[None, :]) % M
    return g_M[diff_idx]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_exp5() -> dict:
    print("=== Exp 5: Structure-preserving Fourier truncation ===\n")

    u = make_grid(M)
    x0 = make_x0(u)
    du = 1.0 / M

    # -----------------------------------------------------------------------
    # Full kernel
    # -----------------------------------------------------------------------
    print("Building full kernel W = W_blk + W_sm ...", flush=True)
    W_blk = build_block_kernel(u, B_MATRIX)          # (M, M)
    W_sm_full = build_smooth_periodic_kernel(u)        # (M, M)
    W_full = W_blk + W_sm_full

    print("Running GraphonSolver (full kernel) ...", flush=True)
    t0 = time.time()
    sol_full = GraphonSolver(
        x0=x0, W=W_full, mu=mu, r=r, T=T, dt=dt, ell=hard_threshold
    ).solve()
    print(f"  Done in {time.time() - t0:.1f}s", flush=True)

    X_full = sol_full["X"]          # (n_steps+1, M)
    h_full = sol_full["h"]          # (n_steps+1,)
    t_grid = sol_full["t_grid"]

    # -----------------------------------------------------------------------
    # Fourier-truncated approximations
    # -----------------------------------------------------------------------
    rows = []
    h_approx_dict = {}

    for M_modes in M_MODES_LIST:
        print(f"\nM_modes = {M_modes}", flush=True)

        # Build approximate smooth kernel and full approximate kernel
        W_sm_approx = truncate_smooth_kernel(M, M_modes)
        W_approx = W_blk + W_sm_approx

        # Kernel error
        k_linf = kernel_linf(W_approx, W_full)
        print(f"  kernel_linf = {k_linf:.4e}", flush=True)

        # Solve dynamics
        t1 = time.time()
        sol_approx = GraphonSolver(
            x0=x0, W=W_approx, mu=mu, r=r, T=T, dt=dt, ell=hard_threshold
        ).solve()
        print(f"  Solver done in {time.time() - t1:.1f}s", flush=True)

        X_approx = sol_approx["X"]
        h_approx = sol_approx["h"]
        h_approx_dict[M_modes] = h_approx

        # Path errors
        state_l1 = sup_l1_error(X_approx, X_full, du)
        h_err = sup_error(h_approx, h_full)
        term_thresh = float(h_approx[-1])

        print(
            f"  state_L1 = {state_l1:.4e}  "
            f"h_error = {h_err:.4e}  "
            f"terminal_thresh = {term_thresh:.6f}",
            flush=True,
        )

        rows.append(
            {
                "M_modes": M_modes,
                "kernel_linf": k_linf,
                "state_L1": state_l1,
                "h_error": h_err,
                "terminal_thresh": term_thresh,
            }
        )

    # -----------------------------------------------------------------------
    # Print summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"{'M_modes':>8}  {'kernel_linf':>14}  {'state_L1':>14}  {'h_error':>14}  {'term_thresh':>12}")
    print("-" * 72)
    for row in rows:
        print(
            f"{row['M_modes']:>8d}  "
            f"{row['kernel_linf']:>14.4e}  "
            f"{row['state_L1']:>14.4e}  "
            f"{row['h_error']:>14.4e}  "
            f"{row['terminal_thresh']:>12.6f}"
        )
    print("=" * 72)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    # 1. Error vs M_modes (log scale)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    modes_arr = [r["M_modes"] for r in rows]
    k_linf_arr = [r["kernel_linf"] for r in rows]
    state_l1_arr = [r["state_L1"] for r in rows]
    h_err_arr = [r["h_error"] for r in rows]

    ax = axes[0]
    ax.semilogy(modes_arr, k_linf_arr, "o-", label=r"$\|W_M - W\|_\infty$")
    ax.semilogy(modes_arr, state_l1_arr, "s--", label=r"$\sup_t\|X_M - X\|_{L^1}$")
    ax.semilogy(modes_arr, h_err_arr, "^:", label=r"$\sup_t|h_M - h|$")
    ax.set_xlabel("Retained Fourier modes $M$")
    ax.set_ylabel("Error")
    ax.set_title("Exp 5: Fourier truncation errors vs modes")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)

    # 2. h(t) paths
    ax2 = axes[1]
    ax2.plot(t_grid, h_full, "k-", lw=2, label="Full kernel")
    styles = ["--", "-.", ":", "-", "--"]
    for i, M_modes in enumerate([1, 2, 8, 16]):
        ax2.plot(
            t_grid,
            h_approx_dict[M_modes],
            styles[i],
            label=f"$M={M_modes}$ modes",
        )
    ax2.set_xlabel("Time $t$")
    ax2.set_ylabel("Threshold fraction $h(t)$")
    ax2.set_title("Exp 5: $h(t)$ paths")
    ax2.legend()
    ax2.grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp5_errors.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved: {plot_path}")

    # -----------------------------------------------------------------------
    # Save results JSON
    # -----------------------------------------------------------------------
    output = {
        "experiment": "exp5_structure_preserving",
        "parameters": {
            "M": M, "r": r, "mu": mu, "T": T, "dt": dt,
            "B_matrix": B_MATRIX.tolist(),
            "M_modes_list": M_MODES_LIST,
        },
        "results": rows,
    }
    json_path = os.path.join(RESULTS_DIR, "exp5_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved: {json_path}")

    return output


if __name__ == "__main__":
    run_exp5()
