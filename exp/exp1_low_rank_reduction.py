"""
Experiment 1: Exact low-rank reduction in synthetic finite networks.

Demonstrates:
  - Algebraic equivalence of DirectSolver and ReducedSolver (machine-precision
    identical paths when E = (1/K) A B^T).
  - Convergence of the finite-N threshold fraction h^N(t) to the deterministic
    grouped-Gaussian limit h_det(t) as N grows.
  - Timestep sensitivity of the Euler scheme.
  - Monte Carlo variability over i.i.d.-sampled initial conditions.
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loss import positive_side_ramp, hard_threshold
from src.solvers import DirectSolver, ReducedSolver
from src.deterministic import (
    solve_deterministic_limit,
    build_quantile_matched_initial,
    compute_group_imbalance,
)
from src.kernels import build_factorized_kernel
from src.metrics import sup_error, sup_l1_error, path_max_abs, wasserstein1_1d

RESULTS_DIR = Path(__file__).parent.parent / "results"

# ---------------------------------------------------------------------------
# Scenario parameters
# ---------------------------------------------------------------------------
G = 3
K = 2
p = np.array([0.4, 0.35, 0.25])
m_grp = np.array([0.30, 0.20, 0.10])
sigma_grp = np.array([0.12, 0.15, 0.10])
a_grp = np.array([[1.5, 0.8], [1.0, 1.2], [0.6, 1.8]])   # (G, K)
b_grp = np.array([[0.8, 1.5], [1.2, 1.0], [1.8, 0.6]])   # (G, K)
mu = 0.0
r = 0.0
T = 1.5
DT_DEFAULT = 5e-4
EPS_RAMP = 0.02


def ell(x: np.ndarray) -> np.ndarray:
    return positive_side_ramp(x, EPS_RAMP)


# ---------------------------------------------------------------------------
# Network builder
# ---------------------------------------------------------------------------

def build_finite_network(
    N: int,
    rng: np.random.Generator | None = None,
    random_types: bool = False,
) -> tuple:
    """Build finite-N network arrays.

    Args:
        N:            Number of institutions.
        rng:          Random generator (required when random_types=True).
        random_types: If True sample group labels and initial states i.i.d.;
                      otherwise use quantile-matched deterministic initial states.

    Returns:
        x0, labels, A, B, E, Lambda_inst
    """
    if random_types:
        labels = rng.choice(G, size=N, p=p)
        x0 = m_grp[labels] + sigma_grp[labels] * rng.standard_normal(N)
    else:
        x0, labels = build_quantile_matched_initial(p, m_grp, sigma_grp, N)

    # Factor loadings: each institution inherits its group's row
    A = a_grp[labels]   # (N, K)
    B = b_grp[labels]   # (N, K)

    # Exposure matrix E = (1/K) A B^T
    E = build_factorized_kernel(A, B)

    # Verify factorized structure
    err_E = np.max(np.abs(E - (A @ B.T) / K))
    assert err_E < 1e-12, f"Factorization error: {err_E:.2e}"

    # Per-institution imbalance:
    #   Lambda_i = (r/K) sum_k (A[i,k]*bbar_k - B[i,k]*abar_k)
    # Use theoretical group Lambda expanded by labels (exact for quantile-matched;
    # for random_types use empirical bbar/abar so no systematic bias).
    if random_types:
        bbar = B.mean(axis=0)   # (K,)
        abar = A.mean(axis=0)   # (K,)
        Lambda_inst = (r / K) * np.sum(A * bbar[None, :] - B * abar[None, :], axis=1)
    else:
        Lambda_g = compute_group_imbalance(a_grp, b_grp, p, r)  # (G,)
        Lambda_inst = Lambda_g[labels]                           # (N,)

    return x0, labels, A, B, E, Lambda_inst


# ---------------------------------------------------------------------------
# Single-N comparison: Direct vs Reduced, and vs deterministic limit
# ---------------------------------------------------------------------------

def run_main_comparison(N: int = 400, dt: float = DT_DEFAULT) -> dict:
    """Run DirectSolver and ReducedSolver, compare both to each other and to
    the deterministic limit.

    Returns a dict with solver outputs and key error scalars.
    """
    x0, labels, A, B, E, Lambda_inst = build_finite_network(N)

    direct = DirectSolver(x0, E, mu=mu, Lambda=Lambda_inst, T=T, dt=dt, ell=ell)
    direct_out = direct.solve()

    reduced = ReducedSolver(x0, A, B, mu=mu, Lambda=Lambda_inst, T=T, dt=dt, ell=ell)
    reduced_out = reduced.solve()

    # Exact equivalence check
    err_dr = path_max_abs(direct_out["X"], reduced_out["X"])

    # Deterministic limit on the same time grid
    n_steps = int(round(T / dt))
    det_out = solve_deterministic_limit(
        p, m_grp, sigma_grp, a_grp, b_grp, mu=mu, r=r, T=T, n_eval=n_steps + 1
    )

    # Sup-time error of aggregate threshold fraction
    err_h = sup_error(reduced_out["h"], det_out["h"])

    return {
        "direct_out": direct_out,
        "reduced_out": reduced_out,
        "det_out": det_out,
        "err_direct_reduced": float(err_dr),
        "err_h_N_vs_det": float(err_h),
    }


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

def convergence_study(
    N_values: list[int] | None = None,
    dt: float = DT_DEFAULT,
) -> tuple[dict, dict, dict]:
    """Compute sup_t |h^N - h_det| for each N.

    Returns:
        errors:   {N: float}
        h_paths:  {N: {"t_grid": list, "h": list}}
        det_out:  deterministic solution dict
    """
    if N_values is None:
        N_values = [100, 200, 400, 800, 1600]

    n_steps = int(round(T / dt))
    det_out = solve_deterministic_limit(
        p, m_grp, sigma_grp, a_grp, b_grp, mu=mu, r=r, T=T, n_eval=n_steps + 1
    )
    h_det = det_out["h"]
    t_det = det_out["t_grid"]

    errors: dict[int, float] = {}
    h_paths: dict[int, dict] = {}

    for N in N_values:
        x0, _, A, B, _, Lambda_inst = build_finite_network(N)
        sol = ReducedSolver(
            x0, A, B, mu=mu, Lambda=Lambda_inst, T=T, dt=dt, ell=ell
        ).solve()

        h_N = sol["h"]
        t_N = sol["t_grid"]
        # Align: interpolate deterministic onto reduced solver's grid
        h_det_on_N = np.interp(t_N, t_det, h_det)
        errors[N] = float(sup_error(h_N, h_det_on_N))
        h_paths[N] = {"t_grid": t_N.tolist(), "h": h_N.tolist()}

    return errors, h_paths, det_out


# ---------------------------------------------------------------------------
# Timestep sensitivity
# ---------------------------------------------------------------------------

def timestep_check(N: int = 400) -> dict:
    """Run ReducedSolver at dt=5e-4 and dt=2.5e-4, report sup-time h difference."""
    x0, _, A, B, _, Lambda_inst = build_finite_network(N)

    dt_coarse = DT_DEFAULT       # 5e-4
    dt_fine = DT_DEFAULT / 2.0  # 2.5e-4

    out_c = ReducedSolver(x0, A, B, mu=mu, Lambda=Lambda_inst, T=T, dt=dt_coarse, ell=ell).solve()
    out_f = ReducedSolver(x0, A, B, mu=mu, Lambda=Lambda_inst, T=T, dt=dt_fine,   ell=ell).solve()

    # Interpolate fine solution onto coarse grid
    h_f_on_c = np.interp(out_c["t_grid"], out_f["t_grid"], out_f["h"])
    err = float(sup_error(out_c["h"], h_f_on_c))

    return {
        "dt_coarse": dt_coarse,
        "dt_fine": dt_fine,
        "dt_error": err,
        "h_coarse": out_c["h"].tolist(),
        "t_coarse": out_c["t_grid"].tolist(),
        "h_fine":   out_f["h"].tolist(),
        "t_fine":   out_f["t_grid"].tolist(),
    }


# ---------------------------------------------------------------------------
# Monte Carlo study
# ---------------------------------------------------------------------------

def monte_carlo(N: int = 400, n_reps: int = 10, seed: int = 42) -> dict:
    """Repeat with i.i.d.-sampled types; report mean/std of sup_t|h^N - h_det|."""
    rng = np.random.default_rng(seed)

    n_steps = int(round(T / DT_DEFAULT))
    det_out = solve_deterministic_limit(
        p, m_grp, sigma_grp, a_grp, b_grp, mu=mu, r=r, T=T, n_eval=n_steps + 1
    )
    h_det = det_out["h"]
    t_det = det_out["t_grid"]

    errors = []
    for _ in range(n_reps):
        x0, _, A, B, _, Lambda_inst = build_finite_network(N, rng=rng, random_types=True)
        sol = ReducedSolver(
            x0, A, B, mu=mu, Lambda=Lambda_inst, T=T, dt=DT_DEFAULT, ell=ell
        ).solve()
        h_N = sol["h"]
        t_N = sol["t_grid"]
        h_det_aligned = np.interp(t_N, t_det, h_det)
        errors.append(float(sup_error(h_N, h_det_aligned)))

    return {
        "N": N,
        "n_reps": n_reps,
        "errors": errors,
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors)),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_h_paths(det_out: dict, h_paths: dict, outpath: Path) -> None:
    """Finite-N h(t) paths vs deterministic limit for multiple N values."""
    fig, ax = plt.subplots(figsize=(8, 5))

    N_list = sorted(h_paths)
    cmap = plt.cm.Blues(np.linspace(0.35, 0.90, len(N_list)))

    for color, N in zip(cmap, N_list):
        t = np.array(h_paths[N]["t_grid"])
        h = np.array(h_paths[N]["h"])
        ax.plot(t, h, color=color, lw=1.5, alpha=0.9, label=f"$N={N}$")

    ax.plot(det_out["t_grid"], det_out["h"], "k--", lw=2, label="Deterministic", zorder=5)

    ax.set_xlabel("$t$", fontsize=12)
    ax.set_ylabel("$h(t)$", fontsize=12)
    ax.set_title("Threshold fraction: finite-$N$ vs deterministic limit")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_convergence(errors: dict, outpath: Path) -> None:
    """Log-log convergence plot of sup_t|h^N - h_det| vs N."""
    N_arr = np.array(sorted(errors), dtype=float)
    err_arr = np.array([errors[int(N)] for N in N_arr])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(N_arr, err_arr, "o-", color="steelblue", lw=2, ms=8, label="Experiment")

    # O(N^{-1/2}) reference line anchored at smallest N
    ref = err_arr[0] * (N_arr[0] / N_arr) ** 0.5
    ax.loglog(N_arr, ref, "k--", lw=1.2, alpha=0.6, label=r"$N^{-1/2}$ reference")

    ax.set_xlabel("$N$", fontsize=12)
    ax.set_ylabel(r"$\sup_t\,|h^N - h_{\rm det}|$", fontsize=12)
    ax.set_title("Convergence to deterministic limit")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_direct_vs_reduced(direct_out: dict, reduced_out: dict, outpath: Path) -> None:
    """h(t) for Direct vs Reduced (should overlap); residual on log scale."""
    t = direct_out["t_grid"]
    h_dir = direct_out["h"]
    h_red = reduced_out["h"]
    residual = np.abs(h_dir - h_red)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(t, h_dir, "b-",  lw=2.5, label="Direct",   alpha=0.8)
    ax.plot(t, h_red, "r--", lw=1.5, label="Reduced",  alpha=0.9)
    ax.set_xlabel("$t$", fontsize=12)
    ax.set_ylabel("$h(t)$", fontsize=12)
    ax.set_title("Threshold fraction: Direct vs Reduced")
    ax.legend(fontsize=10)

    ax = axes[1]
    ax.semilogy(t, residual + 1e-20, "k-", lw=1.5)
    ax.set_xlabel("$t$", fontsize=12)
    ax.set_ylabel(r"$|h_{\rm dir}(t) - h_{\rm red}(t)|$", fontsize=12)
    ax.set_title("Absolute residual (Direct $-$ Reduced)")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_exp() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Experiment 1: Exact Low-Rank Reduction")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Main comparison: Direct == Reduced, and h^N vs h_det (N=400)
    # ------------------------------------------------------------------
    print("\n[1] Main run  (N=400, dt=5e-4) ...")
    main = run_main_comparison(N=400, dt=DT_DEFAULT)
    print(f"    Direct vs Reduced path error : {main['err_direct_reduced']:.2e}  (should be ~0)")
    print(f"    h^N vs h_det  sup_error      : {main['err_h_N_vs_det']:.6f}")

    # ------------------------------------------------------------------
    # 2. Convergence study  N in [100, 200, 400, 800, 1600]
    # ------------------------------------------------------------------
    print("\n[2] Convergence study ...")
    conv_errors, h_paths, det_out = convergence_study([100, 200, 400, 800, 1600])
    for N in sorted(conv_errors):
        print(f"    N={N:5d}  sup_error = {conv_errors[N]:.6f}")

    # ------------------------------------------------------------------
    # 3. Timestep check  dt=5e-4 vs dt=2.5e-4
    # ------------------------------------------------------------------
    print("\n[3] Timestep check (N=400) ...")
    ts = timestep_check(N=400)
    print(f"    sup_t|h(dt=5e-4) - h(dt=2.5e-4)| = {ts['dt_error']:.4e}")

    # ------------------------------------------------------------------
    # 4. Monte Carlo  10 replications, N=400, i.i.d. types
    # ------------------------------------------------------------------
    print("\n[4] Monte Carlo (N=400, 10 reps) ...")
    mc = monte_carlo(N=400, n_reps=10, seed=42)
    print(f"    mean sup_error = {mc['mean']:.6f}")
    print(f"    std  sup_error = {mc['std']:.6f}")

    # ------------------------------------------------------------------
    # Save results JSON
    # ------------------------------------------------------------------
    results = {
        "scenario": {
            "G": G, "K": K, "mu": mu, "r": r, "T": T, "dt_default": DT_DEFAULT,
            "p": p.tolist(), "m": m_grp.tolist(), "sigma": sigma_grp.tolist(),
            "a": a_grp.tolist(), "b": b_grp.tolist(),
        },
        "main": {
            "N": 400,
            "err_direct_reduced": main["err_direct_reduced"],
            "err_h_N_vs_det": main["err_h_N_vs_det"],
        },
        "convergence": {
            "N_values": sorted(conv_errors.keys()),
            "errors": [conv_errors[N] for N in sorted(conv_errors.keys())],
        },
        "timestep_check": {
            "dt_coarse": ts["dt_coarse"],
            "dt_fine":   ts["dt_fine"],
            "dt_error":  ts["dt_error"],
        },
        "monte_carlo": mc,
    }

    json_path = RESULTS_DIR / "exp1_results.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nResults saved  -> {json_path}")

    # ------------------------------------------------------------------
    # Generate plots
    # ------------------------------------------------------------------
    print("\nGenerating plots ...")

    plot_h_paths(det_out, h_paths, RESULTS_DIR / "exp1_h_paths.png")
    print("  saved exp1_h_paths.png")

    plot_convergence(conv_errors, RESULTS_DIR / "exp1_convergence.png")
    print("  saved exp1_convergence.png")

    plot_direct_vs_reduced(
        main["direct_out"], main["reduced_out"],
        RESULTS_DIR / "exp1_direct_vs_reduced.png",
    )
    print("  saved exp1_direct_vs_reduced.png")

    print("\n" + "=" * 60)
    print("Experiment 1 complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_exp()
