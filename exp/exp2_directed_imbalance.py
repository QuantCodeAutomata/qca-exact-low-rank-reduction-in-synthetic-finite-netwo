"""
Experiment 2: Directed imbalance in a two-group rank-one network.

Shows how asymmetric exposures (a_g != b_g) combined with a non-zero
imbalance coefficient r split the default fractions of the two groups.

Setup:
  - Two groups, K=1 rank.
  - Group 1: high receiver (a=2.0) / low sender (b=0.6)  → Lambda_1 > 0
  - Group 2: low receiver (a=0.6) / high sender (b=2.0)  → Lambda_2 < 0
  - Compares r=0 (no imbalance) with r=0.05 (directed imbalance).

Key analytical values (r=0.05):
    abar = bbar = 0.5*2.0 + 0.5*0.6 = 1.3
    Lambda_1 =  r * (2.0 - 0.6) * 1.3 =  0.091
    Lambda_2 =  r * (0.6 - 2.0) * 1.3 = -0.091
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
G = 2
K = 1
p = np.array([0.5, 0.5])
a_grp = np.array([[2.0], [0.6]])   # (G, K)
b_grp = np.array([[0.6], [2.0]])   # (G, K)
m_grp = np.array([0.50, 0.45])
sigma_grp = np.array([0.18, 0.18])
mu = 0.0
T = 2.5
N_EVAL = 2501   # ODE evaluation grid points (n_eval ~ T/1e-3 + 1)


# ---------------------------------------------------------------------------
# Lambda verification
# ---------------------------------------------------------------------------

def verify_lambda(r: float = 0.05) -> np.ndarray:
    """Compute per-group imbalance and assert analytical values for r=0.05."""
    Lambda = compute_group_imbalance(a_grp, b_grp, p, r)

    if abs(r - 0.05) < 1e-15:
        # abar = bbar = 0.5*2.0 + 0.5*0.6 = 1.3
        # Lambda_g = (r/K) * (a_{g,0} * bbar_0 - b_{g,0} * abar_0)
        # Lambda_1 = 0.05 * (2.0*1.3 - 0.6*1.3) = 0.05 * 1.82 = 0.091
        # Lambda_2 = 0.05 * (0.6*1.3 - 2.0*1.3) = 0.05 * (-1.82) = -0.091
        assert abs(Lambda[0] - 0.091) < 1e-10, (
            f"Lambda[0] = {Lambda[0]:.15f}, expected 0.091"
        )
        assert abs(Lambda[1] + 0.091) < 1e-10, (
            f"Lambda[1] = {Lambda[1]:.15f}, expected -0.091"
        )

    return Lambda


# ---------------------------------------------------------------------------
# ODE solve for a given r
# ---------------------------------------------------------------------------

def solve_for_r(r: float) -> dict:
    """Solve deterministic ODE and return enriched result dict."""
    sol = solve_deterministic_limit(
        p, m_grp, sigma_grp, a_grp, b_grp,
        mu=mu, r=r, T=T, n_eval=N_EVAL,
    )
    # sol["h_g"] has shape (n_eval, G); sol["h"] shape (n_eval,)
    h1 = sol["h_g"][:, 0]
    h2 = sol["h_g"][:, 1]
    h  = sol["h"]
    t  = sol["t_grid"]

    max_gap = float(np.max(np.abs(h1 - h2)))

    return {
        "t_grid":          t,
        "beta":            sol["beta"],
        "h":               h,
        "h_g":             sol["h_g"],
        "h1":              h1,
        "h2":              h2,
        "Lambda":          sol["Lambda"],
        "h1_terminal":     float(h1[-1]),
        "h2_terminal":     float(h2[-1]),
        "h_terminal":      float(h[-1]),
        "max_intergroup_gap": max_gap,
    }


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def make_plot(sol_r0: dict, sol_r05: dict, outpath: Path) -> None:
    """Side-by-side subplots: group threshold fractions for r=0 and r=0.05."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    _GROUP_COLORS = ["#1f77b4", "#d62728"]   # blue=group1, red=group2
    _LABELS = ["Group 1 ($a=2.0, b=0.6$)", "Group 2 ($a=0.6, b=2.0$)"]

    for ax, sol, r_label in zip(
        axes,
        [sol_r0, sol_r05],
        ["$r = 0$ (no imbalance)", "$r = 0.05$ (directed imbalance)"],
    ):
        t = sol["t_grid"]

        for g, (color, lbl) in enumerate(zip(_GROUP_COLORS, _LABELS)):
            ax.plot(t, sol["h_g"][:, g], color=color, lw=2.0, label=lbl)

        ax.plot(t, sol["h"], "k--", lw=1.8, label="Aggregate $h(t)$")

        ax.set_xlabel("$t$", fontsize=12)
        ax.set_ylabel("Threshold fraction $h_g(t)$", fontsize=12)
        ax.set_title(r_label, fontsize=13)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Two-group rank-1 network: effect of directed imbalance",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_exp() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Experiment 2: Directed Imbalance in Two-Group Rank-1 Network")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Verify analytical Lambda values
    # ------------------------------------------------------------------
    print("\n[1] Verifying Lambda values for r=0.05 ...")
    Lambda_r0   = verify_lambda(r=0.0)
    Lambda_r05  = verify_lambda(r=0.05)
    print(f"    Lambda (r=0  ) = {Lambda_r0.tolist()}")
    print(f"    Lambda (r=0.05) = {Lambda_r05.tolist()}")
    print(f"    Lambda[0] = {Lambda_r05[0]:.6f}  (expected  0.091)")
    print(f"    Lambda[1] = {Lambda_r05[1]:.6f}  (expected -0.091)")

    # ------------------------------------------------------------------
    # Solve deterministic ODE for r=0 and r=0.05
    # ------------------------------------------------------------------
    print("\n[2] Solving deterministic ODE ...")
    sol_r0  = solve_for_r(r=0.0)
    sol_r05 = solve_for_r(r=0.05)

    for label, sol in [("r=0.00", sol_r0), ("r=0.05", sol_r05)]:
        print(
            f"    {label}:  h1(T)={sol['h1_terminal']:.4f}  "
            f"h2(T)={sol['h2_terminal']:.4f}  "
            f"h(T)={sol['h_terminal']:.4f}  "
            f"max|h1-h2|={sol['max_intergroup_gap']:.4f}"
        )

    # Change in inter-group gap due to imbalance
    gap_r0  = sol_r0["max_intergroup_gap"]
    gap_r05 = sol_r05["max_intergroup_gap"]
    print(f"\n    Max inter-group gap increase: {gap_r05 - gap_r0:.4f}")

    # ------------------------------------------------------------------
    # Save results JSON
    # ------------------------------------------------------------------
    results = {
        "scenario": {
            "G": G, "K": K, "mu": mu, "T": T,
            "p": p.tolist(),
            "a": a_grp.tolist(),
            "b": b_grp.tolist(),
            "m": m_grp.tolist(),
            "sigma": sigma_grp.tolist(),
        },
        "r0": {
            "r": 0.0,
            "Lambda": Lambda_r0.tolist(),
            "h1_terminal":       sol_r0["h1_terminal"],
            "h2_terminal":       sol_r0["h2_terminal"],
            "h_terminal":        sol_r0["h_terminal"],
            "max_intergroup_gap": sol_r0["max_intergroup_gap"],
        },
        "r005": {
            "r": 0.05,
            "Lambda": Lambda_r05.tolist(),
            "h1_terminal":       sol_r05["h1_terminal"],
            "h2_terminal":       sol_r05["h2_terminal"],
            "h_terminal":        sol_r05["h_terminal"],
            "max_intergroup_gap": sol_r05["max_intergroup_gap"],
        },
    }

    json_path = RESULTS_DIR / "exp2_results.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nResults saved  -> {json_path}")

    # ------------------------------------------------------------------
    # Generate plot
    # ------------------------------------------------------------------
    print("\nGenerating plot ...")
    make_plot(sol_r0, sol_r05, RESULTS_DIR / "exp2_imbalance.png")
    print("  saved exp2_imbalance.png")

    print("\n" + "=" * 60)
    print("Experiment 2 complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_exp()
