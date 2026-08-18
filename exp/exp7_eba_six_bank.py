"""
Experiment 7: EBA six-bank empirical sovereign-factor construction.

N=6 banks  |  K=4 sovereigns (France, Germany, Italy, Netherlands)
c_E=0.30, lambda_E=c_E/K=0.075, eps=0.05, mu=0, r=0, T=3, dt=1e-3
Stress: x_* = 0.40, eta=[0.35, 0.15, 0.45, 0.05]
Loss: negative_side_ramp(x, eps=0.05)
"""
import sys
import os
import json
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eba_data import (
    load_eba_six_bank,
    clean_holdings,
    build_factor_loadings,
    build_factor_loadings_full_book,
    verify_row_mean_identity,
)
from src.solvers import DirectSolver, ReducedSolver
from src.loss import negative_side_ramp
from src.metrics import path_max_abs, kernel_frobenius

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N = 6
K = 4
c_E = 0.30
lambda_E = c_E / K           # 0.075
eps = 0.05
mu = 0.0
r = 0.0
T = 3.0
dt = 1e-3
x_star = 0.40
eta = np.array([0.35, 0.15, 0.45, 0.05])   # (France, Germany, Italy, Netherlands)

ell = lambda x: negative_side_ramp(x, eps=eps)


# ---------------------------------------------------------------------------
# Helper: run dynamics with a given exposure matrix E
# ---------------------------------------------------------------------------
def _run_direct(x0: np.ndarray, E: np.ndarray) -> dict:
    return DirectSolver(x0, E, mu=mu, T=T, dt=dt, ell=ell).solve()


def _run_reduced(x0: np.ndarray, A_scaled: np.ndarray, B: np.ndarray) -> dict:
    """ReducedSolver with A already pre-multiplied by lambda_E."""
    return ReducedSolver(x0, A_scaled, B, mu=mu, T=T, dt=dt, ell=ell).solve()


# ---------------------------------------------------------------------------
# 1–5. Load data and build initial conditions
# ---------------------------------------------------------------------------
print("Loading EBA six-bank holdings …")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    df = load_eba_six_bank()
    holdings = clean_holdings(df)

A, B, E = build_factor_loadings(holdings, lambda_E=lambda_E)

# Row mean of E equals lambda_E / K (not lambda_E) — see identity derivation
assert verify_row_mean_identity(E, lambda_E=lambda_E / K), (
    "Row-mean identity failed: E row means should equal lambda_E/K."
)

# Scenario buffers: x_i = x_* - sum_k eta_k * A[i,k]
x0 = x_star - A @ eta

print(f"  Banks : {list(holdings.index)}")
print(f"  x0    : {np.round(x0, 4)}")

# ---------------------------------------------------------------------------
# 6. DirectSolver baseline
# ---------------------------------------------------------------------------
print("\n[1/5] Running DirectSolver (baseline) …")
sol_d = _run_direct(x0, E)

# ---------------------------------------------------------------------------
# 7. ReducedSolver (pass lambda_E * A so dynamics are identical)
# ---------------------------------------------------------------------------
print("[2/5] Running ReducedSolver (baseline) …")
sol_r = _run_reduced(x0, lambda_E * A, B)

# ---------------------------------------------------------------------------
# 8. Max absolute discrepancy
# ---------------------------------------------------------------------------
discrepancy = path_max_abs(sol_d["X"], sol_r["X"])
print(f"  Max |X_direct - X_reduced| = {discrepancy:.3e}   (should be < 1e-9)")

terminal_distress_baseline = float(np.mean(ell(sol_d["X"][-1])))
terminal_fraction_baseline = float(np.mean(sol_d["X"][-1] <= 0.0))
print(f"  Terminal mean distress   = {terminal_distress_baseline:.4f}")
print(f"  Terminal threshold frac  = {terminal_fraction_baseline:.4f}  "
      f"({int(terminal_fraction_baseline*N)}/{N})")

# ---------------------------------------------------------------------------
# 9. Alternative denominator check (full book = row sums over selected 4)
# ---------------------------------------------------------------------------
print("\n[3/5] Alternative denominator check …")
full_book = holdings.sum(axis=1)
A_alt, B_alt, E_alt = build_factor_loadings_full_book(
    holdings, full_book, lambda_E=lambda_E
)
sol_alt = _run_direct(x0, E_alt)
terminal_distress_alt = float(np.mean(ell(sol_alt["X"][-1])))
terminal_fraction_alt = float(np.mean(sol_alt["X"][-1] <= 0.0))
print(f"  Alt denominator – terminal distress  = {terminal_distress_alt:.4f}")
print(f"  Alt denominator – threshold fraction = {terminal_fraction_alt:.4f}")

# ---------------------------------------------------------------------------
# 10. Intensity sensitivity: c_E multipliers {0.5, 1.0, 2.0}
# ---------------------------------------------------------------------------
print("\n[4/5] Intensity sensitivity …")
multipliers = [0.5, 1.0, 2.0]
sensitivity_results = []

for mult in multipliers:
    lam = lambda_E * mult
    E_m = lam * (A @ B.T) / K        # same A, B; only lambda_E changes
    sol_m = _run_direct(x0, E_m)
    td = float(np.mean(ell(sol_m["X"][-1])))
    tf = float(np.mean(sol_m["X"][-1] <= 0.0))
    n_below = int(np.sum(sol_m["X"][-1] <= 0.0))
    print(f"  {mult:.1f}x  lambda_E={lam:.4f}  "
          f"terminal_distress={td:.4f}  threshold_frac={n_below}/{N}")
    sensitivity_results.append({
        "multiplier": mult,
        "lambda_E": lam,
        "terminal_distress": td,
        "terminal_threshold_fraction": tf,
        "n_below_threshold": n_below,
    })

# ---------------------------------------------------------------------------
# 11. SVD comparison (q = 1, 2, 3)
# ---------------------------------------------------------------------------
print("\n[5/5] SVD comparison …")
U, s, Vt = np.linalg.svd(E)
svd_results = []

for q in [1, 2, 3]:
    E_q = U[:, :q] @ np.diag(s[:q]) @ Vt[:q, :]
    sol_q = _run_direct(x0, E_q)
    frob_err = kernel_frobenius(E_q, E, relative=True)
    td_q = float(np.mean(ell(sol_q["X"][-1])))
    tf_q = float(np.mean(sol_q["X"][-1] <= 0.0))
    n_neg_q = int(np.sum(E_q < 0))
    print(f"  q={q}  Frob err={frob_err:.4f}  "
          f"distress={td_q:.4f}  frac={tf_q:.2f}  neg_entries={n_neg_q}")
    svd_results.append({
        "rank": q,
        "frobenius_relative_error": frob_err,
        "terminal_distress": td_q,
        "terminal_threshold_fraction": tf_q,
        "n_negative_entries": n_neg_q,
    })

# Full-rank singular values
print(f"  Singular values: {np.round(s, 6)}")

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
results = {
    "experiment": "exp7_eba_six_bank",
    "parameters": {
        "N": N, "K": K, "c_E": c_E, "lambda_E": lambda_E,
        "eps": eps, "mu": mu, "r": r, "T": T, "dt": dt,
        "x_star": x_star, "eta": eta.tolist(),
    },
    "baseline": {
        "x0": x0.tolist(),
        "discrepancy_direct_reduced": discrepancy,
        "terminal_distress": terminal_distress_baseline,
        "terminal_threshold_fraction": terminal_fraction_baseline,
    },
    "alternative_denominator": {
        "terminal_distress": terminal_distress_alt,
        "terminal_threshold_fraction": terminal_fraction_alt,
    },
    "sensitivity": sensitivity_results,
    "svd": svd_results,
    "singular_values": s.tolist(),
}

out_path = os.path.join(RESULTS_DIR, "exp7_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_path}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
t_grid = sol_d["t_grid"]

# -- h(t) comparison: direct vs reduced ------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t_grid, sol_d["h"], label="Direct (full E)", linewidth=2)
ax.plot(t_grid, sol_r["h"], "--", label="Reduced (K=4 factors)", linewidth=1.5)
ax.set_xlabel("Time $t$")
ax.set_ylabel("Mean smoothed distress $h(t)$")
ax.set_title("Exp 7 – Direct vs Reduced: $h(t)$ comparison")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp7_h_comparison.png"), dpi=150)
plt.close()

# -- Distress sensitivity --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
mults = [r["multiplier"] for r in sensitivity_results]
td_vals = [r["terminal_distress"] for r in sensitivity_results]
tf_vals = [r["terminal_threshold_fraction"] for r in sensitivity_results]

axes[0].bar([str(m) + "×" for m in mults], td_vals, color=["steelblue", "orange", "green"])
axes[0].set_xlabel("$c_E$ multiplier")
axes[0].set_ylabel("Terminal mean distress")
axes[0].set_title("Intensity sensitivity – terminal distress")
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar([str(m) + "×" for m in mults], tf_vals, color=["steelblue", "orange", "green"])
axes[1].set_xlabel("$c_E$ multiplier")
axes[1].set_ylabel("Terminal threshold fraction")
axes[1].set_title("Intensity sensitivity – threshold fraction")
axes[1].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp7_distress_sensitivity.png"), dpi=150)
plt.close()

# -- SVD errors ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
qs = [r["rank"] for r in svd_results]
errs = [r["frobenius_relative_error"] for r in svd_results]
ax.semilogy(qs, errs, "o-", linewidth=2, markersize=8)
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("SVD rank $q$")
ax.set_ylabel("Relative Frobenius error $\\|E - E_q\\|_F / \\|E\\|_F$")
ax.set_title("Exp 7 – SVD approximation errors")
ax.set_xticks(qs)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp7_svd_errors.png"), dpi=150)
plt.close()

print("Plots saved to results/exp7_*.png")
print("\nExp 7 complete.")
