"""
Experiment 8: EBA 116-institution full-sample study.

N=116 banks  |  K=38 sovereigns (4 main + 34 others)
lambda_E=0.075, eps=0.05, mu=0, r=0, T=3, dt=1e-3
Stress: x_*=0.40, eta nonzero only on France(0.35), Germany(0.15),
        Italy(0.45), Netherlands(0.05)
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
    load_eba_full_sample,
    clean_holdings,
    build_factor_loadings,
    verify_row_mean_identity,
)
from src.solvers import DirectSolver, ReducedSolver
from src.loss import negative_side_ramp
from src.metrics import path_max_abs, kernel_frobenius, wasserstein1_1d

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
lambda_E = 0.075
eps = 0.05
mu = 0.0
T = 3.0
dt = 1e-3
x_star = 0.40

ell = lambda x: negative_side_ramp(x, eps=eps)

# Stress vector: nonzero only for France(0), Germany(1), Italy(2), Netherlands(3)
ETA_MAIN = np.array([0.35, 0.15, 0.45, 0.05])   # for 4 main sovereigns

# ---------------------------------------------------------------------------
# 1–3. Load data and build factor loadings
# ---------------------------------------------------------------------------
print("Loading EBA full-sample 116-institution holdings …")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    df = load_eba_full_sample()
    holdings = clean_holdings(df)

N_full, K_full = holdings.shape
print(f"  Shape: {N_full} banks × {K_full} sovereigns")

A, B, E = build_factor_loadings(holdings, lambda_E=lambda_E)

# Verify row-mean identity: row mean of E = lambda_E / K
assert verify_row_mean_identity(E, lambda_E=lambda_E / K_full), (
    "Row-mean identity failed."
)
print(f"  Row-mean identity holds: E.mean(axis=1) ≈ {lambda_E/K_full:.6f}")

# ---------------------------------------------------------------------------
# 4. Build scenario buffers
# ---------------------------------------------------------------------------
# eta has K_full entries, nonzero only on first 4 (France, Germany, Italy, NL)
eta_full = np.zeros(K_full)
eta_full[:4] = ETA_MAIN
x0 = x_star - A @ eta_full

n_initially_below = int(np.sum(x0 <= 0.0))
n_in_band = int(np.sum((x0 > 0.0) & (x0 < eps)))
print(f"  x0 range: [{x0.min():.4f}, {x0.max():.4f}]")
print(f"  Initially below threshold (x0 ≤ 0): {n_initially_below}")
print(f"  Initially in smoothing band (0 < x0 < eps): {n_in_band}")

# ---------------------------------------------------------------------------
# 5. DirectSolver (116-dimensional)
# ---------------------------------------------------------------------------
print("\n[1/6] Running 116-bank DirectSolver …")
sol_direct = DirectSolver(x0, E, mu=mu, T=T, dt=dt, ell=ell).solve()

terminal_distress_direct = float(np.mean(ell(sol_direct["X"][-1])))
terminal_fraction_direct = float(np.mean(sol_direct["X"][-1] <= 0.0))
print(f"  Terminal mean distress   = {terminal_distress_direct:.4f}")
print(f"  Terminal threshold frac  = {terminal_fraction_direct:.4f}")

# ---------------------------------------------------------------------------
# 6. ReducedSolver (38-factor, lambda_E*A passed for exact equivalence)
# ---------------------------------------------------------------------------
print("[2/6] Running 38-factor ReducedSolver …")
sol_reduced = ReducedSolver(x0, lambda_E * A, B, mu=mu, T=T, dt=dt, ell=ell).solve()

discrepancy = path_max_abs(sol_direct["X"], sol_reduced["X"])
terminal_distress_reduced = float(np.mean(ell(sol_reduced["X"][-1])))
print(f"  Max |X_direct - X_reduced| = {discrepancy:.3e}")
print(f"  Reduced terminal distress  = {terminal_distress_reduced:.4f}")

# ---------------------------------------------------------------------------
# 7. Report baseline outputs
# ---------------------------------------------------------------------------
n_below_terminal = int(np.sum(sol_direct["X"][-1] <= 0.0))
n_in_band_terminal = int(np.sum(
    (sol_direct["X"][-1] > 0.0) & (sol_direct["X"][-1] < eps)
))
print(f"  Terminal banks below threshold: {n_below_terminal}/{N_full}")
print(f"  Terminal banks in smoothing band: {n_in_band_terminal}/{N_full}")

# ---------------------------------------------------------------------------
# 8. K=39 robustness check
# ---------------------------------------------------------------------------
print("\n[3/6] K=39 robustness check …")
# For synthetic data with exactly K=38 columns, add a small 'Other' column
# representing aggregated exposure to all non-modelled sovereigns.
# Use 1% of the France column as a proxy 'Other' synthetic exposure.
rng_robust = np.random.default_rng(99)
other_col = rng_robust.uniform(0.0, holdings.iloc[:, 0].max() * 0.01, N_full)
holdings_39 = holdings.copy()
holdings_39["Other"] = other_col
K_39 = holdings_39.shape[1]   # 39

A39, B39, E39 = build_factor_loadings(holdings_39, lambda_E=lambda_E)
eta_39 = np.zeros(K_39)
eta_39[:4] = ETA_MAIN
x0_39 = x_star - A39 @ eta_39

sol_39 = DirectSolver(x0_39, E39, mu=mu, T=T, dt=dt, ell=ell).solve()
td_39 = float(np.mean(ell(sol_39["X"][-1])))
tf_39 = float(np.mean(sol_39["X"][-1] <= 0.0))
delta_td = abs(td_39 - terminal_distress_direct)
print(f"  K=39 terminal distress   = {td_39:.4f}  (K=38: {terminal_distress_direct:.4f})")
print(f"  K=39 threshold fraction  = {tf_39:.4f}")
print(f"  |Δ terminal distress|    = {delta_td:.4f}")

# ---------------------------------------------------------------------------
# 9. SVD analysis
# ---------------------------------------------------------------------------
print("\n[4/6] SVD analysis of 116×116 kernel E …")
U, s_vals, Vt = np.linalg.svd(E)

# Cumulative energy
cum_energy = np.cumsum(s_vals ** 2) / np.sum(s_vals ** 2)
n_modes_90 = int(np.searchsorted(cum_energy, 0.90)) + 1
n_modes_99 = int(np.searchsorted(cum_energy, 0.99)) + 1
print(f"  Modes for 90% cumulative energy: {n_modes_90}")
print(f"  Modes for 99% cumulative energy: {n_modes_99}")
print(f"  Top-5 singular values: {np.round(s_vals[:5], 6)}")

svd_results = []
for q in [1, 2, 4, 8, 12, 16, 24]:
    E_q = U[:, :q] @ np.diag(s_vals[:q]) @ Vt[:q, :]
    sol_q = DirectSolver(x0, E_q, mu=mu, T=T, dt=dt, ell=ell).solve()
    frob_err = kernel_frobenius(E_q, E, relative=True)
    path_err = path_max_abs(sol_q["X"], sol_direct["X"])
    td_q = float(np.mean(ell(sol_q["X"][-1])))
    tf_q = float(np.mean(sol_q["X"][-1] <= 0.0))
    n_neg_q = int(np.sum(E_q < 0))
    print(f"  q={q:3d}  Frob={frob_err:.4f}  path_err={path_err:.4f}  "
          f"distress={td_q:.4f}  frac={tf_q:.4f}  neg={n_neg_q}")
    svd_results.append({
        "rank": q,
        "frobenius_relative_error": frob_err,
        "path_max_abs_error": path_err,
        "terminal_distress": td_q,
        "terminal_threshold_fraction": tf_q,
        "n_negative_entries": n_neg_q,
    })

# ---------------------------------------------------------------------------
# 10. Italian book rescaling
# ---------------------------------------------------------------------------
print("\n[5/6] Italian book rescaling …")
italy_idx = list(holdings.columns).index("Italy")
deltas = [-0.20, -0.10, 0.0, 0.10, 0.20]
X_T_baseline = sol_direct["X"][-1].copy()

italian_results = []
for delta in deltas:
    holdings_sc = holdings.copy()
    holdings_sc.iloc[:, italy_idx] *= (1.0 + delta)
    A_sc, B_sc, E_sc = build_factor_loadings(holdings_sc, lambda_E=lambda_E)
    x0_sc = x_star - A_sc @ eta_full
    sol_sc = DirectSolver(x0_sc, E_sc, mu=mu, T=T, dt=dt, ell=ell).solve()
    X_T_sc = sol_sc["X"][-1]
    td_sc = float(np.mean(ell(X_T_sc)))
    tf_sc = float(np.mean(X_T_sc <= 0.0))
    envelope = float(np.max(np.abs(X_T_sc - X_T_baseline)))
    print(f"  delta={delta:+.2f}  distress={td_sc:.4f}  "
          f"frac={tf_sc:.4f}  max|ΔX_T|={envelope:.4f}")
    italian_results.append({
        "delta": delta,
        "terminal_distress": td_sc,
        "terminal_threshold_fraction": tf_sc,
        "envelope_max_delta_XT": envelope,
    })

# ---------------------------------------------------------------------------
# 11. Resampling study (Wasserstein-1 convergence)
# ---------------------------------------------------------------------------
print("\n[6/6] Resampling study (20 reps × 7 sizes) …")
N_vals = [8, 16, 32, 64, 128, 256, 512]
n_reps = 20
dt_resample = 5e-3   # coarser grid for speed (300 steps vs 3000)
rng_resamp = np.random.default_rng(42)

# Recompute baseline terminal states with the same coarser grid for fair comparison
print("  Computing 116-bank baseline with dt=5e-3 …")
sol_pop = ReducedSolver(
    x0, lambda_E * A, B, mu=mu, T=T, dt=dt_resample, ell=ell
).solve()
X_pop_T = sol_pop["X"][-1]

w1_means = []
w1_stds = []
for N_rep in N_vals:
    w1_reps = []
    for rep in range(n_reps):
        idx = rng_resamp.integers(0, N_full, size=N_rep)
        x0_rep = x0[idx]
        A_rep = A[idx]
        B_rep = B[idx]
        sol_rep = ReducedSolver(
            x0_rep, lambda_E * A_rep, B_rep,
            mu=mu, T=T, dt=dt_resample, ell=ell
        ).solve()
        X_rep_T = sol_rep["X"][-1]
        w1 = wasserstein1_1d(X_rep_T, None, X_pop_T, None)
        w1_reps.append(w1)
    mean_w1 = float(np.mean(w1_reps))
    std_w1 = float(np.std(w1_reps))
    w1_means.append(mean_w1)
    w1_stds.append(std_w1)
    print(f"  N={N_rep:4d}  mean W1={mean_w1:.4f}  std W1={std_w1:.4f}")

# Log-log slope
log_N = np.log(N_vals)
log_W1 = np.log(np.array(w1_means))
slope, intercept = np.polyfit(log_N, log_W1, 1)
print(f"  Log-log slope of mean W1 vs N: {slope:.4f}  (expected ~ -0.43 to -0.49)")

resample_results = {
    "N_vals": N_vals,
    "w1_means": w1_means,
    "w1_stds": w1_stds,
    "loglog_slope": float(slope),
    "loglog_intercept": float(intercept),
    "n_reps": n_reps,
    "dt_resample": dt_resample,
    "note": "Coarser dt=5e-3 used for computational feasibility (reduced from dt=1e-3).",
}

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
results = {
    "experiment": "exp8_eba_full_sample",
    "parameters": {
        "N": N_full, "K": K_full,
        "lambda_E": lambda_E, "eps": eps, "mu": mu, "T": T, "dt": dt,
        "x_star": x_star, "eta_main": ETA_MAIN.tolist(),
    },
    "baseline": {
        "n_initially_below_threshold": n_initially_below,
        "n_initially_in_band": n_in_band,
        "terminal_distress_direct": terminal_distress_direct,
        "terminal_distress_reduced": terminal_distress_reduced,
        "terminal_threshold_fraction": terminal_fraction_direct,
        "n_below_terminal": n_below_terminal,
        "n_in_band_terminal": n_in_band_terminal,
        "discrepancy_direct_reduced": discrepancy,
    },
    "k39_robustness": {
        "terminal_distress": td_39,
        "terminal_threshold_fraction": tf_39,
        "abs_delta_distress_vs_k38": delta_td,
    },
    "svd": {
        "n_modes_90pct_energy": n_modes_90,
        "n_modes_99pct_energy": n_modes_99,
        "top5_singular_values": s_vals[:5].tolist(),
        "approximants": svd_results,
    },
    "italian_rescaling": italian_results,
    "resampling": resample_results,
}

out_path = os.path.join(RESULTS_DIR, "exp8_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_path}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
t_grid = sol_direct["t_grid"]

# -- h(t) direct vs reduced ------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t_grid, sol_direct["h"], label="Direct (116×116)", linewidth=2)
ax.plot(t_grid, sol_reduced["h"], "--", label="Reduced (K=38 factors)", linewidth=1.5)
ax.set_xlabel("Time $t$")
ax.set_ylabel("Mean smoothed distress $h(t)$")
ax.set_title("Exp 8 – Direct vs Reduced: $h(t)$ (N=116)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp8_h_comparison.png"), dpi=150)
plt.close()

# -- SVD singular values cumulative energy ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
n_nonzero = int(np.sum(s_vals > 1e-12))
idx_plot = np.arange(1, n_nonzero + 1)

axes[0].semilogy(idx_plot, s_vals[:n_nonzero], "o-", markersize=4)
axes[0].set_xlabel("Mode index $q$")
axes[0].set_ylabel("Singular value $\\sigma_q$")
axes[0].set_title("Exp 8 – SVD singular values")
axes[0].grid(True, alpha=0.3)

axes[1].plot(idx_plot, cum_energy[:n_nonzero] * 100, "o-", markersize=4)
axes[1].axhline(90, color="red", linestyle="--", linewidth=1, label="90%")
axes[1].axhline(99, color="orange", linestyle="--", linewidth=1, label="99%")
axes[1].axvline(n_modes_90, color="red", linestyle=":", linewidth=1)
axes[1].axvline(n_modes_99, color="orange", linestyle=":", linewidth=1)
axes[1].set_xlabel("Mode index $q$")
axes[1].set_ylabel("Cumulative energy (%)")
axes[1].set_title(f"Exp 8 – SVD cumulative energy  (90%→q={n_modes_90}, 99%→q={n_modes_99})")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp8_svd_energy.png"), dpi=150)
plt.close()

# -- SVD approximation: distress vs q -------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
qs_plot = [r["rank"] for r in svd_results]
td_svd = [r["terminal_distress"] for r in svd_results]
frob_svd = [r["frobenius_relative_error"] for r in svd_results]
ax.plot(qs_plot, td_svd, "o-", linewidth=2, label="Terminal distress")
ax.axhline(terminal_distress_direct, color="gray", linestyle="--",
           label=f"Full rank (q={K_full})", linewidth=1.5)
ax.set_xlabel("SVD rank $q$")
ax.set_ylabel("Terminal mean distress")
ax.set_title("Exp 8 – SVD rank-q approximation: terminal distress")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp8_svd_distress.png"), dpi=150)
plt.close()

# -- Italian book rescaling ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
delta_vals = [r["delta"] for r in italian_results]
td_vals_it = [r["terminal_distress"] for r in italian_results]
env_vals = [r["envelope_max_delta_XT"] for r in italian_results]

axes[0].plot(delta_vals, td_vals_it, "o-", linewidth=2)
axes[0].axvline(0, color="gray", linestyle="--", linewidth=0.8)
axes[0].set_xlabel("Italy scaling $\\delta$")
axes[0].set_ylabel("Terminal mean distress")
axes[0].set_title("Exp 8 – Italian book rescaling: distress")
axes[0].grid(True, alpha=0.3)

axes[1].plot(delta_vals, env_vals, "s-", linewidth=2, color="orange")
axes[1].axvline(0, color="gray", linestyle="--", linewidth=0.8)
axes[1].set_xlabel("Italy scaling $\\delta$")
axes[1].set_ylabel("$\\max_i |\\Delta X_T^i|$")
axes[1].set_title("Exp 8 – Italian book rescaling: envelope")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp8_italy_rescaling.png"), dpi=150)
plt.close()

# -- Resampling: Wasserstein-1 vs N ----------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(N_vals, w1_means, "o-", linewidth=2, label="Mean $W_1$")
ax.fill_between(
    N_vals,
    [m - s for m, s in zip(w1_means, w1_stds)],
    [m + s for m, s in zip(w1_means, w1_stds)],
    alpha=0.3,
)
# Plot fitted power law
N_fine = np.logspace(np.log10(8), np.log10(512), 100)
ax.loglog(N_fine, np.exp(intercept) * N_fine ** slope, "--",
          color="gray", label=f"Slope ≈ {slope:.3f}")
ax.set_xlabel("Sample size $N$")
ax.set_ylabel("Mean $W_1$ distance")
ax.set_title("Exp 8 – Resampling: $W_1$ convergence to population law")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "exp8_resampling_w1.png"), dpi=150)
plt.close()

print("Plots saved to results/exp8_*.png")
print("\nExp 8 complete.")
