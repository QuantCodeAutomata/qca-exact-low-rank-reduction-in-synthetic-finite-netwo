#!/usr/bin/env python3
"""
Exp 6: Osgood boundary and ramp-selection mechanism.

Solves scalar ODEs driven by three nonlinearities F under
positive-side and negative-side ramp regularisations G_eps and G_eps^-.

Nonlinearities:
  1. F(a) = a                         [linear]
  2. F(a) = a*(1 - log(a))  (a>0, 0 at a=0)   [log / Osgood-unique]
  3. F(a) = sqrt(a)         (a>=0)             [sqrt / non-unique]

Positive-side averaged vector field:
  G_eps(b) = (1/eps) * int_0^eps F(b+s) ds

Negative-side averaged vector field:
  G_eps^-(b) = (1/eps) * int_{-eps}^0 F(b+s) ds
             = (1/eps) * int_{b-eps}^b F(s) ds

Antiderivatives used (exact):
  F_1(a) = a          : I_1(x) = x^2 / 2
  F_2(a) = a*(1-loga) : I_2(x) = x^2 * (3/4 - log(x)/2)   [I_2(0) := 0]
  F_3(a) = sqrt(a)    : I_3(x) = (2/3) * x^(3/2)

Epsilon values: eps = 2^{-k} for k = 4, ..., 12.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T_END = 1.0
N_EVAL = 1001
T_EVAL = np.linspace(0.0, T_END, N_EVAL)
EPS_K_LIST = list(range(4, 13))          # k = 4, ..., 12
EPS_LIST = [2.0 ** (-k) for k in EPS_K_LIST]

ODE_KWARGS = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=False)


# ---------------------------------------------------------------------------
# Antiderivative helpers
# ---------------------------------------------------------------------------
def _I2(x: float | np.ndarray) -> float | np.ndarray:
    """Antiderivative of F_2(a)=a*(1-log a): I_2(x) = x^2*(3/4 - log(x)/2).

    Defined to be 0 at x = 0 (limiting value is 0 since x^2*log(x)->0).
    Guard: clip argument to max(x, 1e-300) before taking log.
    """
    xc = np.maximum(x, 1e-300)
    return xc ** 2 * (0.75 - 0.5 * np.log(xc))


def _I3(x: float | np.ndarray) -> float | np.ndarray:
    """Antiderivative of F_3(a)=sqrt(a): I_3(x) = (2/3)*x^(3/2).

    Guard: clip argument to max(x, 0).
    """
    return (2.0 / 3.0) * np.maximum(x, 0.0) ** 1.5


# ---------------------------------------------------------------------------
# Positive-side averaged vector fields G_eps(b)
# ---------------------------------------------------------------------------
def G_eps_linear(b: float, eps: float) -> float:
    """G_eps for F(a)=a: exact average over [b, b+eps]."""
    return b + 0.5 * eps


def G_eps_log(b: float, eps: float) -> float:
    """G_eps for F(a)=a*(1-log a): [I_2(b+eps) - I_2(b)] / eps."""
    return (_I2(b + eps) - _I2(np.maximum(b, 0.0))) / eps


def G_eps_sqrt(b: float, eps: float) -> float:
    """G_eps for F(a)=sqrt(a): [I_3(b+eps) - I_3(b)] / eps."""
    return (_I3(b + eps) - _I3(np.maximum(b, 0.0))) / eps


# ---------------------------------------------------------------------------
# Negative-side averaged vector fields G_eps^-(b)
# ---------------------------------------------------------------------------
def G_neg_linear(b: float, eps: float) -> float:
    """G_eps^- for F(a)=a: exact average over [b-eps, b]."""
    return b - 0.5 * eps


def G_neg_log(b: float, eps: float) -> float:
    """G_eps^- for F(a)=a*(1-log a): [I_2(max(b,0)) - I_2(max(b-eps,0))] / eps.

    Clips the lower limit of integration to 0 when b < eps.
    """
    upper = np.maximum(b, 0.0)
    lower = np.maximum(b - eps, 0.0)
    return (_I2(upper) - _I2(lower)) / eps


def G_neg_sqrt(b: float, eps: float) -> float:
    """G_eps^- for F(a)=sqrt(a): [I_3(max(b,0)) - I_3(max(b-eps,0))] / eps."""
    upper = np.maximum(b, 0.0)
    lower = np.maximum(b - eps, 0.0)
    return (_I3(upper) - _I3(lower)) / eps


# ---------------------------------------------------------------------------
# Hard (un-regularised) vector fields F
# ---------------------------------------------------------------------------
def F_linear(a: float) -> float:
    return float(a)


def F_log(a: float) -> float:
    if a <= 0.0:
        return 0.0
    return a * (1.0 - np.log(a))


def F_sqrt(a: float) -> float:
    return float(np.sqrt(max(a, 0.0)))


# ---------------------------------------------------------------------------
# ODE solver wrapper
# ---------------------------------------------------------------------------
def _solve(vf, t_eval: np.ndarray, y0: float = 0.0) -> np.ndarray:
    """Solve scalar ODE y'(t) = vf(t, y), y(t_eval[0]) = y0.

    Returns solution on t_eval.
    """
    sol = solve_ivp(
        lambda t, y: [vf(t, float(y[0]))],
        (t_eval[0], t_eval[-1]),
        [y0],
        t_eval=t_eval,
        **ODE_KWARGS,
    )
    return sol.y[0]


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def run_exp6() -> dict:
    print("=== Exp 6: Osgood boundary and ramp-selection ===\n")

    results = {}

    # -----------------------------------------------------------------------
    # Exact hard solutions (beta_0)
    # -----------------------------------------------------------------------
    # F_linear: beta' = beta, beta(0)=0  → beta = 0 (unique trivial)
    # F_log:    beta' = beta*(1-log beta) → Osgood unique → beta = 0
    # F_sqrt:   beta' = sqrt(beta) → non-unique; greatest solution = t^2/4
    beta0_linear = np.zeros(N_EVAL)
    beta0_log = np.zeros(N_EVAL)
    beta0_sqrt = (T_EVAL ** 2) / 4.0   # greatest hard solution

    # -----------------------------------------------------------------------
    # Solve positive-side ramp ODEs for all three F and all eps
    # -----------------------------------------------------------------------
    label_map = {
        "linear": ("Linear $F(a)=a$", G_eps_linear, beta0_linear),
        "log": (r"Log $F(a)=a(1-\log a)$", G_eps_log, beta0_log),
        "sqrt": (r"Sqrt $F(a)=\sqrt{a}$", G_eps_sqrt, beta0_sqrt),
    }
    neg_label_map = {
        "linear": G_neg_linear,
        "log": G_neg_log,
        "sqrt": G_neg_sqrt,
    }

    pos_paths = {name: [] for name in label_map}   # list over eps
    neg_paths = {name: [] for name in label_map}
    errors_pos = {name: [] for name in label_map}  # |beta_eps(T) - beta0(T)|

    for name, (title, G_pos, beta0) in label_map.items():
        G_neg = neg_label_map[name]
        print(f"\n--- {title} ---")
        for eps in EPS_LIST:
            # Positive-side
            path_p = _solve(lambda t, b, g=G_pos, e=eps: g(b, e), T_EVAL)
            pos_paths[name].append(path_p)
            err = abs(float(path_p[-1]) - float(beta0[-1]))
            errors_pos[name].append(err)

            # Negative-side
            path_n = _solve(lambda t, b, g=G_neg, e=eps: g(b, e), T_EVAL)
            neg_paths[name].append(path_n)

            print(
                f"  eps=2^{{-{int(round(-np.log2(eps)))}}}  "
                f"beta_eps+(1)={path_p[-1]:.6e}  "
                f"beta_eps-(1)={path_n[-1]:.6e}  "
                f"err+={err:.4e}"
            )

    # -----------------------------------------------------------------------
    # LINEAR case exact validation
    # -----------------------------------------------------------------------
    print("\n--- Linear case exact validation ---")
    exact_linear = {
        eps: 0.5 * eps * (np.exp(T_EVAL) - 1.0) for eps in EPS_LIST
    }
    max_devs = []
    for i, eps in enumerate(EPS_LIST):
        deviation = float(np.max(np.abs(pos_paths["linear"][i] - exact_linear[eps])))
        max_devs.append(deviation)
        print(
            f"  eps=2^{{-{EPS_K_LIST[i]}}}  "
            f"max|numerical - exact| = {deviation:.4e}"
        )

    # -----------------------------------------------------------------------
    # Monotonicity check: beta_{eps/2}(t) <= beta_eps(t) for pos-side
    # -----------------------------------------------------------------------
    print("\n--- Monotonicity check (positive-side ramp) ---")
    for name in label_map:
        violations = 0
        for i in range(len(EPS_LIST) - 1):
            # eps_list is decreasing, so EPS_LIST[i] > EPS_LIST[i+1]
            beta_large = pos_paths[name][i]       # larger eps
            beta_small = pos_paths[name][i + 1]   # smaller eps
            # Expect beta_small <= beta_large  (smaller eps → smaller positive ramp drive)
            viol = int(np.sum(beta_small > beta_large + 1e-12))
            violations += viol
        status = "OK" if violations == 0 else f"VIOLATIONS={violations}"
        print(f"  {name}: {status}")

    # -----------------------------------------------------------------------
    # Log-log slope fitting
    # -----------------------------------------------------------------------
    print("\n--- Log-log slope fitting (positive-side ramp) ---")
    slopes = {}
    for name in label_map:
        errs = np.array(errors_pos[name])
        eps_arr = np.array(EPS_LIST)
        # Use only entries where error > 0
        mask = errs > 0
        if mask.sum() < 2:
            slopes[name] = float("nan")
            print(f"  {name}: insufficient data")
            continue
        log_eps = np.log(eps_arr[mask])
        log_err = np.log(errs[mask])
        coeff = np.polyfit(log_eps, log_err, 1)
        slope = float(coeff[0])
        slopes[name] = slope
        print(f"  {name}: slope = {slope:.4f}  (expected: linear≈1.0, log≈0.365, sqrt≈0.500)")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    # Plot 1: beta_eps+(t) for each F
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.15, 0.85, len(EPS_LIST)))

    for ax, (name, (title, _, beta0)) in zip(axes, label_map.items()):
        for i, (eps, path) in enumerate(zip(EPS_LIST, pos_paths[name])):
            k = EPS_K_LIST[i]
            ax.plot(T_EVAL, path, color=colors[i], lw=1.2, label=f"$2^{{-{k}}}$")
        ax.plot(T_EVAL, beta0, "k--", lw=2, label="Hard limit")
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\beta_\varepsilon(t)$")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, ls="--", alpha=0.4)

    plt.suptitle("Exp 6: Positive-side ramp ODEs")
    plt.tight_layout()
    path_pos = os.path.join(RESULTS_DIR, "exp6_positive_ramp.png")
    fig.savefig(path_pos, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved: {path_pos}")

    # Plot 2: positive vs negative ramp for sqrt and log
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ["sqrt", "log"]):
        title = label_map[name][0]
        beta0 = label_map[name][2]
        for i, (eps, pp, pn) in enumerate(
            zip(EPS_LIST, pos_paths[name], neg_paths[name])
        ):
            k = EPS_K_LIST[i]
            ax.plot(T_EVAL, pp, color=colors[i], lw=1.2, ls="-")
            ax.plot(T_EVAL, pn, color=colors[i], lw=1.2, ls=":")
        ax.plot(T_EVAL, beta0, "k--", lw=2, label="Hard limit")
        # Legend proxy
        from matplotlib.lines import Line2D
        proxy = [
            Line2D([0], [0], color="k", lw=1.5, ls="-", label="Pos. ramp"),
            Line2D([0], [0], color="k", lw=1.5, ls=":", label="Neg. ramp"),
            Line2D([0], [0], color="k", lw=2, ls="--", label="Hard limit"),
        ]
        ax.legend(handles=proxy)
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$\beta_\varepsilon(t)$")
        ax.set_title(f"{title}: ramp comparison")
        ax.grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    path_cmp = os.path.join(RESULTS_DIR, "exp6_ramp_comparison.png")
    fig.savefig(path_cmp, dpi=150)
    plt.close(fig)
    print(f"Plot saved: {path_cmp}")

    # Plot 3: log-log convergence
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"linear": "o", "log": "s", "sqrt": "^"}
    for name, (title, _, _) in label_map.items():
        errs = np.array(errors_pos[name])
        eps_arr = np.array(EPS_LIST)
        mask = errs > 0
        if mask.sum() > 0:
            ax.loglog(
                eps_arr[mask], errs[mask],
                marker=markers[name], label=f"{name} (slope≈{slopes[name]:.3f})"
            )
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(r"$|\beta_\varepsilon(1) - \beta_0(1)|$")
    ax.set_title("Exp 6: Convergence rate (positive-side ramp)")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    plt.tight_layout()
    path_loglog = os.path.join(RESULTS_DIR, "exp6_loglog_convergence.png")
    fig.savefig(path_loglog, dpi=150)
    plt.close(fig)
    print(f"Plot saved: {path_loglog}")

    # -----------------------------------------------------------------------
    # Save results JSON
    # -----------------------------------------------------------------------
    output = {
        "experiment": "exp6_osgood_boundary",
        "parameters": {
            "T": T_END,
            "N_eval": N_EVAL,
            "eps_list": EPS_LIST,
            "eps_k_list": EPS_K_LIST,
        },
        "slopes": slopes,
        "linear_exact_max_deviations": {
            f"2^(-{k})": d for k, d in zip(EPS_K_LIST, max_devs)
        },
        "errors_pos": {
            name: list(map(float, errors_pos[name])) for name in label_map
        },
    }
    json_path = os.path.join(RESULTS_DIR, "exp6_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved: {json_path}")

    return output


if __name__ == "__main__":
    run_exp6()
