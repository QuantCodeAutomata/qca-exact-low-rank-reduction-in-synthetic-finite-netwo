"""
Deterministic grouped-Gaussian low-rank limit solver.

Solves the ODE system for beta_k(t) in the continuum (N->inf) limit
when initial states within group g are Gaussian(m_g, sigma_g) and
imbalance r = 0 (or imbalance enters through Lambda_g = r*(a_g*bbar - b_g*abar)).

ODE:
    beta_k'(t) = sum_g p_g * b_{g,k} * Phi((-m_g - mu*t - t*Lambda_g
                 + (1/K) sum_l a_{g,l} beta_l(t)) / sigma_g),
    beta_k(0) = 0,

where Phi = scipy.stats.norm.cdf (standard normal CDF).

Threshold fraction:
    h(t) = sum_g p_g * Phi((-m_g - mu*t - t*Lambda_g
           + (1/K) sum_l a_{g,l} beta_l(t)) / sigma_g).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr  # fast standard normal CDF


def compute_group_imbalance(
    a: np.ndarray,
    b: np.ndarray,
    p: np.ndarray,
    r: float,
) -> np.ndarray:
    """Compute per-group imbalance Lambda_g = r*(a_g*bbar - b_g*abar).

    For rank-K: Lambda_g = (r/K) * sum_k (a_{g,k}*bbar_k - b_{g,k}*abar_k).

    Args:
        a: Group receiver loadings, shape (G, K).
        b: Group sender loadings, shape (G, K).
        p: Group masses, shape (G,), sums to 1.
        r: Imbalance scaling.

    Returns:
        Lambda: shape (G,).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p = np.asarray(p, dtype=float)
    K = a.shape[1]
    abar = p @ a  # shape (K,)
    bbar = p @ b  # shape (K,)
    # Lambda_g = (r/K) sum_k (a_{g,k} bbar_k - b_{g,k} abar_k)
    Lambda = (r / K) * ((a * bbar[None, :] - b * abar[None, :]).sum(axis=1))
    return Lambda


def solve_deterministic_limit(
    p: np.ndarray,
    m: np.ndarray,
    sigma: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    mu: float = 0.0,
    r: float = 0.0,
    T: float = 1.0,
    n_eval: int = 2001,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> dict:
    """Solve the deterministic grouped-Gaussian limit ODE.

    Args:
        p:      Group masses, shape (G,).
        m:      Group initial-state means, shape (G,).
        sigma:  Group initial-state standard deviations, shape (G,) or scalar.
        a:      Group receiver factor loadings, shape (G, K).
        b:      Group sender factor loadings, shape (G, K).
        mu:     Common drift.
        r:      Imbalance scaling (0 = no imbalance).
        T:      Horizon.
        n_eval: Number of evaluation points (including t=0).
        rtol:   ODE solver relative tolerance.
        atol:   ODE solver absolute tolerance.

    Returns:
        dict with:
            't_grid' : shape (n_eval,)
            'beta'   : shape (n_eval, K)
            'h'      : shape (n_eval,)   aggregate threshold fraction
            'h_g'    : shape (n_eval, G) group-specific threshold fractions
            'Lambda' : shape (G,)        per-group imbalance
    """
    p = np.asarray(p, dtype=float)
    m = np.asarray(m, dtype=float)
    sigma = np.full(len(p), sigma, dtype=float) if np.isscalar(sigma) else np.asarray(sigma, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    G, K = a.shape

    Lambda = compute_group_imbalance(a, b, p, r)  # shape (G,)

    def rhs(t: float, beta: np.ndarray) -> np.ndarray:
        # Argument to Phi for each group:
        # arg_g = (-m_g - mu*t - Lambda_g*t + (1/K) sum_l a_{g,l} beta_l) / sigma_g
        linear = (a @ beta) / K  # shape (G,)
        arg = (-m - mu * t - Lambda * t + linear) / sigma  # shape (G,)
        Phi_arg = ndtr(arg)  # shape (G,)
        # dbeta_k/dt = sum_g p_g * b_{g,k} * Phi(arg_g)
        return (b.T * p[None, :]) @ Phi_arg  # shape (K,)

    t_eval = np.linspace(0.0, T, n_eval)
    sol = solve_ivp(
        rhs,
        (0.0, T),
        np.zeros(K),
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )

    beta = sol.y.T  # shape (n_eval, K)
    t_grid = sol.t

    # Compute threshold fractions
    linear = (beta @ a.T) / K  # shape (n_eval, G)
    # shape (n_eval, G): arg[i, g] = (-m_g - mu*t_i - Lambda_g*t_i + linear[i,g]) / sigma_g
    arg = (-m[None, :] - mu * t_grid[:, None] - Lambda[None, :] * t_grid[:, None] + linear) / sigma[None, :]
    h_g = ndtr(arg)  # shape (n_eval, G)
    h = h_g @ p  # shape (n_eval,)

    return {
        "t_grid": t_grid,
        "beta": beta,
        "h": h,
        "h_g": h_g,
        "Lambda": Lambda,
    }


def build_quantile_matched_initial(
    p: np.ndarray,
    m: np.ndarray,
    sigma: np.ndarray,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic quantile-matched initial states for finite-N.

    Within group g with count n_g = round(p_g * N), assign
        x_{g,i} = m_g + sigma_g * Phi^{-1}((i - 0.5) / n_g), i = 1,...,n_g.

    Rounding is done to ensure counts sum to exactly N.

    Args:
        p:     Group masses, shape (G,).
        m:     Group means, shape (G,).
        sigma: Group std devs, shape (G,) or scalar.
        N:     Total number of institutions.

    Returns:
        x0:     Initial states, shape (N,).
        labels: Group labels, shape (N,), values in 0,...,G-1.
    """
    from scipy.special import ndtri  # inverse normal CDF
    p = np.asarray(p, dtype=float)
    m = np.asarray(m, dtype=float)
    G = len(p)
    sigma = np.full(G, sigma, dtype=float) if np.isscalar(sigma) else np.asarray(sigma, dtype=float)

    # Compute integer counts summing to N
    counts_float = p * N
    counts = np.floor(counts_float).astype(int)
    remainder = N - counts.sum()
    # Distribute remainder to groups with largest fractional parts
    fracs = counts_float - counts
    for idx in np.argsort(fracs)[::-1][:remainder]:
        counts[idx] += 1
    assert counts.sum() == N, "Group counts must sum to N."

    x0_list = []
    labels_list = []
    for g in range(G):
        ng = counts[g]
        quantiles = (np.arange(1, ng + 1) - 0.5) / ng
        x_g = m[g] + sigma[g] * ndtri(quantiles)
        x0_list.append(x_g)
        labels_list.append(np.full(ng, g, dtype=int))

    x0 = np.concatenate(x0_list)
    labels = np.concatenate(labels_list)
    return x0, labels
