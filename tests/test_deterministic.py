import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from deterministic import (
    solve_deterministic_limit,
    build_quantile_matched_initial,
    compute_group_imbalance,
)


def test_quantile_matched_sums_to_N():
    """Group counts must sum to N for various N values."""
    p = np.array([0.4, 0.35, 0.25])
    m = np.array([0.1, 0.0, -0.1])
    sigma = 0.2
    for N in [10, 20, 37, 100]:
        x0, labels = build_quantile_matched_initial(p, m, sigma, N)
        assert len(x0) == N
        assert len(labels) == N


def test_quantile_matched_monotone():
    """Within each group, x values are sorted (quantile construction)."""
    p = np.array([0.5, 0.5])
    m = np.array([0.1, -0.1])
    sigma = np.array([0.2, 0.15])
    N = 20
    x0, labels = build_quantile_matched_initial(p, m, sigma, N)
    for g in range(2):
        x_g = x0[labels == g]
        assert np.all(np.diff(x_g) >= 0.0), f"Group {g} x values not sorted."


def test_solve_deterministic_beta_zero():
    """With b = 0, beta stays zero throughout."""
    G, K = 2, 2
    p = np.array([0.5, 0.5])
    m = np.array([0.1, -0.1])
    sigma = np.array([0.2, 0.2])
    a = np.ones((G, K))
    b = np.zeros((G, K))  # zero sender loadings → zero feedback

    result = solve_deterministic_limit(p, m, sigma, a, b, mu=0.0, r=0.0, T=0.5, n_eval=101)
    assert np.allclose(result["beta"], 0.0, atol=1e-10)


def test_solve_deterministic_h_in_unit():
    """Threshold fraction h(t) stays in [0, 1] for all t."""
    G, K = 2, 2
    p = np.array([0.6, 0.4])
    m = np.array([0.15, -0.05])
    sigma = np.array([0.2, 0.15])
    a = np.array([[1.2, 0.8], [0.8, 1.2]])
    b = np.array([[1.0, 1.0], [1.0, 1.0]])

    result = solve_deterministic_limit(p, m, sigma, a, b, mu=0.0, r=0.0, T=1.0, n_eval=201)
    assert np.all(result["h"] >= 0.0)
    assert np.all(result["h"] <= 1.0)


def test_group_imbalance_antisymmetric():
    """With two equal-weight groups, Lambda[0] = -Lambda[1] (p @ Lambda = 0)."""
    # Asymmetric a gives nonzero imbalance: abar != bbar
    # a = [[3,0.5],[0.5,1]], b = [[0.5,1.5],[1.5,0.5]], p=[0.5,0.5]
    # Lambda[0] = r/2 * 1.5 = 0.4, Lambda[1] = -0.4
    a = np.array([[3.0, 0.5], [0.5, 1.0]])
    b = np.array([[0.5, 1.5], [1.5, 0.5]])
    p = np.array([0.5, 0.5])
    r = 0.8

    Lambda = compute_group_imbalance(a, b, p, r)
    assert np.isclose(Lambda[0] + Lambda[1], 0.0, atol=1e-14)
    # Lambda[0] should be nonzero (= r/K * 1.5 ≠ 0)
    assert not np.isclose(Lambda[0], 0.0, atol=1e-10)
