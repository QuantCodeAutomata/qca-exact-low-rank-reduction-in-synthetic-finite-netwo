import sys
import os

# Add project root so that `src` is a proper package (needed for relative imports)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.solvers import DirectSolver, ReducedSolver, GraphonSolver
from src.kernels import build_factorized_kernel
from src.loss import hard_threshold, negative_side_ramp


def test_factorized_kernel_identity():
    rng = np.random.default_rng(7)
    N, K = 8, 3
    A = rng.uniform(0.5, 2.0, (N, K))
    B = rng.uniform(0.5, 2.0, (N, K))
    E = build_factorized_kernel(A, B)
    expected = (A @ B.T) / K
    assert np.allclose(E, expected, atol=1e-14)


def test_direct_reduced_equivalence():
    """DirectSolver and ReducedSolver are algebraically identical for factorized E."""
    rng = np.random.default_rng(1)
    N, K = 10, 2
    A = rng.uniform(0.5, 2.0, (N, K))
    B = rng.uniform(0.5, 2.0, (N, K))
    E = build_factorized_kernel(A, B)  # E = A @ B.T / K, no extra lambda_E
    x0 = rng.uniform(-0.1, 0.5, N)

    ell = lambda x: negative_side_ramp(x, eps=0.05)
    T, dt = 0.3, 0.01

    sol_d = DirectSolver(x0, E, mu=0.0, T=T, dt=dt, ell=ell).solve()
    sol_r = ReducedSolver(x0, A, B, mu=0.0, T=T, dt=dt, ell=ell).solve()

    assert np.max(np.abs(sol_d["X"] - sol_r["X"])) < 1e-10


def test_direct_solver_stable():
    """h(t) stays in [0, 1] for all time steps."""
    rng = np.random.default_rng(2)
    N = 8
    E = rng.uniform(0.0, 0.3, (N, N))
    x0 = rng.uniform(-0.2, 0.5, N)

    sol = DirectSolver(x0, E, mu=0.0, T=0.5, dt=0.01, ell=hard_threshold).solve()
    h = sol["h"]
    assert np.all(h >= 0.0) and np.all(h <= 1.0)


def test_reduced_solver_K1():
    """K=1 single-factor system runs and produces valid output."""
    N, K = 6, 1
    A = np.ones((N, K))
    B = np.ones((N, K))
    x0 = np.array([0.3, 0.2, -0.1, 0.4, 0.05, -0.2])

    sol = ReducedSolver(x0, A, B, mu=0.0, T=0.5, dt=0.01, ell=hard_threshold).solve()

    assert sol["X"].shape == (51, N)
    assert sol["beta"].shape == (51, K)
    assert np.all(sol["h"] >= 0.0) and np.all(sol["h"] <= 1.0)


def test_graphon_solver_constant_kernel():
    """With W = w0*ones and x0 < 0, analytic solution holds exactly in Euler."""
    M = 8
    x_bar = -0.1
    w0 = 0.2
    T = 0.5
    dt = 0.01

    x0 = np.full(M, x_bar)
    W = np.full((M, M), w0)

    sol = GraphonSolver(x0, W, mu=0.0, r=0.0, T=T, dt=dt, ell=hard_threshold).solve()

    # For constant x0 < 0: ell = 1 always, H_avg grows at rate 1,
    # all nodes stay symmetric, so X_T = x_bar - w0 * T (exact in Euler).
    X_T_analytic = x_bar - w0 * T
    assert np.allclose(sol["X"][-1], X_T_analytic, atol=1e-14)
    assert sol["h"][-1] == 1.0
