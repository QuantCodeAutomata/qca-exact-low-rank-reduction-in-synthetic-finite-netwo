import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from kernels import (
    build_factorized_kernel,
    build_graphon_kernel,
    graphon_mode_vectors,
    build_smooth_periodic_kernel,
    build_block_kernel,
    compute_directed_imbalance,
)


def test_graphon_kernel_positive():
    """All entries of the graphon kernel are strictly positive."""
    u = np.linspace(0.05, 0.95, 10)
    W = build_graphon_kernel(u, u, n_modes=5)
    assert np.all(W > 0.0)


def test_graphon_kernel_shape():
    """Graphon kernel has correct output shape."""
    u = np.linspace(0.05, 0.95, 12)
    v = np.linspace(0.05, 0.95, 8)
    W = build_graphon_kernel(u, v, n_modes=5)
    assert W.shape == (12, 8)


def test_graphon_mode_vectors_shape():
    """Mode vectors have correct shapes."""
    u = np.linspace(0.05, 0.95, 15)
    n_modes = 6
    sigma_vec, A_mat, B_mat = graphon_mode_vectors(u, n_modes=n_modes)
    assert sigma_vec.shape == (n_modes,)
    assert A_mat.shape == (15, n_modes)
    assert B_mat.shape == (15, n_modes)


def test_smooth_periodic_kernel_symmetric():
    """Smooth periodic kernel is symmetric: W[i,j] == W[j,i]."""
    u = np.linspace(0.05, 0.95, 10)
    W = build_smooth_periodic_kernel(u)
    assert np.allclose(W, W.T, atol=1e-14)


def test_block_kernel_shape():
    """Block kernel has correct output shape (M, M)."""
    u = np.linspace(0.05, 0.95, 20)
    B_matrix = np.array([[0.5, 0.2], [0.2, 0.4]])
    W = build_block_kernel(u, B_matrix)
    assert W.shape == (20, 20)


def test_directed_imbalance_antisymmetric_kernel():
    """Symmetric kernel gives zero directed imbalance."""
    rng = np.random.default_rng(4)
    M = 8
    A = rng.uniform(0.0, 1.0, (M, M))
    W = (A + A.T) / 2  # symmetric
    du = 1.0 / M
    R_W = compute_directed_imbalance(W, du)
    assert np.allclose(R_W, 0.0, atol=1e-14)


def test_factorized_kernel_rank():
    """Rank of build_factorized_kernel(A, B) is at most K."""
    rng = np.random.default_rng(5)
    N, K = 10, 3
    A = rng.uniform(0.5, 2.0, (N, K))
    B = rng.uniform(0.5, 2.0, (N, K))
    E = build_factorized_kernel(A, B)
    rank = np.linalg.matrix_rank(E, tol=1e-10)
    assert rank <= K
