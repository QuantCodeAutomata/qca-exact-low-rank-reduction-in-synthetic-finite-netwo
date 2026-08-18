"""
Kernel construction utilities.

Provides:
  - build_factorized_kernel: e_ij = (1/K) sum_k a_ik b_jk
  - build_graphon_kernel: 30-mode directed graphon kernel for Exp 3
  - build_smooth_periodic_kernel: 0.16 * exp(-10 sin^2(pi(u-v))) for Exps 4/5
  - build_block_plus_smooth_kernel: block + smooth periodic kernel for Exps 4/5
  - truncate_kernel_modes: retains first K modes of a mode expansion
  - compute_directed_imbalance: R_W(u) = int (W(u,v)-W(v,u)) dv on grid
"""
from __future__ import annotations

import numpy as np


def build_factorized_kernel(
    A: np.ndarray,
    B: np.ndarray,
) -> np.ndarray:
    """Build exposure matrix E = (1/K) A B^T.

    Args:
        A: Receiver loadings, shape (N, K).
        B: Sender loadings, shape (N, K).

    Returns:
        E: Exposure matrix, shape (N, N).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    K = A.shape[1]
    return (A @ B.T) / K


def build_graphon_kernel(
    u: np.ndarray,
    v: np.ndarray,
    n_modes: int = 30,
) -> np.ndarray:
    """Build the directed graphon kernel W(u,v) = sum_{m=1}^{n_modes} sigma_m a_m(u) b_m(v).

    Spectral weights: sigma_m = 0.35 * m^{-1.8}
    Receiver modes:   a_m(u) = max(0.05, 1 + 0.45*sin(2*pi*m*u) + 0.15*cos(2*pi*(m+1)*u))
    Sender modes:     b_m(v) = max(0.05, 1 + 0.40*cos(2*pi*m*v + 0.6) + 0.12*sin(2*pi*(m+2)*v))

    Args:
        u: Row grid points, shape (M,).
        v: Column grid points, shape (M,) or same as u.
        n_modes: Number of retained modes (max 30 for reference).

    Returns:
        W: Kernel matrix, shape (M_u, M_v).
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    W = np.zeros((len(u), len(v)), dtype=float)
    for m in range(1, n_modes + 1):
        sigma_m = 0.35 * m ** (-1.8)
        a_m = np.maximum(
            0.05,
            1.0 + 0.45 * np.sin(2 * np.pi * m * u) + 0.15 * np.cos(2 * np.pi * (m + 1) * u),
        )
        b_m = np.maximum(
            0.05,
            1.0 + 0.40 * np.cos(2 * np.pi * m * v + 0.6) + 0.12 * np.sin(2 * np.pi * (m + 2) * v),
        )
        W += sigma_m * np.outer(a_m, b_m)
    return W


def graphon_mode_vectors(
    u: np.ndarray,
    n_modes: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mode matrices for the graphon kernel.

    Returns:
        sigma_vec: shape (n_modes,)
        A_mat:     shape (M, n_modes),  A_mat[:, m] = a_{m+1}(u)
        B_mat:     shape (M, n_modes),  B_mat[:, m] = b_{m+1}(u)
    """
    u = np.asarray(u, dtype=float)
    M = len(u)
    sigma_vec = np.array([0.35 * m ** (-1.8) for m in range(1, n_modes + 1)])
    A_mat = np.zeros((M, n_modes))
    B_mat = np.zeros((M, n_modes))
    for idx, m in enumerate(range(1, n_modes + 1)):
        A_mat[:, idx] = np.maximum(
            0.05,
            1.0 + 0.45 * np.sin(2 * np.pi * m * u) + 0.15 * np.cos(2 * np.pi * (m + 1) * u),
        )
        B_mat[:, idx] = np.maximum(
            0.05,
            1.0 + 0.40 * np.cos(2 * np.pi * m * u + 0.6) + 0.12 * np.sin(2 * np.pi * (m + 2) * u),
        )
    return sigma_vec, A_mat, B_mat


def build_smooth_periodic_kernel(
    u: np.ndarray,
    amplitude: float = 0.16,
    rate: float = 10.0,
) -> np.ndarray:
    """Build the smooth periodic kernel W_sm(u,v) = amplitude * exp(-rate * sin^2(pi*(u-v))).

    Args:
        u: Grid points, shape (M,).
        amplitude: Amplitude scalar.
        rate: Rate parameter in the exponent.

    Returns:
        W_sm: shape (M, M).
    """
    u = np.asarray(u, dtype=float)
    diff = u[:, None] - u[None, :]
    return amplitude * np.exp(-rate * np.sin(np.pi * diff) ** 2)


def build_block_kernel(
    u: np.ndarray,
    B_matrix: np.ndarray,
    thresholds: list[float] | None = None,
) -> np.ndarray:
    """Build a piecewise-constant block kernel on [0,1].

    Args:
        u: Grid points, shape (M,).
        B_matrix: Block values, shape (G, G).
        thresholds: Boundary points, length G-1.  Default: equal groups.

    Returns:
        W_blk: shape (M, M).
    """
    u = np.asarray(u, dtype=float)
    B_matrix = np.asarray(B_matrix, dtype=float)
    G = B_matrix.shape[0]
    if thresholds is None:
        thresholds = [g / G for g in range(1, G)]
    boundaries = [0.0] + list(thresholds) + [1.0]

    def group_of(x: np.ndarray) -> np.ndarray:
        labels = np.zeros(len(x), dtype=int)
        for g in range(1, G):
            labels[x >= boundaries[g]] = g
        return labels

    row_labels = group_of(u)
    col_labels = group_of(u)
    return B_matrix[row_labels[:, None], col_labels[None, :]]


def compute_directed_imbalance(W: np.ndarray, du: float) -> np.ndarray:
    """Compute directed imbalance profile R_W(u_i) = sum_j (W_ij - W_ji) * du.

    Args:
        W:  Kernel matrix, shape (M, M).
        du: Quadrature weight.

    Returns:
        R_W: shape (M,).
    """
    return (W - W.T).sum(axis=1) * du


def build_graphon_kernel_factorized(
    u: np.ndarray,
    K: int,
    sigma_vec: np.ndarray,
    A_mat: np.ndarray,
    B_mat: np.ndarray,
) -> np.ndarray:
    """Build rank-K graphon kernel from precomputed mode matrices (memory-efficient).

    W_K(u_i, u_j) = sum_{m=0}^{K-1} sigma_m A_mat[i,m] B_mat[j,m]

    Args:
        u:        Grid points (unused, shape context only).
        K:        Number of retained modes.
        sigma_vec: shape (n_modes,).
        A_mat:    shape (M, n_modes).
        B_mat:    shape (M, n_modes).

    Returns:
        W_K: shape (M, M).
    """
    return (A_mat[:, :K] * sigma_vec[:K][None, :]) @ B_mat[:, :K].T
