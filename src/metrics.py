"""
Performance metrics for contagion dynamics experiments.

Provides:
  - sup_error: sup_t of a scalar path error
  - sup_l1_error: sup_t of L1 spatial error
  - wasserstein1_1d: exact 1D Wasserstein-1 distance
  - path_max_abs: max absolute error between two state paths
  - kernel_frobenius: relative Frobenius error between kernel matrices
  - kernel_linf: L-infinity (max-entry) error between kernel matrices
"""
from __future__ import annotations

import numpy as np


def sup_error(path1: np.ndarray, path2: np.ndarray) -> float:
    """Sup-time absolute scalar path error.

    Args:
        path1: shape (T,).
        path2: shape (T,).

    Returns:
        sup_t |path1[t] - path2[t]|.
    """
    return float(np.max(np.abs(path1 - path2)))


def sup_l1_error(X1: np.ndarray, X2: np.ndarray, du: float = 1.0) -> float:
    """Sup-time L1 spatial error between two state paths.

    Args:
        X1: shape (T, M).
        X2: shape (T, M).
        du: Spatial quadrature weight.

    Returns:
        sup_t ||X1[t] - X2[t]||_{L1} = sup_t sum_j |X1[t,j] - X2[t,j]| * du.
    """
    return float(np.max(np.sum(np.abs(X1 - X2), axis=1) * du))


def path_max_abs(X1: np.ndarray, X2: np.ndarray) -> float:
    """Maximum absolute discrepancy between two state path arrays.

    Args:
        X1: shape (T, N).
        X2: shape (T, N).

    Returns:
        max_{t,i} |X1[t,i] - X2[t,i]|.
    """
    return float(np.max(np.abs(X1 - X2)))


def wasserstein1_1d(
    values1: np.ndarray,
    weights1: np.ndarray | None,
    values2: np.ndarray,
    weights2: np.ndarray | None,
) -> float:
    """Exact 1D Wasserstein-1 distance between two discrete distributions.

    Computed via the sorted CDF difference formula:
        W1 = integral |F1(x) - F2(x)| dx
    implemented via sorting and cumulative sums (no external library required).

    Args:
        values1:  Support points of distribution 1, shape (n1,).
        weights1: Probability weights, shape (n1,).  None => uniform.
        values2:  Support points of distribution 2, shape (n2,).
        weights2: Probability weights, shape (n2,).  None => uniform.

    Returns:
        W1 distance (float).
    """
    v1 = np.asarray(values1, dtype=float)
    v2 = np.asarray(values2, dtype=float)
    w1 = np.ones(len(v1)) / len(v1) if weights1 is None else np.asarray(weights1, dtype=float)
    w2 = np.ones(len(v2)) / len(v2) if weights2 is None else np.asarray(weights2, dtype=float)
    # Normalize
    w1 = w1 / w1.sum()
    w2 = w2 / w2.sum()
    # Merge, sort by value, compute integral of |CDF1 - CDF2|
    all_v = np.concatenate([v1, v2])
    order = np.argsort(all_v)
    all_v = all_v[order]
    # Assign CDF increments
    deltas = np.zeros(len(all_v))
    n1, n2 = len(v1), len(v2)
    deltas[:n1] = w1
    deltas[n1:] += w2 * 0  # will rebuild below
    # Rebuild properly: +w1 for each v1 point, -w2 for each v2 point
    cdf_diff_inc = np.zeros(len(all_v))
    for i, vi in enumerate(v1):
        pos = np.searchsorted(all_v, vi, side="left")
        # find exact match
        cdf_diff_inc[pos] += w1[i]
    for i, vi in enumerate(v2):
        pos = np.searchsorted(all_v, vi, side="left")
        cdf_diff_inc[pos] -= w2[i]
    cdf_diff = np.cumsum(cdf_diff_inc)
    # Width of each interval
    widths = np.diff(all_v, append=all_v[-1])
    widths[-1] = 0.0
    return float(np.sum(np.abs(cdf_diff) * widths))


def kernel_frobenius(W1: np.ndarray, W2: np.ndarray, relative: bool = True) -> float:
    """Frobenius norm difference between two kernel matrices.

    Args:
        W1: shape (M, M).
        W2: shape (M, M).
        relative: If True, normalize by ||W2||_F.

    Returns:
        ||W1 - W2||_F  (or relative if requested).
    """
    diff = np.linalg.norm(W1 - W2, "fro")
    if relative:
        denom = np.linalg.norm(W2, "fro")
        return float(diff / denom) if denom > 0 else float(diff)
    return float(diff)


def kernel_linf(W1: np.ndarray, W2: np.ndarray) -> float:
    """L-infinity (max entry) error between two kernel matrices.

    Args:
        W1: shape (M, M).
        W2: shape (M, M).

    Returns:
        max_{i,j} |W1[i,j] - W2[i,j]|.
    """
    return float(np.max(np.abs(W1 - W2)))
