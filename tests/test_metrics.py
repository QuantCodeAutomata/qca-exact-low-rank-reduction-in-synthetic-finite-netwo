import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from metrics import (
    sup_error,
    sup_l1_error,
    path_max_abs,
    wasserstein1_1d,
    kernel_frobenius,
    kernel_linf,
)


def test_sup_error_zero():
    path = np.array([0.1, 0.2, 0.3])
    assert sup_error(path, path) == 0.0


def test_sup_error_known():
    path1 = np.array([0.0, 0.5, 1.0])
    path2 = np.array([0.1, 0.5, 0.7])
    # max |diff| = max(0.1, 0.0, 0.3) = 0.3
    assert np.isclose(sup_error(path1, path2), 0.3)


def test_kernel_frobenius_self():
    W = np.array([[1.0, 0.5], [0.3, 0.8]])
    assert kernel_frobenius(W, W) == 0.0


def test_kernel_frobenius_known():
    W1 = np.array([[2.0, 0.0], [0.0, 2.0]])
    W2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    # ||W1 - W2||_F = sqrt(2), ||W2||_F = sqrt(2), relative = 1.0
    assert np.isclose(kernel_frobenius(W1, W2, relative=True), 1.0)


def test_kernel_linf_known():
    W1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    W2 = np.array([[1.5, 2.0], [3.0, 4.5]])
    # max |diff| = max(0.5, 0.0, 0.0, 0.5) = 0.5
    assert np.isclose(kernel_linf(W1, W2), 0.5)


def test_wasserstein1_same():
    v = np.array([0.1, 0.4, 0.7])
    assert wasserstein1_1d(v, None, v, None) == 0.0


def test_wasserstein1_point_masses():
    # W1([0], [1]) = 1
    result = wasserstein1_1d(np.array([0.0]), None, np.array([1.0]), None)
    assert np.isclose(result, 1.0)


def test_sup_l1_error_known():
    # X1[t, :] = t * ones(3), X2 = 0
    T = 4
    X1 = np.outer(np.arange(T, dtype=float), np.ones(3))
    X2 = np.zeros((T, 3))
    # L1 at time t: 3 * t * du.  With du=1: sup_t = 3*(T-1) = 9
    val = sup_l1_error(X1, X2, du=1.0)
    assert np.isclose(val, 9.0)


def test_path_max_abs_zero():
    X = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert path_max_abs(X, X) == 0.0


def test_path_max_abs_known():
    X1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    X2 = np.array([[1.5, 2.0], [3.0, 4.2]])
    # max |diff| = max(0.5, 0, 0, 0.2) = 0.5
    assert np.isclose(path_max_abs(X1, X2), 0.5)
