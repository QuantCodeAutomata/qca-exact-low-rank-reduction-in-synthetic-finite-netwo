import pytest
import numpy as np


@pytest.fixture
def small_ab():
    rng = np.random.default_rng(0)
    N, K = 6, 2
    A = rng.uniform(0.5, 2.0, (N, K))
    B = rng.uniform(0.5, 2.0, (N, K))
    return A, B


@pytest.fixture
def small_x0():
    return np.array([0.3, 0.2, 0.1, -0.05, 0.15, 0.25])
