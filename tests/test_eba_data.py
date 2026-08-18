import sys
import os
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from eba_data import (
    load_eba_six_bank,
    clean_holdings,
    build_factor_loadings,
    verify_row_mean_identity,
)


def _six_bank_df():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return load_eba_six_bank()


def test_six_bank_shape():
    df = _six_bank_df()
    assert df.shape == (6, 4)


def test_six_bank_nonneg():
    df = _six_bank_df()
    assert (df.values >= 0.0).all()


def test_clean_holdings_zeros_near_neg():
    """Values in [-0.001, 0) are zeroed; strictly negative raise an error."""
    df = pd.DataFrame(
        {"A": [100.0, -0.0005, 200.0], "B": [50.0, 80.0, -0.0009]},
        index=["b0", "b1", "b2"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cleaned = clean_holdings(df)
    assert cleaned.loc["b1", "A"] == 0.0
    assert cleaned.loc["b2", "B"] == 0.0
    assert cleaned.loc["b0", "A"] == 100.0  # unchanged


def test_verify_row_mean():
    """verify_row_mean_identity passes with the correct expected mean (lambda_E/K)."""
    data = {
        "France": [450_000.0, 60_000.0, 30_000.0, 120_000.0],
        "Germany": [120_000.0, 280_000.0, 25_000.0, 40_000.0],
    }
    holdings = pd.DataFrame(data, index=["B0", "B1", "B2", "B3"])
    lambda_E = 0.1
    K = holdings.shape[1]
    _, _, E = build_factor_loadings(holdings, lambda_E=lambda_E)
    # Row mean of E equals lambda_E / K by construction
    assert verify_row_mean_identity(E, lambda_E=lambda_E / K)


def test_build_factor_loadings_shape():
    df = _six_bank_df()
    N, K = df.shape
    A, B, E = build_factor_loadings(df, lambda_E=0.075)
    assert A.shape == (N, K)
    assert B.shape == (N, K)
    assert E.shape == (N, N)


def test_build_factor_loadings_row_norm():
    """Receiver loadings A have rows summing to 1."""
    df = _six_bank_df()
    A, _, _ = build_factor_loadings(df, lambda_E=0.075)
    row_sums = A.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12)
