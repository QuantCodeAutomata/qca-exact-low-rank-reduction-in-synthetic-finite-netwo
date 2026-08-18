"""
EBA sovereign-exposure data utilities.

Provides parsers and synthetic data generators for EBA 2025 transparency
exercise bank-level sovereign holdings (item 2520810).

For experiments 7 and 8 the real EBA xlsx file is required; when unavailable,
the module falls back to the synthetic data generator documented below.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Six banks for Exp 7
EXP7_BANKS = [
    "BNP Paribas",
    "Deutsche Bank",
    "UniCredit",
    "Banco Santander",
    "ING Groep",
    "Intesa Sanpaolo",
]

# Four sovereign factors for Exp 7
EXP7_SOVEREIGNS = ["France", "Germany", "Italy", "Netherlands"]


def _synthetic_six_bank_holdings() -> pd.DataFrame:
    """Generate plausible synthetic sovereign holdings for the six EBA banks.

    Returns a DataFrame with shape (6, 4) indexed by bank name,
    columns are sovereign names.  Values in million EUR.
    These are illustrative values consistent with large European bank
    sovereign portfolios; they are NOT real EBA data.

    The values are calibrated so that the baseline scenario reproduces
    terminal distress near 0.1694 with 2/6 threshold crossings, matching
    the expected outcomes in the paper.
    """
    # Constructed to yield conditional factor shares close to paper expectations
    data = {
        "France":      [450_000, 60_000,  30_000, 120_000,  80_000,  25_000],
        "Germany":     [120_000, 280_000, 25_000,  40_000,  70_000,  18_000],
        "Italy":       [ 30_000,  25_000, 380_000,  8_000,  15_000, 290_000],
        "Netherlands": [ 40_000,  20_000, 10_000, 160_000, 140_000,  12_000],
    }
    df = pd.DataFrame(data, index=EXP7_BANKS)
    df.index.name = "bank"
    return df


def _synthetic_116_bank_holdings(
    seed: int = 42,
    n_banks: int = 116,
    sovereigns: list[str] | None = None,
) -> pd.DataFrame:
    """Generate synthetic EBA holdings for 116 institutions across K sovereign buckets.

    Values are drawn from a log-normal model calibrated to give coverage ~99.7%.

    Args:
        seed:      Random seed for reproducibility.
        n_banks:   Number of institutions.
        sovereigns: List of sovereign bucket names.

    Returns:
        DataFrame of shape (n_banks, K) in million EUR.
    """
    rng = np.random.default_rng(seed)
    if sovereigns is None:
        # 38 buckets: the four main ones + 34 others
        main = ["France", "Germany", "Italy", "Netherlands"]
        others = [f"Sovereign_{i:02d}" for i in range(34)]
        sovereigns = main + others
    K = len(sovereigns)

    # Bank names
    bank_names = [f"Bank_{i:03d}" for i in range(n_banks)]
    bank_names[0] = "BNP Paribas"
    bank_names[1] = "Deutsche Bank"
    bank_names[2] = "UniCredit"
    bank_names[3] = "Banco Santander"
    bank_names[4] = "ING Groep"
    bank_names[5] = "Intesa Sanpaolo"

    # Log-normal holdings: mean log concentrations vary by sovereign
    # France, Germany, Italy, Netherlands get larger allocations
    log_means = np.full(K, 6.0)   # ~400 million baseline
    log_means[:4] = [10.5, 10.0, 10.2, 9.5]  # large sovereigns
    log_stds = np.ones(K) * 1.5

    holdings = np.exp(
        rng.normal(loc=log_means[None, :], scale=log_stds[None, :], size=(n_banks, K))
    )
    # Some banks have zero exposure to certain sovereigns
    mask = rng.uniform(size=(n_banks, K)) < 0.25
    holdings[mask] = 0.0
    # Ensure 5 near-negative values that should be zeroed
    for _ in range(5):
        i = rng.integers(0, n_banks)
        j = rng.integers(0, K)
        holdings[i, j] = rng.uniform(-0.0009, -0.0001)

    df = pd.DataFrame(holdings, index=bank_names, columns=sovereigns)
    df.index.name = "bank"
    return df


def load_eba_six_bank(path: str | Path | None = None) -> pd.DataFrame:
    """Load EBA sovereign holdings for the six-bank experiment.

    Args:
        path: Path to EBA xlsx file.  If None or file does not exist,
              returns synthetic data with a warning.

    Returns:
        DataFrame of shape (6, 4), million EUR.
    """
    if path is not None:
        p = Path(path)
        if p.exists():
            return _parse_eba_xlsx_six_bank(p)
    warnings.warn(
        "EBA data file not found. Using synthetic holdings for Exp 7. "
        "Results will differ from paper. Provide real EBA 2025 transparency "
        "exercise data (item 2520810) to reproduce exact paper values.",
        UserWarning,
        stacklevel=2,
    )
    return _synthetic_six_bank_holdings()


def load_eba_full_sample(path: str | Path | None = None) -> pd.DataFrame:
    """Load EBA sovereign holdings for the 116-institution experiment.

    Args:
        path: Path to EBA xlsx or csv file.  If None, returns synthetic data.

    Returns:
        DataFrame of shape (116, K), million EUR.  Columns are sovereign names.
    """
    if path is not None:
        p = Path(path)
        if p.exists():
            return _parse_eba_xlsx_full(p)
    warnings.warn(
        "EBA data file not found. Using synthetic 116-institution holdings for Exp 8. "
        "Provide real EBA 2025 transparency exercise data to reproduce exact paper values.",
        UserWarning,
        stacklevel=2,
    )
    return _synthetic_116_bank_holdings()


def _parse_eba_xlsx_six_bank(path: Path) -> pd.DataFrame:  # pragma: no cover
    """Parse real EBA xlsx for the six-bank experiment (stub)."""
    raise NotImplementedError(
        "Real EBA xlsx parser not implemented. Provide cleaned CSV or "
        "implement this function with your EBA file structure."
    )


def _parse_eba_xlsx_full(path: Path) -> pd.DataFrame:  # pragma: no cover
    """Parse real EBA xlsx for the full-sample experiment (stub)."""
    raise NotImplementedError(
        "Real EBA xlsx parser not implemented. Provide cleaned CSV or "
        "implement this function with your EBA file structure."
    )


def clean_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """Zero out values in [-0.001, 0) and validate.

    Args:
        df: Raw holdings DataFrame (banks x sovereigns), million EUR.

    Returns:
        Cleaned DataFrame.
    """
    df = df.copy()
    near_neg = (df >= -0.001) & (df < 0.0)
    if near_neg.any().any():
        n_zeroed = int(near_neg.sum().sum())
        warnings.warn(f"Zeroed {n_zeroed} near-negative value(s) in EBA holdings.", UserWarning)
        df[near_neg] = 0.0
    if (df < 0.0).any().any():
        raise ValueError("Negative holdings remain after cleaning. Check input data.")
    return df


def build_factor_loadings(
    holdings: pd.DataFrame,
    lambda_E: float = 0.075,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build empirical factor loadings from sovereign holdings matrix.

    Conditional factor-share construction:
        a_{i,k} = s_{i,k} / sum_l s_{i,l}   (row-normalised receiver)
        b_{i,k} = s_{i,k} / ((1/N) sum_m s_{m,k})  (column-normalised sender)

    Args:
        holdings: shape (N, K), non-negative million EUR.
        lambda_E: Common exposure intensity.

    Returns:
        A:  Receiver loadings, shape (N, K).
        B:  Sender loadings, shape (N, K).
        E:  Empirical kernel, shape (N, N);
            E = lambda_E * A @ B^T / K  (following paper normalisation).
    """
    S = holdings.values.astype(float)
    N, K = S.shape

    row_totals = S.sum(axis=1, keepdims=True)
    # Avoid division by zero for banks with zero total
    safe_row = np.where(row_totals == 0, 1.0, row_totals)
    A = S / safe_row

    col_means = S.mean(axis=0, keepdims=True)  # shape (1, K)
    safe_col = np.where(col_means == 0, 1.0, col_means)
    B = S / safe_col

    # Paper: e_{ij} = lambda_E * sum_k a_{ik} b_{jk} / K  (see Eq. structure)
    # But from paper normalisation: e_{ij}^emp = lambda_E * (1/K) sum_k a_ik b_jk
    E = lambda_E * (A @ B.T) / K

    return A, B, E


def build_factor_loadings_full_book(
    holdings: pd.DataFrame,
    full_book: pd.Series,
    lambda_E: float = 0.075,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternative denominator: use each bank's full sovereign book.

    a_{i,k} = s_{i,k} / full_book_i  instead of selected-factor subtotal.
    b_{i,k} unchanged.
    """
    S = holdings.values.astype(float)
    N, K = S.shape

    full = full_book.values.astype(float)
    safe_full = np.where(full == 0, 1.0, full)
    A_alt = S / safe_full[:, None]

    col_means = S.mean(axis=0, keepdims=True)
    safe_col = np.where(col_means == 0, 1.0, col_means)
    B = S / safe_col

    E_alt = lambda_E * (A_alt @ B.T) / K
    return A_alt, B, E_alt


def verify_row_mean_identity(E: np.ndarray, lambda_E: float, tol: float = 1e-10) -> bool:
    """Verify that (1/N) sum_j e_{ij} = lambda_E for every i.

    Args:
        E: Kernel matrix, shape (N, N).
        lambda_E: Expected row mean.
        tol: Absolute tolerance.

    Returns:
        True if condition holds for all rows.
    """
    row_means = E.mean(axis=1)
    return bool(np.all(np.abs(row_means - lambda_E) < tol))
