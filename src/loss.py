"""
Loss functions for occupation-time contagion models.

Implements hard-threshold indicator ell(x)=1_{x<=0} and positive/negative
side ramp regularizations as described in the paper.
"""
import numpy as np


def hard_threshold(x: np.ndarray) -> np.ndarray:
    """Hard-threshold indicator: ell(x) = 1_{x <= 0}.

    Args:
        x: State array of shape (...,).

    Returns:
        Array of 0.0 / 1.0 values.
    """
    return (x <= 0.0).astype(float)


def positive_side_ramp(x: np.ndarray, eps: float) -> np.ndarray:
    """Positive-side ramp regularization.

    ell_eps(x) = 1         if x <= 0
               = 1 - x/eps if 0 < x < eps
               = 0         if x >= eps

    Approximates the non-strict indicator 1_{x<=0} from above.

    Args:
        x:   State array.
        eps: Regularization width (> 0).

    Returns:
        Regularized loss values in [0, 1].
    """
    out = np.ones_like(x, dtype=float)
    mask_mid = (x > 0.0) & (x < eps)
    mask_out = x >= eps
    out[mask_mid] = 1.0 - x[mask_mid] / eps
    out[mask_out] = 0.0
    return out


def negative_side_ramp(x: np.ndarray, eps: float) -> np.ndarray:
    """Negative-side ramp regularization.

    ell_eps^-(x) = 0            if x >= 0
                 = -x/eps       if -eps < x < 0  (ramp from 0 to 1)
                 = 1            if x <= -eps

    Corresponds to strict-threshold limit; selects a different hard solution.
    In the EBA section this is max(0, min(1, -x/eps)).

    Args:
        x:   State array.
        eps: Regularization width (> 0).

    Returns:
        Regularized loss values in [0, 1].
    """
    return np.clip(-x / eps, 0.0, 1.0)
