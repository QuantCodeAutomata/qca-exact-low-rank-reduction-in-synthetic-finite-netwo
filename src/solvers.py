"""
Core solvers for finite-network occupation-time contagion dynamics.

Implements:
  - DirectSolver: full N-dimensional explicit-Euler solver using the
    assembled exposure matrix E (shape N x N).
  - ReducedSolver: exact K-factor reduced solver using factor loadings
    A (N x K) and B (N x K), algebraically equivalent to DirectSolver
    when E = (1/K) A B^T.
  - GraphonSolver: uniform-grid graphon dynamics with an arbitrary
    kernel matrix W (M x M) and explicit Euler time stepping.

All solvers store full time-paths for downstream analysis.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Finite-network direct solver
# ---------------------------------------------------------------------------

class DirectSolver:
    """Full N-dimensional occupation-time contagion solver.

    Dynamics (r = mu = 0 default):
        X_t^i = x_i + mu*t + t*Lambda_i - (1/N) sum_j e_ij H_t^j
        H_t^j += dt * ell(X_t^j)

    For non-zero r, the drift Lambda_i must be precomputed and passed as
    `Lambda`.

    Args:
        x0:     Initial states, shape (N,).
        E:      Exposure matrix, shape (N, N).  e_ij in the *unscaled* sense;
                the solver computes (1/N) E @ H internally.
        mu:     Common drift scalar.
        Lambda: Per-node imbalance vector, shape (N,), default zeros.
        T:      Horizon.
        dt:     Euler time step.
        ell:    Loss function callable accepting an ndarray.
    """

    def __init__(
        self,
        x0: np.ndarray,
        E: np.ndarray,
        mu: float = 0.0,
        Lambda: np.ndarray | None = None,
        T: float = 1.0,
        dt: float = 5e-4,
        ell: Callable[[np.ndarray], np.ndarray] = None,
    ) -> None:
        from .loss import hard_threshold
        self.x0 = np.asarray(x0, dtype=float)
        self.E = np.asarray(E, dtype=float)
        self.N = len(x0)
        self.mu = float(mu)
        self.Lambda = np.zeros(self.N) if Lambda is None else np.asarray(Lambda, dtype=float)
        self.T = float(T)
        self.dt = float(dt)
        self.ell = hard_threshold if ell is None else ell

    def solve(self) -> dict:
        """Run explicit-Euler integration and return paths.

        Returns:
            dict with keys:
                't_grid'  : shape (n_steps+1,)
                'X'       : shape (n_steps+1, N)
                'H'       : shape (n_steps+1, N)  cumulative occupation
                'h'       : shape (n_steps+1,)    threshold fraction
        """
        N, dt, T = self.N, self.dt, self.T
        n_steps = int(round(T / dt))
        t_grid = np.linspace(0.0, T, n_steps + 1)

        X = np.empty((n_steps + 1, N))
        H = np.empty((n_steps + 1, N))
        h = np.empty(n_steps + 1)

        # Initial condition
        H[0] = 0.0
        X[0] = self.x0.copy()
        h[0] = np.mean(self.ell(X[0]))

        for n in range(n_steps):
            t_next = t_grid[n + 1]
            H[n + 1] = H[n] + dt * self.ell(X[n])
            # X_i = x0_i + mu*t + Lambda_i*t - (1/N) sum_j e_ij H_j
            X[n + 1] = (
                self.x0
                + self.mu * t_next
                + self.Lambda * t_next
                - (self.E @ H[n + 1]) / N
            )
            h[n + 1] = np.mean(self.ell(X[n + 1]))

        return {"t_grid": t_grid, "X": X, "H": H, "h": h}


# ---------------------------------------------------------------------------
# Exact K-factor reduced solver
# ---------------------------------------------------------------------------

class ReducedSolver:
    """Exact K-factor reduced occupation-time contagion solver.

    Assumes E = (1/K) A B^T (so e_ij = (1/K) sum_k a_ik b_jk).

    Reduced state: beta_k(t) = int_0^t m_k(s) ds,
        where m_k(t) = (1/N) sum_j b_jk ell(X_t^j).

    Then: X_t^i = x0_i + mu*t + Lambda_i*t - (1/K) sum_k a_ik beta_k(t).

    Args:
        x0:     Initial states, shape (N,).
        A:      Receiver loadings, shape (N, K).
        B:      Sender loadings, shape (N, K).
        mu:     Common drift scalar.
        Lambda: Per-node imbalance vector (N,), default zeros.
        T:      Horizon.
        dt:     Euler time step.
        ell:    Loss function callable.
    """

    def __init__(
        self,
        x0: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
        mu: float = 0.0,
        Lambda: np.ndarray | None = None,
        T: float = 1.0,
        dt: float = 5e-4,
        ell: Callable[[np.ndarray], np.ndarray] = None,
    ) -> None:
        from .loss import hard_threshold
        self.x0 = np.asarray(x0, dtype=float)
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.N, self.K = self.A.shape
        self.mu = float(mu)
        self.Lambda = np.zeros(self.N) if Lambda is None else np.asarray(Lambda, dtype=float)
        self.T = float(T)
        self.dt = float(dt)
        self.ell = hard_threshold if ell is None else ell

    def solve(self) -> dict:
        """Run explicit-Euler integration and return paths.

        Returns:
            dict with keys:
                't_grid' : shape (n_steps+1,)
                'X'      : shape (n_steps+1, N)
                'beta'   : shape (n_steps+1, K)  cumulative factor feedbacks
                'h'      : shape (n_steps+1,)
        """
        N, K, dt, T = self.N, self.K, self.dt, self.T
        n_steps = int(round(T / dt))
        t_grid = np.linspace(0.0, T, n_steps + 1)

        X = np.empty((n_steps + 1, N))
        beta = np.zeros((n_steps + 1, K))
        h = np.empty(n_steps + 1)

        X[0] = self.x0.copy()
        h[0] = np.mean(self.ell(X[0]))

        for n in range(n_steps):
            t_next = t_grid[n + 1]
            # m_k = (1/N) sum_j b_jk ell(X_j)
            m = (self.B.T @ self.ell(X[n])) / N   # shape (K,)
            beta[n + 1] = beta[n] + dt * m
            # X_i = x0 + mu*t + Lambda*t - (1/K) A beta
            X[n + 1] = (
                self.x0
                + self.mu * t_next
                + self.Lambda * t_next
                - (self.A @ beta[n + 1]) / K
            )
            h[n + 1] = np.mean(self.ell(X[n + 1]))

        return {"t_grid": t_grid, "X": X, "beta": beta, "h": h}


# ---------------------------------------------------------------------------
# Graphon solver on a uniform spatial grid
# ---------------------------------------------------------------------------

class GraphonSolver:
    """Graphon occupation-time contagion solver on a uniform midpoint grid.

    Evolves:
        H^{n+1}(u_j) = H^n(u_j) + dt * ell(X^n(u_j))
        X^{n+1}(u_i) = x0(u_i) + mu*t_{n+1} + r*t_{n+1}*R_W(u_i)
                       - sum_j W(u_i,u_j) H^{n+1}(u_j) * du

    where du = 1/M is the quadrature weight.

    For factorized kernels W = A_mat @ diag(sigma) @ B_mat^T with M modes,
    pass `A_fac` and `B_fac` instead of `W_full` for memory efficiency.

    Args:
        x0:     Initial profile, shape (M,).
        W:      Kernel matrix, shape (M, M).  Precomputed.
        R_W:    Directed imbalance profile, shape (M,), default zeros.
        mu:     Drift scalar.
        r:      Imbalance scaling.
        T:      Horizon.
        dt:     Time step.
        ell:    Loss function callable.
        du:     Spatial quadrature weight (default 1/M).
    """

    def __init__(
        self,
        x0: np.ndarray,
        W: np.ndarray,
        R_W: np.ndarray | None = None,
        mu: float = 0.0,
        r: float = 0.0,
        T: float = 1.0,
        dt: float = 2e-3,
        ell: Callable[[np.ndarray], np.ndarray] = None,
        du: float | None = None,
    ) -> None:
        from .loss import hard_threshold
        self.x0 = np.asarray(x0, dtype=float)
        self.W = np.asarray(W, dtype=float)
        self.M = len(x0)
        self.R_W = np.zeros(self.M) if R_W is None else np.asarray(R_W, dtype=float)
        self.mu = float(mu)
        self.r = float(r)
        self.T = float(T)
        self.dt = float(dt)
        self.ell = hard_threshold if ell is None else ell
        self.du = 1.0 / self.M if du is None else float(du)

    def solve(self) -> dict:
        """Run explicit-Euler integration.

        Returns:
            dict with keys:
                't_grid' : shape (n_steps+1,)
                'X'      : shape (n_steps+1, M)
                'H'      : shape (n_steps+1, M)
                'h'      : shape (n_steps+1,)   threshold fraction (grid average)
        """
        M, dt, T, du = self.M, self.dt, self.T, self.du
        n_steps = int(round(T / dt))
        t_grid = np.linspace(0.0, T, n_steps + 1)

        X = np.empty((n_steps + 1, M))
        H = np.zeros((n_steps + 1, M))
        h = np.empty(n_steps + 1)

        X[0] = self.x0.copy()
        h[0] = np.mean(self.ell(X[0]))

        for n in range(n_steps):
            t_next = t_grid[n + 1]
            H[n + 1] = H[n] + dt * self.ell(X[n])
            # X = x0 + mu*t + r*t*R_W - W @ H * du
            X[n + 1] = (
                self.x0
                + self.mu * t_next
                + self.r * t_next * self.R_W
                - (self.W @ H[n + 1]) * du
            )
            h[n + 1] = np.mean(self.ell(X[n + 1]))

        return {"t_grid": t_grid, "X": X, "H": H, "h": h}
