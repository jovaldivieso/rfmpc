"""Small SPD box-constrained quadratic program solver."""

from __future__ import annotations

import numpy as np
import scipy.optimize

BOX_QP_MAX_ITERATIONS = 30
BOX_QP_BOUND_TOL = 1e-12
BOX_QP_STEP_EPS = 1e-15
BOX_QP_DUAL_TOL = 1e-10


def _solve_spd(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ x = rhs`` for a symmetric positive-definite matrix using Cholesky with a safe fallback."""
    try:
        factor = np.linalg.cholesky(matrix)
        return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    except np.linalg.LinAlgError:
        return np.linalg.solve(matrix, rhs)


def solve_box_qp(
    H: np.ndarray,
    g: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    max_iter: int = BOX_QP_MAX_ITERATIONS,
) -> np.ndarray:
    """Solve ``min_{lo <= x <= hi} 0.5 x^T H x + g^T x`` for a small SPD ``H`` with a primal active-set method from
    ``x = 0`` (feasible: ``lo <= 0 <= hi``), one bound added or released per iteration; SciPy's ``lsq_linear`` on the
    Cholesky factor solves it if that does not finish within ``max_iter`` iterations."""
    n = H.shape[0]
    x = np.clip(np.zeros(n, dtype=float), lo, hi)
    active = np.zeros(n, dtype=np.int8)  # -1 = lower bound, +1 = upper bound, 0 = free
    for _ in range(max_iter):
        free = active == 0
        x_try = np.where(active < 0, lo, np.where(active > 0, hi, x))
        if np.any(free):
            rhs = -(g[free] + H[np.ix_(free, ~free)] @ x_try[~free])
            x_cand = x_try.copy()
            x_cand[free] = _solve_spd(H[np.ix_(free, free)], rhs)
        else:
            x_cand = x_try

        d = x_cand - x
        alpha = 1.0
        block_idx = -1
        block_side = 0
        for i in range(n):
            if active[i] != 0:
                continue
            if x_cand[i] < lo[i] - BOX_QP_BOUND_TOL and d[i] < -BOX_QP_STEP_EPS:
                step_alpha = (lo[i] - x[i]) / d[i]
                if step_alpha < alpha:
                    alpha = step_alpha
                    block_idx = i
                    block_side = -1
            elif x_cand[i] > hi[i] + BOX_QP_BOUND_TOL and d[i] > BOX_QP_STEP_EPS:
                step_alpha = (hi[i] - x[i]) / d[i]
                if step_alpha < alpha:
                    alpha = step_alpha
                    block_idx = i
                    block_side = 1
        if block_idx >= 0:
            x = np.clip(x + max(0.0, alpha) * d, lo, hi)
            active[block_idx] = block_side
            continue

        x = np.clip(x_cand, lo, hi)
        grad = H @ x + g
        worst_idx = -1
        worst_dual = -BOX_QP_DUAL_TOL
        for i in range(n):
            if active[i] < 0 and grad[i] < worst_dual:
                worst_dual = grad[i]
                worst_idx = i
            elif active[i] > 0 and -grad[i] < worst_dual:
                worst_dual = -grad[i]
                worst_idx = i
        if worst_idx >= 0:
            active[worst_idx] = 0
            continue
        return x

    factor = np.linalg.cholesky(H)
    target = -np.linalg.solve(factor, g)
    return scipy.optimize.lsq_linear(factor.T, target, bounds=(lo, hi)).x

