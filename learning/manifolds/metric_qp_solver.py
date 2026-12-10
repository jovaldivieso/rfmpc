"""Equality- and soft-inequality-constrained metric QP solver via Lagrangian dual NNLS reduction."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls

from learning.manifolds.manifold_tangent_projector import MANIFOLD_DAMPING

QP_DUAL_JITTER = 1e-12  # initial dual Hessian regularization before escalating
QP_DUAL_ACTIVE_TOL = 1e-12  # primal inequality tolerance for bypassing the dual NNLS solve


def solve_metric_equality_inequality_qp(
    g_mat: np.ndarray | None,
    j_tilde: np.ndarray,
    h_rhs: np.ndarray,
    d_des: np.ndarray,
    c_ineq: np.ndarray,
    b_ineq: np.ndarray,
    slack_penalties: np.ndarray | float,
    *,
    g_factor: tuple[np.ndarray, bool] | None = None,
) -> np.ndarray:
    """Solve the equality- and soft-inequality-constrained metric QP via exact Lagrangian dual NNLS reduction.

    Problem (own derivation):
        min_{dy, s >= 0}  0.5 (dy - d_des)^T G (dy - d_des) + 0.5 sum_k rho_k s_k^2
        s.t.              J dy = -h_rhs,    C dy + s >= b_ineq.

    Method: solve the equality-constrained subproblem ``dy_0 = d_des - G^{-1} J^T Gamma^{-1} (h_rhs + J d_des)``
    with iterative refinement on damped ``Gamma = J G^{-1} J^T + MANIFOLD_DAMPING I``. If ``C dy_0 >= b_ineq``,
    return ``dy_0`` immediately. Otherwise reduce to the dual QP ``min_{mu >= 0} 0.5 mu^T Q mu + r^T mu`` with
    ``Q = C P_J^G G^{-1} C^T + diag(1 / rho)`` and ``r = C dy_0 - b_ineq``, solved via Cholesky factorization
    followed by exact Lawson-Hanson NNLS (``scipy.optimize.nnls``). Accepts an optional precomputed Cholesky factor
    ``g_factor = cho_factor(g_mat, lower=True)`` to avoid re-factorizing ``G`` across SQP iterations.
    """
    d_dim = len(d_des)
    m_eff = len(h_rhs)

    if g_factor is None and g_mat is not None:
        g_factor = cho_factor(g_mat, lower=True, check_finite=False)

    def apply_g_inv(rhs: np.ndarray) -> np.ndarray:
        if g_factor is None:
            return rhs
        return cho_solve(g_factor, rhs, check_finite=False)

    if m_eff > 0:
        g_inv_jt = apply_g_inv(j_tilde.T)
        gram = j_tilde @ g_inv_jt + MANIFOLD_DAMPING * np.eye(m_eff, dtype=np.float64)
        gram_factor = cho_factor(gram, lower=True, check_finite=False)

        def solve_gram(rhs: np.ndarray) -> np.ndarray:
            sol = cho_solve(gram_factor, rhs, check_finite=False)
            return sol + cho_solve(gram_factor, MANIFOLD_DAMPING * sol, check_finite=False)

        lam = solve_gram(h_rhs + j_tilde @ d_des)
        dy_0 = d_des - g_inv_jt @ lam
    else:
        g_inv_jt = np.zeros((d_dim, 0), dtype=np.float64)
        solve_gram = None
        dy_0 = d_des.copy()

    if len(b_ineq) == 0:
        return dy_0

    residual = c_ineq @ dy_0 - b_ineq
    if np.all(residual >= -QP_DUAL_ACTIVE_TOL):
        return dy_0

    g_inv_ct = apply_g_inv(c_ineq.T)
    if m_eff > 0:
        assert solve_gram is not None
        proj_c_inv = g_inv_ct - g_inv_jt @ solve_gram(j_tilde @ g_inv_ct)
    else:
        proj_c_inv = g_inv_ct

    penalties = np.broadcast_to(np.asarray(slack_penalties, dtype=np.float64), (len(b_ineq),))
    q_dual = 0.5 * (c_ineq @ proj_c_inv + (c_ineq @ proj_c_inv).T) + np.diag(1.0 / np.maximum(penalties, 1.0))
    chol = None
    jitter = QP_DUAL_JITTER
    eye_k = np.eye(len(b_ineq), dtype=np.float64)
    for _ in range(8):
        try:
            chol = np.linalg.cholesky(q_dual + jitter * eye_k)
            break
        except np.linalg.LinAlgError:
            jitter *= 100.0
    if chol is None:
        return dy_0

    rhs_z = solve_triangular(chol, -residual, lower=True, check_finite=False)
    mu, _ = nnls(chol.T, rhs_z)
    return dy_0 + proj_c_inv @ mu
