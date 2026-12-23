"""Orthogonal tangent-space and tangent-cone projectors for embedded equality/box-constrained manifolds."""

from __future__ import annotations

import torch

from learning.manifolds.nonnegative_quadratic_program import solve_nonnegative_quadratic_program
from learning.manifolds.trajectory_metric import (
    IDENTITY_METRIC_FACTOR,
    MetricFactor,
    assemble_block_diag,
    factorize_spd_cholesky,
    solve_with_cholesky,
)

MANIFOLD_DAMPING = 1e-6
CLOSED_FORM_GRAM_DIM = 3  # _solve_3x3_spd avoids batched LAPACK Cholesky overhead (~4x faster on large 3x3 batches)
CHOLESKY_DIAG_FLOOR = 1e-12
PROJECTION_BOUND_EPS = 1e-12  # normalized margin for detecting a joint sitting on an active bound
FLOAT32_BOUND_EPS = 1e-5  # normalized margin for detecting active bounds in float32 tangent-cone projection
BOX_STEP_DIRECTION_EPS = 1e-12  # minimum normalized direction magnitude for computing step-to-boundary ratios
BOX_HIT_REL_TOL = 1e-12  # relative tolerance identifying coordinates that hit a box bound at alpha_box
BOX_HIT_ABS_TOL = 1e-12  # absolute tolerance identifying coordinates that hit a box bound at alpha_box


def to_cpu_float64(tensor: torch.Tensor) -> torch.Tensor:
    """Convert ``tensor`` to float64 on CPU (MPS has no float64 support)."""
    return tensor.detach().cpu().to(torch.float64)


def assemble_block_jacobian(j_blocks: torch.Tensor) -> torch.Tensor:
    """Assemble per-step constraint Jacobians ``(..., H, m, n)`` into block-diagonal ``(..., H m, H n)``."""
    return assemble_block_diag(j_blocks)


def compute_box_step_limit(
    x: torch.Tensor,
    step: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    max_alpha: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Largest feasible step scale ``alpha <= max_alpha`` keeping ``lo <= x + alpha * step <= hi``:
    ``alpha_box = min(min_{d_i > eps} (u_i - x_i) / d_i, min_{d_i < -eps} (l_i - x_i) / d_i)``,
    ``alpha = min(max_alpha, alpha_box)`` (active-set step-to-boundary blocking to preserve 
    linearized feasibility J_tilde dq = 0, contrasted with componentwise box projection in Bertsekas, 
    1982).

    Inputs ``x, step (..., n)`` and bounds ``lo, hi`` are in normalized coordinates. Returns
    ``(alpha (..., 1), hit_bound (..., n))`` where ``hit_bound`` marks coordinates blocking at ``alpha_box < max_alpha``.
    """
    max_alpha_t = torch.as_tensor(max_alpha, dtype=x.dtype, device=x.device)
    if max_alpha_t.ndim == x.ndim - 1:
        max_alpha_t = max_alpha_t.unsqueeze(-1)
    pos = step > BOX_STEP_DIRECTION_EPS
    neg = step < -BOX_STEP_DIRECTION_EPS
    safe_step = torch.where(pos | neg, step, torch.ones_like(step))
    ratio_hi = (hi - x).clamp(min=0.0) / safe_step
    ratio_lo = (lo - x).clamp(max=0.0) / safe_step
    inf = torch.full_like(step, float("inf"))
    alpha_per_coord = torch.where(pos, ratio_hi, torch.where(neg, ratio_lo, inf))
    alpha_box = alpha_per_coord.amin(dim=-1, keepdim=True)
    alpha = torch.minimum(max_alpha_t, alpha_box)
    hit_bound = (alpha_box < max_alpha_t) & (
        alpha_per_coord <= alpha_box * (1.0 + BOX_HIT_REL_TOL) + BOX_HIT_ABS_TOL
    )
    return alpha, hit_bound


def _solve_3x3_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(3, 3)`` SPD matrices via closed-form Cholesky (CPU/MPS/CUDA safe)."""
    l00 = torch.sqrt(torch.clamp(G[..., 0, 0], min=CHOLESKY_DIAG_FLOOR))
    l10 = G[..., 1, 0] / l00
    l20 = G[..., 2, 0] / l00
    l11 = torch.sqrt(torch.clamp(G[..., 1, 1] - l10 * l10, min=CHOLESKY_DIAG_FLOOR))
    l21 = (G[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt(torch.clamp(G[..., 2, 2] - l20 * l20 - l21 * l21, min=CHOLESKY_DIAG_FLOOR))

    y0 = b[..., 0] / l00
    y1 = (b[..., 1] - l10 * y0) / l11
    y2 = (b[..., 2] - l20 * y0 - l21 * y1) / l22

    x2 = y2 / l22
    x1 = (y1 - l21 * x2) / l11
    x0 = (y0 - l10 * x1 - l20 * x2) / l00
    return torch.stack([x0, x1, x2], dim=-1)


def solve_damped_gram(
    damped_gram: torch.Tensor,
    b: torch.Tensor,
    *,
    gram_chol: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve ``J G^{-1} J^T x = b`` given ``J G^{-1} J^T + MANIFOLD_DAMPING I`` with one iterative refinement step
    cutting damping bias from ``O(damping)`` to ``O(damping^2)``."""
    if gram_chol is None and damped_gram.shape[-1] == CLOSED_FORM_GRAM_DIM and b.ndim == damped_gram.ndim - 1:
        x = _solve_3x3_spd(damped_gram, b)
        return x + _solve_3x3_spd(damped_gram, MANIFOLD_DAMPING * x)
    chol = factorize_spd_cholesky(damped_gram) if gram_chol is None else gram_chol
    x = solve_with_cholesky(chol, b)
    return x + solve_with_cholesky(chol, MANIFOLD_DAMPING * x)


class ManifoldTangentProjector:
    """``G``-orthogonal projections onto ``T_q M`` and the boundary tangent cone ``T_q^{cone} M``."""

    def __init__(self, constraint_dim: int) -> None:
        self.constraint_dim = int(constraint_dim)

    def compute_projector_factors(
        self,
        j_tilde: torch.Tensor,
        metric_factor: MetricFactor = IDENTITY_METRIC_FACTOR,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(j_tilde, left_op)`` with ``left_op = G^{-1} J^T (J G^{-1} J^T + damping I)^{-1}``."""
        m_eff = j_tilde.shape[-2]
        eye_m = torch.eye(m_eff, dtype=j_tilde.dtype, device=j_tilde.device).expand(*j_tilde.shape[:-2], m_eff, m_eff)
        g_inv_jt = metric_factor.solve_matrix(j_tilde.transpose(-1, -2))
        gram = torch.matmul(j_tilde, g_inv_jt) + MANIFOLD_DAMPING * eye_m
        gram_inv = solve_damped_gram(gram, eye_m)
        return j_tilde, torch.matmul(g_inv_jt, gram_inv)

    @staticmethod
    def apply_projector_factors(
        v_norm: torch.Tensor, j_tilde: torch.Tensor, left_op: torch.Tensor
    ) -> torch.Tensor:
        """Apply precomputed tangent projector factors ``(j_tilde, left_op)`` to ``v_norm``."""
        jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
        left = left_op.to(device=v_norm.device, dtype=v_norm.dtype)
        d_left = left.shape[-2]
        if v_norm.ndim >= 2 and v_norm.shape[-1] != d_left and v_norm.shape[-2] * v_norm.shape[-1] == d_left:
            v_work = v_norm.reshape(*v_norm.shape[:-2], d_left)
            if jt.shape[-1] == v_norm.shape[-1]:
                jv = torch.einsum("...hmn,...hn->...hm", jt, v_norm).reshape(*v_norm.shape[:-2], -1)
            else:
                jv = torch.einsum("...mn,...n->...m", jt, v_work)
            out = v_work - torch.einsum("...dm,...m->...d", left, jv)
            return out.view(v_norm.shape)
        jv = torch.einsum("...mn,...n->...m", jt, v_norm)
        return v_norm - torch.einsum("...nm,...m->...n", left, jv)

    def project_free_tangent(
        self,
        j_tilde: torch.Tensor,
        held: torch.Tensor,
        v: torch.Tensor,
        eye_m: torch.Tensor,
        metric_factor: MetricFactor = IDENTITY_METRIC_FACTOR,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``v`` in metric ``G`` onto ``{u : J u = 0, u_i = 0 for i in held}``, returning ``(P^G_free v, lam)``."""
        free = (~held).to(dtype=v.dtype)
        if not bool(held.any()):
            ginv_jt = metric_factor.solve_matrix(j_tilde.transpose(-1, -2))
            gram = torch.matmul(j_tilde, ginv_jt) + MANIFOLD_DAMPING * eye_m
            lam = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_tilde, v))
            return v - torch.matmul(ginv_jt, lam.unsqueeze(-1)).squeeze(-1), lam

        gv = metric_factor.apply(v) * free
        j_free = j_tilde * free.unsqueeze(-2)
        rhs = torch.cat([j_free.transpose(-1, -2), gv.unsqueeze(-1)], dim=-1)
        sol = metric_factor.solve_free(free, rhs, has_held=True)
        ginv_jt = sol[..., :-1]
        ginv_gv = sol[..., -1]
        gram = torch.matmul(j_free, ginv_jt) + MANIFOLD_DAMPING * eye_m
        lam = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_free, ginv_gv))
        u = (ginv_gv - torch.matmul(ginv_jt, lam.unsqueeze(-1)).squeeze(-1)) * free
        return u, lam

    def project_tangent_cone(
        self,
        q_norm: torch.Tensor,
        j_tilde: torch.Tensor,
        v_norm: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        metric_factor: MetricFactor = IDENTITY_METRIC_FACTOR,
    ) -> torch.Tensor:
        """``G``-orthogonal projection onto the tangent cone ``T_q^{cone} M``:
        ``P^G_{T_q^{cone} M}(v) = argmin_w ||w - v||_G^2  s.t.  J w = 0,  E^T w >= 0``
        where ``E = [s_i e_i] in R^{d x k}`` collects the ``k`` active-bound unit vectors with ``s_i = +1`` at lower
        bounds and ``s_i = -1`` at upper bounds (Chen & Lipman, ICLR 2024, App. G.2; dual nonnegative QP reduction,
        own derivation; Lawson & Hanson, SIAM, 1995, Ch. 23).

        Eliminating the equality multiplier ``lambda`` from the KKT system ``G(w - v) + J^T lambda - E mu = 0`` via
        ``Pi = I - G^{-1} J^T (J G^{-1} J^T + delta I)^{-1} J`` yields ``w(mu) = Pi (v + G^{-1} E mu)`` and
        ``E^T w = a + S mu``, reducing the problem to the ``k``-dimensional strictly convex nonnegative QP:
        ``mu* = argmin_{mu >= 0} 0.5 * mu^T S mu + a^T mu``, ``S = E^T Pi G^{-1} E``, ``a = E^T Pi v``.

        Inputs are in normalized coordinates, supporting both per-step ``(..., n)`` and coupled ``(..., H, n)``
        layouts (flattened internally to ``d = H n``). ``solve_nonnegative_quadratic_program`` terminates finitely;
        the final ``project_free_tangent`` call on the binding set ``B = {i : mu*_i > 0}`` ensures ``w_i == 0``
        exactly on ``B`` and ``J w = 0``.
        """
        orig_shape = v_norm.shape
        m_eff, d_dim = j_tilde.shape[-2], j_tilde.shape[-1]
        is_coupled = q_norm.ndim >= 2 and q_norm.shape[-1] != d_dim and q_norm.shape[-2] * q_norm.shape[-1] == d_dim
        if is_coupled:
            batch_prefix = q_norm.shape[:-2]
            horizon, n = q_norm.shape[-2], q_norm.shape[-1]
            q_w = q_norm.reshape(*batch_prefix, d_dim)
            v_w = v_norm.reshape(*batch_prefix, d_dim)
            lo_w = lo.view(*([1] * len(batch_prefix)), 1, n).expand(*batch_prefix, horizon, n).reshape(*batch_prefix, d_dim)
            hi_w = hi.view(*([1] * len(batch_prefix)), 1, n).expand(*batch_prefix, horizon, n).reshape(*batch_prefix, d_dim)
        else:
            batch_prefix = q_norm.shape[:-1]
            q_w, v_w, lo_w, hi_w = q_norm, v_norm, lo, hi

        eye_m = torch.eye(m_eff, dtype=q_norm.dtype, device=q_norm.device)
        bound_eps = PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS
        at_lo = q_w <= lo_w + bound_eps
        at_hi = (q_w >= hi_w - bound_eps) & (~at_lo)

        factor_work = metric_factor.expand_batch(batch_prefix)
        j_work = j_tilde if j_tilde.shape[:-2] == batch_prefix else j_tilde.expand(*batch_prefix, m_eff, d_dim)
        ginv_jt = factor_work.solve_matrix(j_work.transpose(-1, -2))
        gram = torch.matmul(j_work, ginv_jt) + MANIFOLD_DAMPING * eye_m
        gram_chol = factorize_spd_cholesky(gram) if m_eff != CLOSED_FORM_GRAM_DIM else None
        lam_0 = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_work, v_w), gram_chol=gram_chol)
        u_0 = v_w - torch.matmul(ginv_jt, lam_0.unsqueeze(-1)).squeeze(-1)

        if not bool((at_lo | at_hi).any()):
            return u_0.view(orig_shape)

        viol = ((at_lo & (u_0 < 0.0)) | (at_hi & (u_0 > 0.0))).any(dim=-1)
        if not bool(viol.any()):
            return u_0.view(orig_shape)

        j_sub = j_work[viol]
        v_sub = v_w[viol]
        u0_sub = u_0[viol]
        ginv_jt_sub = ginv_jt[viol]
        gram_sub = gram[viol]
        gram_chol_sub = None if gram_chol is None else gram_chol[viol]
        at_lo_sub = at_lo[viol]
        at_hi_sub = at_hi[viol]
        n_viol = j_sub.shape[0]
        factor_sub = factor_work.select(viol)

        cand_mask = at_lo_sub | at_hi_sub
        k_max = int(cand_mask.sum(dim=-1).max().item())
        row_nz, col_nz = cand_mask.nonzero(as_tuple=True)
        ranks = (torch.cumsum(cand_mask.to(torch.long), dim=-1) - 1)[row_nz, col_nz]

        cand_idx = torch.zeros((n_viol, k_max), dtype=torch.long, device=q_w.device)
        valid_mask = torch.zeros((n_viol, k_max), dtype=torch.bool, device=q_w.device)
        cand_sign = torch.zeros((n_viol, k_max), dtype=q_w.dtype, device=q_w.device)
        cand_idx[row_nz, ranks] = col_nz
        valid_mask[row_nz, ranks] = True
        cand_sign[row_nz, ranks] = torch.where(at_lo_sub[row_nz, col_nz], 1.0, -1.0).to(q_w.dtype)

        e_mat = torch.zeros((n_viol, d_dim, k_max), dtype=q_w.dtype, device=q_w.device)
        e_mat.scatter_(1, cand_idx.unsqueeze(1), cand_sign.unsqueeze(1))

        a_vec = torch.einsum("bdk,bd->bk", e_mat, u0_sub)
        g_inv_e = factor_sub.solve_matrix(e_mat)
        j_g_inv_e = torch.matmul(j_sub, g_inv_e)
        y_mat = solve_damped_gram(gram_sub, j_g_inv_e, gram_chol=gram_chol_sub)
        pi_g_inv_e = g_inv_e - torch.matmul(ginv_jt_sub, y_mat)
        s_mat = torch.matmul(e_mat.transpose(-1, -2), pi_g_inv_e)
        s_mat = 0.5 * (s_mat + s_mat.transpose(-1, -2))

        mu = solve_nonnegative_quadratic_program(s_mat, a_vec, valid_mask=valid_mask)
        binding_k = valid_mask & (mu > 0.0)
        held_sub = torch.zeros((n_viol, d_dim), dtype=torch.bool, device=q_w.device)
        b_rows, k_cols = binding_k.nonzero(as_tuple=True)
        held_sub[b_rows, cand_idx[b_rows, k_cols]] = True

        u_sub, _ = self.project_free_tangent(j_sub, held_sub, v_sub, eye_m, metric_factor=factor_sub)
        if len(batch_prefix) == 0:
            return u_sub.view(orig_shape)
        u_out = u_0.clone()
        u_out[viol] = u_sub
        return u_out.view(orig_shape)
