"""Orthogonal tangent-space and tangent-cone projectors for embedded equality/box-constrained manifolds."""

from __future__ import annotations

from collections.abc import Callable

import torch

from learning.manifolds.trajectory_metric import (
    HELD_DIAG_PENALTY,
    assemble_block_diag,
    factorize_spd_cholesky,
    solve_spd_system,
    solve_with_cholesky,
)

MANIFOLD_DAMPING = 1e-6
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


def solve_free_metric_system(
    g_mat: torch.Tensor,
    free: torch.Tensor,
    rhs: torch.Tensor,
    *,
    g_chol: torch.Tensor | None = None,
    has_held: bool | None = None,
) -> torch.Tensor:
    """Solve ``G_eff x = rhs`` restricted to unmasked coordinates ``free`` (holding ``1 - free`` via ``HELD_DIAG_PENALTY``)."""
    held_active = bool((free < 0.5).any()) if has_held is None else bool(has_held)
    if not held_active:
        chol = factorize_spd_cholesky(g_mat) if g_chol is None else g_chol
        return solve_with_cholesky(chol, rhs)
    g_eff = g_mat * (free.unsqueeze(-1) * free.unsqueeze(-2)) + torch.diag_embed(1.0 - free) * HELD_DIAG_PENALTY
    return solve_spd_system(g_eff, rhs)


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
    if gram_chol is None and damped_gram.shape[-1] == 3 and b.ndim == damped_gram.ndim - 1:
        x = _solve_3x3_spd(damped_gram, b)
        return x + _solve_3x3_spd(damped_gram, MANIFOLD_DAMPING * x)
    chol = factorize_spd_cholesky(damped_gram) if gram_chol is None else gram_chol
    x = solve_with_cholesky(chol, b)
    return x + solve_with_cholesky(chol, MANIFOLD_DAMPING * x)


class ManifoldTangentProjector:
    """``G``-orthogonal projections onto ``T_q M`` and the boundary tangent cone ``T_q^{cone} M``."""

    def __init__(self, constraint_dim: int) -> None:
        self.constraint_dim = int(constraint_dim)

    def build_projector(
        self,
        j_tilde: torch.Tensor,
        g_mat: torch.Tensor | None = None,
        *,
        g_chol: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return linear callable ``P^G(v) = v - G^{-1} J^T (J G^{-1} J^T)^{-1} J v`` for ``j_tilde (..., m_eff, d)``."""
        if g_mat is None and g_chol is None:
            eye = torch.eye(self.constraint_dim, dtype=j_tilde.dtype, device=j_tilde.device)
            gram = j_tilde @ j_tilde.transpose(-1, -2) + MANIFOLD_DAMPING * eye

            def project_euclidean(v_norm: torch.Tensor) -> torch.Tensor:
                jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
                g = gram.to(device=v_norm.device, dtype=v_norm.dtype)
                lam = solve_damped_gram(g, torch.einsum("...mn,...n->...m", jt, v_norm))
                return v_norm - torch.einsum("...mn,...m->...n", jt, lam)

            return project_euclidean

        m_eff, d_dim = j_tilde.shape[-2], j_tilde.shape[-1]
        eye_m = torch.eye(m_eff, dtype=j_tilde.dtype, device=j_tilde.device).expand(*j_tilde.shape[:-2], m_eff, m_eff)
        if g_chol is not None:
            chol = g_chol.to(dtype=j_tilde.dtype, device=j_tilde.device)
        else:
            assert g_mat is not None
            chol = factorize_spd_cholesky(g_mat.to(dtype=j_tilde.dtype, device=j_tilde.device))
        g_inv_jt = solve_with_cholesky(chol, j_tilde.transpose(-1, -2))
        gram = torch.matmul(j_tilde, g_inv_jt) + MANIFOLD_DAMPING * eye_m
        # Precompute Gram inverse (via solve_damped_gram) on j_tilde's device so runtime/autograd projections stay pure matmuls.
        gram_inv = solve_damped_gram(gram, eye_m)
        left_op = torch.matmul(g_inv_jt, gram_inv)

        def project_metric(v_norm: torch.Tensor) -> torch.Tensor:
            orig_shape = v_norm.shape
            jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
            left = left_op.to(device=v_norm.device, dtype=v_norm.dtype)
            is_coupled_chunk = v_norm.ndim >= 2 and v_norm.shape[-1] != d_dim and v_norm.shape[-2] * v_norm.shape[-1] == d_dim
            v_work = v_norm.reshape(*v_norm.shape[:-2], d_dim) if is_coupled_chunk else v_norm
            jv = torch.einsum("...mn,...n->...m", jt, v_work)
            out = v_work - torch.einsum("...dm,...m->...d", left, jv)
            return out.view(orig_shape)

        return project_metric

    def project_free_tangent(
        self,
        j_tilde: torch.Tensor,
        held: torch.Tensor,
        v: torch.Tensor,
        eye_m: torch.Tensor,
        g_mat: torch.Tensor | None = None,
        *,
        g_chol: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``v`` in metric ``G`` onto ``{u : J u = 0, u_i = 0 for i in held}``, returning ``(P^G_free v, lam)``."""
        free = (~held).to(dtype=v.dtype)
        if g_mat is None:
            v_free = v * free
            j_free = j_tilde * free.unsqueeze(-2)
            gram = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye_m
            lam = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_free, v_free))
            return v_free - torch.einsum("...mn,...m->...n", j_free, lam), lam

        has_held = bool(held.any())
        if not has_held:
            ginv_jt = solve_free_metric_system(
                g_mat, free, j_tilde.transpose(-1, -2), g_chol=g_chol, has_held=False
            )
            gram = torch.matmul(j_tilde, ginv_jt) + MANIFOLD_DAMPING * eye_m
            lam = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_tilde, v))
            u = v - torch.matmul(ginv_jt, lam.unsqueeze(-1)).squeeze(-1)
            return u, lam

        gv = torch.matmul(g_mat, v.unsqueeze(-1)).squeeze(-1) * free
        j_free = j_tilde * free.unsqueeze(-2)
        rhs = torch.cat([j_free.transpose(-1, -2), gv.unsqueeze(-1)], dim=-1)
        sol = solve_free_metric_system(g_mat, free, rhs, has_held=True)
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
        g_mat: torch.Tensor | None = None,
        *,
        g_chol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``G``-orthogonal projection onto the tangent cone ``T_q^{cone} M``:
        ``P^G_{T_q^{cone} M}(v) = argmin_u ||u - v||_G^2  s.t.  J u = 0,  u_i >= 0 if q_i = lo_i,  u_i <= 0 if q_i = hi_i``
        (Chen & Lipman, ICLR 2024, App. G.2 boundary tangency; metric-KKT active-set solver, own derivation),
        stopping in at most ``d + 1`` active-set updates once active bounds stabilize."""
        if g_mat is None:
            eye_m = torch.eye(self.constraint_dim, dtype=q_norm.dtype, device=q_norm.device)
            bound_eps = PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS
            at_lo = q_norm <= lo + bound_eps
            at_hi = q_norm >= hi - bound_eps
            if not bool((at_lo | at_hi).any()):
                u, _ = self.project_free_tangent(j_tilde, at_lo, v_norm, eye_m)
                return u
            held_lo = torch.zeros_like(at_lo)
            held_hi = torch.zeros_like(at_hi)
            u = v_norm
            for _ in range(q_norm.shape[-1] + 1):
                held = held_lo | held_hi
                u, lam = self.project_free_tangent(j_tilde, held, v_norm, eye_m)
                mult = torch.einsum("...mn,...m->...n", j_tilde, lam) - v_norm
                release = (held_lo & (mult < 0)) | (held_hi & (mult > 0))
                new_lo = (held_lo & ~release) | ((~held) & at_lo & (u < 0))
                new_hi = (held_hi & ~release) | ((~held) & at_hi & (u > 0))
                if torch.equal(new_lo, held_lo) and torch.equal(new_hi, held_hi):
                    break
                held_lo, held_hi = new_lo, new_hi
            return u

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
            q_w, v_w, lo_w, hi_w = q_norm, v_norm, lo, hi

        eye_m = torch.eye(m_eff, dtype=q_norm.dtype, device=q_norm.device)
        bound_eps = PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS
        at_lo = q_w <= lo_w + bound_eps
        at_hi = q_w >= hi_w - bound_eps
        if not bool((at_lo | at_hi).any()):
            u, _ = self.project_free_tangent(j_tilde, at_lo, v_w, eye_m, g_mat=g_mat, g_chol=g_chol)
            return u.view(orig_shape)

        held_lo = torch.zeros_like(at_lo)
        held_hi = torch.zeros_like(at_hi)
        u = v_w
        for _ in range(d_dim + 1):
            held = held_lo | held_hi
            u, lam = self.project_free_tangent(j_tilde, held, v_w, eye_m, g_mat=g_mat, g_chol=g_chol)
            # KKT multiplier for G(u - v) + J^T lam - nu_lo + nu_hi = 0
            mult = torch.matmul(g_mat, (u - v_w).unsqueeze(-1)).squeeze(-1) + torch.einsum("...mn,...m->...n", j_tilde, lam)
            release = (held_lo & (mult < 0)) | (held_hi & (mult > 0))
            new_lo = (held_lo & ~release) | ((~held) & at_lo & (u < 0))
            new_hi = (held_hi & ~release) | ((~held) & at_hi & (u > 0))
            if torch.equal(new_lo, held_lo) and torch.equal(new_hi, held_hi):
                break
            held_lo, held_hi = new_lo, new_hi
        return u.view(orig_shape)
