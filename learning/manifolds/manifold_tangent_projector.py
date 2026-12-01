"""Orthogonal tangent-space and tangent-cone projectors for embedded equality/box-constrained manifolds."""

from __future__ import annotations

from collections.abc import Callable

import torch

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


def _solve_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(m, m)`` SPD matrices, using the closed-form 3x3 fast path when ``m == 3``."""
    if G.shape[-1] == 3:
        return _solve_3x3_spd(G, b)
    chol = torch.linalg.cholesky(G)
    return torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)


def solve_damped_gram(damped_gram: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``J J^T x = b`` given ``J J^T + MANIFOLD_DAMPING I`` with one iterative refinement step
    cutting damping bias from ``O(damping)`` to ``O(damping^2)``."""
    x = _solve_spd(damped_gram, b)
    return x + _solve_spd(damped_gram, MANIFOLD_DAMPING * x)


class ManifoldTangentProjector:
    """Orthogonal projections onto ``T_q M`` and the boundary tangent cone ``T_q^{cone} M``."""

    def __init__(self, constraint_dim: int) -> None:
        self.constraint_dim = int(constraint_dim)

    def build_projector(self, j_tilde: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return linear callable ``P(v) = v - J^T (J J^T)^{-1} J v`` for normalized Jacobian ``j_tilde (..., m, n)``."""
        eye = torch.eye(self.constraint_dim, dtype=j_tilde.dtype, device=j_tilde.device)
        gram = j_tilde @ j_tilde.transpose(-1, -2) + MANIFOLD_DAMPING * eye

        def project(v_norm: torch.Tensor) -> torch.Tensor:
            jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
            g = gram.to(device=v_norm.device, dtype=v_norm.dtype)
            lam = solve_damped_gram(g, torch.einsum("...mn,...n->...m", jt, v_norm))
            return v_norm - torch.einsum("...mn,...m->...n", jt, lam)

        return project

    def project_free_tangent(
        self,
        j_tilde: torch.Tensor,
        held: torch.Tensor,
        v: torch.Tensor,
        eye_m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``v`` onto ``{u : J u = 0, u_i = 0 for i in held}``, returning ``(P_free v, lam)``."""
        free = (~held).to(dtype=v.dtype)
        v_free = v * free
        j_free = j_tilde * free.unsqueeze(-2)
        gram = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye_m
        lam = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_free, v_free))
        return v_free - torch.einsum("...mn,...m->...n", j_free, lam), lam

    def project_tangent_cone(
        self,
        q_norm: torch.Tensor,
        j_tilde: torch.Tensor,
        v_norm: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
    ) -> torch.Tensor:
        """Orthogonal projection onto the tangent cone ``T_q^{cone} M``:
        ``P_{T_q^{cone} M}(v) = argmin_u ||u - v||^2  s.t.  J u = 0,  u_i >= 0 if q_i = lo_i,  u_i <= 0 if q_i = hi_i``
        (Chen & Lipman, ICLR 2024, App. G.2 boundary tangency; KKT active-set solver, own derivation), in normalized
        coordinates for configurations ``(..., n)``; stops in at most ``n + 1`` active-set updates once active bounds
        stabilize."""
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
