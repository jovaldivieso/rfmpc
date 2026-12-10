"""Active-set linearized equality- and box-constrained QP projections for closest-point steps."""

from __future__ import annotations

import torch

from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING,
    solve_damped_gram,
    solve_free_metric_system,
)


def project_on_linearization_euclidean(
    x: torch.Tensor,
    j_tilde: torch.Tensor,
    target: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    at_lower: torch.Tensor,
    at_upper: torch.Tensor,
    constraint_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Active-set solution of ``min ||y - x||  s.t.  J y = target, lo <= y <= hi``."""
    eye = torch.eye(constraint_dim, dtype=x.dtype, device=x.device)
    y = x
    for _ in range(x.shape[-1] + 1):
        held = at_lower | at_upper
        bound = torch.where(at_lower, lo, hi)
        base = torch.where(held, bound, x)
        j_free = j_tilde * (~held).to(dtype=x.dtype).unsqueeze(-2)
        gram = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye
        mu = solve_damped_gram(gram, torch.einsum("...mn,...n->...m", j_tilde, base) - target)
        normal = torch.einsum("...mn,...m->...n", j_tilde, mu)
        y = torch.where(held, bound, x - normal)
        multiplier = y - x + normal
        release = (at_lower & (multiplier < 0)) | (at_upper & (multiplier > 0))
        new_lower = (at_lower & ~release) | (~held & (y < lo))
        new_upper = (at_upper & ~release) | (~held & (y > hi))
        if torch.equal(new_lower, at_lower) and torch.equal(new_upper, at_upper):
            break
        at_lower, at_upper = new_lower, new_upper
    return torch.clamp(y, lo, hi), at_lower, at_upper


def project_on_linearization_metric(
    x: torch.Tensor,
    j_tilde: torch.Tensor,
    target: torch.Tensor,
    g_mat: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    at_lower: torch.Tensor,
    at_upper: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Active-set solution of ``min 0.5 ||y - x||^2_G  s.t.  J y = target, lo <= y <= hi``."""
    m_eff, d_dim = j_tilde.shape[-2], j_tilde.shape[-1]
    eye_m = torch.eye(m_eff, dtype=x.dtype, device=x.device)
    y = x
    for _ in range(d_dim + 1):
        held = at_lower | at_upper
        free = (~held).to(dtype=x.dtype)
        bound = torch.where(at_lower, lo, hi)
        base = torch.where(held, bound, x)
        delta_held = torch.where(held, bound - x, torch.zeros_like(x))
        rhs_off = -torch.matmul(g_mat, delta_held.unsqueeze(-1)).squeeze(-1) * free
        j_free = j_tilde * free.unsqueeze(-2)
        sol = solve_free_metric_system(
            g_mat,
            free,
            torch.cat([j_free.transpose(-1, -2), rhs_off.unsqueeze(-1)], dim=-1),
            has_held=bool(held.any()),
        )
        ginv_jt = sol[..., :-1]
        ginv_rhs = sol[..., -1]
        gram = torch.matmul(j_free, ginv_jt) + MANIFOLD_DAMPING * eye_m
        residual = torch.einsum("...mn,...n->...m", j_tilde, base) - target
        mu = solve_damped_gram(gram, residual + torch.einsum("...mn,...n->...m", j_free, ginv_rhs))
        delta_free = ginv_rhs - torch.matmul(ginv_jt, mu.unsqueeze(-1)).squeeze(-1)
        y = torch.where(held, bound, x + delta_free)
        multiplier = torch.matmul(g_mat, (y - x).unsqueeze(-1)).squeeze(-1) + torch.einsum(
            "...mn,...m->...n", j_tilde, mu
        )
        release = (at_lower & (multiplier < 0)) | (at_upper & (multiplier > 0))
        new_lower = (at_lower & ~release) | (~held & (y < lo))
        new_upper = (at_upper & ~release) | (~held & (y > hi))
        if torch.equal(new_lower, at_lower) and torch.equal(new_upper, at_upper):
            break
        at_lower, at_upper = new_lower, new_upper
    return torch.clamp(y, lo, hi), at_lower, at_upper
