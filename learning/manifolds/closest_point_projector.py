"""Feasibility restoration and closest-point projection onto constrained equality/box manifolds."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING,
    PROJECTION_BOUND_EPS,
    ManifoldTangentProjector,
    compute_box_step_limit,
    solve_damped_gram,
)

PROJECTION_MAX_STEP = 0.3  # [rad] longest physical step of one projection iterate
PROJECTION_ITERS = 100
PROJECTION_ARMIJO = 1e-4  # sufficient decrease of the projection's line search
PROJECTION_HALVINGS = 20
PROJECTION_TOL = 1e-9  # exact closest-point projection tolerance in float64
PROJECTION_RESTORE_TOL_RATIO = 1e-4  # feasibility tolerance relative to outer step tolerance so Armijo is noise-free
PROJECTION_RESTORE_TOL_FLOOR = 1e-13  # float64 floor for inner feasibility restoration
RESTORE_BOUND_EPS = 1e-6  # [rad] physical margin for holding a joint blocked by a bound during restoration
PROJECTION_STEP_FLOOR = 1e-12  # guards division by zero when clipping restoration step length
PROJECTION_DESCENT_EPS = 1e-16  # float64 relative floor on directional derivative to stop at rounding precision
BFGS_CURVATURE_EPS = 1e-10  # cautious BFGS curvature threshold s^T u > eps ||s|| ||u||
BFGS_NORM_FLOOR = 1e-36  # guards zero-norm curvature products in BFGS scaling
BFGS_INIT_SCALE_MIN = 1e-3  # lower clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_INIT_SCALE_MAX = 1e3  # upper clamp on Oren-Luenberger initial inverse-Hessian scale

ConstraintEvalFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
BoundsFn = Callable[[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]]


class ClosestPointProjector:
    """Closest-point projection ``pi(x) = argmin ||y - x||  s.t.  h(y) = 0, lower <= y <= upper`` (Chen & Lipman, Eq. 27)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        bounds_fn: BoundsFn,
        constraint_dim: int,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._bounds = bounds_fn
        self.constraint_dim = int(constraint_dim)

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "projection_tol": PROJECTION_TOL,
            "projection_restore_tol_ratio": PROJECTION_RESTORE_TOL_RATIO,
            "projection_restore_tol_floor": PROJECTION_RESTORE_TOL_FLOOR,
        }

    def restore(
        self,
        y: torch.Tensor,
        scale: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        tol: float = PROJECTION_TOL,
        held: torch.Tensor | None = None,
        max_iters: int = PROJECTION_ITERS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Restore ``y`` onto ``M`` by damped minimum-norm Gauss-Newton steps ``-J^+ h``, returning ``(y, h, J_tilde)``.

        ``held`` joints and joints pushing against an active bound are held fixed so remaining joints absorb ``h``.
        Steps longer than ``PROJECTION_MAX_STEP`` [rad] are shortened and scaled to the first hit joint bound
        (``compute_box_step_limit``) to preserve linearized feasibility; stops when ``||h||_inf < tol`` or at ``max_iters``.
        """
        orig_shape = y.shape
        n = orig_shape[-1]
        eye = torch.eye(self.constraint_dim, dtype=y.dtype, device=y.device)
        bound_eps = RESTORE_BOUND_EPS / scale
        y_flat = y.reshape(-1, n).clone()
        held_flat = None if held is None else held.reshape(-1, n)
        h_flat, j_h = self._constraint_and_jacobian(y_flat * scale)
        j_flat = j_h * scale
        for _ in range(max_iters):
            active = h_flat.abs().amax(dim=-1) >= tol
            if not bool(active.any()):
                break
            y_a, h_a, j_a = y_flat[active], h_flat[active], j_flat[active]
            blocked = held_flat[active].clone() if held_flat is not None else torch.zeros_like(y_a, dtype=torch.bool)
            j_work = j_a * (~blocked).to(dtype=y.dtype).unsqueeze(-2) if bool(blocked.any()) else j_a
            gram = j_work @ j_work.transpose(-1, -2) + MANIFOLD_DAMPING * eye
            step = -torch.einsum("...mn,...m->...n", j_work, solve_damped_gram(gram, h_a))
            for _ in range(n):
                outward = (~blocked) & (((y_a <= lo + bound_eps) & (step < 0)) | ((y_a >= hi - bound_eps) & (step > 0)))
                if not bool(outward.any()):
                    break
                blocked = blocked | outward
                j_free = j_a * (~blocked).to(dtype=y.dtype).unsqueeze(-2)
                gram_free = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye
                step_free = -torch.einsum("...mn,...m->...n", j_free, solve_damped_gram(gram_free, h_a))
                step = torch.where(outward.any(dim=-1, keepdim=True), step_free, step)
            length = torch.linalg.norm(step * scale, dim=-1, keepdim=True).clamp(min=PROJECTION_STEP_FLOOR)
            step_capped = step * torch.clamp(PROJECTION_MAX_STEP / length, max=1.0)
            alpha_box, _ = compute_box_step_limit(y_a, step_capped, lo, hi, max_alpha=1.0)
            y_new = torch.clamp(y_a + alpha_box * step_capped, lo, hi)
            h_new, j_h_new = self._constraint_and_jacobian(y_new * scale)
            y_flat[active] = y_new
            h_flat[active] = h_new
            j_flat[active] = j_h_new * scale
        return (
            y_flat.view(orig_shape),
            h_flat.view(*orig_shape[:-1], self.constraint_dim),
            j_flat.view(*orig_shape[:-1], self.constraint_dim, n),
        )

    def _project_on_linearization(
        self,
        x: torch.Tensor,
        j_tilde: torch.Tensor,
        target: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        at_lower: torch.Tensor,
        at_upper: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Active-set solution of ``min ||y - x||  s.t.  J y = target, lo <= y <= hi``."""
        eye = torch.eye(self.constraint_dim, dtype=x.dtype, device=x.device)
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

    def project_closest_point(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float = PROJECTION_TOL
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closest point ``pi(x) = argmin ||y - x||  s.t.  h(y) = 0, lower <= y <= upper`` per configuration, in the
        normalized metric (Chen & Lipman, 2023, Eq. 27), and the normalized constraint Jacobian there; float64 inputs
        of shape ``(..., n)``.

        Algorithm: feasible restoration onto ``M`` followed by active-set Riemannian BFGS in the free-joint tangent
        space. Each iterate computes the Riemannian gradient ``g = P_free(y - x)`` (updating the active bound set via
        KKT multipliers ``y - x - J^T lam``), maintains a cautious vector-transported BFGS inverse-Hessian approximation
        ``H`` with Oren-Luenberger initial scaling, falls back to ``_project_on_linearization`` when a free step crosses
        a joint limit, and backtracks with strict-descent Armijo restoration. Stops when KKT error is below ``tol``,
        directional derivative falls below ``PROJECTION_DESCENT_EPS``, ``PROJECTION_HALVINGS`` is exhausted, or at
        ``PROJECTION_ITERS``."""
        orig_shape = x.shape
        n = orig_shape[-1]
        restore_tol = max(tol * PROJECTION_RESTORE_TOL_RATIO, PROJECTION_RESTORE_TOL_FLOOR)
        lo_phys, hi_phys = self._bounds(torch.float64, x.device)
        lo, hi = lo_phys / scale, hi_phys / scale
        x_flat = x.reshape(-1, n)
        m_rows = len(x_flat)
        y_flat, h_flat, j_flat = self.restore(torch.clamp(x_flat, lo, hi), scale, lo, hi, tol=restore_tol)
        distance = ((y_flat - x_flat) ** 2).sum(dim=-1)
        at_lower = torch.zeros_like(x_flat, dtype=torch.bool)
        at_upper = torch.zeros_like(x_flat, dtype=torch.bool)
        alive = torch.ones(m_rows, dtype=torch.bool, device=x.device)
        eye_n = torch.eye(n, dtype=x.dtype, device=x.device)
        eye_m = torch.eye(self.constraint_dim, dtype=x.dtype, device=x.device)
        inv_hess = eye_n.unsqueeze(0).expand(m_rows, n, n).clone()
        has_prev = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        scaled_init = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        prev_y = y_flat.clone()
        prev_g = torch.zeros_like(y_flat)

        for _ in range(PROJECTION_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            x_a, y_a, h_a, j_a = x_flat[idx], y_flat[idx], h_flat[idx], j_flat[idx]
            lo_a, hi_a = at_lower[idx], at_upper[idx]
            held_a = lo_a | hi_a

            g_a, lam_a = self._tangent_projector.project_free_tangent(j_a, held_a, y_a - x_a, eye_m)
            if bool(held_a.any()):
                normal_a = torch.einsum("...mn,...m->...n", j_a, lam_a)
                mult = (y_a - x_a) - normal_a
                release = (lo_a & (mult < 0)) | (hi_a & (mult > 0))
                if bool(release.any()):
                    changed = release.any(dim=-1)
                    lo_a, hi_a = lo_a & ~release, hi_a & ~release
                    at_lower[idx], at_upper[idx] = lo_a, hi_a
                    held_a = lo_a | hi_a
                    ch_idx = idx[changed]
                    inv_hess[ch_idx], has_prev[ch_idx], scaled_init[ch_idx] = eye_n, False, False
                    g_a, _ = self._tangent_projector.project_free_tangent(j_a, held_a, y_a - x_a, eye_m)

            push_lo = (~held_a) & (y_a <= lo + PROJECTION_BOUND_EPS) & (g_a > 0)
            push_hi = (~held_a) & (y_a >= hi - PROJECTION_BOUND_EPS) & (g_a < 0)
            if bool((push_lo | push_hi).any()):
                changed = (push_lo | push_hi).any(dim=-1)
                lo_a, hi_a = lo_a | push_lo, hi_a | push_hi
                at_lower[idx], at_upper[idx] = lo_a, hi_a
                held_a = lo_a | hi_a
                ch_idx = idx[changed]
                inv_hess[ch_idx], has_prev[ch_idx], scaled_init[ch_idx] = eye_n, False, False
                g_a, _ = self._tangent_projector.project_free_tangent(j_a, held_a, y_a - x_a, eye_m)

            hp = has_prev[idx]
            if bool(hp.any()):
                hp_idx = idx[hp]
                s_k, _ = self._tangent_projector.project_free_tangent(j_a[hp], held_a[hp], y_a[hp] - prev_y[hp_idx], eye_m)
                pg_proj, _ = self._tangent_projector.project_free_tangent(j_a[hp], held_a[hp], prev_g[hp_idx], eye_m)
                u_k = g_a[hp] - pg_proj
                su = (s_k * u_k).sum(dim=-1)
                uu = (u_k * u_k).sum(dim=-1)
                ss = (s_k * s_k).sum(dim=-1)
                good = su > BFGS_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=BFGS_NORM_FLOOR))
                if bool(good.any()):
                    g_idx = hp_idx[good]
                    s_g, u_g, su_g, uu_g = s_k[good], u_k[good], su[good], uu[good]
                    h_g = inv_hess[g_idx]
                    first = ~scaled_init[g_idx]
                    if bool(first.any()):
                        gamma = (su_g[first] / uu_g[first].clamp(min=BFGS_NORM_FLOOR)).clamp(
                            BFGS_INIT_SCALE_MIN, BFGS_INIT_SCALE_MAX
                        )
                        h_g[first] = gamma.view(-1, 1, 1) * eye_n
                        scaled_init[g_idx[first]] = True
                    rho = 1.0 / su_g
                    hu = torch.einsum("...ij,...j->...i", h_g, u_g)
                    uhu = (u_g * hu).sum(dim=-1)
                    inv_hess[g_idx] = (
                        h_g
                        - rho.view(-1, 1, 1) * (s_g.unsqueeze(-1) * hu.unsqueeze(-2) + hu.unsqueeze(-1) * s_g.unsqueeze(-2))
                        + (rho * (1.0 + rho * uhu)).view(-1, 1, 1) * (s_g.unsqueeze(-1) * s_g.unsqueeze(-2))
                    )

            prev_y[idx], prev_g[idx], has_prev[idx] = y_a, g_a, True

            step_a, _ = self._tangent_projector.project_free_tangent(
                j_a, held_a, -torch.einsum("...ij,...j->...i", inv_hess[idx], g_a), eye_m
            )
            opt_err = g_a.abs().amax(dim=-1)

            y_cand = y_a + step_a
            crosses = ((~held_a) & ((y_cand < lo) | (y_cand > hi))).any(dim=-1)
            if bool(crosses.any()):
                cr_local = crosses.nonzero(as_tuple=False).squeeze(-1)
                cr_idx = idx[cr_local]
                target_c = torch.einsum("...mn,...n->...m", j_a[cr_local], y_a[cr_local]) - h_a[cr_local]
                y_lin, lo_c, hi_c = self._project_on_linearization(
                    x_a[cr_local], j_a[cr_local], target_c, lo, hi, at_lower[cr_idx], at_upper[cr_idx]
                )
                at_lower[cr_idx], at_upper[cr_idx] = lo_c, hi_c
                qp_step = y_lin - y_a[cr_local]
                step_a[cr_local] = qp_step
                opt_err[cr_local] = qp_step.abs().amax(dim=-1)
                inv_hess[cr_idx], has_prev[cr_idx], scaled_init[cr_idx] = eye_n, False, False

            dir_deriv = 2.0 * ((y_a - x_a) * step_a).sum(dim=-1)
            needs_step = (opt_err >= tol) & (dir_deriv < -PROJECTION_DESCENT_EPS * distance[idx].clamp(min=1.0))
            alive[idx[~needs_step]] = False
            if not bool(needs_step.any()):
                break

            pend_idx = idx[needs_step]
            step_p = step_a[needs_step]
            decrease_p = -PROJECTION_ARMIJO * dir_deriv[needs_step]
            alpha_p = torch.ones(len(pend_idx), dtype=x.dtype, device=x.device)
            for _ in range(PROJECTION_HALVINGS):
                held_p = at_lower[pend_idx] | at_upper[pend_idx]
                trial, trial_h, trial_j = self.restore(
                    y_flat[pend_idx] + alpha_p.unsqueeze(-1) * step_p, scale, lo, hi, tol=restore_tol, held=held_p
                )
                trial_dist = ((trial - x_flat[pend_idx]) ** 2).sum(dim=-1)
                feasible = trial_h.abs().amax(dim=-1) < tol
                accept = feasible & (trial_dist < distance[pend_idx] - alpha_p * decrease_p)
                if bool(accept.any()):
                    acc_idx = pend_idx[accept]
                    y_flat[acc_idx] = trial[accept]
                    h_flat[acc_idx] = trial_h[accept]
                    j_flat[acc_idx] = trial_j[accept]
                    distance[acc_idx] = trial_dist[accept]
                keep = ~accept
                if not bool(keep.any()):
                    pend_idx = pend_idx[keep]
                    break
                pend_idx = pend_idx[keep]
                step_p = step_p[keep]
                decrease_p = decrease_p[keep]
                alpha_p = 0.5 * alpha_p[keep]
            if len(pend_idx) > 0:
                alive[pend_idx] = False
        return y_flat.view(orig_shape), j_flat.view(*orig_shape[:-1], self.constraint_dim, n)
