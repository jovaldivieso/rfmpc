"""Closest-point projection onto constrained equality/box manifolds under metric ``G``."""

from __future__ import annotations

from typing import Any

import torch

from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.linearized_box_projector import project_on_linearization_euclidean
from learning.manifolds.manifold_restorer import (
    BoundsFn,
    ConstraintEvalFn,
    PROJECTION_ARMIJO,
    PROJECTION_BOUND_EPS,
    PROJECTION_DESCENT_EPS,
    PROJECTION_HALVINGS,
    PROJECTION_ITERS,
    PROJECTION_RESTORE_TOL_FLOOR,
    PROJECTION_RESTORE_TOL_RATIO,
    PROJECTION_TOL,
    ManifoldRestorer,
)
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.metric_closest_point_projector import MetricClosestPointProjector
from learning.manifolds.riemannian_lbfgs_memory import RiemannianLbfgsMemory
from learning.manifolds.trajectory_metric import TrajectoryMetric


class ClosestPointProjector:
    """Closest-point projection ``pi^G(x) = argmin ||y - x||_G  s.t.  h(y) = 0, lower <= y <= upper`` (Chen & Lipman, Eq. 27)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        bounds_fn: BoundsFn,
        constraint_dim: int,
        metric: TrajectoryMetric | None = None,
        restorer: ManifoldRestorer | None = None,
        metric_projector: MetricClosestPointProjector | None = None,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._bounds = bounds_fn
        self.constraint_dim = int(constraint_dim)
        self._metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric
        self.restorer = (
            restorer
            if restorer is not None
            else ManifoldRestorer(constraint_and_jacobian, self.constraint_dim, metric=self._metric)
        )
        self.metric_projector = (
            metric_projector
            if metric_projector is not None
            else MetricClosestPointProjector(
                constraint_and_jacobian,
                tangent_projector,
                bounds_fn,
                self.constraint_dim,
                self._metric,
                self.restorer,
            )
        )

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self._metric.cache_metadata(),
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
        *,
        fixed_g_mat: torch.Tensor | None = None,
        fixed_g_chol: torch.Tensor | None = None,
        initial_eval: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Delegate Gauss-Newton feasibility restoration to ``self.restorer``."""
        return self.restorer.restore(
            y,
            scale,
            lo,
            hi,
            tol=tol,
            held=held,
            max_iters=max_iters,
            fixed_g_mat=fixed_g_mat,
            fixed_g_chol=fixed_g_chol,
            initial_eval=initial_eval,
        )

    def project_closest_point(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float = PROJECTION_TOL
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closest point ``pi^G(x) = argmin ||y - x||_G  s.t.  h(y) = 0, lower <= y <= upper`` per configuration (or
        coupled trajectory chunk), in normalized metric ``G`` (Chen & Lipman, 2023, Eq. 27), and the normalized
        constraint Jacobian there; float64 inputs of shape ``(..., n)``.

        Algorithm: feasible ``G``-restoration onto ``M`` followed by active-set Riemannian BFGS/L-BFGS in the
        free-joint tangent space. Each iterate computes ``g = P^G_free(y - x)`` (updating active bounds via KKT
        multipliers), falls back to linearization when a free step crosses a joint limit, and backtracks with
        strict-descent Armijo restoration until ``tol``, ``PROJECTION_DESCENT_EPS``, or ``PROJECTION_ITERS``."""
        if not self._metric.is_euclidean:
            return self.metric_projector.project_closest_point(x, scale, tol)
        orig_shape = x.shape
        n = orig_shape[-1]
        restore_tol = max(tol * PROJECTION_RESTORE_TOL_RATIO, PROJECTION_RESTORE_TOL_FLOOR)
        lo_phys, hi_phys = self._bounds(torch.float64, x.device)
        lo, hi = lo_phys / scale, hi_phys / scale
        x_all = x.reshape(-1, n)
        h0, j0_phys = self._constraint_and_jacobian(x_all * scale)
        already_feasible = (h0.abs().amax(dim=-1) < tol) & ((x_all >= lo) & (x_all <= hi)).all(dim=-1)
        if bool(already_feasible.all()):
            return x, (j0_phys * scale).view(*orig_shape[:-1], self.constraint_dim, n)

        has_feasible = bool(already_feasible.any())
        need_idx = (~already_feasible).nonzero(as_tuple=False).squeeze(-1) if has_feasible else None
        x_flat = x_all[need_idx] if need_idx is not None else x_all
        m_rows = len(x_flat)
        x_clamped = torch.clamp(x_flat, lo, hi)
        h0_solve = h0[need_idx] if need_idx is not None else h0
        j0_solve = j0_phys[need_idx] if need_idx is not None else j0_phys
        initial_eval = None if bool((x_clamped != x_flat).any()) else (h0_solve, j0_solve * scale)
        y_flat, h_flat, j_flat = self.restore(
            x_clamped, scale, lo, hi, tol=restore_tol, initial_eval=initial_eval
        )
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

            RiemannianLbfgsMemory.update_dense_inverse_hessian(
                idx, y_a, g_a, j_a, held_a, prev_y, prev_g, has_prev, scaled_init, inv_hess, eye_n, eye_m,
                self._tangent_projector,
            )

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
                y_lin, lo_c, hi_c = project_on_linearization_euclidean(
                    x_a[cr_local],
                    j_a[cr_local],
                    target_c,
                    lo,
                    hi,
                    at_lower[cr_idx],
                    at_upper[cr_idx],
                    self.constraint_dim,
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
        if need_idx is None:
            return y_flat.view(orig_shape), j_flat.view(*orig_shape[:-1], self.constraint_dim, n)
        y_all = x_all.clone()
        y_all[need_idx] = y_flat
        j_all = j0_phys * scale
        j_all[need_idx] = j_flat
        return y_all.view(orig_shape), j_all.view(*orig_shape[:-1], self.constraint_dim, n)
