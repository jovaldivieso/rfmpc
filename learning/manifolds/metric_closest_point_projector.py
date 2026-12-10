"""Metric closest-point projection onto constrained equality/box manifolds via two-loop Riemannian L-BFGS."""

from __future__ import annotations

import torch

from learning.manifolds.linearized_box_projector import project_on_linearization_metric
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
    ManifoldRestorer,
)
from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING,
    ManifoldTangentProjector,
    assemble_block_jacobian,
    solve_damped_gram,
)
from learning.manifolds.riemannian_lbfgs_memory import RiemannianLbfgsMemory
from learning.manifolds.trajectory_metric import TrajectoryMetric, factorize_spd_cholesky, solve_with_cholesky

COUPLED_PROJECTION_BATCH = 16  # micro-batch size for temporally coupled projections (avoids L2/RAM thrashing)


class MetricClosestPointProjector:
    """Closest-point projection ``pi^G(x) = argmin ||y - x||_G  s.t.  h(y) = 0, lower <= y <= upper`` for general ``G``."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        bounds_fn: BoundsFn,
        constraint_dim: int,
        metric: TrajectoryMetric,
        restorer: ManifoldRestorer,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._bounds = bounds_fn
        self.constraint_dim = int(constraint_dim)
        self._metric = metric
        self._restorer = restorer

    def _uses_coupled_chunks(self, tensor: torch.Tensor) -> bool:
        return self._metric.is_temporally_coupled and tensor.ndim >= 3 and tensor.shape[-2] > 1

    def _compute_work_metric(self, q_work: torch.Tensor, scale: torch.Tensor, coupled: bool) -> torch.Tensor:
        if not coupled and self._metric.is_temporally_coupled:
            return self._metric.compute_metric_matrix(q_work.unsqueeze(-2), scale)
        return self._metric.compute_metric_matrix(q_work, scale)

    def project_closest_point(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``x`` onto ``M`` in non-Euclidean / temporally coupled metric ``G`` using two-loop L-BFGS."""
        orig_shape = x.shape
        n = orig_shape[-1]
        coupled = self._uses_coupled_chunks(x)
        horizon = orig_shape[-2] if coupled else 1
        d_dim = horizon * n
        m_eff = horizon * self.constraint_dim
        restore_tol = max(tol * PROJECTION_RESTORE_TOL_RATIO, PROJECTION_RESTORE_TOL_FLOOR)
        lo_phys, hi_phys = self._bounds(torch.float64, x.device)
        lo, hi = lo_phys / scale, hi_phys / scale
        lo_d = lo.view(1, n).expand(horizon, n).reshape(1, d_dim) if coupled else lo.view(1, n)
        hi_d = hi.view(1, n).expand(horizon, n).reshape(1, d_dim) if coupled else hi.view(1, n)

        work_shape = (-1, horizon, n) if coupled else (-1, n)
        x_work = x.reshape(work_shape)
        if coupled and len(x_work) > COUPLED_PROJECTION_BATCH:
            ys: list[torch.Tensor] = []
            js: list[torch.Tensor] = []
            for start in range(0, len(x_work), COUPLED_PROJECTION_BATCH):
                y_part, j_part = self.project_closest_point(
                    x_work[start : start + COUPLED_PROJECTION_BATCH], scale, tol
                )
                ys.append(y_part)
                js.append(j_part)
            return (
                torch.cat(ys, dim=0).view(orig_shape),
                torch.cat(js, dim=0).view(*orig_shape[:-1], self.constraint_dim, n),
            )
        total_rows = len(x_work)
        x_all_flat = x_work.reshape(total_rows, d_dim)

        h0, j0_phys = self._constraint_and_jacobian(x_work * scale)
        already_feasible = (h0.reshape(total_rows, m_eff).abs().amax(dim=-1) < tol) & (
            (x_all_flat >= lo_d) & (x_all_flat <= hi_d)
        ).all(dim=-1)
        if bool(already_feasible.all()):
            return x, (j0_phys * scale).view(*orig_shape[:-1], self.constraint_dim, n)

        has_feasible = bool(already_feasible.any())
        need_idx = (~already_feasible).nonzero(as_tuple=False).squeeze(-1) if has_feasible else None
        x_solve = x_work[need_idx] if need_idx is not None else x_work
        m_rows = len(x_solve)
        x_flat = x_solve.reshape(m_rows, d_dim)

        if self._metric.is_constant:
            g_x = self._compute_work_metric(x_solve[:1], scale, coupled).expand(m_rows, d_dim, d_dim)
            g_x_chol = factorize_spd_cholesky(g_x[:1]).expand(m_rows, d_dim, d_dim)
        else:
            g_x = self._compute_work_metric(x_solve, scale, coupled)
            g_x_chol = factorize_spd_cholesky(g_x)

        x_clamped = torch.clamp(x_solve, lo, hi)
        h0_solve = h0[need_idx] if need_idx is not None else h0
        j0_solve = j0_phys[need_idx] if need_idx is not None else j0_phys
        initial_eval = None if bool((x_clamped != x_solve).any()) else (h0_solve, j0_solve * scale)
        y_init, h_init, j_init_t = self._restorer.restore(
            x_clamped,
            scale,
            lo,
            hi,
            tol=restore_tol,
            held=None,
            max_iters=PROJECTION_ITERS,
            fixed_g_mat=g_x,
            fixed_g_chol=g_x_chol,
            initial_eval=initial_eval,
        )
        y_flat = y_init.reshape(m_rows, d_dim)
        h_flat = h_init.reshape(m_rows, m_eff)
        j_tilde_cur = j_init_t.clone()
        j_flat = assemble_block_jacobian(j_init_t) if coupled else j_init_t

        lbfgs = RiemannianLbfgsMemory(m_rows, d_dim, x.dtype, x.device)
        dx0 = y_flat - x_flat
        distance = (dx0 * torch.matmul(g_x, dx0.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
        at_lower = torch.zeros_like(x_flat, dtype=torch.bool)
        at_upper = torch.zeros_like(x_flat, dtype=torch.bool)
        alive = torch.ones(m_rows, dtype=torch.bool, device=x.device)
        eye_m = torch.eye(m_eff, dtype=x.dtype, device=x.device)

        for _ in range(PROJECTION_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            x_a, y_a, h_a, j_a, g_xa = x_flat[idx], y_flat[idx], h_flat[idx], j_flat[idx], g_x[idx]
            g_x_chol_a = g_x_chol[idx]
            lo_a, hi_a = at_lower[idx], at_upper[idx]
            held_a = lo_a | hi_a

            use_unheld_cache = not bool(held_a.any())
            ginv_jt_all: torch.Tensor | None = None
            gram_all: torch.Tensor | None = None
            gram_chol_all: torch.Tensor | None = None
            j_blk_a = j_tilde_cur[idx] if coupled else None
            if use_unheld_cache:
                ginv_jt_all = solve_with_cholesky(g_x_chol_a, j_a.transpose(-1, -2))
                if coupled:
                    assert j_blk_a is not None
                    gram_all = (
                        torch.einsum("bhmn,bhnk->bhmk", j_blk_a, ginv_jt_all.view(len(idx), horizon, n, m_eff)).reshape(
                            len(idx), m_eff, m_eff
                        )
                        + MANIFOLD_DAMPING * eye_m
                    )
                else:
                    gram_all = torch.matmul(j_a, ginv_jt_all) + MANIFOLD_DAMPING * eye_m
                gram_chol_all = factorize_spd_cholesky(gram_all) if m_eff != 3 else None

                def project_unheld(
                    vec: torch.Tensor, mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    assert ginv_jt_all is not None and gram_all is not None
                    gjt_sub = ginv_jt_all if mask is None else ginv_jt_all[mask]
                    gram_sub = gram_all if mask is None else gram_all[mask]
                    chol_sub = None if gram_chol_all is None else (gram_chol_all if mask is None else gram_chol_all[mask])
                    if coupled:
                        assert j_blk_a is not None
                        j_blk_sub = j_blk_a if mask is None else j_blk_a[mask]
                        j_vec = torch.einsum("bhmn,bhn->bhm", j_blk_sub, vec.view(-1, horizon, n)).reshape(-1, m_eff)
                    else:
                        j_sub = j_a if mask is None else j_a[mask]
                        j_vec = torch.einsum("...mn,...n->...m", j_sub, vec)
                    lam = solve_damped_gram(gram_sub, j_vec, gram_chol=chol_sub)
                    return vec - torch.matmul(gjt_sub, lam.unsqueeze(-1)).squeeze(-1), lam

                g_a, lam_a = project_unheld(y_a - x_a)
            else:
                project_unheld = None
                g_a, lam_a = self._tangent_projector.project_free_tangent(
                    j_a, held_a, y_a - x_a, eye_m, g_mat=g_xa, g_chol=g_x_chol_a
                )
                grad_f = torch.matmul(g_xa, (y_a - x_a).unsqueeze(-1)).squeeze(-1)
                normal_a = torch.einsum("...mn,...m->...n", j_a, lam_a)
                mult = grad_f - normal_a
                release = (lo_a & (mult < 0)) | (hi_a & (mult > 0))
                if bool(release.any()):
                    changed = release.any(dim=-1)
                    lo_a, hi_a = lo_a & ~release, hi_a & ~release
                    at_lower[idx], at_upper[idx] = lo_a, hi_a
                    held_a = lo_a | hi_a
                    lbfgs.reset_indices(idx[changed])
                    g_a, _ = self._tangent_projector.project_free_tangent(
                        j_a, held_a, y_a - x_a, eye_m, g_mat=g_xa, g_chol=g_x_chol_a
                    )

            push_lo = (~held_a) & (y_a <= lo_d + PROJECTION_BOUND_EPS) & (g_a > 0)
            push_hi = (~held_a) & (y_a >= hi_d - PROJECTION_BOUND_EPS) & (g_a < 0)
            if bool((push_lo | push_hi).any()):
                changed = (push_lo | push_hi).any(dim=-1)
                lo_a, hi_a = lo_a | push_lo, hi_a | push_hi
                at_lower[idx], at_upper[idx] = lo_a, hi_a
                held_a = lo_a | hi_a
                use_unheld_cache = False
                lbfgs.reset_indices(idx[changed])
                g_a, _ = self._tangent_projector.project_free_tangent(
                    j_a, held_a, y_a - x_a, eye_m, g_mat=g_xa, g_chol=g_x_chol_a
                )

            lbfgs.update_curvature(
                idx,
                y_a,
                g_a,
                j_a,
                held_a,
                g_x,
                g_x_chol,
                eye_m,
                self._tangent_projector,
                project_unheld if use_unheld_cache else None,
            )
            raw_step = lbfgs.compute_raw_step(idx, g_a, g_xa, g_x_chol_a)
            if use_unheld_cache:
                assert project_unheld is not None
                step_a, _ = project_unheld(raw_step, None)
            else:
                step_a, _ = self._tangent_projector.project_free_tangent(
                    j_a, held_a, raw_step, eye_m, g_mat=g_xa, g_chol=g_x_chol_a
                )
            opt_err = g_a.abs().amax(dim=-1)

            y_cand = y_a + step_a
            crosses = ((~held_a) & ((y_cand < lo_d) | (y_cand > hi_d))).any(dim=-1)
            if bool(crosses.any()):
                cr_local = crosses.nonzero(as_tuple=False).squeeze(-1)
                cr_idx = idx[cr_local]
                target_c = torch.einsum("...mn,...n->...m", j_a[cr_local], y_a[cr_local]) - h_a[cr_local]
                y_lin, lo_c, hi_c = project_on_linearization_metric(
                    x_a[cr_local], j_a[cr_local], target_c, g_xa[cr_local], lo_d, hi_d, at_lower[cr_idx], at_upper[cr_idx]
                )
                at_lower[cr_idx], at_upper[cr_idx] = lo_c, hi_c
                qp_step = y_lin - y_a[cr_local]
                step_a[cr_local] = qp_step
                opt_err[cr_local] = qp_step.abs().amax(dim=-1)
                lbfgs.reset_indices(cr_idx)

            g_dx = torch.matmul(g_xa, (y_a - x_a).unsqueeze(-1)).squeeze(-1)
            dir_deriv = 2.0 * (g_dx * step_a).sum(dim=-1)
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
                trial_in = y_flat[pend_idx] + alpha_p.unsqueeze(-1) * step_p
                trial_w, trial_hw, trial_jw = self._restorer.restore(
                    trial_in.view(-1, horizon, n) if coupled else trial_in,
                    scale,
                    lo,
                    hi,
                    tol=restore_tol,
                    held=held_p.view(-1, horizon, n) if coupled else held_p,
                    max_iters=PROJECTION_ITERS,
                    fixed_g_mat=g_x[pend_idx],
                    fixed_g_chol=g_x_chol[pend_idx],
                )
                trial = trial_w.reshape(len(pend_idx), d_dim)
                trial_h = trial_hw.reshape(len(pend_idx), m_eff)
                trial_j = assemble_block_jacobian(trial_jw) if coupled else trial_jw
                dx_t = trial - x_flat[pend_idx]
                trial_dist = (dx_t * torch.matmul(g_x[pend_idx], dx_t.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
                feasible = trial_h.abs().amax(dim=-1) < tol
                accept = feasible & (trial_dist < distance[pend_idx] - alpha_p * decrease_p)
                if bool(accept.any()):
                    acc_idx = pend_idx[accept]
                    y_flat[acc_idx] = trial[accept]
                    h_flat[acc_idx] = trial_h[accept]
                    j_flat[acc_idx] = trial_j[accept]
                    j_tilde_cur[acc_idx] = trial_jw[accept]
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

        y_solve = y_flat.view_as(x_solve)
        j_solve = j_tilde_cur
        if need_idx is None:
            return y_solve.view(orig_shape), j_solve.view(*orig_shape[:-1], self.constraint_dim, n)
        y_all = x_work.clone()
        y_all[need_idx] = y_solve
        j_all = j0_phys * scale
        j_all[need_idx] = j_solve
        return y_all.view(orig_shape), j_all.view(*orig_shape[:-1], self.constraint_dim, n)
