"""Feasibility restoration and closest-point projection onto constrained equality/box manifolds."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING,
    ManifoldTangentProjector,
    assemble_block_jacobian,
    compute_box_step_limit,
    solve_damped_gram,
    solve_free_metric_system,
)
from learning.manifolds.trajectory_metric import (
    TrajectoryMetric,
    factorize_spd_cholesky,
    solve_with_cholesky,
)

PROJECTION_MAX_STEP = 0.3  # [rad] longest physical step of one projection iterate
PROJECTION_ITERS = 100
PROJECTION_ARMIJO = 1e-4  # sufficient decrease of the projection's line search
PROJECTION_HALVINGS = 20
PROJECTION_TOL = 1e-9  # exact closest-point projection tolerance in float64
PROJECTION_RESTORE_TOL_RATIO = 1e-4  # feasibility tolerance relative to outer step tolerance so Armijo is noise-free
PROJECTION_RESTORE_TOL_FLOOR = 1e-13  # float64 floor for inner feasibility restoration
RESTORE_BOUND_EPS = 1e-6  # [rad] physical margin for holding a joint blocked by a bound during restoration
PROJECTION_BOUND_EPS = 1e-12  # normalized active-bound threshold in closest-point R-BFGS
PROJECTION_STEP_FLOOR = 1e-12  # guards division by zero when clipping restoration step length
PROJECTION_DESCENT_EPS = 1e-16  # float64 relative floor on directional derivative to stop at rounding precision
BFGS_CURVATURE_EPS = 1e-10  # cautious BFGS curvature threshold s^T u > eps ||s|| ||u||
BFGS_NORM_FLOOR = 1e-36  # guards zero-norm curvature products in BFGS scaling
BFGS_INIT_SCALE_MIN = 1e-3  # lower clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_INIT_SCALE_MAX = 1e3  # upper clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_HISTORY = 16  # two-loop Riemannian L-BFGS curvature memory (exact equivalence to dense BFGS for <= 16 iters)
COUPLED_PROJECTION_BATCH = 16  # micro-batch size for temporally coupled projections (avoids L2/RAM thrashing)

ConstraintEvalFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
BoundsFn = Callable[[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]]


class ClosestPointProjector:
    """Closest-point projection ``pi^G(x) = argmin ||y - x||_G  s.t.  h(y) = 0, lower <= y <= upper`` (Chen & Lipman, Eq. 27)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        bounds_fn: BoundsFn,
        constraint_dim: int,
        metric: TrajectoryMetric | None = None,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._bounds = bounds_fn
        self.constraint_dim = int(constraint_dim)
        self._metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self._metric.cache_metadata(),
            "projection_tol": PROJECTION_TOL,
            "projection_restore_tol_ratio": PROJECTION_RESTORE_TOL_RATIO,
            "projection_restore_tol_floor": PROJECTION_RESTORE_TOL_FLOOR,
        }

    def _uses_coupled_chunks(self, tensor: torch.Tensor) -> bool:
        return self._metric.is_temporally_coupled and tensor.ndim >= 3 and tensor.shape[-2] > 1

    def _compute_work_metric(self, q_work: torch.Tensor, scale: torch.Tensor, coupled: bool) -> torch.Tensor:
        if not coupled and self._metric.is_temporally_coupled:
            return self._metric.compute_metric_matrix(q_work.unsqueeze(-2), scale)
        return self._metric.compute_metric_matrix(q_work, scale)

    def _restore_metric(
        self,
        y: torch.Tensor,
        scale: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        tol: float,
        held: torch.Tensor | None,
        max_iters: int,
        *,
        fixed_g_mat: torch.Tensor | None = None,
        fixed_g_chol: torch.Tensor | None = None,
        initial_eval: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = y.shape
        n = orig_shape[-1]
        coupled = self._uses_coupled_chunks(y)
        horizon = orig_shape[-2] if coupled else 1
        d_dim = horizon * n
        m_eff = horizon * self.constraint_dim
        work_shape = (-1, horizon, n) if coupled else (-1, n)
        y_work = y.reshape(work_shape).clone()
        b_rows = len(y_work)
        bound_eps = (RESTORE_BOUND_EPS / scale).reshape(1, n)
        lo_d = lo.view(1, n).expand(horizon, n).reshape(1, d_dim) if coupled else lo.view(1, n)
        hi_d = hi.view(1, n).expand(horizon, n).reshape(1, d_dim) if coupled else hi.view(1, n)
        scale_d = scale.view(1, n).expand(horizon, n).reshape(1, d_dim) if coupled else scale.view(1, n)
        beps_d = bound_eps.expand(horizon, n).reshape(1, d_dim) if coupled else bound_eps
        held_d = None if held is None else held.reshape(b_rows, d_dim)
        eye_m = torch.eye(m_eff, dtype=y.dtype, device=y.device)

        g_const: torch.Tensor | None = None
        chol_const: torch.Tensor | None = None
        if fixed_g_mat is None and self._metric.is_constant:
            g_const = self._compute_work_metric(y_work[:1], scale, coupled)
            chol_const = factorize_spd_cholesky(g_const)
        elif fixed_g_mat is not None and fixed_g_chol is None:
            fixed_g_chol = factorize_spd_cholesky(fixed_g_mat)

        if initial_eval is None:
            h_val, j_phys = self._constraint_and_jacobian(y_work * scale)
            j_tilde = j_phys * scale
        else:
            h_init_in, j_init_in = initial_eval
            h_val = h_init_in.reshape(*y_work.shape[:-1], self.constraint_dim).clone()
            j_tilde = j_init_in.reshape(*y_work.shape[:-1], self.constraint_dim, n).clone()
        h_vec = h_val.reshape(b_rows, m_eff)
        j_mat = assemble_block_jacobian(j_tilde) if coupled else j_tilde

        for _ in range(max_iters):
            active = h_vec.abs().amax(dim=-1) >= tol
            if not bool(active.any()):
                break
            y_a_raw = y_work[active]
            y_a = y_a_raw.reshape(-1, d_dim)
            h_a = h_vec[active]
            j_a = j_mat[active]
            n_act = len(y_a_raw)
            if fixed_g_mat is not None:
                g_a = fixed_g_mat[active]
                g_chol_a = None if fixed_g_chol is None else fixed_g_chol[active]
            elif g_const is not None and chol_const is not None:
                g_a = g_const.expand(n_act, d_dim, d_dim)
                g_chol_a = chol_const.expand(n_act, d_dim, d_dim)
            else:
                g_a = self._compute_work_metric(y_a_raw, scale, coupled)
                g_chol_a = factorize_spd_cholesky(g_a)
            j_a_blk = j_tilde[active] if coupled else None
            blocked = held_d[active].clone() if held_d is not None else torch.zeros_like(y_a, dtype=torch.bool)

            def solve_min_norm_step(blk: torch.Tensor) -> torch.Tensor:
                free = (~blk).to(dtype=y.dtype)
                has_held = bool(blk.any())
                j_free = j_a * free.unsqueeze(-2)
                ginv_jt = solve_free_metric_system(
                    g_a, free, j_free.transpose(-1, -2), g_chol=g_chol_a, has_held=has_held
                )
                if coupled:
                    assert j_a_blk is not None
                    j_free_blk = j_a_blk * free.view(-1, horizon, 1, n)
                    gram = (
                        torch.einsum("bhmn,bhnk->bhmk", j_free_blk, ginv_jt.view(n_act, horizon, n, m_eff)).reshape(
                            n_act, m_eff, m_eff
                        )
                        + MANIFOLD_DAMPING * eye_m
                    )
                else:
                    gram = torch.matmul(j_free, ginv_jt) + MANIFOLD_DAMPING * eye_m
                lam = solve_damped_gram(gram, h_a)
                return -torch.matmul(ginv_jt, lam.unsqueeze(-1)).squeeze(-1) * free

            step = solve_min_norm_step(blocked)
            for _ in range(d_dim):
                outward = (~blocked) & (((y_a <= lo_d + beps_d) & (step < 0)) | ((y_a >= hi_d - beps_d) & (step > 0)))
                if not bool(outward.any()):
                    break
                blocked = blocked | outward
                step_free = solve_min_norm_step(blocked)
                step = torch.where(outward.any(dim=-1, keepdim=True), step_free, step)

            step_phys_cfg = (step * scale_d).reshape(-1, horizon, n) if coupled else (step * scale_d).reshape(-1, 1, n)
            max_step_cfg = torch.linalg.norm(step_phys_cfg, dim=-1).amax(dim=-1, keepdim=True).clamp(min=PROJECTION_STEP_FLOOR)
            step_capped = step * torch.clamp(PROJECTION_MAX_STEP / max_step_cfg, max=1.0)
            alpha_box, _ = compute_box_step_limit(y_a, step_capped, lo_d, hi_d, max_alpha=1.0)
            y_new_d = torch.clamp(y_a + alpha_box * step_capped, lo_d, hi_d)
            y_new_raw = y_new_d.view(-1, horizon, n) if coupled else y_new_d
            h_new, j_new_phys = self._constraint_and_jacobian(y_new_raw * scale)
            j_new_t = j_new_phys * scale
            y_work[active] = y_new_raw
            h_val[active] = h_new
            j_tilde[active] = j_new_t
            h_vec[active] = h_new.reshape(len(y_new_raw), m_eff)
            j_mat[active] = assemble_block_jacobian(j_new_t) if coupled else j_new_t

        return (
            y_work.view(orig_shape),
            h_val.view(*orig_shape[:-1], self.constraint_dim),
            j_tilde.view(*orig_shape[:-1], self.constraint_dim, n),
        )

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
        """Restore ``y`` onto ``M`` by damped ``G``-minimum-norm Gauss-Newton steps, returning ``(y, h, J_tilde)``.

        ``held`` coordinates and coordinates pushing against an active bound are held fixed so remaining coordinates
        absorb ``h``. Steps longer than ``PROJECTION_MAX_STEP`` [rad] per configuration are shortened and scaled to the
        first hit joint bound (``compute_box_step_limit``) to preserve linearized feasibility; stops when
        ``||h||_inf < tol`` or at ``max_iters``."""
        if not self._metric.is_euclidean:
            return self._restore_metric(
                y,
                scale,
                lo,
                hi,
                tol,
                held,
                max_iters,
                fixed_g_mat=fixed_g_mat,
                fixed_g_chol=fixed_g_chol,
                initial_eval=initial_eval,
            )
        orig_shape = y.shape
        n = orig_shape[-1]
        eye = torch.eye(self.constraint_dim, dtype=y.dtype, device=y.device)
        bound_eps = RESTORE_BOUND_EPS / scale
        y_flat = y.reshape(-1, n).clone()
        held_flat = None if held is None else held.reshape(-1, n)
        if initial_eval is None:
            h_flat, j_h = self._constraint_and_jacobian(y_flat * scale)
            j_flat = j_h * scale
        else:
            h_flat = initial_eval[0].reshape(-1, self.constraint_dim).clone()
            j_flat = initial_eval[1].reshape(-1, self.constraint_dim, n).clone()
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

    def _project_on_linearization_metric(
        self,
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

    def _project_closest_point_metric(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
                y_part, j_part = self._project_closest_point_metric(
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
        y_init, h_init, j_init_t = self._restore_metric(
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

        s_hist = torch.zeros((m_rows, BFGS_HISTORY, d_dim), dtype=x.dtype, device=x.device)
        u_cov_hist = torch.zeros((m_rows, BFGS_HISTORY, d_dim), dtype=x.dtype, device=x.device)
        rho_hist = torch.zeros((m_rows, BFGS_HISTORY), dtype=x.dtype, device=x.device)
        hist_len = torch.zeros(m_rows, dtype=torch.long, device=x.device)
        init_gamma = torch.ones(m_rows, dtype=x.dtype, device=x.device)
        dx0 = y_flat - x_flat
        distance = (dx0 * torch.matmul(g_x, dx0.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
        at_lower = torch.zeros_like(x_flat, dtype=torch.bool)
        at_upper = torch.zeros_like(x_flat, dtype=torch.bool)
        alive = torch.ones(m_rows, dtype=torch.bool, device=x.device)
        eye_m = torch.eye(m_eff, dtype=x.dtype, device=x.device)
        has_prev = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        scaled_init = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        prev_y = y_flat.clone()
        prev_g = torch.zeros_like(y_flat)

        def reset_bfgs(indices: torch.Tensor) -> None:
            hist_len[indices] = 0
            init_gamma[indices] = 1.0
            has_prev[indices] = False
            scaled_init[indices] = False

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
                    reset_bfgs(idx[changed])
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
                reset_bfgs(idx[changed])
                g_a, _ = self._tangent_projector.project_free_tangent(
                    j_a, held_a, y_a - x_a, eye_m, g_mat=g_xa, g_chol=g_x_chol_a
                )

            hp = has_prev[idx]
            if bool(hp.any()):
                hp_idx = idx[hp]
                g_xh = g_x[hp_idx]
                if use_unheld_cache:
                    s_k, _ = project_unheld(y_a[hp] - prev_y[hp_idx], mask=hp)
                    pg_proj, _ = project_unheld(prev_g[hp_idx], mask=hp)
                else:
                    s_k, _ = self._tangent_projector.project_free_tangent(
                        j_a[hp], held_a[hp], y_a[hp] - prev_y[hp_idx], eye_m, g_mat=g_xh, g_chol=g_x_chol[hp_idx]
                    )
                    pg_proj, _ = self._tangent_projector.project_free_tangent(
                        j_a[hp], held_a[hp], prev_g[hp_idx], eye_m, g_mat=g_xh, g_chol=g_x_chol[hp_idx]
                    )
                u_k = g_a[hp] - pg_proj
                s_cov = torch.matmul(g_xh, s_k.unsqueeze(-1)).squeeze(-1)
                u_cov = torch.matmul(g_xh, u_k.unsqueeze(-1)).squeeze(-1)
                su = (s_k * u_cov).sum(dim=-1)
                uu = (u_k * u_cov).sum(dim=-1)
                ss = (s_k * s_cov).sum(dim=-1)
                good = su > BFGS_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=BFGS_NORM_FLOOR))
                if bool(good.any()):
                    g_idx = hp_idx[good]
                    s_g, u_cov_g, su_g, uu_g = s_k[good], u_cov[good], su[good], uu[good]
                    first = ~scaled_init[g_idx]
                    if bool(first.any()):
                        gamma = (su_g[first] / uu_g[first].clamp(min=BFGS_NORM_FLOOR)).clamp(
                            BFGS_INIT_SCALE_MIN, BFGS_INIT_SCALE_MAX
                        )
                        init_gamma[g_idx[first]] = gamma
                        scaled_init[g_idx[first]] = True
                    full = hist_len[g_idx] >= BFGS_HISTORY
                    if bool(full.any()):
                        full_idx = g_idx[full]
                        s_hist[full_idx, :-1] = s_hist[full_idx, 1:].clone()
                        u_cov_hist[full_idx, :-1] = u_cov_hist[full_idx, 1:].clone()
                        rho_hist[full_idx, :-1] = rho_hist[full_idx, 1:].clone()
                        hist_len[full_idx] = BFGS_HISTORY - 1
                    pos = hist_len[g_idx]
                    s_hist[g_idx, pos] = s_g
                    u_cov_hist[g_idx, pos] = u_cov_g
                    rho_hist[g_idx, pos] = 1.0 / su_g
                    hist_len[g_idx] = pos + 1

            prev_y[idx], prev_g[idx], has_prev[idx] = y_a, g_a, True

            hl = hist_len[idx]
            max_h = int(hl.max().item())
            if max_h == 0:
                raw_step = -g_a
            else:
                q_vec = torch.matmul(g_xa, g_a.unsqueeze(-1)).squeeze(-1)
                alphas: list[torch.Tensor] = [torch.empty(0, dtype=x.dtype, device=x.device)] * max_h
                for k in range(max_h - 1, -1, -1):
                    s_k_h = s_hist[idx, k]
                    u_k_h = u_cov_hist[idx, k]
                    rho_k_h = rho_hist[idx, k]
                    active_k = (hl > k).to(dtype=x.dtype)
                    a_k = rho_k_h * (s_k_h * q_vec).sum(dim=-1) * active_k
                    q_vec = q_vec - a_k.unsqueeze(-1) * u_k_h
                    alphas[k] = a_k
                r_vec = init_gamma[idx].unsqueeze(-1) * solve_with_cholesky(g_x_chol_a, q_vec)
                for k in range(max_h):
                    s_k_h = s_hist[idx, k]
                    u_k_h = u_cov_hist[idx, k]
                    rho_k_h = rho_hist[idx, k]
                    active_k = (hl > k).to(dtype=x.dtype)
                    b_k = rho_k_h * (u_k_h * r_vec).sum(dim=-1) * active_k
                    r_vec = r_vec + (alphas[k] - b_k).unsqueeze(-1) * s_k_h
                raw_step = -r_vec
            if use_unheld_cache:
                step_a, _ = project_unheld(raw_step)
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
                y_lin, lo_c, hi_c = self._project_on_linearization_metric(
                    x_a[cr_local], j_a[cr_local], target_c, g_xa[cr_local], lo_d, hi_d, at_lower[cr_idx], at_upper[cr_idx]
                )
                at_lower[cr_idx], at_upper[cr_idx] = lo_c, hi_c
                qp_step = y_lin - y_a[cr_local]
                step_a[cr_local] = qp_step
                opt_err[cr_local] = qp_step.abs().amax(dim=-1)
                reset_bfgs(cr_idx)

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
                trial_w, trial_hw, trial_jw = self._restore_metric(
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

    def project_closest_point(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float = PROJECTION_TOL
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closest point ``pi^G(x) = argmin ||y - x||_G  s.t.  h(y) = 0, lower <= y <= upper`` per configuration (or
        coupled trajectory chunk), in normalized metric ``G`` (Chen & Lipman, 2023, Eq. 27), and the normalized
        constraint Jacobian there; float64 inputs of shape ``(..., n)``.

        Algorithm: feasible ``G``-restoration onto ``M`` followed by active-set Riemannian L-BFGS in the free-joint
        tangent space (two-loop recursion, Nocedal 1980, with ``BFGS_HISTORY`` memory and Oren-Luenberger base scaling
        ``H_0 = gamma G_x^{-1}``). Each iterate computes the Riemannian gradient ``g = P^G_free(y - x)`` (updating the
        active bound set via KKT multipliers ``G(y - x) - J^T lam``), falls back to linearization when a free step
        crosses a joint limit, and backtracks with strict-descent Armijo restoration. Stops when KKT error is below
        ``tol``, directional derivative falls below ``PROJECTION_DESCENT_EPS``, ``PROJECTION_HALVINGS`` is exhausted,
        or at ``PROJECTION_ITERS``."""
        if not self._metric.is_euclidean:
            return self._project_closest_point_metric(x, scale, tol)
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
        if need_idx is None:
            return y_flat.view(orig_shape), j_flat.view(*orig_shape[:-1], self.constraint_dim, n)
        y_all = x_all.clone()
        y_all[need_idx] = y_flat
        j_all = j0_phys * scale
        j_all[need_idx] = j_flat
        return y_all.view(orig_shape), j_all.view(*orig_shape[:-1], self.constraint_dim, n)
