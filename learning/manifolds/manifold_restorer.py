"""Gauss-Newton feasibility restoration onto constrained equality/box manifolds under metric ``G``."""

from __future__ import annotations

from collections.abc import Callable

import torch

from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING,
    assemble_block_jacobian,
    compute_box_step_limit,
    solve_damped_gram,
    solve_free_metric_system,
)
from learning.manifolds.trajectory_metric import TrajectoryMetric, factorize_spd_cholesky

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

ConstraintEvalFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
BoundsFn = Callable[[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]]


class ManifoldRestorer:
    """Restore points onto ``M = {q : h(q) = 0, lower <= q <= upper}`` via ``G``-minimum-norm Gauss-Newton steps."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        constraint_dim: int,
        metric: TrajectoryMetric | None = None,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self.constraint_dim = int(constraint_dim)
        self._metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric
        self._eye_cache: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}

    def _eye_matrix(self, dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (dim, dtype, device)
        eye = self._eye_cache.get(key)
        if eye is None:
            with torch.inference_mode(False):
                eye = torch.eye(dim, dtype=dtype, device=device)
            self._eye_cache[key] = eye
        return eye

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
        eye_m = self._eye_matrix(m_eff, y.dtype, y.device)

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

        for _ in range(max_iters):
            active = h_vec.abs().amax(dim=-1) >= tol
            if not bool(active.any()):
                break
            y_a_raw = y_work[active]
            y_a = y_a_raw.reshape(-1, d_dim)
            h_a = h_vec[active]
            j_a_src = j_tilde[active]
            j_a = assemble_block_jacobian(j_a_src) if coupled else j_a_src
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
            j_a_blk = j_a_src if coupled else None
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
            max_step_cfg = (
                torch.linalg.norm(step_phys_cfg, dim=-1).amax(dim=-1, keepdim=True).clamp(min=PROJECTION_STEP_FLOOR)
            )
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
        ``||h||_inf < tol`` or at ``max_iters``.
        """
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
        eye = self._eye_matrix(self.constraint_dim, y.dtype, y.device)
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
