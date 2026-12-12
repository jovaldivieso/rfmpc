"""Discrete variational Riemannian geodesic solver and evaluator on embedded manifolds."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from learning.manifolds.closest_point_projector import ClosestPointProjector
from learning.manifolds.geodesic_interpolator import GeodesicInterpolator, TangentHermiteGeodesicInterpolator
from learning.manifolds.geodesic_lbfgs_direction import (
    GeodesicLbfgsBuffer,
    GeodesicLbfgsDirection,
    compute_curve_energy,
    compute_curve_metric_and_grad,
    compute_work_metric,
)
from learning.manifolds.manifold_restorer import BoundsFn, ConstraintEvalFn
from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.manifold_tangent_projector import (
    FLOAT32_BOUND_EPS,
    MANIFOLD_DAMPING,
    PROJECTION_BOUND_EPS,
    ManifoldTangentProjector,
    assemble_block_jacobian,
    compute_box_step_limit,
    solve_damped_gram,
    to_cpu_float64,
)
from learning.manifolds.trajectory_metric import TrajectoryMetric, factorize_spd_cholesky, solve_with_cholesky

PATH_PROJECTION_TOL = 1e-7  # per-step projection tolerance inside discrete geodesic refinement
GEODESIC_SEGMENTS = 8  # discrete geodesic segments (power of 2 for dyadic midpoint initialization)
GEODESIC_MAX_ITERS = 24  # maximum outer iterations per discrete geodesic
GEODESIC_TOL = 2e-3  # relative tangent-cone gradient stopping tolerance for discrete geodesics
GEODESIC_CHORD_FLOOR = 1e-4  # minimum chord norm for relative geodesic gradient stopping
GEODESIC_LINE_SEARCH_HALVINGS = 6  # backtracking halvings from full unit step alpha = 1
GEODESIC_ENERGY_EPS = 1e-12  # float64 tolerance for monotone energy acceptance
GEODESIC_ARMIJO = 1e-4  # Armijo sufficient-decrease coefficient evaluated on actual displaced step
GEODESIC_FEASIBILITY_FACTOR = 10.0  # allowed multiplier over PATH_PROJECTION_TOL during trial restoration
EVAL_RESTORE_ITERS = 8  # Gauss-Newton restoration iterations when evaluating a geodesic segment at continuous t
EVAL_RESTORE_TOL_F32 = 1e-4  # float32 restoration tolerance during evaluate_geodesic on training devices
COUPLED_GEODESIC_BATCH = 16  # micro-batch size for temporally coupled geodesic solves (cache & memory efficiency)
SLOPE_PRECOMPUTE_CHUNK = 128  # dataset chunk size when precomputing tangent-cone knot slopes once per round


class DiscreteGeodesicSolver:
    """Discrete variational geodesic solver minimizing curve energy on ``M`` (Chen & Lipman, ICLR 2024, Sec. 3.1)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector,
        bounds_fn: BoundsFn,
        metric: TrajectoryMetric | None = None,
        interpolator: GeodesicInterpolator | None = None,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._closest_point = closest_point_projector
        self._bounds = bounds_fn
        self._metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric
        self.interpolator: GeodesicInterpolator = (
            TangentHermiteGeodesicInterpolator() if interpolator is None else interpolator
        )

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self._metric.cache_metadata(),
            "geodesic_solver": "gn_lbfgs",
            "geodesic_interpolation": self.interpolator.name,
            "geodesic_segments": GEODESIC_SEGMENTS,
            "geodesic_max_iters": GEODESIC_MAX_ITERS,
            "geodesic_tol": GEODESIC_TOL,
            "geodesic_armijo": GEODESIC_ARMIJO,
            "path_projection_tol": PATH_PROJECTION_TOL,
        }

    def solve_geodesic(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor, segments: int
    ) -> torch.Tensor:
        """Discrete Riemannian geodesic minimizing curve energy ``E_G`` on ``M`` (or ``M^H``):
        ``min_{q_1,...,q_{M-1} in M}  E_G(q) = (M / 2) sum_{k=0}^{M-1} ||q_{k+1} - q_k||^2_{G(mid_k)}`` with
        ``q_0 = x_0, q_M = x_1`` (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10 & App. G.2; discrete variational
        geodesic, own derivation), mapping normalized configurations ``(..., n)`` to ``(..., segments + 1, n)``.

        Algorithm: recursive dyadic midpoint initialization via ``restore``, followed by cautious vector-transported
        Riemannian L-BFGS preconditioned by ``GEODESIC_GN_CG_ITERS`` CG iterations on the coupled block-tridiagonal
        tangent-space Gauss-Newton system ``K (G_k (v_k - v_{k+1}) + G_{k-1} (v_k - v_{k-1}))`` (using the exact
        block-diagonal midpoint preconditioner ``P_{T M} (2 K G)^{-1}``), per-knot step-to-boundary blocking
        (``compute_box_step_limit``), bound-held ``G``-restoration, and Bertsekas's displaced-step Armijo sufficient
        decrease (Bertsekas, 1982, Eq. 7b)."""
        if segments < 1 or (segments & (segments - 1)) != 0:
            raise ValueError(f"'segments' must be a positive power of 2, got {segments}.")
        orig_shape = x_0.shape
        n = orig_shape[-1]
        if segments == 1:
            return torch.stack([x_0, x_1], dim=-2)

        is_euc = self._metric.is_euclidean
        is_const = self._metric.is_constant
        coupled = (not is_euc) and self._metric.is_temporally_coupled and x_0.ndim >= 3 and orig_shape[-2] > 1
        horizon = orig_shape[-2] if coupled else 1
        d_dim = horizon * n
        m_eff = horizon * self._closest_point.constraint_dim
        tail_shape = (horizon, n) if coupled else (n,)
        interior_k = segments - 1

        scale_64 = to_cpu_float64(position_scale)
        lo_phys, hi_phys = self._bounds(torch.float64, scale_64.device)
        lo, hi = lo_phys / scale_64, hi_phys / scale_64
        lo_d = lo.view(1, 1, n).expand(1, horizon, n).reshape(1, 1, d_dim) if coupled else lo.view(1, 1, n)
        hi_d = hi.view(1, 1, n).expand(1, horizon, n).reshape(1, 1, d_dim) if coupled else hi.view(1, 1, n)
        x_0_flat = to_cpu_float64(x_0).reshape(-1, *tail_shape)
        x_1_flat = to_cpu_float64(x_1).reshape(-1, *tail_shape)
        batch_flat = len(x_0_flat)
        if coupled and batch_flat > COUPLED_GEODESIC_BATCH:
            parts = [
                self.solve_geodesic(
                    x_0_flat[start : start + COUPLED_GEODESIC_BATCH],
                    x_1_flat[start : start + COUPLED_GEODESIC_BATCH],
                    position_scale,
                    segments,
                )
                for start in range(0, batch_flat, COUPLED_GEODESIC_BATCH)
            ]
            return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

        g_const: torch.Tensor | None = None
        chol_const: torch.Tensor | None = None
        if not is_euc and is_const:
            g_const = compute_work_metric(x_0_flat[:1], self._metric, scale_64, coupled)
            chol_const = factorize_spd_cholesky(g_const)

        knots = torch.empty((batch_flat, segments + 1, *tail_shape), dtype=torch.float64)
        knots[:, 0] = x_0_flat
        knots[:, segments] = x_1_flat
        stride = segments
        while stride > 1:
            half = stride // 2
            mids_idx = list(range(half, segments, stride))
            left = knots[:, [k - half for k in mids_idx]]
            right = knots[:, [k + half for k in mids_idx]]
            n_mids = batch_flat * len(mids_idx)
            mids, _, _ = self._closest_point.restore(
                torch.clamp(0.5 * (left + right), lo, hi).reshape(-1, *tail_shape),
                scale_64,
                lo,
                hi,
                tol=PATH_PROJECTION_TOL,
                fixed_g_mat=None if g_const is None else g_const.expand(n_mids, d_dim, d_dim),
                fixed_g_chol=None if chol_const is None else chol_const.expand(n_mids, d_dim, d_dim),
            )
            knots[:, mids_idx] = mids.view(batch_flat, len(mids_idx), *tail_shape)
            stride = half

        q_int = knots[:, 1:segments].clone()
        _, j_h = self._constraint_and_jacobian(q_int * scale_64)
        j_int = j_h * scale_64
        e_cur = compute_curve_energy(knots, self._metric, scale_64, segments)

        eye_m = torch.eye(m_eff, dtype=torch.float64)
        alive = torch.ones(batch_flat, dtype=torch.bool)
        lbfgs_buf = GeodesicLbfgsBuffer.create(batch_flat, interior_k, d_dim, d_dim)
        scale_rms = math.sqrt(float(horizon)) if coupled else 1.0

        for _ in range(GEODESIC_MAX_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            na = len(idx)
            x0_a, x1_a, q_a, j_a = x_0_flat[idx], x_1_flat[idx], q_int[idx], j_int[idx]
            full = torch.cat([x0_a.unsqueeze(1), q_a, x1_a.unsqueeze(1)], dim=1)
            grad_cov, g_inv_grad, g_mid, g_nodes, g_chol = compute_curve_metric_and_grad(
                full, x0_a, q_a, x1_a, self._metric, scale_64, g_const, chol_const, coupled=coupled, segments=segments
            )

            j_eff = assemble_block_jacobian(j_a) if coupled else j_a
            q_d = q_a.reshape(na, interior_k, d_dim)
            on_bound = (q_d <= lo_d + PROJECTION_BOUND_EPS) | (q_d >= hi_d - PROJECTION_BOUND_EPS)
            has_bound = bool(on_bound.any())
            if has_bound:
                neg_g_cone = self._tangent_projector.project_tangent_cone(
                    q_a,
                    j_eff,
                    (-g_inv_grad).view_as(q_a),
                    lo,
                    hi,
                    g_mat=g_nodes,
                    g_chol=g_chol,
                ).reshape(na, interior_k, d_dim)
                g_tan = -neg_g_cone
                held_a = on_bound & (g_tan.abs() <= PROJECTION_BOUND_EPS)
            else:
                held_a = on_bound

            use_unheld = not bool(held_a.any())
            ginv_jt_u = torch.empty(0, dtype=torch.float64)
            gram_u = torch.empty(0, dtype=torch.float64)
            gram_chol_u: torch.Tensor | None = None
            if use_unheld:
                if is_euc:
                    gram_u = torch.matmul(j_a, j_a.transpose(-1, -2)) + MANIFOLD_DAMPING * eye_m
                    ginv_jt_u = j_a.transpose(-1, -2)
                else:
                    assert g_chol is not None
                    ginv_jt_u = solve_with_cholesky(g_chol, j_eff.transpose(-1, -2))
                    if coupled:
                        j_g_jt = torch.einsum("bkhmn,bkhnq->bkhmq", j_a, ginv_jt_u.view(na, interior_k, horizon, n, m_eff))
                        gram_u = j_g_jt.reshape(na, interior_k, m_eff, m_eff) + MANIFOLD_DAMPING * eye_m
                    else:
                        gram_u = torch.matmul(j_a, ginv_jt_u) + MANIFOLD_DAMPING * eye_m
                gram_chol_u = factorize_spd_cholesky(gram_u) if m_eff != 3 else None

                def proj_tan(vec_d: torch.Tensor, subset: torch.Tensor | None = None) -> torch.Tensor:
                    gjt = ginv_jt_u if subset is None else ginv_jt_u[subset]
                    gr = gram_u if subset is None else gram_u[subset]
                    gr_c = None if gram_chol_u is None else (gram_chol_u if subset is None else gram_chol_u[subset])
                    j_sub = j_a if subset is None else j_a[subset]
                    if coupled:
                        j_vec = torch.einsum("bkhmn,bkhn->bkhm", j_sub, vec_d.view(len(j_sub), interior_k, horizon, n)).reshape(
                            len(j_sub), interior_k, m_eff
                        )
                    else:
                        j_vec = torch.einsum("...mn,...n->...m", j_sub, vec_d)
                    lam = solve_damped_gram(gr, j_vec, gram_chol=gr_c)
                    return vec_d - torch.matmul(gjt, lam.unsqueeze(-1)).squeeze(-1)

                if not has_bound:
                    g_tan = proj_tan(g_inv_grad)
            else:
                def proj_tan(vec_d: torch.Tensor, subset: torch.Tensor | None = None) -> torch.Tensor:
                    j_e = j_eff if subset is None else j_eff[subset]
                    h_e = held_a if subset is None else held_a[subset]
                    gn_e = None if g_nodes is None else (g_nodes if subset is None else g_nodes[subset])
                    gc_e = None if g_chol is None else (g_chol if subset is None else g_chol[subset])
                    return self._tangent_projector.project_free_tangent(
                        j_e, h_e, vec_d, eye_m, g_mat=gn_e, g_chol=gc_e
                    )[0]

            chord = torch.linalg.norm((x1_a - x0_a).reshape(na, -1), dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
            converged = (g_tan / float(segments)).abs().amax(dim=(1, 2)) < (GEODESIC_TOL * chord / scale_rms)
            if bool(converged.any()):
                alive[idx[converged]] = False
                keep = ~converged
                if not bool(keep.any()):
                    break
                idx = idx[keep]
                na = len(idx)
                x0_a, x1_a, q_a, q_d = x0_a[keep], x1_a[keep], q_a[keep], q_d[keep]
                grad_cov, g_tan = grad_cov[keep], g_tan[keep]
                j_a, j_eff = j_a[keep], j_eff[keep]
                held_a = held_a[keep]
                if use_unheld:
                    ginv_jt_u = ginv_jt_u[keep]
                    gram_u = gram_u[keep]
                    gram_chol_u = None if gram_chol_u is None else gram_chol_u[keep]
                if not is_euc:
                    assert g_mid is not None and g_nodes is not None and g_chol is not None
                    g_mid = g_mid[keep]
                    g_nodes = g_nodes[keep]
                    g_chol = g_chol[keep]

            step_dir = GeodesicLbfgsDirection.update_and_step(
                lbfgs_buf,
                idx,
                q_d,
                g_tan,
                grad_cov,
                held_a,
                proj_tan,
                g_nodes,
                g_chol,
                g_mid,
                g_const,
                is_euc=is_euc,
                is_const=is_const,
                segments=segments,
                out_shape=q_a.shape,
            )

            pend_idx = idx
            pend_x0, pend_x1, pend_q, pend_grad = x0_a, x1_a, q_a, grad_cov.view_as(q_a)
            pend_step = step_dir
            pend_g_nodes = g_nodes
            pend_g_chol = g_chol
            alpha_p = torch.ones(na, dtype=torch.float64)
            for _ in range(GEODESIC_LINE_SEARCH_HALVINGS):
                npend = len(pend_idx)
                alpha_k, hit_bound = compute_box_step_limit(
                    pend_q,
                    pend_step,
                    lo,
                    hi,
                    max_alpha=alpha_p.view(-1, *([1] * (pend_q.ndim - 1))),
                )
                q_trial = torch.clamp(pend_q + alpha_k * pend_step, lo, hi)
                q_cand_r, h_cand_r, j_cand_r = self._closest_point.restore(
                    q_trial.reshape(-1, *tail_shape),
                    scale_64,
                    lo,
                    hi,
                    tol=PATH_PROJECTION_TOL,
                    held=hit_bound.reshape(-1, *tail_shape),
                    fixed_g_mat=None if pend_g_nodes is None else pend_g_nodes.reshape(-1, d_dim, d_dim),
                    fixed_g_chol=None if pend_g_chol is None else pend_g_chol.reshape(-1, d_dim, d_dim),
                )
                q_cand = q_cand_r.view(npend, interior_k, *tail_shape)
                h_cand = h_cand_r.view(npend, interior_k, *tail_shape[:-1], h_cand_r.shape[-1])
                j_cand = j_cand_r.view(npend, interior_k, *tail_shape[:-1], j_cand_r.shape[-2], n)
                e_cand = compute_curve_energy(
                    torch.cat([pend_x0.unsqueeze(1), q_cand, pend_x1.unsqueeze(1)], dim=1),
                    self._metric,
                    scale_64,
                    segments,
                )
                feasible = h_cand.abs().amax(dim=tuple(range(1, h_cand.ndim))) < (
                    PATH_PROJECTION_TOL * GEODESIC_FEASIBILITY_FACTOR
                )
                lin_dec = (-pend_grad * (q_cand - pend_q)).sum(dim=tuple(range(1, pend_q.ndim))).clamp(min=0.0)
                accept = feasible & (e_cand <= e_cur[pend_idx] - GEODESIC_ARMIJO * lin_dec + GEODESIC_ENERGY_EPS)
                if bool(accept.any()):
                    acc_idx = pend_idx[accept]
                    q_int[acc_idx] = q_cand[accept]
                    j_int[acc_idx] = j_cand[accept]
                    e_cur[acc_idx] = e_cand[accept]
                keep_p = ~accept
                if not bool(keep_p.any()):
                    pend_idx = pend_idx[keep_p]
                    break
                pend_idx = pend_idx[keep_p]
                pend_x0, pend_x1 = pend_x0[keep_p], pend_x1[keep_p]
                pend_q, pend_grad, pend_step = pend_q[keep_p], pend_grad[keep_p], pend_step[keep_p]
                if pend_g_nodes is not None and pend_g_chol is not None:
                    pend_g_nodes = pend_g_nodes[keep_p]
                    pend_g_chol = pend_g_chol[keep_p]
                alpha_p = 0.5 * alpha_p[keep_p]
            if len(pend_idx) > 0:
                alive[pend_idx] = False

        knots[:, 1:segments] = q_int
        if coupled:
            knots = knots.movedim(1, -2)
        return knots.reshape(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.solve_geodesic(x_0, x_1, position_scale, GEODESIC_SEGMENTS).movedim(-2, 1)

    def project_cone_with_metric(
        self,
        x_work: torch.Tensor,
        v_work: torch.Tensor,
        scale: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        *,
        j_tilde: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        """Project ``v_work`` onto ``T^{cone}_{x_work} M`` in the active metric on ``x_work.device``."""
        if j_tilde is None:
            _, j_phys = self._constraint_and_jacobian(x_work * scale)
            j_tilde = j_phys * scale
        bound_eps = PROJECTION_BOUND_EPS if x_work.dtype == torch.float64 else FLOAT32_BOUND_EPS
        on_bound_row = ((x_work <= lo + bound_eps) | (x_work >= hi - bound_eps)).reshape(len(x_work), -1).any(dim=1)
        if self._metric.is_euclidean:
            proj_fn = self._tangent_projector.build_projector(j_tilde)
            v_tan = proj_fn(v_work)
            if bool(on_bound_row.any()):
                bound_idx = on_bound_row.nonzero(as_tuple=False).reshape(-1)
                if len(bound_idx) == len(x_work):
                    v_tan = self._tangent_projector.project_tangent_cone(x_work, j_tilde, v_work, lo, hi)
                else:
                    v_tan = v_tan.clone()
                    v_tan[bound_idx] = self._tangent_projector.project_tangent_cone(
                        x_work[bound_idx], j_tilde[bound_idx], v_work[bound_idx], lo, hi
                    )
            return v_tan, proj_fn, None, None
        coupled = self._metric.is_temporally_coupled and x_work.ndim >= 3 and x_work.shape[-2] > 1
        if self._metric.is_constant:
            g_one = compute_work_metric(x_work[:1], self._metric, scale, coupled)
            chol_one = factorize_spd_cholesky(g_one)
            g_mat = g_one.expand(len(x_work), *g_one.shape[1:])
            g_chol = chol_one.expand(len(x_work), *chol_one.shape[1:])
        else:
            g_mat = compute_work_metric(x_work, self._metric, scale, coupled)
            g_chol = factorize_spd_cholesky(g_mat)
        j_eff = assemble_block_jacobian(j_tilde) if coupled else j_tilde
        proj_fn = self._tangent_projector.build_projector(j_eff, g_mat=g_mat, g_chol=g_chol)
        v_tan = proj_fn(v_work)
        if bool(on_bound_row.any()):
            bound_idx = on_bound_row.nonzero(as_tuple=False).reshape(-1)
            if len(bound_idx) == len(x_work):
                v_tan = self._tangent_projector.project_tangent_cone(
                    x_work, j_eff, v_work, lo, hi, g_mat=g_mat, g_chol=g_chol
                )
            else:
                v_tan = v_tan.clone()
                v_tan[bound_idx] = self._tangent_projector.project_tangent_cone(
                    x_work[bound_idx],
                    j_eff[bound_idx],
                    v_work[bound_idx],
                    lo,
                    hi,
                    g_mat=g_mat[bound_idx],
                    g_chol=g_chol[bound_idx],
                )
        return v_tan, proj_fn, g_mat, g_chol

    def precompute_geodesic_slopes(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor | None:
        """Precompute ``knots.shape`` tangent-cone knot slopes in bounded chunks (``None`` if interpolator uses none)."""
        with torch.no_grad():
            if len(knots) == 0:
                return self.interpolator.compute_all_knot_slopes(knots)
            work_device = torch.device("cpu") if knots.device.type == "mps" else knots.device
            scale = position_scale.to(device=work_device, dtype=knots.dtype)
            lo_phys, hi_phys = self._bounds(knots.dtype, work_device)
            lo, hi = lo_phys / scale, hi_phys / scale

            def project_slopes(q_pts: torch.Tensor, v_pts: torch.Tensor) -> torch.Tensor:
                return self.project_cone_with_metric(q_pts, v_pts, scale, lo, hi)[0]

            chunks: list[torch.Tensor] = []
            for start in range(0, len(knots), SLOPE_PRECOMPUTE_CHUNK):
                k_sub = knots[start : start + SLOPE_PRECOMPUTE_CHUNK].to(device=work_device)
                s_sub = self.interpolator.compute_all_knot_slopes(k_sub, project_slopes)
                if s_sub is None:
                    return None
                chunks.append(s_sub.to(device=knots.device))
            return torch.cat(chunks, dim=0)

    def evaluate_geodesic_with_metric(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor], torch.Tensor | None]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector, g_mat)`` where ``g_mat`` is ``None`` when Euclidean."""
        out_device = t.device
        work_device = torch.device("cpu") if out_device.type == "mps" else out_device
        t_w = t.to(device=work_device, dtype=knots.dtype)
        knots_w = knots.to(device=work_device) if knots.device != work_device else knots
        slopes_w = None if knot_slopes is None else (knot_slopes.to(device=work_device) if knot_slopes.device != work_device else knot_slopes)
        scale = position_scale.to(device=work_device, dtype=knots.dtype)
        lo_phys, hi_phys = self._bounds(knots.dtype, work_device)
        lo, hi = lo_phys / scale, hi_phys / scale

        def project_slopes(q_pts: torch.Tensor, v_pts: torch.Tensor) -> torch.Tensor:
            return self.project_cone_with_metric(q_pts, v_pts, scale, lo, hi)[0]

        x_interp, v_raw = self.interpolator.interpolate(
            knots_w, t_w, project_slopes=project_slopes, precomputed_slopes=slopes_w
        )
        tol = PATH_PROJECTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
        x_t, _, j_tilde = self._closest_point.restore(
            torch.clamp(x_interp, lo, hi), scale, lo, hi, tol=tol, max_iters=EVAL_RESTORE_ITERS
        )
        conditional_velocity, projector_work, g_mat, _ = self.project_cone_with_metric(
            x_t, v_raw, scale, lo, hi, j_tilde=j_tilde
        )
        projector_out = (
            self._tangent_projector.build_projector(j_tilde.to(device=out_device))
            if self._metric.is_euclidean and out_device != work_device
            else projector_work
        )
        g_out = None if g_mat is None else g_mat.to(device=out_device)
        return x_t.to(device=out_device), conditional_velocity.to(device=out_device), projector_out, g_out

    def evaluate_geodesic(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at continuous times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector)`` on ``t.device``."""
        x_t, conditional_velocity, projector, _ = self.evaluate_geodesic_with_metric(
            knots, t, position_scale, knot_slopes=knot_slopes
        )
        return x_t, conditional_velocity, projector
