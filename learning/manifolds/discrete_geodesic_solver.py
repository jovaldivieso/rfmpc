"""Discrete variational Riemannian geodesic solver and evaluator on embedded manifolds."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from learning.manifolds.closest_point_projector import BoundsFn, ClosestPointProjector, ConstraintEvalFn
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
GEODESIC_GN_CG_ITERS = 8  # PCG iterations on the coupled block-tridiagonal tangent-space Gauss-Newton system
GEODESIC_LBFGS_HISTORY = 6  # cautious vector-transported Riemannian L-BFGS history length across the curve
GEODESIC_LINE_SEARCH_HALVINGS = 6  # backtracking halvings from full unit step alpha = 1
GEODESIC_CURVATURE_EPS = 1e-10  # cautious L-BFGS curvature threshold s^T u > eps ||s|| ||u||
GEODESIC_NORM_FLOOR = 1e-30  # guards zero-norm inner products in PCG and L-BFGS
GEODESIC_ENERGY_EPS = 1e-12  # float64 tolerance for monotone energy acceptance
GEODESIC_ARMIJO = 1e-4  # Armijo sufficient-decrease coefficient evaluated on actual displaced step
GEODESIC_FEASIBILITY_FACTOR = 10.0  # allowed multiplier over PATH_PROJECTION_TOL during trial restoration
EVAL_RESTORE_ITERS = 8  # Gauss-Newton restoration iterations when evaluating a geodesic segment at continuous t
EVAL_RESTORE_TOL_F32 = 1e-4  # float32 restoration tolerance during evaluate_geodesic on training devices
COUPLED_GEODESIC_BATCH = 16  # micro-batch size for temporally coupled geodesic solves (cache & memory efficiency)


class DiscreteGeodesicSolver:
    """Discrete variational geodesic solver minimizing curve energy on ``M`` (Chen & Lipman, ICLR 2024, Sec. 3.1)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector,
        bounds_fn: BoundsFn,
        metric: TrajectoryMetric | None = None,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._closest_point = closest_point_projector
        self._bounds = bounds_fn
        self._metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self._metric.cache_metadata(),
            "geodesic_solver": "gn_lbfgs",
            "geodesic_segments": GEODESIC_SEGMENTS,
            "geodesic_max_iters": GEODESIC_MAX_ITERS,
            "geodesic_tol": GEODESIC_TOL,
            "geodesic_armijo": GEODESIC_ARMIJO,
            "path_projection_tol": PATH_PROJECTION_TOL,
        }

    def _curve_energy(self, full: torch.Tensor, scale_64: torch.Tensor, segments: int) -> torch.Tensor:
        if self._metric.is_euclidean:
            diff = full[:, 1:] - full[:, :-1]
            return 0.5 * float(segments) * (diff * diff).sum(dim=tuple(range(1, diff.ndim)))
        return self._metric.compute_curve_energy(full, scale_64)

    def _compute_work_metric(self, q_work: torch.Tensor, scale: torch.Tensor, coupled: bool) -> torch.Tensor:
        if not coupled and self._metric.is_temporally_coupled:
            return self._metric.compute_metric_matrix(q_work.unsqueeze(-2), scale)
        return self._metric.compute_metric_matrix(q_work, scale)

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
            return (
                torch.cat(parts, dim=0)
                .reshape(*orig_shape[:-1], segments + 1, n)
                .to(dtype=x_0.dtype, device=x_0.device)
            )

        g_const: torch.Tensor | None = None
        chol_const: torch.Tensor | None = None
        if not is_euc and is_const:
            g_const = self._compute_work_metric(x_0_flat[:1], scale_64, coupled)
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
        e_cur = self._curve_energy(knots, scale_64, segments)

        eye_m = torch.eye(m_eff, dtype=torch.float64)
        alive = torch.ones(batch_flat, dtype=torch.bool)
        s_hist = torch.zeros((batch_flat, GEODESIC_LBFGS_HISTORY, interior_k, d_dim), dtype=torch.float64)
        u_cov_hist = torch.zeros((batch_flat, GEODESIC_LBFGS_HISTORY, interior_k, d_dim), dtype=torch.float64)
        rho_hist = torch.zeros((batch_flat, GEODESIC_LBFGS_HISTORY), dtype=torch.float64)
        hist_len = torch.zeros(batch_flat, dtype=torch.long)
        prev_q = torch.zeros((batch_flat, interior_k, d_dim), dtype=torch.float64)
        prev_g_cov = torch.zeros((batch_flat, interior_k, d_dim), dtype=torch.float64)
        prev_held = torch.zeros((batch_flat, interior_k, d_dim), dtype=torch.bool)
        has_prev = torch.zeros(batch_flat, dtype=torch.bool)
        scale_rms = math.sqrt(float(horizon)) if coupled else 1.0

        def reset_history(indices: torch.Tensor) -> None:
            hist_len[indices] = 0
            has_prev[indices] = False

        for _ in range(GEODESIC_MAX_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            na = len(idx)
            x0_a, x1_a, q_a, j_a = x_0_flat[idx], x_1_flat[idx], q_int[idx], j_int[idx]
            full = torch.cat([x0_a.unsqueeze(1), q_a, x1_a.unsqueeze(1)], dim=1)

            if is_euc:
                lap = 2.0 * q_a - full[:, :-2] - full[:, 2:]
                g_inv_grad = float(segments) * lap.reshape(na, interior_k, d_dim)
                grad_cov = g_inv_grad
                g_mid = g_nodes = g_chol = None
            elif is_const:
                assert g_const is not None and chol_const is not None
                lap = 2.0 * q_a - full[:, :-2] - full[:, 2:]
                g_inv_grad = float(segments) * lap.reshape(na, interior_k, d_dim)
                grad_cov = torch.matmul(g_const, g_inv_grad.unsqueeze(-1)).squeeze(-1)
                g_mid = g_const.unsqueeze(1).expand(na, segments, d_dim, d_dim)
                g_nodes = g_const.unsqueeze(1).expand(na, interior_k, d_dim, d_dim)
                g_chol = chol_const.unsqueeze(1).expand(na, interior_k, d_dim, d_dim)
            else:
                with torch.enable_grad():
                    q_req = q_a.detach().requires_grad_(True)
                    e_vec = self._metric.compute_curve_energy(
                        torch.cat([x0_a.unsqueeze(1), q_req, x1_a.unsqueeze(1)], dim=1), scale_64
                    )
                    (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
                grad_cov = grad_q.detach().reshape(na, interior_k, d_dim)
                mids = 0.5 * (full[:, :-1] + full[:, 1:])
                g_mid = self._compute_work_metric(mids, scale_64, coupled)
                g_nodes = 0.5 * (g_mid[:, :-1] + g_mid[:, 1:])
                g_chol = factorize_spd_cholesky(g_nodes)
                g_inv_grad = solve_with_cholesky(g_chol, grad_cov)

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
                        gram_u = (
                            torch.einsum(
                                "bkhmn,bkhnq->bkhmq",
                                j_a,
                                ginv_jt_u.view(na, interior_k, horizon, n, m_eff),
                            ).reshape(na, interior_k, m_eff, m_eff)
                            + MANIFOLD_DAMPING * eye_m
                        )
                    else:
                        gram_u = torch.matmul(j_a, ginv_jt_u) + MANIFOLD_DAMPING * eye_m
                gram_chol_u = factorize_spd_cholesky(gram_u) if m_eff != 3 else None

                def proj_tan(vec_d: torch.Tensor, subset: torch.Tensor | None = None) -> torch.Tensor:
                    gjt = ginv_jt_u if subset is None else ginv_jt_u[subset]
                    gr = gram_u if subset is None else gram_u[subset]
                    gr_c = None if gram_chol_u is None else (gram_chol_u if subset is None else gram_chol_u[subset])
                    if coupled:
                        j_sub = j_a if subset is None else j_a[subset]
                        j_vec = torch.einsum("bkhmn,bkhn->bkhm", j_sub, vec_d.view(len(j_sub), interior_k, horizon, n)).reshape(
                            len(j_sub), interior_k, m_eff
                        )
                    else:
                        j_sub = j_a if subset is None else j_a[subset]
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

            held_changed = (held_a != prev_held[idx]).any(dim=(1, 2))
            if bool(held_changed.any()):
                reset_history(idx[held_changed])
                prev_held[idx[held_changed]] = held_a[held_changed]

            if is_euc:
                g_tan_cov = g_tan
            else:
                assert g_nodes is not None
                g_tan_cov = torch.matmul(g_nodes, g_tan.unsqueeze(-1)).squeeze(-1)

            hp = has_prev[idx]
            if bool(hp.any()):
                hp_idx = idx[hp]
                s_k = proj_tan(q_d[hp] - prev_q[hp_idx], subset=hp)
                if is_euc:
                    prev_t = proj_tan(prev_g_cov[hp_idx], subset=hp)
                    u_k_cov = g_tan_cov[hp] - prev_t
                    s_cov_k = s_k
                    u_k = u_k_cov
                else:
                    assert g_nodes is not None and g_chol is not None
                    prev_t = proj_tan(solve_with_cholesky(g_chol[hp], prev_g_cov[hp_idx]), subset=hp)
                    u_k_cov = g_tan_cov[hp] - torch.matmul(g_nodes[hp], prev_t.unsqueeze(-1)).squeeze(-1)
                    s_cov_k = torch.matmul(g_nodes[hp], s_k.unsqueeze(-1)).squeeze(-1)
                    u_k = solve_with_cholesky(g_chol[hp], u_k_cov)
                su = (s_k * u_k_cov).sum(dim=(1, 2))
                ss = (s_k * s_cov_k).sum(dim=(1, 2))
                uu = (u_k * u_k_cov).sum(dim=(1, 2))
                good = su > GEODESIC_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=GEODESIC_NORM_FLOOR))
                if bool(good.any()):
                    g_idx = hp_idx[good]
                    full_h = hist_len[g_idx] >= GEODESIC_LBFGS_HISTORY
                    if bool(full_h.any()):
                        full_idx = g_idx[full_h]
                        s_hist[full_idx, :-1] = s_hist[full_idx, 1:].clone()
                        u_cov_hist[full_idx, :-1] = u_cov_hist[full_idx, 1:].clone()
                        rho_hist[full_idx, :-1] = rho_hist[full_idx, 1:].clone()
                        hist_len[full_idx] = GEODESIC_LBFGS_HISTORY - 1
                    pos = hist_len[g_idx]
                    s_hist[g_idx, pos] = s_k[good]
                    u_cov_hist[g_idx, pos] = u_k_cov[good]
                    rho_hist[g_idx, pos] = 1.0 / su[good]
                    hist_len[g_idx] = pos + 1

            prev_q[idx] = q_d
            prev_g_cov[idx] = g_tan_cov
            has_prev[idx] = True

            def apply_precond(r_cov: torch.Tensor) -> torch.Tensor:
                if is_euc:
                    return proj_tan(r_cov) / (2.0 * float(segments))
                assert g_chol is not None
                return proj_tan(solve_with_cholesky(g_chol, r_cov)) / (2.0 * float(segments))

            def apply_hessian(v_tan: torch.Tensor) -> torch.Tensor:
                v_pad = torch.zeros((na, segments + 1, d_dim), dtype=torch.float64)
                v_pad[:, 1:segments] = v_tan
                dv = v_pad[:, 1:] - v_pad[:, :-1]
                if is_euc:
                    gdv = dv
                elif is_const:
                    assert g_const is not None
                    gdv = torch.matmul(g_const, dv.unsqueeze(-1)).squeeze(-1)
                else:
                    assert g_mid is not None
                    gdv = torch.matmul(g_mid, dv.unsqueeze(-1)).squeeze(-1)
                return float(segments) * (gdv[:, :-1] - gdv[:, 1:])

            def solve_gn_pcg(rhs_cov: torch.Tensor) -> torch.Tensor:
                z = apply_precond(rhs_cov)
                r = rhs_cov.clone()
                p = z.clone()
                rz = (r * z).sum(dim=(1, 2))
                x_sol = torch.zeros_like(z)
                for _ in range(GEODESIC_GN_CG_ITERS):
                    hp_vec = apply_hessian(p)
                    alpha_cg = rz / (p * hp_vec).sum(dim=(1, 2)).clamp(min=GEODESIC_NORM_FLOOR)
                    x_sol = x_sol + alpha_cg.view(-1, 1, 1) * p
                    r = r - alpha_cg.view(-1, 1, 1) * hp_vec
                    z = apply_precond(r)
                    rz_next = (r * z).sum(dim=(1, 2))
                    if float(rz_next.max()) < 1e-18:
                        break
                    p = z + (rz_next / rz.clamp(min=GEODESIC_NORM_FLOOR)).view(-1, 1, 1) * p
                    rz = rz_next
                return x_sol

            hl = hist_len[idx]
            max_h = int(hl.max().item())
            q_vec = g_tan_cov.clone()
            alphas: list[torch.Tensor] = [torch.empty(0, dtype=torch.float64)] * max_h
            for k in range(max_h - 1, -1, -1):
                active_k = (hl > k).to(dtype=torch.float64)
                a_k = rho_hist[idx, k] * (s_hist[idx, k] * q_vec).sum(dim=(1, 2)) * active_k
                q_vec = q_vec - a_k.view(-1, 1, 1) * u_cov_hist[idx, k]
                alphas[k] = a_k
            r_vec = solve_gn_pcg(q_vec)
            for k in range(max_h):
                active_k = (hl > k).to(dtype=torch.float64)
                b_k = rho_hist[idx, k] * (u_cov_hist[idx, k] * r_vec).sum(dim=(1, 2)) * active_k
                r_vec = r_vec + (alphas[k] - b_k).view(-1, 1, 1) * s_hist[idx, k]
            step_dir = proj_tan(-r_vec).view_as(q_a)

            dir_deriv = (grad_cov * step_dir.reshape(na, interior_k, d_dim)).sum(dim=(1, 2))
            bad_descent = dir_deriv >= -1e-16 * (g_tan * g_tan_cov).sum(dim=(1, 2))
            if bool(bad_descent.any()):
                step_dir[bad_descent] = (-g_tan[bad_descent] / float(segments)).view_as(q_a[bad_descent])
                reset_history(idx[bad_descent])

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
                e_cand = self._curve_energy(
                    torch.cat([pend_x0.unsqueeze(1), q_cand, pend_x1.unsqueeze(1)], dim=1), scale_64, segments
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

    def evaluate_geodesic_with_metric(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor], torch.Tensor | None]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector, g_mat)`` where ``g_mat`` is ``None`` when Euclidean."""
        out_device = t.device
        work_device = torch.device("cpu") if out_device.type == "mps" else out_device
        segments = knots.shape[1] - 1
        t_w = t.to(device=work_device, dtype=knots.dtype)
        pos = t_w * float(segments)
        seg = pos.floor().clamp(0, segments - 1).long()
        s = (pos - seg.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
        seg_k = seg.to(device=knots.device)
        rows = torch.arange(len(t), device=knots.device)
        q_start = knots[rows, seg_k].to(device=work_device)
        q_end = knots[rows, seg_k + 1].to(device=work_device)
        scale = position_scale.to(device=work_device, dtype=knots.dtype)
        lo_phys, hi_phys = self._bounds(knots.dtype, work_device)
        lo, hi = lo_phys / scale, hi_phys / scale
        x_lin = torch.clamp((1.0 - s) * q_start + s * q_end, lo, hi)
        tol = PATH_PROJECTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
        x_t, _, j_tilde = self._closest_point.restore(x_lin, scale, lo, hi, tol=tol, max_iters=EVAL_RESTORE_ITERS)
        v_raw = float(segments) * (q_end - q_start)
        if self._metric.is_euclidean:
            conditional_velocity = self._tangent_projector.project_tangent_cone(x_t, j_tilde, v_raw, lo, hi)
            return (
                x_t.to(device=out_device),
                conditional_velocity.to(device=out_device),
                self._tangent_projector.build_projector(j_tilde.to(device=out_device)),
                None,
            )

        coupled = self._metric.is_temporally_coupled and x_t.ndim >= 3 and x_t.shape[-2] > 1
        if self._metric.is_constant:
            g_one = self._compute_work_metric(x_t[:1], scale, coupled)
            chol_one = factorize_spd_cholesky(g_one)
            g_mat = g_one.expand(len(x_t), *g_one.shape[1:])
            g_chol = chol_one.expand(len(x_t), *chol_one.shape[1:])
        else:
            g_mat = self._compute_work_metric(x_t, scale, coupled)
            g_chol = factorize_spd_cholesky(g_mat)
        j_eff = assemble_block_jacobian(j_tilde) if coupled else j_tilde
        projector_work = self._tangent_projector.build_projector(j_eff, g_mat=g_mat, g_chol=g_chol)
        bound_eps = PROJECTION_BOUND_EPS if x_t.dtype == torch.float64 else FLOAT32_BOUND_EPS
        on_bound = bool(((x_t <= lo + bound_eps) | (x_t >= hi - bound_eps)).any())
        if not on_bound:
            conditional_velocity = projector_work(v_raw)
        else:
            conditional_velocity = self._tangent_projector.project_tangent_cone(
                x_t, j_eff, v_raw, lo, hi, g_mat=g_mat, g_chol=g_chol
            )
        return (
            x_t.to(device=out_device),
            conditional_velocity.to(device=out_device),
            projector_work,
            g_mat.to(device=out_device),
        )

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at continuous times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector)`` on ``t.device``."""
        x_t, conditional_velocity, projector, _ = self.evaluate_geodesic_with_metric(knots, t, position_scale)
        return x_t, conditional_velocity, projector
