"""Discrete variational geodesic solver on obstacle- and body-constrained surface manifolds ``M_obs``."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from learning.manifolds.discrete_geodesic_solver import (
    COUPLED_GEODESIC_BATCH, EVAL_RESTORE_ITERS, EVAL_RESTORE_TOL_F32, GEODESIC_ARMIJO,
    GEODESIC_CHORD_FLOOR, GEODESIC_ENERGY_EPS, GEODESIC_FEASIBILITY_FACTOR,
    GEODESIC_LINE_SEARCH_HALVINGS, GEODESIC_TOL, PATH_PROJECTION_TOL,
    pack_geodesic_target, precompute_chunked_slopes,
)
from learning.manifolds.embedded_manifold import GeodesicTargetBatch, RETRACTION_TOL
from learning.manifolds.geodesic_interpolator import GeodesicInterpolator
from learning.manifolds.geodesic_lbfgs_direction import GeodesicLbfgsBuffer, GeodesicLbfgsDirection
from learning.manifolds.manifold_tangent_projector import (
    MANIFOLD_DAMPING, PROJECTION_BOUND_EPS, assemble_block_jacobian, compute_box_step_limit, to_cpu_float64,
)
from learning.manifolds.obstacle_clearance_model import CLEARANCE_SCREEN_MARGIN, ObstacleClearanceModel
from learning.manifolds.obstacle_sqp_projector import OBSTACLE_CLEARANCE_TOL, OBSTACLE_RESTORE_ITERS, ObstacleSqpProjector
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.manifolds.trajectory_metric import MetricFactor

OBSTACLE_GEODESIC_ITERS = 20  # maximum outer GN-L-BFGS iterations for obstacle-constrained geodesic refinement
OBSTACLE_GEODESIC_FEAS_TOL = 1e-5  # maximum surface equality residual accepted along geodesic trial steps
OBSTACLE_ACTIVE_EPS = 2e-3  # [m] clearance threshold marking an obstacle/body half-space as active on the binding face
OBSTACLE_BLOCK_MARGIN = 5e-4  # [m] small safety offset retained when blocking interior steps at linearized walls
OBSTACLE_SLOPE_TOL = 1e-12  # minimum inward clearance slope triggering linearized wall step-blocking
OBSTACLE_EVAL_RESTORE_ITERS = 12  # SQP restoration iterations for float32 training geodesic evaluations
SCP_POLYTOPE_MARGIN = 0.05  # [m] clearance radius for linearized SCP free-space polytope rows
SCP_TRUST_REGION_RAD = 0.15  # [rad] trust-region radius per physical configuration during SCP geodesic steps


class ObstacleGeodesicSolver:
    """Discrete variational geodesic solver on ``M_obs = M cap C_safe^{geom}``.

    Solves Eq. (10) (Chen & Lipman, 2024) subject to ``h(q) = 0``, joint limits ``[lower, upper]``, and
    nonlinear obstacle/body clearances ``g(q) >= 0`` via:
    1. Homotopy-coherent initialization comparing retracted base geodesics against retracted ambient chords;
    2. Coupled block-tridiagonal Gauss--Newton PCG preconditioning cautious vector-transported Riemannian L-BFGS on
       the active binding face (surface equalities, held box bounds, and outward-opposing active half-spaces) with a
       per-configuration trust region;
    3. Per-knot step-to-polytope blocking ``min(alpha_box, alpha_obs)`` preserving ``J_h dq = 0``, single-QP local
       convex free-space polytope projection with true nonlinear Armijo clearance acceptance, and Bertsekas's
       displaced-step Armijo rule.
    """

    def __init__(
        self,
        base_manifold: SurfaceConstraintManifold,
        clearance_model: ObstacleClearanceModel,
        sqp_projector: ObstacleSqpProjector,
        project_tangent_cone_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        interpolator: GeodesicInterpolator | None = None,
        refine_obstacle_cone_fn: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        self.base_manifold = base_manifold
        self.clearance_model = clearance_model
        self.sqp_projector = sqp_projector
        self._project_tangent_cone = project_tangent_cone_fn
        self._refine_obstacle_cone = refine_obstacle_cone_fn
        self.interpolator: GeodesicInterpolator = (
            base_manifold.geodesic_solver.interpolator if interpolator is None else interpolator
        )

    def cache_metadata(self) -> dict[str, Any]:
        return {"obstacle_geodesic_solver": "scp_polytope_gn_lbfgs", "obstacle_geodesic_interpolation": self.interpolator.name,
                "obstacle_geodesic_iters": OBSTACLE_GEODESIC_ITERS, "obstacle_active_eps": OBSTACLE_ACTIVE_EPS}

    @staticmethod
    def _clearance_slope(a_clr: np.ndarray, step_phys_np: np.ndarray, coupled: bool) -> np.ndarray:
        return np.einsum("bkhpn,bkhn->bkhp" if coupled else "bkpn,bkn->bkp", a_clr, step_phys_np)

    def _fast_retract(
        self,
        q_flat_64: torch.Tensor,
        scale_64: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        *,
        tol: float = PATH_PROJECTION_TOL,
        max_iters: int | None = None,
        held: torch.Tensor | None = None,
        fixed_factor: MetricFactor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """Retract onto ``M_obs``, invoking SQP only on rows whose surface-projected points violate clearances."""
        restore_kwargs: dict[str, Any] = {"tol": tol, "held": held, "fixed_factor": fixed_factor}
        if max_iters is not None:
            restore_kwargs["max_iters"] = max_iters
        y_base, h_base, j_base = self.base_manifold.closest_point_projector.restore(
            torch.clamp(q_flat_64, lo, hi), scale_64, lo, hi, **restore_kwargs
        )
        scale_np = scale_64.numpy()
        n = q_flat_64.shape[-1]
        g_flat = self.clearance_model.compute_clearances(
            (y_base.numpy() * scale_np).reshape(-1, n), screen_margin=CLEARANCE_SCREEN_MARGIN
        )
        if g_flat.shape[1] == 0:
            return y_base, h_base, j_base, np.ones((len(q_flat_64), 1), dtype=np.float64)

        g_items = g_flat.reshape(len(q_flat_64), -1)
        viol_idx = np.flatnonzero(g_items.min(axis=1) < -OBSTACLE_CLEARANCE_TOL)
        if len(viol_idx) == 0:
            return y_base, h_base, j_base, g_items

        y_out, h_out, j_out = y_base.clone(), h_base.clone(), j_base.clone()
        y_sqp = self.sqp_projector.solve_over_items(
            q_flat_64[viol_idx], scale_64, y_base[viol_idx], with_target=False, tol=RETRACTION_TOL, max_iters=OBSTACLE_RESTORE_ITERS
        )
        y_out[viol_idx] = y_sqp
        h_v, j_v = self.base_manifold.compute_constraint_and_jacobian(y_sqp * scale_64)
        h_out[viol_idx] = h_v
        j_out[viol_idx] = j_v * scale_64
        g_v = self.clearance_model.compute_clearances((y_sqp.numpy() * scale_np).reshape(-1, n)).reshape(len(viol_idx), -1)
        g_items[viol_idx] = g_v
        return y_out, h_out, j_out, g_items

    def _initialize_violating_curves(
        self,
        knots_base: torch.Tensor,
        scale_64: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        segments: int,
        tail_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Homotopy-coherent initialization: pick min-energy feasible between retracted base vs retracted ambient chord."""
        x0, x1 = knots_base[:, 0], knots_base[:, -1]
        b_v, interior_k = len(knots_base), segments - 1

        cand_a = knots_base.clone()
        y_a, h_a, _, g_a = self._fast_retract(cand_a[:, 1:-1].reshape(-1, *tail_shape), scale_64, lo, hi)
        cand_a[:, 1:-1] = y_a.view(b_v, interior_k, *tail_shape)
        feas_a = (h_a.view(b_v, -1).abs().amax(dim=1) < OBSTACLE_GEODESIC_FEAS_TOL) & torch.from_numpy(
            g_a.reshape(b_v, -1).min(axis=1) >= -OBSTACLE_CLEARANCE_TOL
        )
        e_a = self.base_manifold.metric.compute_curve_energy(cand_a, scale_64)

        s_grid = torch.linspace(0.0, 1.0, segments + 1, dtype=torch.float64).view(1, segments + 1, *([1] * len(tail_shape)))
        cand_b = torch.clamp((1.0 - s_grid) * x0.unsqueeze(1) + s_grid * x1.unsqueeze(1), lo, hi)
        y_b, h_b, _, g_b = self._fast_retract(cand_b[:, 1:-1].reshape(-1, *tail_shape), scale_64, lo, hi)
        cand_b[:, 1:-1] = y_b.view(b_v, interior_k, *tail_shape)
        feas_b = (h_b.view(b_v, -1).abs().amax(dim=1) < OBSTACLE_GEODESIC_FEAS_TOL) & torch.from_numpy(
            g_b.reshape(b_v, -1).min(axis=1) >= -OBSTACLE_CLEARANCE_TOL
        )
        e_b = self.base_manifold.metric.compute_curve_energy(cand_b, scale_64)

        choose_b = (feas_b & ~feas_a) | (feas_b & feas_a & (e_b < e_a))
        chosen = torch.where(choose_b.view(b_v, *([1] * (knots_base.ndim - 1))), cand_b, cand_a)
        g_chosen = np.where(choose_b.numpy()[:, None], g_b.reshape(b_v, -1), g_a.reshape(b_v, -1))
        return chosen, g_chosen

    def _project_on_binding_face(
        self,
        vec_d: torch.Tensor,
        j_eff: torch.Tensor,
        held_box: torch.Tensor,
        obs_active: np.ndarray,
        a_clr_np: np.ndarray,
        node_factor: MetricFactor,
        eye_m: torch.Tensor,
        scale_np: np.ndarray,
        coupled: bool,
        horizon: int,
    ) -> torch.Tensor:
        """Linear ``G``-orthogonal projection onto free surface tangent intersected with held box and obstacle walls."""
        out = self.base_manifold.tangent_projector.project_free_tangent(
            j_eff, held_box, vec_d, eye_m, metric_factor=node_factor
        )[0]
        if not bool(obs_active.any()):
            return out

        na, interior_k, d_dim = vec_d.shape
        n = len(scale_np)
        p_clr = a_clr_np.shape[-2]
        obs_per_knot = obs_active.reshape(na, interior_k, horizon, p_clr) if coupled else obs_active.reshape(na, interior_k, p_clr)
        has_obs_knot = obs_per_knot.any(axis=(-2, -1)) if coupled else obs_per_knot.any(axis=-1)
        free_mask = (~held_box).numpy()
        active_coords = np.argwhere(has_obs_knot)
        flat_indices = active_coords[:, 0] * interior_k + active_coords[:, 1]
        knot_metrics = node_factor.slice_matrix_numpy(flat_indices, na * interior_k)
        vec_np = vec_d.numpy()
        j_np = j_eff.numpy()
        out_np = out.numpy()

        for pos_idx, (b_i, k_i) in enumerate(active_coords):
            free = free_mask[b_i, k_i]
            if not bool(free.any()):
                out_np[b_i, k_i] = 0.0
                continue
            rows_list: list[np.ndarray] = [j_np[b_i, k_i][:, free]]
            if coupled:
                act_hp = np.argwhere(obs_per_knot[b_i, k_i])
                c_obs = np.zeros((len(act_hp), d_dim), dtype=np.float64)
                for row_idx, (h_i, p_i) in enumerate(act_hp):
                    c_obs[row_idx, h_i * n : (h_i + 1) * n] = a_clr_np[b_i, k_i, h_i, p_i] * scale_np
            else:
                act_p = np.flatnonzero(obs_per_knot[b_i, k_i])
                c_obs = a_clr_np[b_i, k_i, act_p] * scale_np[None, :]
            rows_list.append(c_obs[:, free])
            a_free = np.vstack(rows_list)
            v_free = vec_np[b_i, k_i, free]
            g_knot = knot_metrics[pos_idx]
            if g_knot is None:
                lam = np.linalg.solve(a_free @ a_free.T + MANIFOLD_DAMPING * np.eye(len(a_free), dtype=np.float64), a_free @ v_free)
                sol_free = v_free - a_free.T @ lam
            else:
                g_sub = g_knot[np.ix_(free, free)]
                ginv_at = np.linalg.solve(g_sub, a_free.T)
                lam = np.linalg.solve(a_free @ ginv_at + MANIFOLD_DAMPING * np.eye(len(a_free), dtype=np.float64), a_free @ v_free)
                sol_free = v_free - ginv_at @ lam
            out_np[b_i, k_i] = 0.0
            out_np[b_i, k_i, free] = sol_free
        return torch.from_numpy(out_np)

    def solve_geodesic(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor, segments: int
    ) -> torch.Tensor:
        """Solve discrete geodesics on ``M_obs`` matching ``DiscreteGeodesicSolver.solve_geodesic`` output layout."""
        knots_raw = self.base_manifold.geodesic_solver.solve_geodesic(x_0, x_1, position_scale, segments)
        if segments <= 1:
            return knots_raw
        orig_shape, n, metric = x_0.shape, x_0.shape[-1], self.base_manifold.metric
        coupled = metric.is_temporally_coupled and x_0.ndim >= 3 and orig_shape[-2] > 1
        horizon = orig_shape[-2] if coupled else 1
        d_dim, m_eff = horizon * n, horizon * self.base_manifold.constraint_dim
        tail_shape = (horizon, n) if coupled else (n,)

        scale_64 = to_cpu_float64(position_scale)
        scale_np = scale_64.numpy()
        knots_arranged = knots_raw.movedim(-2, 1) if coupled else knots_raw
        knots_64 = to_cpu_float64(knots_arranged).reshape(-1, segments + 1, *tail_shape)
        if coupled and len(knots_64) > COUPLED_GEODESIC_BATCH:
            x0_flat = to_cpu_float64(x_0).reshape(-1, *tail_shape)
            x1_flat = to_cpu_float64(x_1).reshape(-1, *tail_shape)
            parts = [
                self.solve_geodesic(x0_flat[s : s + COUPLED_GEODESIC_BATCH], x1_flat[s : s + COUPLED_GEODESIC_BATCH], position_scale, segments)
                for s in range(0, len(knots_64), COUPLED_GEODESIC_BATCH)
            ]
            return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

        g_int = self.clearance_model.compute_clearances(
            (knots_64[:, 1:-1].numpy() * scale_np).reshape(-1, n), screen_margin=CLEARANCE_SCREEN_MARGIN
        )
        if g_int.shape[1] == 0:
            return knots_raw
        viol_idx = np.flatnonzero(g_int.reshape(len(knots_64), -1).min(axis=1) < -OBSTACLE_CLEARANCE_TOL)
        if len(viol_idx) == 0:
            return knots_raw

        lo_phys, hi_phys = self.base_manifold.bounds_tensors(torch.float64, scale_64.device)
        lo, hi = lo_phys / scale_64, hi_phys / scale_64
        lo_d = lo.view(1, 1, n).expand(1, horizon, n).reshape(1, 1, d_dim) if coupled else lo.view(1, 1, n)
        hi_d = hi.view(1, 1, n).expand(1, horizon, n).reshape(1, 1, d_dim) if coupled else hi.view(1, 1, n)

        sub, _ = self._initialize_violating_curves(knots_64[viol_idx], scale_64, lo, hi, segments, tail_shape)
        b_v, interior_k = len(sub), segments - 1
        x0_sub, x1_sub, q_int = sub[:, 0].clone(), sub[:, -1].clone(), sub[:, 1:segments].clone()
        _, j_h = self.base_manifold.compute_constraint_and_jacobian(q_int * scale_64)
        j_int, e_cur = j_h * scale_64, metric.compute_curve_energy(sub, scale_64)

        p_clr = self.clearance_model.compute_clearances(np.zeros((1, n), dtype=np.float64)).shape[1]
        eye_m = torch.eye(m_eff, dtype=torch.float64)
        alive = torch.ones(b_v, dtype=torch.bool)
        lbfgs_buf = GeodesicLbfgsBuffer.create(b_v, interior_k, d_dim, d_dim + horizon * p_clr)
        scale_rms = math.sqrt(float(horizon)) if coupled else 1.0

        for _ in range(OBSTACLE_GEODESIC_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            na = len(idx)
            x0_a, x1_a, q_a, j_a = x0_sub[idx], x1_sub[idx], q_int[idx], j_int[idx]
            full = torch.cat([x0_a.unsqueeze(1), q_a, x1_a.unsqueeze(1)], dim=1)
            grad_cov, g_inv_grad, mid_factor, node_factor = metric.evaluate_curve_metric_and_grad(
                full, x0_a, q_a, x1_a, scale_64, coupled=coupled, segments=segments,
            )
            j_eff, q_d = (assemble_block_jacobian(j_a) if coupled else j_a), q_a.reshape(na, interior_k, d_dim)
            g_tan = -self._project_tangent_cone(q_a, (-g_inv_grad).view_as(q_a), scale_64).reshape(na, interior_k, d_dim)
            chord = torch.linalg.norm((x1_a - x0_a).reshape(na, -1), dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
            converged = (g_tan / float(segments)).abs().amax(dim=(1, 2)) < (GEODESIC_TOL * chord / scale_rms)
            if bool(converged.any()):
                alive[idx[converged]] = False
                keep = ~converged
                if not bool(keep.any()):
                    break
                idx, x0_a, x1_a, q_a, q_d = idx[keep], x0_a[keep], x1_a[keep], q_a[keep], q_d[keep]
                na, grad_cov, g_tan, j_a, j_eff = len(idx), grad_cov[keep], g_tan[keep], j_a[keep], j_eff[keep]
                mid_factor, node_factor = mid_factor.select(keep), node_factor.select(keep)

            on_bound = (q_d <= lo_d + PROJECTION_BOUND_EPS) | (q_d >= hi_d - PROJECTION_BOUND_EPS)
            held_box = on_bound & (g_tan.abs() <= PROJECTION_BOUND_EPS)
            g_clr_raw, a_clr_raw = self.clearance_model.compute_clearance_and_jacobian(
                (q_a.numpy() * scale_np).reshape(-1, n), screen_margin=SCP_POLYTOPE_MARGIN
            )
            g_clr_shape = (na, interior_k, horizon, p_clr) if coupled else (na, interior_k, p_clr)
            g_clr, a_clr = g_clr_raw.reshape(g_clr_shape), a_clr_raw.reshape(*g_clr_shape, n)
            g_tan_arr = (-g_tan).numpy().reshape(na, interior_k, horizon, n) if coupled else (-g_tan).numpy()
            obs_active = (g_clr <= OBSTACLE_ACTIVE_EPS) & (self._clearance_slope(a_clr, g_tan_arr * scale_np, coupled) <= PROJECTION_BOUND_EPS)
            face_sig = torch.cat([held_box, torch.from_numpy(obs_active.reshape(na, interior_k, -1))], dim=-1)

            def proj_tan(vec_d: torch.Tensor, subset: torch.Tensor | None = None) -> torch.Tensor:
                kp = None if subset is None else subset.numpy()
                return self._project_on_binding_face(
                    vec_d, j_eff if subset is None else j_eff[subset],
                    held_box if subset is None else held_box[subset],
                    obs_active if kp is None else obs_active[kp], a_clr if kp is None else a_clr[kp],
                    node_factor if subset is None else node_factor.select(subset),
                    eye_m, scale_np, coupled, horizon,
                )

            step_dir = GeodesicLbfgsDirection.update_and_step(
                lbfgs_buf, idx, q_d, g_tan, grad_cov, face_sig, proj_tan, node_factor, mid_factor,
                segments=segments, out_shape=q_a.shape,
            )
            step_phys = step_dir.numpy() * scale_np
            step_norms = np.linalg.norm(step_phys, axis=-1, keepdims=True)
            step_dir = torch.from_numpy(step_dir.numpy() * np.minimum(1.0, SCP_TRUST_REGION_RAD / np.maximum(step_norms, 1e-12)))
            pend_idx, pend_x0, pend_x1, pend_q, pend_grad = idx, x0_a, x1_a, q_a, grad_cov.view_as(q_a)
            pend_step, pend_anc, pend_g_clr, pend_a_clr, pend_obs_active = step_dir, q_a.numpy(), g_clr, a_clr, obs_active
            pend_node_factor, alpha_p = node_factor, torch.ones(na, dtype=torch.float64)

            def restore_surface(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return self.base_manifold.closest_point_projector.restore(*args, tol=PATH_PROJECTION_TOL, **kwargs)

            for _ in range(GEODESIC_LINE_SEARCH_HALVINGS):
                npend = len(pend_idx)
                alpha_k, hit_bound = compute_box_step_limit(
                    pend_q, pend_step, lo, hi, max_alpha=alpha_p.view(-1, *([1] * (pend_q.ndim - 1)))
                )
                dir_clr = self._clearance_slope(pend_a_clr, pend_step.numpy() * scale_np, coupled)
                block_mask = (~pend_obs_active) & (pend_g_clr > OBSTACLE_ACTIVE_EPS) & (dir_clr < -OBSTACLE_SLOPE_TOL)
                if bool(block_mask.any()):
                    ratios = np.where(
                        block_mask,
                        np.maximum(pend_g_clr - OBSTACLE_BLOCK_MARGIN, 0.0) / np.where(block_mask, -dir_clr, 1.0),
                        np.inf,
                    )
                    alpha_k = torch.minimum(
                        alpha_k, torch.from_numpy(ratios.min(axis=(-2, -1) if coupled else -1)).view(npend, interior_k, *([1] * len(tail_shape)))
                    )
                q_trial = torch.clamp(pend_q + alpha_k * pend_step, lo, hi)
                q_cand_r, h_cand_r, j_cand_r = self.sqp_projector.project_local_polytope(
                    q_trial, hit_bound, pend_node_factor, pend_anc, pend_g_clr, pend_a_clr, scale_64, lo, hi,
                    coupled=coupled, horizon=horizon, d_dim=d_dim, m_eff=m_eff, margin=SCP_POLYTOPE_MARGIN, restore_fn=restore_surface,
                )
                g_cand_np = self.clearance_model.compute_clearances(
                    (q_cand_r.numpy() * scale_np).reshape(-1, n), screen_margin=CLEARANCE_SCREEN_MARGIN
                )
                q_cand = q_cand_r.view(npend, interior_k, *tail_shape)
                h_cand = h_cand_r.view(npend, interior_k, *tail_shape[:-1], h_cand_r.shape[-1])
                j_cand = j_cand_r.view(npend, interior_k, *tail_shape[:-1], j_cand_r.shape[-2], n)
                e_cand = metric.compute_curve_energy(torch.cat([pend_x0.unsqueeze(1), q_cand, pend_x1.unsqueeze(1)], dim=1), scale_64)
                eq_ok = h_cand.abs().amax(dim=tuple(range(1, h_cand.ndim))) < (PATH_PROJECTION_TOL * GEODESIC_FEASIBILITY_FACTOR)
                clr_ok = torch.from_numpy(g_cand_np.reshape(npend, -1).min(axis=1) >= -OBSTACLE_CLEARANCE_TOL)
                lin_dec = (-pend_grad * (q_cand - pend_q)).sum(dim=tuple(range(1, pend_q.ndim))).clamp(min=0.0)
                accept = eq_ok & clr_ok & (e_cand <= e_cur[pend_idx] - GEODESIC_ARMIJO * lin_dec + GEODESIC_ENERGY_EPS)
                if bool(accept.any()):
                    acc_idx = pend_idx[accept]
                    q_int[acc_idx], j_int[acc_idx], e_cur[acc_idx] = q_cand[accept], j_cand[accept], e_cand[accept]
                keep_p = ~accept
                if not bool(keep_p.any()):
                    pend_idx = pend_idx[keep_p]
                    break
                pend_idx = pend_idx[keep_p]
                pend_x0, pend_x1, pend_q, pend_grad, pend_step = pend_x0[keep_p], pend_x1[keep_p], pend_q[keep_p], pend_grad[keep_p], pend_step[keep_p]
                kp_np = keep_p.numpy()
                pend_anc, pend_g_clr, pend_a_clr, pend_obs_active = pend_anc[kp_np], pend_g_clr[kp_np], pend_a_clr[kp_np], pend_obs_active[kp_np]
                pend_node_factor = pend_node_factor.select(keep_p)
                alpha_p = 0.5 * alpha_p[keep_p]
            if len(pend_idx) > 0:
                alive[pend_idx] = False

        sub[:, 1:segments] = q_int
        knots_64[viol_idx] = sub
        knots_out = knots_64.movedim(1, -2) if coupled else knots_64
        return knots_out.reshape(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

    def _slope_projector(
        self, scale_w: torch.Tensor, lo_w: torch.Tensor, hi_w: torch.Tensor
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        base_solver = self.base_manifold.geodesic_solver

        def project_slopes(q_pts: torch.Tensor, v_pts: torch.Tensor) -> torch.Tensor:
            if self._refine_obstacle_cone is None:
                return self._project_tangent_cone(q_pts, v_pts, scale_w)
            v_b, _, metric_factor = base_solver.project_cone_with_factors(q_pts, v_pts, scale_w, lo_w, hi_w)
            return self._refine_obstacle_cone(q_pts, v_b, v_pts, scale_w, metric_factor=metric_factor)

        return project_slopes

    def precompute_geodesic_slopes(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor | None:
        """Precompute ``knots.shape`` tangent-cone slopes on ``M_obs`` in bounded chunks (``None`` if unused)."""
        with torch.no_grad():
            work_device = torch.device("cpu") if knots.device.type == "mps" else knots.device
            scale_w = position_scale.to(device=work_device, dtype=knots.dtype)
            lo_phys, hi_phys = self.base_manifold.bounds_tensors(knots.dtype, work_device)
            proj_slopes = self._slope_projector(scale_w, lo_phys / scale_w, hi_phys / scale_w)
            return precompute_chunked_slopes(knots, self.interpolator, proj_slopes, work_device)

    def evaluate_geodesic_target(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor, *, knot_slopes: torch.Tensor | None = None
    ) -> GeodesicTargetBatch:
        """Pure-tensor evaluation of ``knots (B, K+1, ...)`` on ``M_obs`` at ``t (B,)`` (picklable for workers)."""
        out_device = t.device
        work_device = torch.device("cpu") if out_device.type == "mps" else out_device
        t_w = t.to(device=work_device, dtype=knots.dtype)
        knots_w = knots.to(device=work_device) if knots.device != work_device else knots
        slopes_w = None if knot_slopes is None else (knot_slopes.to(device=work_device) if knot_slopes.device != work_device else knot_slopes)
        scale_w = position_scale.to(device=work_device, dtype=knots.dtype)
        lo_phys, hi_phys = self.base_manifold.bounds_tensors(knots.dtype, work_device)
        lo_w, hi_w = lo_phys / scale_w, hi_phys / scale_w
        base_solver = self.base_manifold.geodesic_solver

        x_interp, v_raw = self.interpolator.interpolate(
            knots_w, t_w, project_slopes=self._slope_projector(scale_w, lo_w, hi_w), precomputed_slopes=slopes_w
        )
        tol_base = PATH_PROJECTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
        x_t, _, j_tilde = self.base_manifold.closest_point_projector.restore(
            torch.clamp(x_interp, lo_w, hi_w), scale_w, lo_w, hi_w, tol=tol_base, max_iters=EVAL_RESTORE_ITERS
        )
        scale_64 = to_cpu_float64(position_scale)
        scale_np, n = scale_64.numpy(), x_t.shape[-1]
        x_t_64_2d = to_cpu_float64(x_t).reshape(-1, n)
        g_screen = self.clearance_model.compute_clearances(
            x_t_64_2d.numpy() * scale_np, screen_margin=CLEARANCE_SCREEN_MARGIN
        )
        if g_screen.shape[1] > 0:
            viol_cfgs = np.flatnonzero(g_screen.min(axis=1) < -OBSTACLE_CLEARANCE_TOL)
            if len(viol_cfgs) > 0:
                sqp_tol = RETRACTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
                sqp_iters = OBSTACLE_RESTORE_ITERS if knots.dtype == torch.float64 else OBSTACLE_EVAL_RESTORE_ITERS
                y_sqp = self.sqp_projector.solve_over_items(
                    to_cpu_float64(x_interp).reshape(-1, n)[viol_cfgs], scale_64,
                    x_t_64_2d[viol_cfgs], with_target=False, tol=sqp_tol, max_iters=sqp_iters,
                )
                x_t, j_tilde = x_t.clone(), j_tilde.clone()
                x_t.reshape(-1, n)[viol_cfgs] = y_sqp.to(dtype=x_t.dtype, device=x_t.device)
                _, j_v = self.base_manifold.compute_constraint_and_jacobian(y_sqp * scale_64)
                j_tilde.reshape(-1, j_tilde.shape[-2], n)[viol_cfgs] = (j_v * scale_64).to(dtype=j_tilde.dtype, device=j_tilde.device)
                g_screen = g_screen.copy()
                g_screen[viol_cfgs] = self.clearance_model.compute_clearances(y_sqp.numpy() * scale_np, screen_margin=CLEARANCE_SCREEN_MARGIN)

        v_base, left_op, metric_factor = base_solver.project_cone_with_factors(x_t, v_raw, scale_w, lo_w, hi_w, j_tilde=j_tilde)
        u_t = (
            self._project_tangent_cone(x_t, v_raw, scale_w)
            if self._refine_obstacle_cone is None
            else self._refine_obstacle_cone(
                x_t, v_base, v_raw, scale_w, g_screen=g_screen, j_tilde=j_tilde, metric_factor=metric_factor
            )
        )
        return pack_geodesic_target(x_t, u_t, j_tilde, left_op, metric_factor, self.base_manifold.metric, out_device)
