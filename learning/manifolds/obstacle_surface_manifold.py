"""Obstacle- and arm-body-constrained surface manifold for hard-aligned Riemannian flow matching (Extreme B)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.embedded_manifold import (
    MANIFOLD_CLEARANCE_TOL,
    RETRACTION_TOL,
    RFM_BASE_NOISE_STD,
    EmbeddedManifold,
)
from learning.manifolds.manifold_restorer import PROJECTION_TOL
from learning.manifolds.manifold_tangent_projector import (
    FLOAT32_BOUND_EPS,
    PROJECTION_BOUND_EPS,
    assemble_block_jacobian,
    to_cpu_float64,
)
from learning.manifolds.metric_qp_solver import solve_metric_equality_inequality_qp
from learning.manifolds.obstacle_clearance_model import CLEARANCE_SCREEN_MARGIN, ObstacleClearanceModel
from learning.manifolds.obstacle_geodesic_solver import ObstacleGeodesicSolver
from learning.manifolds.obstacle_sqp_projector import (
    OBSTACLE_PROJECTION_ITERS,
    OBSTACLE_RESTORE_ITERS,
    ObstacleSqpProjector,
)
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.manifolds.trajectory_metric import factorize_spd_cholesky
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

TANGENT_CLEARANCE_EPS_F64 = 1e-4  # [m] clearance threshold activating obstacle tangent-cone rows in float64
TANGENT_CLEARANCE_EPS_F32 = 1e-3  # [m] clearance threshold activating obstacle tangent-cone rows in float32
OBSTACLE_VEL_VIOL_TOL = 1e-9  # [m/s] inward slope threshold skipping KKT QP when base cone velocity already clears walls


class ObstacleSurfaceManifold(EmbeddedManifold):
    """Hard-aligned obstacle-, arm-body-, box-, and surface-constrained joint manifold ``M_obs`` (Extreme B).

    Definition:
        M_obs = { q in R^n : h(q) = 0,  lower <= q <= upper,
                  ||c_s(q) - p_o|| - (r_s + R_o + buffer) >= 0,
                  d_body(c_s(q)) - (r_s + margin_body) >= 0 },

    sharing ``base_manifold``'s Riemannian metric ``G`` and surface constraints ``h(q) = 0`` while embedding static
    obstacle and arm-body clearances directly into ``project``, ``retract``, ``project_tangent_cone``,
    ``sample_base``, and discrete geodesics (own derivation extending ``SurfaceConstraintManifold``).
    """

    def __init__(
        self,
        base_manifold: SurfaceConstraintManifold,
        simulator: TripleIntegratorBase,
        clearance_buffer: float = COLLISION_BUFFER,
        clearance_model: ObstacleClearanceModel | None = None,
        sqp_projector: ObstacleSqpProjector | None = None,
        geodesic_solver: ObstacleGeodesicSolver | None = None,
    ) -> None:
        self.base_manifold = base_manifold
        self.sim = simulator
        self.clearance_model = (
            clearance_model
            if clearance_model is not None
            else ObstacleClearanceModel(simulator, clearance_buffer=clearance_buffer)
        )
        self.sqp_projector = (
            sqp_projector
            if sqp_projector is not None
            else ObstacleSqpProjector(
                self.compute_constraint_and_jacobian,
                self.clearance_model,
                self.bounds_tensors,
                self.base_manifold.metric,
            )
        )
        self.geodesic_solver = (
            geodesic_solver
            if geodesic_solver is not None
            else ObstacleGeodesicSolver(
                self.base_manifold,
                self.clearance_model,
                self.sqp_projector,
                self.project_tangent_cone,
                self.build_tangent_projector,
                refine_obstacle_cone_fn=self.refine_obstacle_tangent_cone,
            )
        )

    @property
    def simulation_free(self) -> bool:
        return False

    @property
    def includes_obstacles(self) -> bool:
        return True

    def bounds_tensors(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward normalized joint position bounds ``(lower, upper)`` in physical radians."""
        return self.base_manifold.bounds_tensors(dtype, device)

    def compute_constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward TCP surface equality residuals ``h`` and Jacobians ``J_h``."""
        return self.base_manifold.compute_constraint_and_jacobian(q_phys)

    def compute_clearance_and_jacobian(self, q_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute signed clearances ``g (..., P)`` [m] and physical Jacobians ``A (..., P, n)``."""
        return self.clearance_model.compute_clearance_and_jacobian(q_phys)

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self.base_manifold.cache_metadata(),
            **self.geodesic_solver.cache_metadata(),
            "obstacle_constrained_manifold": True,
            "clearance_buffer": self.clearance_model.clearance_buffer,
        }

    def metric_config(self) -> dict[str, Any]:
        return self.base_manifold.metric_config()

    def compute_velocity_loss(
        self,
        x_t: torch.Tensor,
        pred_velocity: torch.Tensor,
        target_velocity: torch.Tensor,
        position_scale: torch.Tensor,
    ) -> torch.Tensor:
        return self.base_manifold.compute_velocity_loss(x_t, pred_velocity, target_velocity, position_scale)

    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        return self.base_manifold.build_tangent_projector(q_norm, position_scale)

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.base_manifold.project_tangent(q_norm, v_norm, position_scale)

    def refine_obstacle_tangent_cone(
        self,
        q_norm: torch.Tensor,
        v_base: torch.Tensor,
        v_raw: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        g_screen: np.ndarray | None = None,
        j_tilde: torch.Tensor | None = None,
        g_mat: torch.Tensor | None = None,
        g_chol: torch.Tensor | None = None,
        tol_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Enforce active obstacle/arm-body tangent-cone rows onto ``v_base`` only where inward slopes violate."""
        with torch.no_grad():
            q_64 = to_cpu_float64(q_norm)
            scale_64 = to_cpu_float64(position_scale)
            scale_np = scale_64.numpy()
            eff_dtype = q_norm.dtype if tol_dtype is None else tol_dtype
            eps_clear = TANGENT_CLEARANCE_EPS_F64 if eff_dtype == torch.float64 else TANGENT_CLEARANCE_EPS_F32

            coupled = self.sqp_projector.uses_coupled_items(q_64, min_ndim=2)
            n = q_64.shape[-1]
            horizon = q_64.shape[-2] if coupled else 1
            item_shape = (horizon, n) if coupled else (n,)
            q_items = q_64.reshape(-1, *item_shape)

            g_arr = (
                self.clearance_model.compute_clearances(
                    (q_items.numpy() * scale_np).reshape(-1, n), screen_margin=CLEARANCE_SCREEN_MARGIN
                )
                if g_screen is None
                else g_screen
            )
            if g_arr.shape[1] == 0:
                return v_base
            g_item_view = g_arr.reshape(len(q_items), horizon, -1) if coupled else g_arr.reshape(len(q_items), -1)
            active_idx = np.flatnonzero(g_item_view.min(axis=tuple(range(1, g_item_view.ndim))) <= eps_clear)
            if len(active_idx) == 0:
                return v_base

            q_act = q_items[active_idx]
            q_act_phys = q_act * scale_64
            g_clr_act, a_clr_act = self.clearance_model.compute_clearance_and_jacobian(
                q_act_phys.numpy(), screen_margin=CLEARANCE_SCREEN_MARGIN
            )
            v_base_act = to_cpu_float64(v_base).reshape(-1, *item_shape)[active_idx].numpy()
            slopes = np.einsum("bhpn,bhn->bhp" if coupled else "bpn,bn->bp", a_clr_act, v_base_act * scale_np)
            viol_mask = ((g_clr_act <= eps_clear) & (slopes < -OBSTACLE_VEL_VIOL_TOL)).any(
                axis=(-2, -1) if coupled else -1
            )
            viol_local = np.flatnonzero(viol_mask)
            if len(viol_local) == 0:
                return v_base

            viol_global = active_idx[viol_local]
            q_viol = q_items[viol_global]
            v_viol_np = to_cpu_float64(v_raw).reshape(-1, *item_shape)[viol_global].numpy()
            if j_tilde is not None:
                j_item_shape = (horizon, *j_tilde.shape[-2:]) if coupled else j_tilde.shape[-2:]
                j_v_tilde = to_cpu_float64(j_tilde).reshape(len(q_items), *j_item_shape)[viol_global]
            else:
                _, j_v_phys = self.compute_constraint_and_jacobian(q_viol * scale_64)
                j_v_tilde = j_v_phys * scale_64
            j_v_eff = assemble_block_jacobian(j_v_tilde) if coupled else j_v_tilde

            if g_mat is not None and not self.base_manifold.metric.is_euclidean:
                g_v_mat = to_cpu_float64(g_mat).reshape(len(q_items), *g_mat.shape[-2:])[viol_global].numpy()
                metrics = [g_v_mat[row_i] for row_i in range(len(viol_global))]
                if g_chol is not None and g_chol.dtype == torch.float64:
                    g_v_chol = to_cpu_float64(g_chol).reshape(len(q_items), *g_chol.shape[-2:])[viol_global].numpy()
                    g_factors: list[tuple[np.ndarray, bool] | None] = [(g_v_chol[row_i], True) for row_i in range(len(viol_global))]
                else:
                    g_factors = [None] * len(viol_global)
            else:
                metrics = self.sqp_projector.compute_item_metrics(q_viol, scale_64, coupled)
                g_factors = [None] * len(viol_global)

            lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
            lo_np = (lo_phys / scale_64).numpy()
            hi_np = (hi_phys / scale_64).numpy()
            bound_eps = (PROJECTION_BOUND_EPS if eff_dtype == torch.float64 else FLOAT32_BOUND_EPS) * np.ones(n)

            q_viol_np = q_viol.numpy()
            g_viol_clr = g_clr_act[viol_local]
            a_viol_clr = a_clr_act[viol_local]
            j_viol_np = j_v_eff.numpy()
            d_dim = horizon * n if coupled else n
            zero_h = np.zeros(j_viol_np.shape[-2], dtype=np.float64)

            solved = np.empty((len(viol_global), d_dim), dtype=np.float64)
            for row_i in range(len(viol_global)):
                c_ineq, b_ineq, penalties, _ = self.clearance_model.build_item_inequalities(
                    q_viol_np[row_i],
                    g_viol_clr[row_i],
                    a_viol_clr[row_i],
                    scale_np,
                    lo_np,
                    hi_np,
                    box_margin_norm=bound_eps,
                    clearance_margin=eps_clear,
                    rhs_mode="cone",
                )
                solved[row_i] = solve_metric_equality_inequality_qp(
                    metrics[row_i],
                    j_viol_np[row_i],
                    zero_h,
                    v_viol_np[row_i].reshape(-1),
                    c_ineq,
                    b_ineq,
                    penalties,
                    g_factor=g_factors[row_i],
                )
            out_items = v_base.clone().reshape(-1, *item_shape)
            out_items[viol_global] = torch.from_numpy(solved.reshape(-1, *item_shape)).to(
                dtype=v_base.dtype, device=v_base.device
            )
            return out_items.view(v_base.shape)

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            v_base = self.base_manifold.project_tangent_cone(q_norm, v_norm, position_scale)
            return self.refine_obstacle_tangent_cone(q_norm, v_base, v_norm, position_scale)

    def are_clearances_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """True per leading batch item where finite and obstacle/arm-body clearances satisfy ``g >= -MANIFOLD_CLEARANCE_TOL``."""
        batch_sz = q_norm.shape[0]
        if batch_sz == 0:
            return torch.empty(0, dtype=torch.bool, device=q_norm.device)
        with torch.no_grad():
            q_64, scale_64 = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            finite = torch.isfinite(q_64).reshape(batch_sz, -1).all(dim=1).numpy()
            q_phys = np.nan_to_num(q_64.numpy() * scale_64.numpy()).reshape(-1, q_64.shape[-1])
            g_flat = self.clearance_model.compute_clearances(q_phys, screen_margin=CLEARANCE_SCREEN_MARGIN)
            if g_flat.shape[1] == 0:
                return torch.from_numpy(finite).to(device=q_norm.device, dtype=torch.bool)
            g_view = g_flat.reshape(batch_sz, -1)
            ok = finite & np.isfinite(g_view).all(axis=1) & (g_view.min(axis=1) >= -MANIFOLD_CLEARANCE_TOL)
            return torch.from_numpy(ok).to(device=q_norm.device, dtype=torch.bool)

    def is_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """True per leading batch item satisfying surface equalities, box bounds, and obstacle/arm-body clearances."""
        return self.base_manifold.is_feasible(q_norm, position_scale) & self.are_clearances_feasible(q_norm, position_scale)

    def retract(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Retract ``q_norm`` onto ``M_obs`` (surface equality, box bounds, and obstacle/body clearances)."""
        with torch.no_grad():
            y_base = self.base_manifold.retract(q_norm, position_scale)
            return self.sqp_projector.solve_over_items(
                q_norm,
                position_scale,
                y_base,
                with_target=False,
                tol=RETRACTION_TOL,
                max_iters=OBSTACLE_RESTORE_ITERS,
            )

    def project(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> torch.Tensor:
        """Closest-point projection ``pi(x) = argmin_{y in M_obs} ||y - x||_{G(x)}^2`` onto ``M_obs``."""
        with torch.no_grad():
            y_base = self.base_manifold.project(q_norm, position_scale, tol=tol)
            eff_tol = PROJECTION_TOL if tol is None else float(tol)
            return self.sqp_projector.solve_over_items(
                q_norm,
                position_scale,
                y_base,
                with_target=True,
                tol=eff_tol,
                max_iters=OBSTACLE_PROJECTION_ITERS,
            )

    def project_for_step(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Project onto ``M_obs`` and return ``(x_on, project_cone)`` reusing surface Jacobian, metric, and clearances."""
        with torch.no_grad():
            y_base_64, j_base_64 = self.base_manifold.project_with_jacobian(q_norm, position_scale, tol=tol)
            eff_tol = PROJECTION_TOL if tol is None else float(tol)
            y_64, g_screen, sqp_modified = self.sqp_projector.solve_over_items_with_screen(
                q_norm, position_scale, y_base_64, with_target=True, tol=eff_tol, max_iters=OBSTACLE_PROJECTION_ITERS
            )
            x_on = y_64.to(dtype=q_norm.dtype, device=q_norm.device)
            scale_64 = to_cpu_float64(position_scale)

            def project_cone(v_norm: torch.Tensor) -> torch.Tensor:
                v_64 = to_cpu_float64(v_norm)
                if sqp_modified:
                    _, j_h = self.compute_constraint_and_jacobian(y_64 * scale_64)
                    j_tilde_64 = j_h * scale_64
                    g_clr_cached = None
                else:
                    j_tilde_64 = j_base_64
                    g_clr_cached = g_screen

                metric = self.base_manifold.metric
                if metric.is_euclidean:
                    j_eff, g_mat, g_chol = j_tilde_64, None, None
                else:
                    coupled = metric.is_temporally_coupled and y_64.ndim >= 2 and y_64.shape[-2] > 1
                    j_eff = assemble_block_jacobian(j_tilde_64) if coupled else j_tilde_64
                    metric_in = y_64.unsqueeze(-2) if (not coupled and metric.is_temporally_coupled) else y_64
                    g_mat = metric.compute_metric_matrix(metric_in, scale_64)
                    g_chol = factorize_spd_cholesky(g_mat)

                lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
                v_base_64 = self.base_manifold.tangent_projector.project_tangent_cone(
                    y_64, j_eff, v_64, lo_phys / scale_64, hi_phys / scale_64, g_mat=g_mat, g_chol=g_chol
                )
                v_out_64 = self.refine_obstacle_tangent_cone(
                    y_64,
                    v_base_64,
                    v_64,
                    scale_64,
                    g_screen=g_clr_cached,
                    j_tilde=j_tilde_64,
                    g_mat=g_mat,
                    g_chol=g_chol,
                    tol_dtype=q_norm.dtype,
                )
                return v_out_64.to(dtype=v_norm.dtype, device=v_norm.device)

            return x_on, project_cone

    def sample_base(
        self, anchor_norm: torch.Tensor, position_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Wrapped local tangent Gaussian on ``M_obs`` around ``anchor_norm``."""
        with torch.no_grad():
            if anchor_norm.ndim == 3 and anchor_norm.shape[1] > 1:
                anchor_head = anchor_norm[:, :1, :]
                if torch.allclose(anchor_norm, anchor_head.expand_as(anchor_norm)):
                    on_manifold = self.project(anchor_head, position_scale)
                    eps = torch.randn_like(anchor_norm) * noise_std
                    tangent = self.project_tangent(on_manifold.expand_as(anchor_norm), eps, position_scale)
                    return self.project(on_manifold + tangent, position_scale)
            on_manifold = self.project(anchor_norm, position_scale)
            eps = torch.randn_like(on_manifold) * noise_std
            return self.project(on_manifold + self.project_tangent(on_manifold, eps, position_scale), position_scale)

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.geodesic_solver.solve_geodesic(x_0, x_1, position_scale, GEODESIC_SEGMENTS).movedim(-2, 1)

    def precompute_geodesic_slopes(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor | None:
        return self.geodesic_solver.precompute_geodesic_slopes(knots, position_scale)

    def evaluate_geodesic(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        with torch.no_grad():
            return self.geodesic_solver.evaluate_geodesic(knots, t, position_scale, knot_slopes=knot_slopes)

    def evaluate_geodesic_and_loss_fn(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        with torch.no_grad():
            x_t, target_velocity, projector, g_mat = self.geodesic_solver.evaluate_geodesic_with_metric(
                knots, t, position_scale, knot_slopes=knot_slopes
            )
        metric = self.base_manifold.metric
        if metric.is_euclidean or g_mat is None:
            return x_t, target_velocity, projector, F.mse_loss
        if metric.is_constant:
            def constant_loss_fn(pred_velocity: torch.Tensor, tgt_velocity: torch.Tensor) -> torch.Tensor:
                per_elem_dim = float(pred_velocity[0].numel())
                return metric.compute_squared_norm(x_t, pred_velocity - tgt_velocity, position_scale).mean() / per_elem_dim
            return x_t, target_velocity, projector, constant_loss_fn
        def cached_loss_fn(pred_velocity: torch.Tensor, tgt_velocity: torch.Tensor) -> torch.Tensor:
            per_elem_dim = float(pred_velocity[0].numel())
            return metric.compute_squared_norm_with_matrix(g_mat, pred_velocity - tgt_velocity).mean() / per_elem_dim
        return x_t, target_velocity, projector, cached_loss_fn
