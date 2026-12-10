"""Obstacle- and arm-body-constrained surface manifold for hard-aligned Riemannian flow matching (Extreme B)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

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
from learning.manifolds.obstacle_clearance_model import ObstacleClearanceModel
from learning.manifolds.obstacle_geodesic_solver import ObstacleGeodesicSolver
from learning.manifolds.obstacle_sqp_projector import (
    OBSTACLE_PROJECTION_ITERS,
    OBSTACLE_RESTORE_ITERS,
    ObstacleSqpProjector,
)
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

TANGENT_CLEARANCE_EPS_F64 = 1e-4  # [m] clearance threshold activating obstacle tangent-cone rows in float64
TANGENT_CLEARANCE_EPS_F32 = 1e-3  # [m] clearance threshold activating obstacle tangent-cone rows in float32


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

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            q_64 = to_cpu_float64(q_norm)
            v_64 = to_cpu_float64(v_norm)
            scale_64 = to_cpu_float64(position_scale)
            scale_np = scale_64.numpy()
            eps_clear = TANGENT_CLEARANCE_EPS_F64 if q_norm.dtype == torch.float64 else TANGENT_CLEARANCE_EPS_F32

            q_phys_2d = (q_64.numpy() * scale_np).reshape(-1, q_64.shape[-1])
            g_screen = self.clearance_model.compute_clearances(q_phys_2d)
            if g_screen.shape[1] == 0 or float(g_screen.min()) > eps_clear:
                return self.base_manifold.project_tangent_cone(q_norm, v_norm, position_scale)

            coupled = self.sqp_projector.uses_coupled_items(q_64, min_ndim=2)
            n = q_64.shape[-1]
            horizon = q_64.shape[-2] if coupled else 1
            item_shape = (horizon, n) if coupled else (n,)
            q_items = q_64.reshape(-1, *item_shape)
            v_items = v_64.reshape(-1, *item_shape)

            g_item_view = g_screen.reshape(len(q_items), horizon, -1) if coupled else g_screen
            active_mask = g_item_view.min(axis=tuple(range(1, g_item_view.ndim))) <= eps_clear
            out_items = self.base_manifold.project_tangent_cone(q_items, v_items, scale_64).clone()

            active_idx = np.flatnonzero(active_mask)
            if len(active_idx) == 0:
                return out_items.view(v_norm.shape).to(dtype=v_norm.dtype, device=v_norm.device)

            q_act = q_items[active_idx]
            v_act = v_items[active_idx]
            q_act_phys = q_act * scale_64
            _, j_act_phys = self.compute_constraint_and_jacobian(q_act_phys)
            j_act_tilde = j_act_phys * scale_64
            j_act_eff = assemble_block_jacobian(j_act_tilde) if coupled else j_act_tilde
            g_clr_act, a_clr_act = self.compute_clearance_and_jacobian(q_act_phys.numpy())
            metrics = self.sqp_projector.compute_item_metrics(q_act, scale_64, coupled)

            lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
            lo_np = (lo_phys / scale_64).numpy()
            hi_np = (hi_phys / scale_64).numpy()
            bound_eps = (PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS) * np.ones(n)

            q_act_np = q_act.numpy()
            v_act_np = v_act.numpy()
            j_act_np = j_act_eff.numpy()
            d_dim = horizon * n if coupled else n
            zero_h = np.zeros(j_act_np.shape[-2], dtype=np.float64)

            solved = np.empty((len(active_idx), d_dim), dtype=np.float64)
            for row_i in range(len(active_idx)):
                c_ineq, b_ineq, penalties, _ = self.clearance_model.build_item_inequalities(
                    q_act_np[row_i],
                    g_clr_act[row_i],
                    a_clr_act[row_i],
                    scale_np,
                    lo_np,
                    hi_np,
                    box_margin_norm=bound_eps,
                    clearance_margin=eps_clear,
                    rhs_mode="cone",
                )
                solved[row_i] = solve_metric_equality_inequality_qp(
                    metrics[row_i],
                    j_act_np[row_i],
                    zero_h,
                    v_act_np[row_i].reshape(-1),
                    c_ineq,
                    b_ineq,
                    penalties,
                )
            out_items[active_idx] = torch.from_numpy(solved.reshape(-1, *item_shape))
            return out_items.view(v_norm.shape).to(dtype=v_norm.dtype, device=v_norm.device)

    def are_clearances_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """True per leading batch item where finite and obstacle/arm-body clearances satisfy ``g >= -MANIFOLD_CLEARANCE_TOL``."""
        batch_sz = q_norm.shape[0]
        if batch_sz == 0:
            return torch.empty(0, dtype=torch.bool, device=q_norm.device)
        with torch.no_grad():
            q_64, scale_64 = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            finite = torch.isfinite(q_64).reshape(batch_sz, -1).all(dim=1).numpy()
            q_phys = np.nan_to_num(q_64.numpy() * scale_64.numpy()).reshape(-1, q_64.shape[-1])
            g_flat = self.clearance_model.compute_clearances(q_phys)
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

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        with torch.no_grad():
            return self.geodesic_solver.evaluate_geodesic(knots, t, position_scale)
