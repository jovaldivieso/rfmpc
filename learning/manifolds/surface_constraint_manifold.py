"""Embedded joint-space surface constraint manifold for Riemannian Flow Matching."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from learning.manifolds.closest_point_projector import ClosestPointProjector
from learning.manifolds.discrete_geodesic_solver import DiscreteGeodesicSolver
from learning.manifolds.embedded_manifold import (
    MANIFOLD_FEASIBILITY_TOL,
    RETRACTION_TOL,
    RFM_BASE_NOISE_STD,
    EmbeddedManifold,
)
from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.geodesic_interpolator import (
    DEFAULT_GEODESIC_INTERPOLATION,
    GeodesicInterpolator,
    create_geodesic_interpolator,
)
from learning.manifolds.manifold_restorer import PROJECTION_TOL
from learning.manifolds.manifold_tangent_projector import (
    ManifoldTangentProjector,
    assemble_block_jacobian,
    to_cpu_float64,
)
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from learning.manifolds.trajectory_metric import TrajectoryMetric
from systems.manifolds.task_constraint import TaskConstraint

NUMPY_SURFACE_EVAL_MAX_POINTS = 64  # small no-grad CPU batches run faster in NumPy with zero numeric difference
COUPLED_TANGENT_BATCH = 16  # micro-batch size for coupled metric tangent projections in sample_base


class SurfaceConstraintManifold(EmbeddedManifold):
    """Embedded joint-space surface manifold ``{q : h(q) = 0, lower <= q <= upper}`` under metric ``G``."""

    def __init__(
        self,
        kinematics: TorchSerialChainKinematics,
        surface: TaskConstraint,
        lower: np.ndarray,
        upper: np.ndarray,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector | None = None,
        geodesic_solver: DiscreteGeodesicSolver | None = None,
        metric: TrajectoryMetric | None = None,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
        interpolator: GeodesicInterpolator | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.surface = surface
        self._lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        self._upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        self._bounds_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.tangent_projector = tangent_projector
        self.metric: TrajectoryMetric = EuclideanMetric() if metric is None else metric
        resolved_interpolator = (
            interpolator if interpolator is not None else create_geodesic_interpolator(geodesic_interpolation)
        )
        self.closest_point_projector = (
            closest_point_projector
            if closest_point_projector is not None
            else ClosestPointProjector(
                self.compute_constraint_and_jacobian,
                self.tangent_projector,
                self.bounds_tensors,
                self.constraint_dim,
                metric=self.metric,
            )
        )
        self.geodesic_solver = (
            geodesic_solver
            if geodesic_solver is not None
            else DiscreteGeodesicSolver(
                self.compute_constraint_and_jacobian,
                self.tangent_projector,
                self.closest_point_projector,
                self.bounds_tensors,
                metric=self.metric,
                interpolator=resolved_interpolator,
            )
        )

    def bounds_tensors(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached joint position limits ``(lower, upper)`` on ``(device, dtype)`` in physical radians."""
        key = (dtype, device)
        cached = self._bounds_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            entry = (
                torch.as_tensor(self._lower_f64, dtype=dtype, device=device),
                torch.as_tensor(self._upper_f64, dtype=dtype, device=device),
            )
        self._bounds_cache[key] = entry
        return entry

    @property
    def simulation_free(self) -> bool:
        return False

    @property
    def constraint_dim(self) -> int:
        """Equality constraints per configuration delegated to ``self.surface``."""
        return self.surface.constraint_dim

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "rfm_base_noise_std": RFM_BASE_NOISE_STD,
            **self.closest_point_projector.cache_metadata(),
            **self.geodesic_solver.cache_metadata(),
        }

    def metric_config(self) -> dict[str, Any]:
        return {
            **self.metric.config_metadata(),
            "geodesic_interpolation": self.geodesic_solver.interpolator.name,
        }

    def compute_velocity_loss(
        self,
        x_t: torch.Tensor,
        pred_velocity: torch.Tensor,
        target_velocity: torch.Tensor,
        position_scale: torch.Tensor,
    ) -> torch.Tensor:
        if self.metric.is_euclidean:
            return F.mse_loss(pred_velocity, target_velocity)
        per_elem_dim = float(pred_velocity[0].numel())
        return self.metric.compute_squared_norm(x_t, pred_velocity - target_velocity, position_scale).mean() / per_elem_dim

    def compute_constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute surface constraint residual ``h (..., m)`` and physical joint Jacobian ``J_h (..., m, n)``."""
        positions, rotations, pos_jac, axis_jac = self.kinematics.tcp_kinematics(
            q_phys, axis_index=self.surface.tcp_axis_index
        )
        if (
            not torch.is_grad_enabled()
            and q_phys.device.type == "cpu"
            and (positions.shape[:-1].numel() <= NUMPY_SURFACE_EVAL_MAX_POINTS or self.surface.prefers_numpy_cpu)
        ):
            h_np, j_np = self.surface.compute_equality_constraint_and_jacobian(
                positions.numpy(), rotations.numpy(), pos_jac.numpy(), axis_jac.numpy(), xp=np
            )
            return torch.from_numpy(h_np).to(dtype=q_phys.dtype), torch.from_numpy(j_np).to(dtype=q_phys.dtype)
        return self.surface.compute_equality_constraint_and_jacobian(positions, rotations, pos_jac, axis_jac, xp=torch)

    def _tangent_jacobian_and_metric(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.compute_constraint_and_jacobian(q_norm * scale)
            j_tilde = j_h * scale
            if self.metric.is_euclidean:
                return j_tilde, None
            coupled = self.metric.is_temporally_coupled and q_norm.ndim >= 2 and q_norm.shape[-2] > 1
            j_eff = assemble_block_jacobian(j_tilde) if coupled else j_tilde
            metric_input = q_norm.unsqueeze(-2) if (not coupled and self.metric.is_temporally_coupled) else q_norm
            g_mat = self.metric.compute_metric_matrix(metric_input, scale)
            return j_eff, g_mat

    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        j_eff, g_mat = self._tangent_jacobian_and_metric(q_norm, position_scale)
        return self.tangent_projector.build_projector(j_eff, g_mat=g_mat)

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.build_tangent_projector(q_norm, position_scale)(v_norm)

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            j_eff, g_mat = self._tangent_jacobian_and_metric(q_norm, scale)
            lo, hi = self.bounds_tensors(q_norm.dtype, q_norm.device)
            return self.tangent_projector.project_tangent_cone(q_norm, j_eff, v_norm, lo / scale, hi / scale, g_mat=g_mat)

    def project_with_jacobian(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``q_norm`` onto ``M`` in CPU float64, returning ``(y_64, j_tilde_64)``."""
        with torch.no_grad():
            x, scale = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            eff_tol = PROJECTION_TOL if tol is None else float(tol)
            return self.closest_point_projector.project_closest_point(x, scale, tol=eff_tol)

    def project(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> torch.Tensor:
        with torch.no_grad():
            y, _ = self.project_with_jacobian(q_norm, position_scale, tol=tol)
            return y.to(q_norm.dtype).to(q_norm.device)

    def project_for_step(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        with torch.no_grad():
            y_64, j_tilde_64 = self.project_with_jacobian(q_norm, position_scale, tol=tol)
            x_on = y_64.to(q_norm.dtype).to(q_norm.device)
            scale_64 = to_cpu_float64(position_scale)

            def project_cone(v_norm: torch.Tensor) -> torch.Tensor:
                v_64 = to_cpu_float64(v_norm)
                if self.metric.is_euclidean:
                    j_eff, g_mat = j_tilde_64, None
                else:
                    coupled = self.metric.is_temporally_coupled and y_64.ndim >= 2 and y_64.shape[-2] > 1
                    j_eff = assemble_block_jacobian(j_tilde_64) if coupled else j_tilde_64
                    metric_in = y_64.unsqueeze(-2) if (not coupled and self.metric.is_temporally_coupled) else y_64
                    g_mat = self.metric.compute_metric_matrix(metric_in, scale_64)
                lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
                out_64 = self.tangent_projector.project_tangent_cone(
                    y_64, j_eff, v_64, lo_phys / scale_64, hi_phys / scale_64, g_mat=g_mat
                )
                return out_64.to(dtype=v_norm.dtype, device=v_norm.device)

            return x_on, project_cone

    def retract(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Metric-compatible Gauss-Newton retraction onto ``M`` stopping at ``RETRACTION_TOL``."""
        with torch.no_grad():
            x, scale = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale.device)
            lo, hi = lo_phys / scale, hi_phys / scale
            y, _, _ = self.closest_point_projector.restore(
                torch.clamp(x, lo, hi), scale, lo, hi, tol=RETRACTION_TOL
            )
            return y.to(q_norm.dtype).to(q_norm.device)

    def is_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """True per leading batch item where finite, within box limits, and ``max |h| <= MANIFOLD_FEASIBILITY_TOL``."""
        if q_norm.shape[0] == 0:
            return torch.empty(0, dtype=torch.bool, device=q_norm.device)
        with torch.no_grad():
            q_64, scale = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            q_phys = q_64 * scale
            lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale.device)
            batch_sz = q_phys.shape[0]
            finite = torch.isfinite(q_phys).reshape(batch_sz, -1).all(dim=1)
            box_ok = ((q_phys >= lo_phys - MANIFOLD_FEASIBILITY_TOL) & (q_phys <= hi_phys + MANIFOLD_FEASIBILITY_TOL)).reshape(
                batch_sz, -1
            ).all(dim=1)
            h_vals, _ = self.compute_constraint_and_jacobian(torch.nan_to_num(q_phys))
            h_ok = (h_vals.abs().reshape(batch_sz, -1).amax(dim=1) <= MANIFOLD_FEASIBILITY_TOL) if h_vals.numel() > 0 else finite
            return (finite & box_ok & h_ok).to(device=q_norm.device)

    def _project_tangent_batched(
        self, base: torch.Tensor, vec: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        if self.metric.is_temporally_coupled and base.ndim >= 3 and base.shape[0] > COUPLED_TANGENT_BATCH:
            return torch.cat(
                [
                    self.project_tangent(
                        base[start : start + COUPLED_TANGENT_BATCH],
                        vec[start : start + COUPLED_TANGENT_BATCH],
                        position_scale,
                    )
                    for start in range(0, base.shape[0], COUPLED_TANGENT_BATCH)
                ],
                dim=0,
            )
        return self.project_tangent(base, vec, position_scale)

    def sample_base(
        self, anchor_norm: torch.Tensor, position_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Wrapped Gaussian: tangent noise of ``noise_std`` at the projected anchor, projected onto ``M``."""
        with torch.no_grad():
            if anchor_norm.ndim == 3 and anchor_norm.shape[1] > 1:
                anchor_head = anchor_norm[:, :1, :]
                if torch.allclose(anchor_norm, anchor_head.expand_as(anchor_norm)):
                    on_manifold = self.project(anchor_head, position_scale)
                    eps = torch.randn_like(anchor_norm) * noise_std
                    proj_base = on_manifold.expand_as(anchor_norm) if self.metric.is_temporally_coupled else on_manifold
                    return self.project(
                        on_manifold + self._project_tangent_batched(proj_base, eps, position_scale),
                        position_scale,
                    )
            on_manifold = self.project(anchor_norm, position_scale)
            eps = torch.randn_like(on_manifold) * noise_std
            return self.project(
                on_manifold + self._project_tangent_batched(on_manifold, eps, position_scale),
                position_scale,
            )

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.geodesic_solver.compute_geodesic_knots(x_0, x_1, position_scale)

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

        if self.metric.is_euclidean or g_mat is None:
            return x_t, target_velocity, projector, F.mse_loss

        if self.metric.is_constant:
            def constant_loss_fn(pred_velocity: torch.Tensor, tgt_velocity: torch.Tensor) -> torch.Tensor:
                per_elem_dim = float(pred_velocity[0].numel())
                return self.metric.compute_squared_norm(x_t, pred_velocity - tgt_velocity, position_scale).mean() / per_elem_dim

            return x_t, target_velocity, projector, constant_loss_fn

        def cached_loss_fn(pred_velocity: torch.Tensor, tgt_velocity: torch.Tensor) -> torch.Tensor:
            per_elem_dim = float(pred_velocity[0].numel())
            return self.metric.compute_squared_norm_with_matrix(g_mat, pred_velocity - tgt_velocity).mean() / per_elem_dim

        return x_t, target_velocity, projector, cached_loss_fn
