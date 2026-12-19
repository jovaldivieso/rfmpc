"""Embedded joint-space surface constraint manifold for Riemannian Flow Matching."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from learning.manifolds.closest_point_projector import ClosestPointProjector
from learning.manifolds.discrete_geodesic_solver import DiscreteGeodesicSolver
from learning.manifolds.embedded_manifold import (
    MANIFOLD_FEASIBILITY_TOL,
    RETRACTION_TOL,
    RFM_BASE_NOISE_STD,
    EmbeddedManifold,
    GeodesicTargetBatch,
)
from learning.manifolds.manifold_restorer import PROJECTION_TOL
from learning.manifolds.manifold_tangent_projector import (
    ManifoldTangentProjector,
    assemble_block_jacobian,
    to_cpu_float64,
)
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from learning.manifolds.trajectory_metric import MetricFactor, TrajectoryMetric
from systems.manifolds.task_constraint import TaskConstraint

NUMPY_SURFACE_EVAL_MAX_POINTS = 64  # small no-grad CPU batches run faster in NumPy with zero numeric difference
COUPLED_TANGENT_BATCH = 16  # micro-batch size for coupled metric tangent projections in sample_base


def evaluate_surface_constraint_and_jacobian(
    kinematics: TorchSerialChainKinematics,
    surface: TaskConstraint,
    q_phys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute surface constraint residual ``h (..., m)`` and physical joint Jacobian ``J_h (..., m, n)``."""
    positions, rotations, pos_jac, axis_jac = kinematics.tcp_kinematics(q_phys, axis_index=surface.tcp_axis_index)
    if (
        not torch.is_grad_enabled()
        and q_phys.device.type == "cpu"
        and (positions.shape[:-1].numel() <= NUMPY_SURFACE_EVAL_MAX_POINTS or surface.prefers_numpy_cpu)
    ):
        h_np, j_np = surface.compute_equality_constraint_and_jacobian(
            positions.numpy(), rotations.numpy(), pos_jac.numpy(), axis_jac.numpy(), xp=np
        )
        return torch.from_numpy(h_np).to(dtype=q_phys.dtype), torch.from_numpy(j_np).to(dtype=q_phys.dtype)
    return surface.compute_equality_constraint_and_jacobian(positions, rotations, pos_jac, axis_jac, xp=torch)


class SurfaceConstraintManifold(EmbeddedManifold):
    """Embedded joint-space surface manifold ``{q : h(q) = 0, lower <= q <= upper}`` under metric ``G``."""

    def __init__(
        self,
        kinematics: TorchSerialChainKinematics,
        surface: TaskConstraint,
        lower: np.ndarray,
        upper: np.ndarray,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector,
        geodesic_solver: DiscreteGeodesicSolver,
        metric: TrajectoryMetric,
    ) -> None:
        self.kinematics = kinematics
        self.surface = surface
        self._lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        self._upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        self._bounds_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.tangent_projector = tangent_projector
        self.metric = metric
        self.closest_point_projector = closest_point_projector
        self.geodesic_solver = geodesic_solver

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

    def prepare_path_knots_and_slopes(
        self,
        paths: torch.Tensor,
        path_slopes: torch.Tensor | None,
        scale: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep knots and slopes on CPU when training on MPS because geodesic target evaluation runs on CPU."""
        if device.type == "mps":
            knots = paths.to(dtype=dtype) / scale.detach().cpu()
            slopes = None if path_slopes is None else path_slopes.to(dtype=dtype)
            return knots, slopes
        return super().prepare_path_knots_and_slopes(paths, path_slopes, scale, device, dtype)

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

    def compute_constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute surface constraint residual ``h (..., m)`` and physical joint Jacobian ``J_h (..., m, n)``."""
        return evaluate_surface_constraint_and_jacobian(self.kinematics, self.surface, q_phys)

    def _tangent_jacobian_and_factor(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, MetricFactor]:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.compute_constraint_and_jacobian(q_norm * scale)
            j_tilde = j_h * scale
            coupled = self.metric.is_temporally_coupled and q_norm.ndim >= 2 and q_norm.shape[-2] > 1
            j_eff = assemble_block_jacobian(j_tilde) if coupled else j_tilde
            metric_factor = self.metric.evaluate_work_factor(q_norm, scale, coupled=coupled)
            return j_eff, metric_factor

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        j_eff, metric_factor = self._tangent_jacobian_and_factor(q_norm, position_scale)
        j_t, left_op = self.tangent_projector.compute_projector_factors(j_eff, metric_factor=metric_factor)
        return ManifoldTangentProjector.apply_projector_factors(v_norm, j_t, left_op)

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            j_eff, metric_factor = self._tangent_jacobian_and_factor(q_norm, scale)
            lo, hi = self.bounds_tensors(q_norm.dtype, q_norm.device)
            return self.tangent_projector.project_tangent_cone(
                q_norm, j_eff, v_norm, lo / scale, hi / scale, metric_factor=metric_factor
            )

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
                coupled = self.metric.is_temporally_coupled and y_64.ndim >= 2 and y_64.shape[-2] > 1
                j_eff = assemble_block_jacobian(j_tilde_64) if coupled else j_tilde_64
                metric_factor = self.metric.evaluate_work_factor(y_64, scale_64, coupled=coupled)
                lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
                out_64 = self.tangent_projector.project_tangent_cone(
                    y_64, j_eff, v_64, lo_phys / scale_64, hi_phys / scale_64, metric_factor=metric_factor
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

    def evaluate_geodesic_target(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> GeodesicTargetBatch:
        with torch.no_grad():
            return self.geodesic_solver.evaluate_geodesic_target(knots, t, position_scale, knot_slopes=knot_slopes)

    def compute_loss_from_target(
        self,
        pred_velocity: torch.Tensor,
        target: GeodesicTargetBatch,
    ) -> torch.Tensor:
        pred_tan = (
            ManifoldTangentProjector.apply_projector_factors(pred_velocity, target.proj_jacobian, target.proj_left_op)
            if target.proj_jacobian is not None and target.proj_left_op is not None
            else pred_velocity
        )
        return self.metric.compute_loss_from_squared_diff(target.metric_matrix, pred_tan - target.target_velocity)
