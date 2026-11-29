"""Embedded joint-space surface constraint manifold for Riemannian Flow Matching."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from learning.manifolds.closest_point_projector import ClosestPointProjector
from learning.manifolds.discrete_geodesic_solver import DiscreteGeodesicSolver
from learning.manifolds.embedded_manifold import RFM_BASE_NOISE_STD, EmbeddedManifold
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector, to_cpu_float64
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.manifolds.surface_model import SurfaceModel


class SurfaceConstraintManifold(EmbeddedManifold):
    """Embedded joint-space surface manifold ``{q : h(q) = 0, lower <= q <= upper}``."""

    def __init__(
        self,
        kinematics: TorchSerialChainKinematics,
        surface: SurfaceModel,
        lower: np.ndarray,
        upper: np.ndarray,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector | None = None,
        geodesic_solver: DiscreteGeodesicSolver | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.surface = surface
        self._lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        self._upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        self._bounds_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.tangent_projector = tangent_projector
        self.closest_point_projector = (
            closest_point_projector
            if closest_point_projector is not None
            else ClosestPointProjector(
                self.compute_constraint_and_jacobian,
                self.tangent_projector,
                self.bounds_tensors,
                self.constraint_dim,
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
            )
        )

    def bounds_tensors(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached joint position limits ``(lower, upper)`` on ``(device, dtype)`` in physical radians."""
        key = (dtype, device)
        cached = self._bounds_cache.get(key)
        if cached is not None:
            return cached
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
        """Equality constraints per configuration: standoff and two tilt residuals."""
        return 3

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "rfm_base_noise_std": RFM_BASE_NOISE_STD,
            **self.closest_point_projector.cache_metadata(),
            **self.geodesic_solver.cache_metadata(),
        }

    def compute_constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute surface constraint residual ``h (..., 3)`` and physical joint Jacobian ``J_h (..., 3, n)``."""
        positions, rotations, pos_jac, z_jac = self.kinematics.tcp_kinematics(q_phys)
        return self.surface.compute_equality_constraint_and_jacobian(positions, rotations, pos_jac, z_jac, xp=torch)

    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.compute_constraint_and_jacobian(q_norm * scale)
        return self.tangent_projector.build_projector(j_h * scale)

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.build_tangent_projector(q_norm, position_scale)(v_norm)

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.compute_constraint_and_jacobian(q_norm * scale)
            lo, hi = self.bounds_tensors(q_norm.dtype, q_norm.device)
            return self.tangent_projector.project_tangent_cone(q_norm, j_h * scale, v_norm, lo / scale, hi / scale)

    def project(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x, scale = to_cpu_float64(q_norm), to_cpu_float64(position_scale)
            y, _ = self.closest_point_projector.project_closest_point(x, scale)
            return y.to(q_norm.dtype).to(q_norm.device)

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
                    return self.project(
                        on_manifold + self.build_tangent_projector(on_manifold, position_scale)(eps),
                        position_scale,
                    )
            on_manifold = self.project(anchor_norm, position_scale)
            eps = torch.randn_like(on_manifold) * noise_std
            return self.project(
                on_manifold + self.build_tangent_projector(on_manifold, position_scale)(eps),
                position_scale,
            )

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.geodesic_solver.compute_geodesic_knots(x_0, x_1, position_scale)

    def compute_geodesic_knots_along_path(
        self, waypoints_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            projected = self.project(waypoints_norm, position_scale)
            return self.geodesic_solver.compute_geodesic_knots_along_path(projected, position_scale)

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        with torch.no_grad():
            return self.geodesic_solver.evaluate_geodesic(knots, t, position_scale)
