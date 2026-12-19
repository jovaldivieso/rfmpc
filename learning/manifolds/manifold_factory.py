"""Factory constructing embedded constraint manifolds and their numerical solvers for a system."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch

from learning.manifolds.closest_point_projector import ClosestPointProjector
from learning.manifolds.discrete_geodesic_solver import DiscreteGeodesicSolver
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION, create_geodesic_interpolator
from learning.manifolds.manifold_restorer import ManifoldRestorer
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.mass_matrix_metric import MassMatrixMetric
from learning.manifolds.metric_closest_point_projector import MetricClosestPointProjector
from learning.manifolds.obstacle_surface_manifold import ObstacleSurfaceManifold
from learning.manifolds.sobolev_mass_metric import SobolevMassMetric
from learning.manifolds.sobolev_metric import SobolevMetric
from learning.manifolds.surface_constraint_manifold import (
    SurfaceConstraintManifold,
    evaluate_surface_constraint_and_jacobian,
)
from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA, METRIC_NAMES, TrajectoryMetric
from systems.manifolds.task_constraint import TaskConstraint
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class ManifoldFactory:
    """Factory building ``EmbeddedManifold`` instances with injected kinematics, metric, and numerical solvers."""

    @staticmethod
    def create_metric(
        model: pin.Model,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
    ) -> TrajectoryMetric:
        """Instantiate a ``TrajectoryMetric`` for ``trajectory_metric`` in ``METRIC_NAMES``."""
        name = trajectory_metric.strip().lower()
        if name == "euclidean":
            return EuclideanMetric()
        if name == "sobolev":
            return SobolevMetric(sobolev_alpha=sobolev_alpha)
        if name == "mass_matrix":
            return MassMatrixMetric(TorchSerialChainInertia(model))
        if name == "sobolev_mass":
            return SobolevMassMetric(TorchSerialChainInertia(model), sobolev_alpha=sobolev_alpha)
        raise ValueError(f"Unknown trajectory metric '{trajectory_metric}'. Available: {METRIC_NAMES}.")

    @staticmethod
    def create_surface_manifold(
        model: pin.Model,
        frame_id: int,
        surface: TaskConstraint,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> SurfaceConstraintManifold:
        """Build a ``SurfaceConstraintManifold`` with injected kinematics, tangent projector, metric, and solvers."""
        name = trajectory_metric.strip().lower()
        metric = ManifoldFactory.create_metric(model, trajectory_metric=name, sobolev_alpha=sobolev_alpha)
        kinematics = TorchSerialChainKinematics(model, frame_id)
        tangent_projector = ManifoldTangentProjector(surface.constraint_dim)
        lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        bounds_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

        def bounds_fn(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            key = (dtype, device)
            cached = bounds_cache.get(key)
            if cached is None:
                with torch.inference_mode(False):
                    cached = (
                        torch.as_tensor(lower_f64, dtype=dtype, device=device),
                        torch.as_tensor(upper_f64, dtype=dtype, device=device),
                    )
                bounds_cache[key] = cached
            return cached

        def constraint_fn(q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return evaluate_surface_constraint_and_jacobian(kinematics, surface, q_phys)

        restorer = ManifoldRestorer(constraint_fn, surface.constraint_dim, metric)
        projector_cls = ClosestPointProjector if name == "euclidean" else MetricClosestPointProjector
        closest_point_projector = projector_cls(
            constraint_fn, tangent_projector, bounds_fn, surface.constraint_dim, metric, restorer
        )
        interpolator = create_geodesic_interpolator(geodesic_interpolation)
        geodesic_solver = DiscreteGeodesicSolver(
            constraint_fn, tangent_projector, closest_point_projector, bounds_fn, metric, interpolator=interpolator
        )
        return SurfaceConstraintManifold(
            kinematics=kinematics,
            surface=surface,
            lower=lower,
            upper=upper,
            tangent_projector=tangent_projector,
            closest_point_projector=closest_point_projector,
            geodesic_solver=geodesic_solver,
            metric=metric,
        )

    @staticmethod
    def create_obstacle_surface_manifold(
        simulator: TripleIntegratorBase,
        *,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> ObstacleSurfaceManifold:
        """Build an ``ObstacleSurfaceManifold`` wrapping ``SurfaceConstraintManifold`` with obstacle/body clearances."""
        if simulator.surface is None:
            raise ValueError("ObstacleSurfaceManifold requires a system with an attached 'surface' model.")
        base = ManifoldFactory.create_surface_manifold(
            simulator.model,
            simulator.tcp_id,
            simulator.surface,
            simulator.state_lower_bounds[: simulator.n],
            simulator.state_upper_bounds[: simulator.n],
            trajectory_metric=trajectory_metric,
            sobolev_alpha=sobolev_alpha,
            geodesic_interpolation=geodesic_interpolation,
        )
        return ObstacleSurfaceManifold(base, simulator)

    @staticmethod
    def create_for_system(
        simulator: TripleIntegratorBase,
        *,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        include_obstacles: bool = False,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> EmbeddedManifold:
        """Build the embedded manifold for ``simulator`` (surface or obstacle-surface if attached, else Euclidean)."""
        if simulator.surface is None:
            return EuclideanManifold()
        if include_obstacles:
            return ManifoldFactory.create_obstacle_surface_manifold(
                simulator,
                trajectory_metric=trajectory_metric,
                sobolev_alpha=sobolev_alpha,
                geodesic_interpolation=geodesic_interpolation,
            )
        return ManifoldFactory.create_surface_manifold(
            simulator.model,
            simulator.tcp_id,
            simulator.surface,
            simulator.state_lower_bounds[: simulator.n],
            simulator.state_upper_bounds[: simulator.n],
            trajectory_metric=trajectory_metric,
            sobolev_alpha=sobolev_alpha,
            geodesic_interpolation=geodesic_interpolation,
        )


def build_manifold_for_system(
    simulator: TripleIntegratorBase,
    *,
    trajectory_metric: str = "euclidean",
    sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
    include_obstacles: bool = False,
    geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
) -> EmbeddedManifold:
    """Build the embedded constraint manifold for ``simulator`` (surface manifold if attached, else Euclidean)."""
    return ManifoldFactory.create_for_system(
        simulator,
        trajectory_metric=trajectory_metric,
        sobolev_alpha=sobolev_alpha,
        include_obstacles=include_obstacles,
        geodesic_interpolation=geodesic_interpolation,
    )
