"""Factory constructing embedded constraint manifolds and their numerical solvers for a system."""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.manifolds.euclidean_metric import EuclideanMetric
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.mass_matrix_metric import MassMatrixMetric
from learning.manifolds.obstacle_surface_manifold import ObstacleSurfaceManifold
from learning.manifolds.sobolev_mass_metric import SobolevMassMetric
from learning.manifolds.sobolev_metric import SobolevMetric
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA, METRIC_NAMES, TrajectoryMetric
from systems.manifolds.surface_model import SurfaceModel
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SURFACE_CONSTRAINT_DIM = 3  # standoff residual + two half-angle tilt residuals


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
        surface: SurfaceModel,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> SurfaceConstraintManifold:
        """Build a ``SurfaceConstraintManifold`` with injected kinematics, tangent projector, and metric."""
        metric = ManifoldFactory.create_metric(model, trajectory_metric=trajectory_metric, sobolev_alpha=sobolev_alpha)
        return SurfaceConstraintManifold(
            kinematics=TorchSerialChainKinematics(model, frame_id),
            surface=surface,
            lower=lower,
            upper=upper,
            tangent_projector=ManifoldTangentProjector(SURFACE_CONSTRAINT_DIM),
            metric=metric,
            geodesic_interpolation=geodesic_interpolation,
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
