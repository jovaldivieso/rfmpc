"""Factory constructing embedded constraint manifolds and their numerical solvers for a system."""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.manifolds.surface_model import SurfaceModel
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SURFACE_CONSTRAINT_DIM = 3  # standoff residual + two half-angle tilt residuals


class ManifoldFactory:
    """Factory building ``EmbeddedManifold`` instances with injected kinematics and numerical solvers."""

    @staticmethod
    def create_surface_manifold(
        model: pin.Model,
        frame_id: int,
        surface: SurfaceModel,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> SurfaceConstraintManifold:
        """Build a ``SurfaceConstraintManifold`` with injected ``TorchSerialChainKinematics`` and tangent projector."""
        return SurfaceConstraintManifold(
            kinematics=TorchSerialChainKinematics(model, frame_id),
            surface=surface,
            lower=lower,
            upper=upper,
            tangent_projector=ManifoldTangentProjector(SURFACE_CONSTRAINT_DIM),
        )

    @staticmethod
    def create_for_system(simulator: TripleIntegratorBase) -> EmbeddedManifold:
        """Build the embedded manifold for ``simulator`` (surface manifold if attached, else ``EuclideanManifold``)."""
        if simulator.surface is None:
            return EuclideanManifold()
        return ManifoldFactory.create_surface_manifold(
            simulator.model,
            simulator.tcp_id,
            simulator.surface,
            simulator.state_lower_bounds[: simulator.n],
            simulator.state_upper_bounds[: simulator.n],
        )


def build_manifold_for_system(simulator: TripleIntegratorBase) -> EmbeddedManifold:
    """Build the embedded constraint manifold for ``simulator`` (surface manifold if attached, else Euclidean)."""
    return ManifoldFactory.create_for_system(simulator)
