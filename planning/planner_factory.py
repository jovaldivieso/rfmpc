from __future__ import annotations

from typing import Any, Callable, Mapping

from planning.planner import Planner
from planning.planners.constrained_ompl_path_generator import ConstrainedOmplPathGenerator
from planning.planners.expert_config import ExpertConfig
from planning.planners.kinetic_geodesic_smoother import KineticGeodesicSmoother
from planning.planners.ompl_path_generator import OmplPathGenerator
from planning.planners.path_tracking_planner import PathTrackingPlanner
from planning.planners.surface_path_generator import SurfacePathGenerator
from planning.projector.projection_config import ProjectionConfig
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

PlannerBuilder = Callable[[TripleIntegratorBase, Mapping[str, Any]], Planner]


def build_ompl_casadi_planner(simulator: TripleIntegratorBase, config: Mapping[str, Any]) -> Planner:
    """The expert that follows an OMPL RRT-Connect path timed by 3rd-order jerk-limited trajectory generation."""
    expert_cfg = ExpertConfig.from_mapping(config)
    tracker = TrajectoryProjector(simulator, ProjectionConfig.from_mapping(config), horizon=expert_cfg.horizon)
    return PathTrackingPlanner(simulator, expert_cfg, OmplPathGenerator(simulator, expert_cfg), tracker)


def build_surface_planner(simulator: TripleIntegratorBase, config: Mapping[str, Any]) -> Planner:
    """The expert that follows a smooth surface-constrained wiping/painting path timed with 3rd-order jerk-limited path timing."""
    expert_cfg = ExpertConfig.from_mapping(config)
    tracker = SurfaceTrajectoryProjector(simulator, ProjectionConfig.from_mapping(config), horizon=expert_cfg.horizon)
    return PathTrackingPlanner(simulator, expert_cfg, SurfacePathGenerator(simulator), tracker)


def build_constrained_ompl_planner(simulator: TripleIntegratorBase, config: Mapping[str, Any]) -> Planner:
    """The expert that follows a kinetic-energy geodesic / constrained OMPL path on ``simulator.surface`` timed with TOPP."""
    expert_cfg = ExpertConfig.from_mapping(config)
    tracker = SurfaceTrajectoryProjector(simulator, ProjectionConfig.from_mapping(config), horizon=expert_cfg.horizon)
    smoother = KineticGeodesicSmoother(simulator)
    return PathTrackingPlanner(
        simulator,
        expert_cfg,
        ConstrainedOmplPathGenerator(simulator, expert_cfg, smoother=smoother),
        tracker,
    )


# The experts the config can choose (``expert``)
PLANNER_REGISTRY: dict[str, PlannerBuilder] = {
    "ompl_casadi": build_ompl_casadi_planner,
    "surface_casadi": build_surface_planner,
    "constrained_ompl_casadi": build_constrained_ompl_planner,
}


class PlannerFactory:
    """Factory for planner instances."""

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(PLANNER_REGISTRY.keys())

    @staticmethod
    def create(
        planner_name: str,
        simulator: TripleIntegratorBase,
        config: Mapping[str, Any],
    ) -> Planner:
        try:
            planner_builder = PLANNER_REGISTRY[planner_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown planner '{planner_name}'. Available: {sorted(PLANNER_REGISTRY.keys())}"
            ) from exc
        return planner_builder(simulator, config)
