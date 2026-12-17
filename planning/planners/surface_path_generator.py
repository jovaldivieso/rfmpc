"""Surface-geodesic waypoint generation strategy lifted to joint space via continuous IK."""

from __future__ import annotations

import numpy as np

from planning.planner_solve_error import PlannerSolveError
from planning.planners.path_generator import PathGenerator
from planning.timing.path_geometry import PathGeometry
from planning.timing.spline_path import SplinePath
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class SurfacePathGenerator(PathGenerator):
    """Surface-geodesic TCP interpolation lifted to joint space via ``FrankaKinematics.follow_pose``."""

    def __init__(self, simulator: TripleIntegratorBase) -> None:
        if simulator.surface is None:
            raise ValueError("SurfacePathGenerator requires a system with an attached 'surface' model.")
        super().__init__(simulator)

    @property
    def path_stat_prefix(self) -> str:
        return "surface"

    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        return SplinePath(waypoints)

    def generate_waypoints(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        del observation
        assert self.sim.surface is not None
        q = state[: self.n_joints]
        start_pose = self.sim.tcp_placement(q)
        goal_pose = self.sim.decode_pose_vector(goal)
        positions, rotations = self.sim.surface.interpolate_poses(
            start_pose.translation, start_pose.rotation, goal_pose.translation, goal_pose.rotation
        )
        waypoints = [q.copy()]
        q_prev = q.copy()
        for position, rotation in zip(positions[1:], rotations[1:]):
            try:
                q_next = self.sim.kinematics.follow_pose(q_prev, position, rotation)
            except RuntimeError as exc:
                raise PlannerSolveError("Surface IK did not converge continuously along path.") from exc
            if not self.sim.is_configuration_clear_of_body(q_next):
                raise PlannerSolveError("Surface path waypoint hits an obstacle or penetrates the surface.")
            waypoints.append(q_next)
            q_prev = q_next
        return np.asarray(waypoints, dtype=float)
