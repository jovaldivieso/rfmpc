"""Surface-geodesic waypoint generation strategy lifted to joint space via continuous IK."""

from __future__ import annotations

import numpy as np

from planning.planner_solve_error import PlannerSolveError
from planning.timing.path_geometry import PathGeometry
from planning.timing.spline_path import SplinePath
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class SurfacePathGenerator:
    """Surface-geodesic TCP interpolation lifted to joint space via ``FrankaKinematics.follow_pose``."""

    def __init__(self, simulator: TripleIntegratorBase) -> None:
        if simulator.surface is None:
            raise ValueError("SurfacePathGenerator requires a system with an attached 'surface' model.")
        self._sim = simulator

    @property
    def path_stat_prefix(self) -> str:
        return "surface"

    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        return SplinePath(waypoints)

    def generate_waypoints(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        del observation
        assert self._sim.surface is not None
        q = state[: self._sim.n]
        start_pose = self._sim.tcp_placement(q)
        goal_pose = self._sim.decode_pose_vector(goal)
        positions, rotations = self._sim.surface.interpolate_poses(
            start_pose.translation, start_pose.rotation, goal_pose.translation, goal_pose.rotation
        )
        waypoints = [q.copy()]
        q_prev = q.copy()
        for position, rotation in zip(positions[1:], rotations[1:]):
            try:
                q_next = self._sim.kinematics.follow_pose(q_prev, position, rotation)
            except RuntimeError as exc:
                raise PlannerSolveError("Surface IK did not converge continuously along path.") from exc
            if not self._sim.is_configuration_clear_of_body(q_next):
                raise PlannerSolveError("Surface path waypoint hits an obstacle or penetrates the surface.")
            waypoints.append(q_next)
            q_prev = q_next
        return np.asarray(waypoints, dtype=float)

    def safe_prefix(self, reference: np.ndarray) -> int:
        """Leading rows clear of obstacle collisions and surface body penetration."""
        assert self._sim.surface is not None
        free = self._sim.collision.free_prefix(reference)
        if free > 0:
            hit = self._sim.surface.penetrating_rows(*self._sim.collision_centers_along(reference[:free]))
            if hit.any():
                free = int(np.argmax(hit))
        return free
