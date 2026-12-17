"""Abstract base strategy supplying collision-free joint waypoints and safe trajectory prefixes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from planning.timing.path_geometry import PathGeometry
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class PathGenerator(ABC):
    """Abstract waypoint generator and safety-prefix strategy for ``PathTrackingPlanner``."""

    def __init__(self, simulator: TripleIntegratorBase) -> None:
        self.sim = simulator
        self.n_joints = simulator.n

    @property
    @abstractmethod
    def path_stat_prefix(self) -> str:
        """Prefix used in ``PathTrackingPlanner.statistics`` keys (e.g. ``'ompl'`` or ``'surface'``)."""

    @abstractmethod
    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        """Construct the C² ``PathGeometry`` interpolating or blending ``waypoints``."""

    @abstractmethod
    def generate_waypoints(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Return ``(K, n)`` collision-free waypoints from the current state toward ``goal``."""

    def safe_prefix(self, reference: np.ndarray) -> int:
        """Leading rows of ``reference`` (H, n) clear of obstacle collisions and any physical surface body."""
        free = self.sim.collision.free_prefix(reference)
        surface = self.sim.surface
        if free > 0 and surface is not None and surface.has_body_clearance:
            hit = surface.penetrating_rows(*self.sim.collision_centers_along(reference[:free]))
            if hit.any():
                free = int(np.argmax(hit))
        return free
