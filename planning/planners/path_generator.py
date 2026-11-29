"""Strategy protocol supplying collision-free joint waypoints and safe trajectory prefixes."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from planning.timing.path_geometry import PathGeometry


class PathGenerator(Protocol):
    """Strategy supplying collision-free joint waypoints and obstacle/body-clear prefixes for ``PathTrackingPlanner``."""

    @property
    def path_stat_prefix(self) -> str:
        """Prefix used in ``PathTrackingPlanner.statistics`` keys (e.g. ``'ompl'`` or ``'surface'``)."""

    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        """Construct the C² ``PathGeometry`` interpolating or blending ``waypoints``."""

    def generate_waypoints(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Return ``(K, n)`` collision-free waypoints from the current state toward ``goal``."""

    def safe_prefix(self, reference: np.ndarray) -> int:
        """Number of leading rows in ``reference`` (H, n) that are collision- and penetration-free."""
