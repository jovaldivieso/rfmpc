"""Exception raised when a path geometry has no dynamically feasible C² time parameterization."""

from __future__ import annotations


class TrajectoryError(RuntimeError):
    """No C² trajectory follows the path within the velocity, acceleration, and jerk limits."""
