"""Exception raised when a planner or safety projector cannot find a valid solution."""

from __future__ import annotations


class PlannerSolveError(RuntimeError):
    """Planner could not find/produce a valid solution."""
