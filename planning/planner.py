"""Abstract expert planner interface and shared goal-configuration helper."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from planning.plan import Plan
from planning.planner_solve_error import PlannerSolveError
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


def goal_configuration(simulator: TripleIntegratorBase, goal: np.ndarray, q_reference: np.ndarray) -> np.ndarray:
    """The configuration of ``goal`` nearest to ``q_reference``, or ``PlannerSolveError`` if there is none."""
    try:
        return simulator.goal_configuration(goal, q_reference)
    except RuntimeError as exc:
        raise PlannerSolveError(f"No joint configuration reaches the goal {np.asarray(goal).tolist()}.") from exc


def goal_configurations(simulator: TripleIntegratorBase, goal: np.ndarray, q_reference: np.ndarray) -> list[np.ndarray]:
    """Valid configurations of ``goal`` (local solution near ``q_reference`` first), or ``PlannerSolveError`` if none."""
    try:
        return simulator.goal_configurations(goal, q_reference)
    except RuntimeError as exc:
        raise PlannerSolveError(f"No joint configuration reaches the goal {np.asarray(goal).tolist()}.") from exc


class Planner(ABC):
    """Abstract base class for all experts: an expert plans from the arm's state to its goal pose."""

    @abstractmethod
    def reset(self) -> None:
        """Clear internal state (e.g., cached trajectories) for a new episode.
        Stateless planners can implement this as a no-op.
        """

    @abstractmethod
    def plan(self, observation: np.ndarray) -> Plan:
        """Plan from the arm's state in ``observation`` to the goal pose in it; raises ``PlannerSolveError`` when it cannot."""

    @property
    def statistics(self) -> dict[str, int]:
        """Counters of what the planner has done since it was built (it keeps none unless a subclass says so)."""
        return {}
