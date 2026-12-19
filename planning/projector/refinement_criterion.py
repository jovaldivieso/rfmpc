"""SQP refinement trigger criteria evaluating nonlinear constraint violations after a linearized QP solve."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class RefinementCriterion(ABC):
    """Computes the nonlinear violation [m] used alongside linearized QP slack to trigger SQP refinement."""

    @abstractmethod
    def compute_violation(self, simulator: TripleIntegratorBase, q_trajectory: np.ndarray) -> float:
        """Return non-negative nonlinear violation [m] for ``q_trajectory`` of shape ``(H, n)``."""


class LinearizedSlackOnlyCriterion(RefinementCriterion):
    """Rely solely on the QP's linearized slack and unbuffered penetration check (zero extra FK pass)."""

    def compute_violation(self, simulator: TripleIntegratorBase, q_trajectory: np.ndarray) -> float:
        del simulator, q_trajectory
        return 0.0


class BufferedObstacleCriterion(RefinementCriterion):
    """Refine whenever ``q_trajectory`` curves into obstacles inflated by ``COLLISION_BUFFER``."""

    def compute_violation(self, simulator: TripleIntegratorBase, q_trajectory: np.ndarray) -> float:
        return simulator.collision.max_buffered_violation(q_trajectory)
