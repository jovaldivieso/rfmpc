"""Linearization-point strategies for constructing the convex collision rows of ``TrajectoryProjector``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np


class LinearizationStrategy(ABC):
    """Selects the trajectory ``q_lin`` (H, n) along which free-space sets and collision rows are linearized."""

    @abstractmethod
    def select_linearization_trajectory(
        self,
        q_ref: np.ndarray,
        candidate_states: np.ndarray,
        position_dim: int,
        *,
        is_feasible: Callable[[np.ndarray], bool] | None = None,
        tail_steps: int = 0,
    ) -> np.ndarray:
        """Return ``q_lin`` of shape ``(H, position_dim)`` from ``q_ref`` (H, n) and ``candidate_states`` (nx, H + 1)."""


class ReferenceLinearization(LinearizationStrategy):
    """Build free-space sets and linearize collision rows along the tracking reference ``q_ref``."""

    def select_linearization_trajectory(
        self,
        q_ref: np.ndarray,
        candidate_states: np.ndarray,
        position_dim: int,
        *,
        is_feasible: Callable[[np.ndarray], bool] | None = None,
        tail_steps: int = 0,
    ) -> np.ndarray:
        del candidate_states, position_dim, is_feasible, tail_steps
        return q_ref


class FeasibleCandidateLinearization(LinearizationStrategy):
    """Build free-space sets and linearize collision rows along the Theorem-2 step-2 feasible candidate ``q_bar``.

    Maths (SafeFlowMPC, Theorem 2, step 2):
        - First tick after reset: ``q_bar`` is the hold-still rollout from ``x_0``.
        - First flow step of a new tick: ``q_bar`` is the previous accepted plan shifted by ``tick_steps`` steps
          with zero jerk appended, rolled out dynamically from ``x_0`` (SafeFlowMPC Eq. 10 & Eq. 12).
        - Subsequent flow steps of the same tick: ``q_bar`` is the last accepted plan of that tick.

    A first-order linearization is exact at its expansion point (``h_lin(q_bar) = h(q_bar)``), and
    ``FreeSpaceSets.build`` returns a convex set containing each collision-free segment it is built around
    (inflated by the sphere radius and margin), so ``q_bar`` is feasible in the new QP with zero slack whenever
    it clears the inflated obstacles. If soft-rest drift pushes the zero-jerk tail outside the feasible set, the
    tail expansion slots hold the last verified-safe terminal knot (while fallback validation still checks the
    true dynamic rollout). ``q_ref`` enters only the quadratic tracking cost.
    """

    def select_linearization_trajectory(
        self,
        q_ref: np.ndarray,
        candidate_states: np.ndarray,
        position_dim: int,
        *,
        is_feasible: Callable[[np.ndarray], bool] | None = None,
        tail_steps: int = 0,
    ) -> np.ndarray:
        del q_ref
        q_bar = candidate_states[:position_dim, 1:].T
        if is_feasible is None or tail_steps <= 0 or tail_steps >= len(q_bar):
            return q_bar
        tail_start = len(q_bar) - tail_steps
        if is_feasible(q_bar[tail_start:]):
            return q_bar
        clamped = q_bar.copy()
        clamped[tail_start:] = q_bar[tail_start - 1]
        return clamped
