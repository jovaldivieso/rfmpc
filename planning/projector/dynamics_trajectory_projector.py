"""Dynamics-only ``TrajectoryProjector`` for obstacle-embedded manifold policies."""

from __future__ import annotations

import numpy as np

from planning.projector.acados_kinematic_graph import AcadosKinematicGraph
from planning.projector.graph_solution import GraphSolution
from planning.projector.tracking_cost import TrackingCost
from planning.projector.trajectory_projector import TrajectoryProjector

_FALLBACK_LIMIT_TOLERANCE = 1e-6


class DynamicsTrajectoryProjector(TrajectoryProjector):
    """Receding-horizon triple-integrator projector handling dynamics, limits, and terminal rest only.

    Used when all geometric constraints (surface equality, joint limits, obstacle clearances, and arm-body clearances)
    are enforced directly by the Riemannian manifold (``ObstacleSurfaceManifold``), leaving the MPC layer to enforce
    triple-integrator dynamics, jerk/velocity/acceleration/position box limits, and recursive feasibility (terminal
    rest + Theorem 2 fallback).

    Problem (Direct Multiple Shooting, Horizon N = H)
    -------------------------------------------------
    Identical to ``TrajectoryProjector``, with ``with_obstacles=False`` (no collision half-spaces, no surface-body
    clearance rows, no slacks) and keeping ``terminal_velocity_weight`` when ``safe=True``.

    Solver Choice (acados, SQP-RTI with HPIPM)
    ------------------------------------------
    Solved in one real-time iteration of the strictly convex linear-quadratic triple-integrator OCP via HPIPM with
    bounds on ``(q, v, a, u)``.

    Initial guess strategy
    ----------------------
    Inherits shifted warm-starting from ``TrajectoryProjector``; fallback revalidation checks dynamic rollout
    compliance with state bounds only.
    """

    def _problem(self) -> AcadosKinematicGraph:
        config = self.config
        cost = TrackingCost(
            config.velocity_weight,
            config.acceleration_weight,
            config.jerk_weight,
            config.terminal_velocity_weight if self.safe else 0.0,
        )
        return AcadosKinematicGraph(self.sim, self.N, cost, with_obstacles=False)

    def is_trajectory_feasible(self, q_trajectory: np.ndarray) -> bool:
        """All geometric constraints live on the manifold; this projector checks dynamics and limits only."""
        del q_trajectory
        return True

    def _linearize(self, x0: np.ndarray, q_ref: np.ndarray) -> None:
        """No geometric half-spaces to linearize."""
        del x0, q_ref

    def _solve(self) -> GraphSolution:
        """Solve the convex dynamics-and-limits QP without obstacle penetration rejection."""
        return self._graph.solve()

    def _revalidate_fallback(self, x0: np.ndarray, u_guess: np.ndarray) -> np.ndarray | None:
        """Roll out ``u_guess`` from ``x0`` and return states if within triple-integrator limits, else None."""
        states = np.zeros((self.sim.nx, self.N + 1))
        states[:, 0] = x0
        for step in range(self.N):
            states[:, step + 1] = self.sim.predict_next_state(states[:, step], u_guess[:, step])
        within_limits = np.all(
            states[:, 1:] >= np.asarray(self.sim.state_lower_bounds)[:, None] - _FALLBACK_LIMIT_TOLERANCE
        ) and np.all(states[:, 1:] <= np.asarray(self.sim.state_upper_bounds)[:, None] + _FALLBACK_LIMIT_TOLERANCE)
        return states if within_limits else None
