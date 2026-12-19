"""Surface-constrained ``TrajectoryProjector`` used by the surface expert planner."""

from __future__ import annotations

import numpy as np

from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE, AcadosKinematicGraph
from planning.projector.linearization_strategy import LinearizationStrategy
from planning.projector.projection_config import ProjectionConfig
from planning.projector.refinement_criterion import RefinementCriterion
from planning.projector.surface_acados_kinematic_graph import SurfaceAcadosKinematicGraph
from planning.projector.surface_constraints import TILT_CONSTRAINT_SCALE
from planning.projector.tracking_cost import TrackingCost
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class SurfaceTrajectoryProjector(TrajectoryProjector):
    """
    Surface-constrained expert variant of ``TrajectoryProjector``.

    Replaces the underlying safety graph with ``SurfaceAcadosKinematicGraph`` so expert demonstrations remain within
    the TCP standoff, tilt, and lateral patch bounds of ``simulator.surface`` alongside obstacle and body clearances.

    Problem (Direct Multiple Shooting, Horizon N = H)
    -------------------------------------------------
    Identical to ``TrajectoryProjector`` with ``safe=True``, plus linearized TCP standoff, tilt, and lateral patch rows
    of ``simulator.surface`` added at stages ``k = 1 .. N`` via ``SurfaceAcadosKinematicGraph``.

    Solver Choice (acados, SQP-RTI with HPIPM)
    ------------------------------------------
    Solved by acados with HPIPM and up to ``SURFACE_SQP_PASSES`` damped SQP relinearization passes in
    ``SurfaceAcadosKinematicGraph.solve``; rejects solutions whose TCP leaves the surface tolerances.

    Initial guess strategy
    ----------------------
    Inherits shifted warm-starting and fallback revalidation from ``TrajectoryProjector``, adding
    ``simulator.surface_violated`` to fallback checks when ``safe=True``.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        config: ProjectionConfig,
        *,
        horizon: int,
        safe: bool = True,
        tick_steps: int = 1,
        linearization_strategy: LinearizationStrategy | None = None,
        refinement_criterion: RefinementCriterion | None = None,
    ) -> None:
        if simulator.surface is None:
            raise ValueError("SurfaceTrajectoryProjector requires a system with an attached 'surface' model.")
        super().__init__(
            simulator,
            config,
            horizon=horizon,
            safe=safe,
            tick_steps=tick_steps,
            linearization_strategy=linearization_strategy,
            refinement_criterion=refinement_criterion,
        )

    def _problem(self) -> AcadosKinematicGraph:
        config = self.config
        cost = TrackingCost(
            config.velocity_weight,
            config.acceleration_weight,
            config.jerk_weight,
            config.terminal_velocity_weight if self.safe else 0.0,
        )
        return SurfaceAcadosKinematicGraph(
            self.sim, self.N, cost, with_obstacles=self.safe, refinement_criterion=self.refinement_criterion
        )

    def is_trajectory_feasible(self, q_trajectory: np.ndarray) -> bool:
        """True if ``q_trajectory`` (H, n) clears obstacles, surface body, and TCP surface tolerances."""
        if not super().is_trajectory_feasible(q_trajectory):
            return False
        if self.safe and self.sim.surface_violated(
            q_trajectory,
            extra_pos_tol=SLACK_TOLERANCE,
            extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
        ):
            return False
        return True

    def _revalidate_fallback(self, x0: np.ndarray, u_guess: np.ndarray) -> np.ndarray | None:
        states = super()._revalidate_fallback(x0, u_guess)
        if states is None or not self.safe:
            return states
        q_traj = states[: self.sim.n, 1:].T
        if self.sim.surface_violated(
            q_traj,
            extra_pos_tol=SLACK_TOLERANCE,
            extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
        ):
            return None
        return states
