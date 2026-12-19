"""Surface-constrained extension of ``AcadosKinematicGraph`` for ``SurfaceTrajectoryProjector``."""

from __future__ import annotations

import numpy as np

from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE, AcadosKinematicGraph
from planning.projector.refinement_criterion import RefinementCriterion
from planning.projector.surface_constraints import (
    TILT_CONSTRAINT_SCALE,
    linearize_surface_body_constraints,
    linearize_tcp_surface_constraints,
    num_tcp_slacks,
    tcp_slack_indices,
)
from planning.projector.tracking_cost import TrackingCost
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SURFACE_SQP_PASSES = 8
SURFACE_DAMPING_THRESHOLD = 0.15  # [rad]


class SurfaceAcadosKinematicGraph(AcadosKinematicGraph):
    """
    ``AcadosKinematicGraph`` augmented with linearized TCP standoff, tilt, and lateral patch bounds for the surface
    expert.

    Problem (Direct Multiple Shooting, Horizon N)
    ---------------------------------------------
    Extends ``AcadosKinematicGraph`` with the TCP equality/band constraints of ``simulator.surface``:
    - ``|h_0(q_k)| <= tol``: TCP standoff distance residual, one slack per stage;
    - ``TILT_CONSTRAINT_SCALE * |h_{1,2}(q_k)| <= TILT_CONSTRAINT_SCALE * 2 sin(max_tilt / 2) / sqrt(2)``: half-angle
      tilt residuals sharing one slack per stage;
    - ``lb_lat <= A_lat q_k <= ub_lat``: TCP lateral patch bounds when ``num_lateral_constraints > 0``, sharing one
      slack per stage.

    Solver Choice (acados, SQP-RTI with HPIPM)
    ------------------------------------------
    Compiled and solved identically to ``AcadosKinematicGraph`` with HPIPM via the expanded stage constraint matrices
    ``(C, lg, ug)`` and shared slack indices ``idxs_rev``.

    Initial guess strategy
    ----------------------
    On the first pass of a tick, surface rows are linearized at the first of ``q_ref``, the warm-start trajectory, or
    the held current position that satisfies ``surface_violated(..., extra_pos_tol=SLACK_TOLERANCE,
    extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE)``. If the first solve penetrates, leaves the surface, or
    exceeds ``slack_tolerance``, up to ``SURFACE_SQP_PASSES`` SQP relinearization steps are run (damped by 0.5 when a
    joint step exceeds ``SURFACE_DAMPING_THRESHOLD``), keeping the best solution by ``(penetrates, violates_surface,
    max_slack)``.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        horizon: int,
        cost: TrackingCost,
        with_obstacles: bool = True,
        refinement_criterion: RefinementCriterion | None = None,
    ) -> None:
        if simulator.surface is None:
            raise ValueError("SurfaceAcadosKinematicGraph requires a system with an attached 'surface' model.")
        self._q_lin: np.ndarray | None = None
        super().__init__(
            simulator, horizon, cost, with_obstacles=with_obstacles, refinement_criterion=refinement_criterion
        )

    def _extra_row_layout(self, with_obstacles: bool) -> tuple[int, np.ndarray]:
        if not with_obstacles:
            return 0, np.empty(0, dtype=int)
        assert self.sim.surface is not None
        body_slacks, body_map = super()._extra_row_layout(with_obstacles)
        tcp_slacks = num_tcp_slacks(self.sim.surface)
        tcp_map = tcp_slack_indices(self.sim.surface)
        return tcp_slacks + body_slacks, np.concatenate([tcp_map, tcp_slacks + body_map])

    def reset(self) -> None:
        self._q_lin = None
        super().reset()

    def _surface_linearization_point(self, q_ref: np.ndarray) -> np.ndarray:
        """On-surface linearization point for the first SQP pass: ``q_ref`` when feasible, else warm/held state."""
        pos_tol = SLACK_TOLERANCE
        tilt_tol = SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE
        q_surf = np.asarray(q_ref, dtype=float)
        if not self.sim.surface_violated(q_surf, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
            return q_surf
        q_init = self._initial_states[: self.n_joints, 1:].T
        if not self.sim.surface_violated(q_init, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
            return q_init.copy()
        if self._q_current is not None:
            q_hold = np.tile(self._q_current, (self.N, 1))
            if not self.sim.surface_violated(q_hold, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
                return q_hold
        return q_surf

    def _linearize_extra_rows(self, q_ref: np.ndarray, *, first_pass: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_surf = self._surface_linearization_point(q_ref) if first_pass else np.asarray(q_ref, dtype=float)
        self._q_lin = q_surf.copy()
        A_tcp, lb_tcp, ub_tcp = linearize_tcp_surface_constraints(self.sim, q_surf)
        A_body, lb_body, ub_body = linearize_surface_body_constraints(self.sim, q_surf)
        return (
            np.concatenate([A_tcp, A_body], axis=1),
            np.concatenate([lb_tcp, lb_body], axis=1),
            np.concatenate([ub_tcp, ub_body], axis=1),
        )

    def _violates_surface(self, states: np.ndarray, slack_tolerance: float = SLACK_TOLERANCE) -> bool:
        if self._num_extra_rows == 0:
            return False
        return self.sim.surface_violated(
            states[: self.n_joints, 1:].T,
            extra_pos_tol=slack_tolerance,
            extra_tilt_tol=slack_tolerance / TILT_CONSTRAINT_SCALE,
        )

    def _sqp_max_passes(self) -> int:
        return SURFACE_SQP_PASSES

    def _initial_linearization_trajectory(self, states: np.ndarray) -> np.ndarray:
        return self._q_lin.copy() if self._q_lin is not None else super()._initial_linearization_trajectory(states)

    def _sqp_damping_weight(self, q_next: np.ndarray, q_lin: np.ndarray) -> float:
        step_size = float(np.max(np.abs(q_next - q_lin)))
        return 1.0 if step_size <= SURFACE_DAMPING_THRESHOLD else 0.5

    def _evaluate_candidate(self, states: np.ndarray, slack_tolerance: float) -> tuple[bool, ...]:
        return (self._penetrates(states), self._violates_surface(states, slack_tolerance))

    def _validate_refined_solution(self, states: np.ndarray, slack_tolerance: float) -> None:
        if self._violates_surface(states, slack_tolerance):
            raise RuntimeError("The projection leaves the surface.")
