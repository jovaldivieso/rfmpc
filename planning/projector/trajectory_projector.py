from __future__ import annotations

import warnings

import numpy as np

from planning.planner_solve_error import PlannerSolveError
from planning.projector.acados_kinematic_graph import AcadosKinematicGraph
from planning.projector.graph_solution import GraphSolution
from planning.projector.linearization_strategy import LinearizationStrategy, ReferenceLinearization
from planning.projector.projection import Projection
from planning.projector.projection_config import ProjectionConfig
from planning.projector.refinement_criterion import LinearizedSlackOnlyCriterion, RefinementCriterion
from planning.projector.tracking_cost import TrackingCost
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class TrajectoryProjector:
    """
    acados projection of a reference chunk of joint positions onto the safe set (SafeFlowMPC, Oelerich et al.,
    2026): the safety filter that tracks the flow's proposal and returns the jerks that execute it.

    ``project`` takes the current state and a
    reference chunk ``q_ref`` (H, n) of the configurations of the next H control periods, and returns the safe plan that
    tracks it (``Projection``), whose first jerk is executed. Each call keeps its solution as the warm start of the next. If a
    solve fails, the previous safe solution shifted by one step is revalidated and reused (SafeFlowMPC, Theorem 2) for at
    most ``max_consecutive_fallbacks`` ticks in a row; else it raises ``PlannerSolveError``. At the start of an episode
    the safe solution (Assumption 2) is holding still, which holds when the arm is at rest and clear of the obstacles. The
    unprojected reference is never returned.

    Problem (Direct Multiple Shooting, Horizon N = H)
    -------------------------------------------------
    State & Action           x_k = [q_k, v_k, a_k] (positions, velocities, accelerations), u_k = j_k (jerks).
    Decision variables       X = [x_0 .. x_N] (nx, N + 1), U = [u_0 .. u_{N-1}] (nu, N), and (when obstacles or a
                             surface are present) slack S = [s_1 .. s_N] (num_slacks, N), one per sphere shared by its
                             free-space half-spaces plus one per arm sphere for surface clearance.
    Parameters               x_init, q_ref, and the linearized free-space half-spaces (A_coll, b_coll): at every node
                             the set of each bounding sphere built and linearized along the trajectory chosen by the
                             injected ``LinearizationStrategy`` (``ReferenceLinearization`` along ``q_ref``, or
                             ``FeasibleCandidateLinearization`` along the Theorem-2 step-2 candidate ``q_bar``),
                             together with linearized arm-body surface clearances when a surface is attached.

    Cost                     min_{X, U, S}  sum_{k=1..N} ( ||q_k - q_ref,k||^2 + w_v ||v_k||^2 + w_a ||a_k||^2 )
                                            + w_u sum_{k=0..N-1} ||u_k||^2 + beta ||[v_N, a_N]||^2 + w_1 sum(S) + w_2 ||S||_F^2
                             with the weights of ``ProjectionConfig``: the positions weigh 1 and the derivatives little, as in the
                             authors' safety filter, beta = terminal_velocity_weight (driving the horizon to rest, a soft
                             version of SafeFlowMPC's Eq. 12 so the problem stays feasible from high speed), w_1 = 10^3 and w_2 = 1.

    Constraints              x_0 = x_init
                             x_{k+1} = A_d x_k + B_d u_k                 triple integrator (``sim.discrete_dynamics_matrices``)
                             -u_max <= u_k <= u_max                      action limits, k = 0 .. N-1
                             x_lower <= x_k <= x_upper                   position, velocity, acceleration limits, k = 1 .. N
                             A_coll,k q_k + s_k >= b_coll,k,  s_k >= 0   linearized free-space half-spaces and surface
                                                                         sphere clearances, k = 1 .. N

    With ``safe=False`` the problem has neither the half-spaces nor the terminal rest: it is the tracking of the reference
    within the plant's limits alone, what a policy without safety filter executes its proposal with. Safe is on or off, with
    nothing in between: a plan is safe when it is clear of the obstacles and surface body and comes to rest.

    The task goal is not part of the problem: the projector never reads the goal of its ``simulator`` (only the dynamics,
    the limits, the obstacles, and any surface geometry), so it can share the simulator of the rollout instead of holding
    a copy of its own.

    Solver Choice (acados, SQP-RTI with HPIPM)
    ------------------------------------------
    During flow ODE integration, ``project`` is called at every Euler step, so solver latency dominates inference time.
    The triple-integrator dynamics, state/action box limits, and linearized free-space half-spaces are affine and the
    tracking + terminal-rest objective is strictly convex quadratic, so the projection is a convex QP with the stage
    structure of an optimal control problem, solved by acados with **HPIPM** (see ``AcadosKinematicGraph``).

    Every Euler step of a tick is one such solve to convergence, linearized along the injected
    ``LinearizationStrategy``; on a system with a surface the problem also holds the linearized arm-body sphere
    clearances above the surface. The rows are first-order, so a solution that still penetrates or has a slack above
    the tolerance is linearized again around itself and solved once more (``AcadosKinematicGraph.solve``); if it is
    still rejected, the projection has failed, as it does in SafeFlowMPC when the slack of its filter exceeds a
    tolerance (see above for what a failed projection does).

    Initial guess strategy
    ----------------------
    The first solve after a reset starts from the current state held still (zero actions: within the limits whatever
    the reference is, which a guess following a far-off reference, such as the flow's initial noise, is not). Within a
    control tick (the same ``x_init``; only the reference is refined between flow steps) the last solution is reused as it
    is; at a new tick the previous actions are shifted by ``tick_steps`` steps with zero jerk appended and rolled out
    dynamically from ``x_init`` (exact even when terminal rest is soft). A solve that fails is not repeated: the
    previous safe solution is the fallback (see above), as in SafeFlowMPC, whose filter keeps its last trajectory when
    the solve fails.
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
    ):
        if int(horizon) < 1:
            raise ValueError("'horizon' must be at least 1.")
        if not 1 <= int(tick_steps) <= int(horizon):
            raise ValueError("'tick_steps' must be between 1 and the horizon.")
        self.tick_steps = int(tick_steps)
        self.config = config
        self.safe = bool(safe)
        self.sim = simulator
        self.tracked_horizon = self.N = int(horizon)
        self.linearization_strategy: LinearizationStrategy = (
            ReferenceLinearization() if linearization_strategy is None else linearization_strategy
        )
        self.refinement_criterion: RefinementCriterion = (
            LinearizedSlackOnlyCriterion() if refinement_criterion is None else refinement_criterion
        )
        self._graph: AcadosKinematicGraph = self._problem()
        self.reset()

    def _problem(self) -> AcadosKinematicGraph:
        """The projection problem: the tracking cost of the config, with the rest at the end of the horizon and the
        obstacles when safe."""
        config = self.config
        cost = TrackingCost(
            config.velocity_weight, config.acceleration_weight, config.jerk_weight,
            config.terminal_velocity_weight if self.safe else 0.0,
        )
        return AcadosKinematicGraph(
            self.sim, self.N, cost, with_obstacles=self.safe, refinement_criterion=self.refinement_criterion
        )

    def is_trajectory_feasible(self, q_trajectory: np.ndarray) -> bool:
        """True if ``q_trajectory`` (H, n) satisfies all geometric constraints enforced by this projector."""
        if not self.sim.collision.trajectory_is_collision_free(q_trajectory):
            return False
        if self.sim.surface is not None and self.sim.surface_body_penetrates(q_trajectory):
            return False
        return True

    def reset(self) -> None:
        """Signals the start of a new episode: nothing of the last one is reused."""
        self._prev_X_sol: np.ndarray | None = None
        self._prev_U_sol: np.ndarray | None = None
        self._prev_x0: np.ndarray | None = None
        self._tick_requested = False
        self._consecutive_fallback_count = 0
        self._graph.reset()

    def begin_tick(self) -> None:
        """The next ``project`` call starts a new control tick even if the state is the same as in the last one: an arm that
        is held at rest has the same state tick after tick, which the state alone does not tell from the flow steps of one
        tick (calls with the same state, only the reference refined)."""
        self._tick_requested = True

    def next_chunk_guess(self) -> np.ndarray | None:
        """The previous solution's positions ``tick_steps`` control periods later (H, n), with the final ``tick_steps``
        steps rolled out dynamically under zero jerk from the terminal state; None right after a reset."""
        if self._prev_X_sol is None:
            return None
        n, k = self.sim.n, self.tick_steps
        tail = self._rollout_states(self._prev_X_sol[:, -1], np.zeros((self.sim.nu, k)))[:n, 1:]
        return np.hstack([self._prev_X_sol[:n, k + 1 :], tail]).T

    def _hold_still_guess(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stay at the current positions at rest: within the limits whatever the reference is, which a guess following
        a far-off reference (e.g. the flow's initial noise) is not, and the solver often fails from there."""
        states = np.zeros((self.sim.nx, self.N + 1))
        states[: self.sim.n, :] = x0[: self.sim.n, None]
        states[:, 0] = x0
        return states, np.zeros((self.sim.nu, self.N))

    def _rollout_states(self, x0: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll out ``actions`` ``(nu, M)`` from ``x0`` through the exact triple-integrator dynamics."""
        steps = actions.shape[1]
        states = np.zeros((self.sim.nx, steps + 1))
        states[:, 0] = x0
        for step in range(steps):
            states[:, step + 1] = self.sim.predict_next_state(states[:, step], actions[:, step])
        return states

    def _revalidate_fallback(self, x0: np.ndarray, u_guess: np.ndarray) -> np.ndarray | None:
        """The states of ``u_guess`` applied from the actual ``x0`` if they respect the limits and, with the safety filter, are
        clear of the obstacles, else None: the cached plan was only verified from the state it was solved from."""
        states = self._rollout_states(x0, u_guess)
        tolerance = 1e-6
        within_limits = np.all(states[:, 1:] >= np.asarray(self.sim.state_lower_bounds)[:, None] - tolerance) and np.all(
            states[:, 1:] <= np.asarray(self.sim.state_upper_bounds)[:, None] + tolerance
        )
        if not self.safe:
            return states if within_limits else None
        q_traj = states[: self.sim.n, 1:].T
        collision_free = self.sim.collision.trajectory_is_collision_free(q_traj)
        if not (within_limits and collision_free):
            return None
        if self.sim.surface is not None and self.sim.surface_body_penetrates(q_traj):
            return None
        return states

    def _linearize(self, x0: np.ndarray, q_ref: np.ndarray) -> None:
        """Linearize the obstacles along the reference ``q_ref`` from ``x0``, which the graph already holds."""
        self._graph.update_collision_halfspaces(q_ref)

    def _solve(self) -> GraphSolution:
        """The converged solution of the problem set, clear of obstacles and surface bodies."""
        solution = self._graph.solve()
        if self.safe and solution.penetrates:
            raise RuntimeError("The projection penetrates an obstacle.")
        return solution

    @staticmethod
    def _set_problem(graph: AcadosKinematicGraph, x0: np.ndarray, q_ref: np.ndarray, states: np.ndarray, actions: np.ndarray) -> None:
        graph.set_state(x0)
        graph.set_reference(q_ref)
        graph.set_initial(states, actions)

    def project(self, state: np.ndarray, q_ref: np.ndarray) -> Projection:
        """The plan that tracks the reference chunk ``q_ref`` (H, n) from ``state``; see the class docstring."""
        q_ref = np.asarray(q_ref, dtype=float)
        if q_ref.shape != (self.N, self.sim.n):
            raise ValueError(f"q_ref must have shape {(self.N, self.sim.n)}, got {q_ref.shape}.")
        x0 = np.asarray(state, dtype=float)
        if x0.shape != (self.sim.nx,):
            raise ValueError(f"state must have shape {(self.sim.nx,)}, got {x0.shape}.")
        # Within a control tick (same x0, only the reference refined between flow steps) the last solution is reused as
        # is; at a new tick (a new state, or ``begin_tick``) previous actions are shifted by ``tick_steps`` with zero
        # jerk appended and rolled out dynamically from x0 (SafeFlowMPC Eq. 10 & Eq. 12).
        is_new_control_tick = self._tick_requested or self._prev_x0 is None or not np.array_equal(x0, self._prev_x0)
        self._tick_requested = False
        has_prev_sol = self._prev_X_sol is not None
        if not has_prev_sol:
            state_guess, u_guess = self._hold_still_guess(x0)
        elif not is_new_control_tick:
            state_guess, u_guess = self._prev_X_sol, self._prev_U_sol
        else:
            k = self.tick_steps
            u_guess = np.hstack([self._prev_U_sol[:, k:], np.zeros((self.sim.nu, k))])
            state_guess = self._rollout_states(x0, u_guess)

        try:
            self._set_problem(self._graph, x0, q_ref, state_guess, u_guess)
            q_lin = self.linearization_strategy.select_linearization_trajectory(
                q_ref,
                state_guess,
                self.sim.n,
                is_feasible=self.is_trajectory_feasible if self.safe else None,
                tail_steps=self.tick_steps if (is_new_control_tick and has_prev_sol) else 0,
            )
            self._linearize(x0, q_lin)
            sol = self._solve()
            self._prev_X_sol = sol.states
            self._prev_U_sol = sol.actions
            self._prev_x0 = x0
            self._consecutive_fallback_count = 0
            return Projection(sol.states[: self.sim.n, 1:].T.copy(), sol.actions.T.copy(), is_fallback=False)
        except RuntimeError as exc:
            budget_left = not is_new_control_tick or self._consecutive_fallback_count < self.config.max_consecutive_fallbacks
            if budget_left:  # without a previous solution u_guess holds still
                revalidated = self._revalidate_fallback(x0, u_guess)
                if revalidated is not None:
                    warnings.warn(
                        f"TrajectoryProjector solve failed, falling back to the last known-safe trajectory: {exc}",
                        stacklevel=2,
                    )
                    self._prev_X_sol, self._prev_U_sol, self._prev_x0 = revalidated, u_guess, x0
                    self._consecutive_fallback_count += int(is_new_control_tick)
                    return Projection(revalidated[: self.sim.n, 1:].T.copy(), u_guess.T.copy(), is_fallback=True)
                self.reset()  # the cached plan no longer holds
            raise PlannerSolveError(
                f"TrajectoryProjector solve failed with no revalidated safe trajectory to fall back on: {exc}"
            ) from exc
