from __future__ import annotations

from collections.abc import Callable

import numpy as np
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou

from planning.planner import goal_configurations
from planning.planner_solve_error import PlannerSolveError
from planning.planners.expert_config import ExpertConfig
from planning.planners.path_generator import PathGenerator
from planning.timing.blended_path import BlendedPath
from planning.timing.path_geometry import PathGeometry
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


def initialize_ompl(seed: int, log_level: ou.LogLevel = ou.LogLevel.LOG_ERROR) -> None:
    """Set OMPL's process-wide random seed and log level.

    OMPL keeps both globally, and accepts its seed only before its generator is first used (a later call prints an
    error and keeps the old seed). Call this once, at the entry point of the application (or of a worker process),
    before any planner is built: ``OmplPathGenerator`` itself does not touch OMPL's global state.
    """
    ou.setLogLevel(log_level)
    ou.RNG.setSeed(int(seed))


# Fraction of the largest joint range between two validity checks along a motion, fine enough that no motion penetrates an
# obstacle between two checks
VALIDITY_RESOLUTION = 0.001
# Largest joint-space step [rad] between the configurations the end effector's path length is summed over
LENGTH_STEP = 0.05


class OmplPathGenerator(PathGenerator):
    """Global joint-space path planner: a path from a configuration to the goal configuration (OMPL RRT-Connect).

    Provides the shared template method (``path`` / ``generate_waypoints``) for validating start and goal
    configurations, sorting IK candidates, connecting via OMPL RRT-Connect + ``PathSimplifier``, and scoring
    candidates. Subclasses customize feasibility, endpoint projection, direct-chord shortcuts, and candidate
    postprocessing.
    """

    _error_prefix = "OMPL"

    def __init__(self, simulator: TripleIntegratorBase, config: ExpertConfig) -> None:
        super().__init__(simulator)
        self.timeout = config.ompl_timeout
        self.candidates = config.ompl_candidates
        self._max_deviation = config.path_max_deviation

    @property
    def path_stat_prefix(self) -> str:
        return "ompl"

    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        return BlendedPath(waypoints, self._max_deviation)

    def generate_waypoints(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        del state
        return self.path(observation, goal)

    # --- template hooks --------------------------------------------------------

    def _is_clear(self, q: np.ndarray) -> bool:
        return not self.sim.collision.obstacles or self.sim.collision.is_collision_free(q)

    def _clear_error_detail(self) -> str:
        return "in collision"

    def _prepare_endpoint(self, q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        del lower, upper
        return q

    def _goal_sort_key(self, q_start: np.ndarray) -> Callable[[np.ndarray], float]:
        return lambda q_g: float(np.linalg.norm(q_g - q_start))

    def _try_direct_paths(
        self, q_start: np.ndarray, valid_goals: list[np.ndarray], lower: np.ndarray, upper: np.ndarray
    ) -> list[np.ndarray]:
        del q_start, valid_goals, lower, upper
        return []

    def _postprocess_candidate(self, path: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        del lower, upper
        return path

    def _score_path(self, path: np.ndarray) -> float:
        return self._end_effector_length(path)

    # --- shared OMPL helpers ---------------------------------------------------

    def _validate_configuration(
        self, q: np.ndarray, lower: np.ndarray, upper: np.ndarray, role: str
    ) -> str | None:
        prefix = self._error_prefix
        if np.any(q < lower) or np.any(q > upper):
            return f"{prefix}: the {role} configuration is out of bounds."
        if not self.sim.in_workspace(q):
            return f"{prefix}: the {role} configuration is outside the workspace."
        if not self._is_clear(q):
            return f"{prefix}: the {role} configuration is {self._clear_error_detail()}."
        return None

    def _validate_start_and_goals(
        self, q_start: np.ndarray, goal: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        prefix = self._error_prefix
        start_error = self._validate_configuration(q_start, lower, upper, "start")
        if start_error is not None:
            raise PlannerSolveError(start_error)
        q_start_plan = self._prepare_endpoint(q_start, lower, upper)
        if not np.array_equal(q_start_plan, q_start):
            projected_start_error = self._validate_configuration(q_start_plan, lower, upper, "projected start")
            if projected_start_error is not None:
                raise PlannerSolveError(projected_start_error)

        raw_goals = goal_configurations(self.sim, goal, q_start)
        valid_goals: list[np.ndarray] = []
        rejection: str | None = None
        for q_goal in raw_goals:
            goal_error = self._validate_configuration(q_goal, lower, upper, "goal")
            if goal_error is not None:
                rejection = rejection or goal_error
                continue
            try:
                q_goal_plan = self._prepare_endpoint(q_goal, lower, upper)
            except PlannerSolveError as exc:
                rejection = rejection or str(exc)
                continue
            if not np.array_equal(q_goal_plan, q_goal):
                projected_goal_error = self._validate_configuration(q_goal_plan, lower, upper, "projected goal")
                if projected_goal_error is not None:
                    rejection = rejection or projected_goal_error
                    continue
            valid_goals.append(q_goal_plan)
        if not valid_goals:
            raise PlannerSolveError(rejection or f"{prefix}: no valid goal configuration found.")
        valid_goals.sort(key=self._goal_sort_key(q_start))
        return q_start_plan, valid_goals

    def _build_bounded_space(self, lower: np.ndarray, upper: np.ndarray) -> ob.RealVectorStateSpace:
        space = ob.RealVectorStateSpace(self.n_joints)
        bounds = ob.RealVectorBounds(self.n_joints)
        for joint in range(self.n_joints):
            bounds.setLow(joint, float(lower[joint]))
            bounds.setHigh(joint, float(upper[joint]))
        space.setBounds(bounds)
        return space

    def _solve_rrt_connect(
        self, space_information: ob.SpaceInformation, problem: ob.ProblemDefinition, timeout_message: str
    ) -> og.PathGeometric:
        planner = og.RRTConnect(space_information)
        planner.setProblemDefinition(problem)
        planner.setup()
        planner.solve(self.timeout)
        if not problem.hasExactSolution():
            raise PlannerSolveError(timeout_message)
        path = problem.getSolutionPath()
        og.PathSimplifier(space_information).simplifyMax(path)
        return path

    def path(self, observation: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
        """Return ``(M, n)`` waypoints from the observed configuration to a valid goal IK configuration."""
        q_start = np.asarray(self.sim.invert_obs(observation), dtype=float)[: self.n_joints]
        target_goal = observation[: self.sim.goal_dim] if goal is None else goal
        lower, upper = self.sim.path_lower, self.sim.path_upper
        q_start_plan, valid_goals = self._validate_start_and_goals(q_start, target_goal, lower, upper)

        direct_paths = self._try_direct_paths(q_start_plan, valid_goals, lower, upper)
        if direct_paths:
            best = min(direct_paths, key=self._score_path)
            best[0] = q_start
            return best

        paths: list[np.ndarray] = []
        failure: PlannerSolveError | None = None
        for _ in range(self.candidates):
            try:
                raw_path = self._connect(q_start_plan, valid_goals, lower, upper)
                paths.append(self._postprocess_candidate(raw_path, lower, upper))
            except PlannerSolveError as exc:
                failure = exc
        if not paths:
            assert failure is not None
            raise failure
        best = min(paths, key=self._score_path)
        best[0] = q_start
        return best

    def _end_effector_length(self, path: np.ndarray) -> float:
        """The length of the path the end effector travels along the straight joint-space motions between the waypoints, summed
        over configurations at most ``LENGTH_STEP`` apart."""
        configurations = [path[:1]]
        for start, end in zip(path[:-1], path[1:]):
            steps = max(int(np.ceil(np.linalg.norm(end - start) / LENGTH_STEP)), 1)
            configurations.append(start + np.linspace(0.0, 1.0, steps + 1)[1:, None] * (end - start))
        positions = np.array([self.sim.tcp_position(q) for q in np.concatenate(configurations)])
        return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())

    def _state(self, space_information: ob.SpaceInformation, q: np.ndarray) -> ob.State:
        state = space_information.allocState()
        for joint in range(self.n_joints):
            state[joint] = float(q[joint])
        return state

    def _connect(self, q_start: np.ndarray, goals: list[np.ndarray], lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """RRT-Connect from the start to any of the goal configurations: the waypoints of the simplified path."""
        space = self._build_bounded_space(lower, upper)
        space_information = ob.SpaceInformation(space)
        has_obstacles = bool(self.sim.collision.obstacles)

        def is_valid(state: ob.State) -> bool:
            if not space_information.satisfiesBounds(state):
                return False
            q = np.array([state[joint] for joint in range(self.n_joints)], dtype=float)
            return self.sim.in_workspace(q) and (not has_obstacles or self.sim.collision.is_collision_free(q))

        space_information.setStateValidityChecker(is_valid)
        space_information.setStateValidityCheckingResolution(VALIDITY_RESOLUTION)
        space_information.setup()

        problem = ob.ProblemDefinition(space_information)
        problem.addStartState(self._state(space_information, q_start))
        goal_states = ob.GoalStates(space_information)
        for q in goals:
            goal_states.addState(self._state(space_information, q))
        problem.setGoal(goal_states)
        path = self._solve_rrt_connect(
            space_information,
            problem,
            f"OMPL: RRT-Connect found no path to the goal pose within {self.timeout} s.",
        )
        return np.array(
            [[path.getState(index)[joint] for joint in range(self.n_joints)] for index in range(path.getStateCount())]
        )
