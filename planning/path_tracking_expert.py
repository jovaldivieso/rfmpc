"""Unified path-tracking expert planner parameterized by a ``PathGenerator`` strategy."""

from __future__ import annotations

import numpy as np

from planning.expert_config import ExpertConfig
from planning.path_generator import PathGenerator
from planning.plan import Plan
from planning.planner import Planner
from planning.planner_solve_error import PlannerSolveError
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from planning.timing.timed_path_progress import TimedPathProgress
from systems.triple_integrator_base import TripleIntegratorBase


class PathTrackingExpert(Planner):
    """Unified 3rd-order timed-path tracking + receding-horizon lookahead + safety/surface projection expert.

    Delegates raw geometric waypoint generation and collision/surface-body safety prefix checks to a ``PathGenerator``
    strategy while owning state-aware TOPP lookahead, goal-set braking hold, reference trimming, and
    ``TrajectoryProjector`` execution in a single implementation.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        config: ExpertConfig,
        projection: ProjectionConfig,
        generator: PathGenerator,
    ) -> None:
        self.sim = simulator
        self.config = config
        self._generator = generator
        self._tracker = TrajectoryProjector(simulator, projection, horizon=config.horizon)
        self._progress: TimedPathProgress | None = None
        self._paths = self._replans = self._path_failures = self._trimmed_labels = self._goal_labels = self._blocked_replans = 0

    def reset(self) -> None:
        self._progress = None
        self._tracker.reset()

    @property
    def statistics(self) -> dict[str, int]:
        """Cumulative planning, replanning, failure, trimming, and goal-blend counters."""
        prefix = self._generator.path_stat_prefix
        return {
            f"{prefix}_paths": self._paths,
            f"{prefix}_replans": self._replans,
            "blocked_replans": self._blocked_replans,
            f"{prefix}_path_failures": self._path_failures,
            "trimmed_labels": self._trimmed_labels,
            "goal_labels": self._goal_labels,
        }

    def plan(self, observation: np.ndarray) -> Plan:
        goal = np.asarray(observation[: self.sim.goal_dim], dtype=float)
        state = np.asarray(self.sim.invert_obs(observation), dtype=float)
        q = state[: self.sim.n]
        if self.sim.goal_ratio(state, goal=goal) < 1.0:
            target = self.sim.local_goal_configuration(goal, q)
            reference = np.tile(q if target is None else target, (self.config.horizon, 1))
            self._goal_labels += 1
        else:
            reference = self._path_reference(observation, state, goal)
        reference = self._trimmed(reference, q)
        self._tracker.begin_tick()
        projection = self._tracker.project(state, reference)
        return Plan(positions=projection.positions, actions=projection.actions, is_fallback=projection.is_fallback)

    def _path_reference(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The positions ``(H, n)`` of the next control periods along the path, replanned if missing or left behind."""
        q = state[: self.sim.n]
        planned = self._progress is None or self._progress.distance(q) > self.config.replan_distance
        if planned:
            self._progress = self._new_progress(observation, state, goal)
        reference = self._progress.reference(state, self.config.horizon, self.sim.dt)
        if planned or self._generator.safe_prefix(reference) > 0:
            return reference
        try:
            progress = self._new_progress(observation, state, goal)
        except PlannerSolveError:
            return reference
        self._blocked_replans += 1
        self._progress = progress
        return progress.reference(state, self.config.horizon, self.sim.dt)

    def _new_progress(self, observation: np.ndarray, state: np.ndarray, goal: np.ndarray) -> TimedPathProgress:
        self._replans += int(self._progress is not None)
        try:
            waypoints = self._generator.generate_waypoints(observation, state, goal)
            progress = TimedPathProgress(
                waypoints,
                self.sim,
                self.config,
                initial_state=state,
                geometry=self._generator.geometry,
            )
        except PlannerSolveError:
            self._path_failures += 1
            raise
        self._paths += 1
        return progress

    def _trimmed(self, reference: np.ndarray, q: np.ndarray) -> np.ndarray:
        free = self._generator.safe_prefix(reference)
        if free == len(reference):
            return reference
        self._trimmed_labels += 1
        trimmed = reference.copy()
        trimmed[free:] = reference[free - 1] if free > 0 else q
        return trimmed
