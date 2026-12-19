from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.flow.pooled_pairs import PooledPairs
from learning.flow.safe_pairs import PAIRS_FILE, SafePairs
from learning.flow.safe_source import (
    DEFAULT_SOURCE_ACTION_SCALE,
    PATH_SEGMENTS,
    SURFACE_FALLBACK_ACTION_SCALE,
    SURFACE_SOURCE_ACTION_SCALE,
    SafeSource,
    build_safe_source_metadata,
)
from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.manifold_factory import build_manifold_for_system
from planning.planner_solve_error import PlannerSolveError
from planning.projector.projection import Projection
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.discrete_integrator import condensed_scalar_matrices
from systems.dynamics.point_mass_system import PointMassSystem
from systems.franka.franka_system import FrankaSystem
from test.planner_fixtures import pinned_config, rest_state

HORIZON = 10
FRAMES = 5
REST_TOLERANCE = 0.1  # of the soft rest of the filter: the final velocity and acceleration of a source


def _states_and_labels(simulator: FrankaSystem, frames: int = FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Arm states at rest, each with the chunk of positions of small random jerks as its label."""
    rng = np.random.default_rng(0)
    states = np.array([rest_state(simulator) + np.concatenate([0.01 * k * np.ones(simulator.n), np.zeros(2 * simulator.n)]) for k in range(frames)])
    labels = np.array([simulator.rollout_positions(state, 0.1 * rng.uniform(-1, 1, (HORIZON, simulator.nu)) * simulator.max_action)[1:] for state in states])
    return states, labels


def _jerks_of(simulator: FrankaSystem, state: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """The jerks (H, nu) whose rollout from ``state`` has the positions ``positions`` (the dynamics are linear and alike per joint)."""
    horizon = len(positions)
    base = simulator.rollout_positions(state, np.zeros((horizon, simulator.nu)))[1:]
    response = np.zeros((horizon, horizon))
    for step in range(horizon):
        jerks = np.zeros((horizon, simulator.nu))
        jerks[step, 0] = 1.0
        response[:, step] = (simulator.rollout_positions(state, jerks)[1:] - base)[:, 0]
    return np.linalg.solve(response, positions - base)


def _assert_within_limits_and_at_rest(test: unittest.TestCase, sim: FrankaSystem, state: np.ndarray, positions: np.ndarray, rest_tolerance: float) -> None:
    """The jerks and states of the plan ``positions`` from ``state`` are within the limits and its final velocity and acceleration are small."""
    jerks = _jerks_of(sim, state, positions)
    states = sim.rollout_states(state, jerks)[1:]
    test.assertTrue(np.all(np.abs(jerks) <= sim.max_action + 1e-4))
    test.assertTrue(np.all(states <= sim.state_upper_bounds + 1e-6) and np.all(states >= sim.state_lower_bounds - 1e-6))
    test.assertLess(np.abs(states[-1, sim.n :]).max(), rest_tolerance)


class SafeSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.projection = ProjectionConfig.from_mapping(cls.config)
        cls.states, cls.labels = _states_and_labels(cls.simulator)

    def setUp(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        self.source = SafeSource(self.simulator, projector, HORIZON, seed=0)

    def _path(self, row: int = 0, index: int = 0) -> np.ndarray:
        path = self.source.build_safe_path(self.states[row], self.labels[row], index)
        self.assertIsNotNone(path)
        return path

    def _assert_a_safe_plan(self, state: np.ndarray, positions: np.ndarray, rest_tolerance: float) -> None:
        _assert_within_limits_and_at_rest(self, self.simulator, state, positions, rest_tolerance)

    def test_a_path_is_a_finite_sequence_of_chunks_from_the_source_to_the_target(self) -> None:
        path = self._path()

        self.assertEqual(path.shape, (PATH_SEGMENTS + 1, HORIZON, self.simulator.n))
        self.assertTrue(np.isfinite(path).all())

    def test_the_path_starts_at_a_source_within_the_limits_that_ends_at_rest(self) -> None:
        for index in range(3):
            with self.subTest(index=index):
                self._assert_a_safe_plan(self.states[0], self._path(0, index)[0], REST_TOLERANCE)

    def test_the_path_ends_at_the_label_made_safe(self) -> None:
        target = self._path()[-1]

        self._assert_a_safe_plan(self.states[0], target, 0.02)
        self.assertLess(np.abs(target - self.labels[0]).max(), 0.2)  # the filter tracks the label, moving it only a little

    def test_a_label_that_stays_in_place_is_its_own_target(self) -> None:
        label = np.tile(self.states[0][: self.simulator.n], (HORIZON, 1))

        target = self.source.build_safe_path(self.states[0], label, 0)[-1]

        np.testing.assert_allclose(target, label, atol=1e-3)

    def test_the_source_is_not_the_target(self) -> None:
        path = self._path()

        self.assertGreater(np.abs(path[0] - path[-1]).max(), 1e-3)

    def test_the_endpoints_are_the_filter_plans_of_a_random_chunk_and_of_the_label(self) -> None:
        real = self.source.make_safe
        plans = []

        def make_safe(state, reference):
            plans.append((reference, real(state, reference)))
            return plans[-1][1]

        with mock.patch.object(self.source, "make_safe", make_safe):
            path = self._path()

        self.assertEqual(len(plans), 2)
        np.testing.assert_array_equal(plans[1][0], self.labels[0])
        np.testing.assert_allclose(path[0], plans[0][1], atol=1e-12)
        np.testing.assert_allclose(path[-1], plans[1][1], atol=1e-12)

    def test_a_line_clear_of_obstacles_is_its_own_projection(self) -> None:
        with mock.patch.object(self.source, "make_safe", wraps=self.source.make_safe) as make_safe:
            path = self._path()

        self.assertEqual(make_safe.call_count, 2)  # the source and the target only
        for segment in range(PATH_SEGMENTS + 1):
            line = path[0] + segment / PATH_SEGMENTS * (path[-1] - path[0])
            np.testing.assert_allclose(path[segment], line, atol=1e-12)

    def test_the_same_index_gives_the_same_path_whatever_was_computed_before(self) -> None:
        first = self._path(0, 3)
        self._path(1, 7)
        again = self._path(0, 3)
        fresh_projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        fresh = SafeSource(self.simulator, fresh_projector, HORIZON, seed=0).build_safe_path(
            self.states[0], self.labels[0], 3
        )

        np.testing.assert_allclose(first, again, atol=1e-9)
        np.testing.assert_allclose(first, fresh, atol=1e-9)

    def test_different_indices_give_different_sources_for_the_same_frame(self) -> None:
        sources = [self._path(0, index)[0] for index in (0, 1)]

        self.assertGreater(np.abs(sources[0] - sources[1]).max(), 1e-3)

    def test_a_different_seed_gives_a_different_source(self) -> None:
        other_projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        other = SafeSource(self.simulator, other_projector, HORIZON, seed=1).build_safe_path(
            self.states[0], self.labels[0], 0
        )

        self.assertGreater(np.abs(other[0] - self._path(0, 0)[0]).max(), 1e-3)

    def test_the_filter_is_reset_before_each_of_its_uses(self) -> None:
        with mock.patch.object(self.source._projector, "reset", wraps=self.source._projector.reset) as reset:
            self._path()

        self.assertEqual(reset.call_count, 2)

    def test_a_failing_projection_of_the_source_or_of_the_target_gives_no_path(self) -> None:
        real_project = self.source._projector.project
        for failing_call in (0, 1):
            with self.subTest(failing_call=failing_call):
                calls = []

                def project(state, reference):
                    calls.append(None)
                    if len(calls) == failing_call + 1:
                        raise PlannerSolveError("forced failure")
                    return real_project(state, reference)

                with mock.patch.object(self.source._projector, "project", project):
                    self.assertIsNone(self.source.build_safe_path(self.states[0], self.labels[0], 0))

    def test_a_fallback_to_an_earlier_plan_counts_as_a_failed_projection(self) -> None:
        def project(state, reference):
            return Projection(np.zeros((HORIZON, self.simulator.n)), np.zeros((HORIZON, self.simulator.nu)), is_fallback=True)

        with mock.patch.object(self.source._projector, "project", project):
            self.assertIsNone(self.source.build_safe_path(self.states[0], self.labels[0], 0))

    def test_paths_stacks_float32_paths_of_consecutive_indices(self) -> None:
        paths = self.source.build_safe_paths(self.states[:3], self.labels[:3], 4)

        self.assertEqual(paths.shape, (3, PATH_SEGMENTS + 1, HORIZON, self.simulator.n))
        self.assertEqual(paths.dtype, np.float32)
        for row in range(3):
            np.testing.assert_allclose(
                paths[row], self.source.build_safe_path(self.states[row], self.labels[row], 4 + row), atol=1e-5
            )

    def test_paths_leaves_nan_where_a_frame_has_no_path(self) -> None:
        real_path = self.source.build_safe_path

        def path(state, label, index):
            return None if index == 1 else real_path(state, label, index)

        with mock.patch.object(self.source, "build_safe_path", path):
            paths = self.source.build_safe_paths(self.states[:3], self.labels[:3], 0)

        self.assertTrue(np.isnan(paths[1]).all())
        self.assertTrue(np.isfinite(paths[[0, 2]]).all())

    def test_reuse_safe_targets_skips_double_projection_for_feasible_float32_labels(self) -> None:
        jerks = 0.2 * self.simulator.max_action[None, :] * np.ones((HORIZON, self.simulator.nu))
        feasible_label = self.simulator.rollout_positions(self.states[0], jerks)[1:].astype(np.float32)
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        source_reuse = SafeSource(self.simulator, projector, HORIZON, seed=0, reuse_safe_targets=True)
        calls: list[np.ndarray] = []
        real_make_safe = source_reuse.make_safe

        def tracking_make_safe(state: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
            calls.append(reference.copy())
            return real_make_safe(state, reference)

        with mock.patch.object(source_reuse, "make_safe", side_effect=tracking_make_safe):
            path = source_reuse.build_safe_path(self.states[0], feasible_label, 0)

        self.assertIsNotNone(path)
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(path[-1], feasible_label, atol=1e-7)

    def test_reuse_safe_targets_falls_back_to_projection_when_infeasible(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        source_reuse = SafeSource(self.simulator, projector, HORIZON, seed=0, reuse_safe_targets=True)
        infeasible_label = np.tile(self.states[0][: self.simulator.n], (HORIZON, 1))
        infeasible_label[-1, 0] += 2.0
        calls: list[np.ndarray] = []
        real_make_safe = source_reuse.make_safe

        def tracking_make_safe(state: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
            calls.append(reference.copy())
            return real_make_safe(state, reference)

        with mock.patch.object(source_reuse, "make_safe", side_effect=tracking_make_safe):
            source_reuse.build_safe_path(self.states[0], infeasible_label, 0)

        self.assertGreaterEqual(len(calls), 2)

    def test_unrelated_user_warning_does_not_drop_frame(self) -> None:
        def project(state, reference):
            warnings.warn("unrelated scipy warning", UserWarning)
            return Projection(self.labels[0], np.zeros((HORIZON, self.simulator.nu)), is_fallback=False)

        with mock.patch.object(self.source._projector, "project", project), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = self.source.build_safe_path(self.states[0], self.labels[0], 0)
        self.assertIsNotNone(path)

    def test_klimits_candidate_source_respects_all_kinematic_limits_near_bounds_and_for_point_mass(self) -> None:
        n, dt = self.simulator.n, float(self.simulator.dt)
        t = np.arange(1, HORIZON + 1, dtype=float) * dt
        a_q, _, _ = condensed_scalar_matrices(HORIZON, dt)
        unit_samples = np.random.default_rng(11).uniform(-1.0, 1.0, (HORIZON, self.simulator.nu))
        q_near_upper = rest_state(self.simulator)[:n].copy()
        q_near_upper[0] = self.simulator.state_upper_bounds[0] - 0.06
        v_toward_upper = np.zeros(n)
        v_toward_upper[0] = 0.35
        near_bound_state = np.concatenate([q_near_upper, v_toward_upper, np.zeros(n)])

        positions = self.source.sample_kinematic_source(near_bound_state, unit_samples, DEFAULT_SOURCE_ACTION_SCALE)
        self.assertEqual(positions.shape, (HORIZON, n))
        self.assertTrue(np.isfinite(positions).all())
        q_free = (
            near_bound_state[:n][None, :]
            + t[:, None] * near_bound_state[n : 2 * n][None, :]
            + 0.5 * (t**2)[:, None] * near_bound_state[2 * n :][None, :]
        )
        jerks = np.linalg.solve(a_q, positions - q_free)
        states = self.simulator.rollout_states(near_bound_state, jerks)[1:]
        np.testing.assert_allclose(states[:, :n], positions, atol=1e-9)
        self.assertTrue(np.all(np.abs(jerks) <= self.simulator.max_action + 1e-4))
        self.assertTrue(np.all(states <= self.simulator.state_upper_bounds + 1e-6))
        self.assertTrue(np.all(states >= self.simulator.state_lower_bounds - 1e-6))

        # PointMassSystem has infinite position bounds: PosVelJerkLimitation must still enforce vel/acc/jerk limits.
        pm_sim = PointMassSystem({"dimension": 2, "horizon": HORIZON, "dt": 0.1})
        pm_proj = TrajectoryProjector(pm_sim, ProjectionConfig.from_mapping({"horizon": HORIZON}), horizon=HORIZON)
        pm_source = SafeSource(pm_sim, pm_proj, HORIZON, seed=5)
        pm_state = np.array([0.0, 0.0, 0.9, -0.8, 0.5, -0.5])
        pm_samples = np.random.default_rng(13).uniform(-1.0, 1.0, (HORIZON, pm_sim.nu))
        pm_positions = pm_source.sample_kinematic_source(pm_state, pm_samples, DEFAULT_SOURCE_ACTION_SCALE)
        pm_q_free = (
            pm_state[:2][None, :]
            + t[:, None] * pm_state[2:4][None, :]
            + 0.5 * (t**2)[:, None] * pm_state[4:][None, :]
        )
        pm_jerks = np.linalg.solve(a_q, pm_positions - pm_q_free)
        pm_states = pm_sim.rollout_states(pm_state, pm_jerks)[1:]
        np.testing.assert_allclose(pm_states[:, : pm_sim.n], pm_positions, atol=1e-9)
        self.assertTrue(np.all(np.abs(pm_jerks) <= pm_sim.max_action + 1e-4))
        self.assertTrue(np.all(pm_states[:, pm_sim.n :] <= pm_sim.state_upper_bounds[pm_sim.n :] + 1e-6))
        self.assertTrue(np.all(pm_states[:, pm_sim.n :] >= pm_sim.state_lower_bounds[pm_sim.n :] - 1e-6))

    def test_source_action_scale_validation_and_spread(self) -> None:
        projector = self.source._projector
        for bad_scale in (0.0, -0.1, 1.2):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(ValueError):
                    SafeSource(self.simulator, projector, HORIZON, seed=0, source_action_scale=bad_scale)
                with self.assertRaises(ValueError):
                    SafeSource(self.simulator, projector, HORIZON, seed=0, source_retry_scale=bad_scale)

        unit_samples = np.random.default_rng(7).uniform(-1.0, 1.0, (HORIZON, self.simulator.nu))
        wide = self.source.sample_kinematic_source(self.states[0], unit_samples, DEFAULT_SOURCE_ACTION_SCALE)
        narrow = self.source.sample_kinematic_source(self.states[0], unit_samples, SURFACE_SOURCE_ACTION_SCALE)
        self.assertLess(float(np.linalg.norm(narrow[-1] - self.states[0][: self.simulator.n])), float(np.linalg.norm(wide[-1] - self.states[0][: self.simulator.n])))


class SafeSourceObstacleTests(unittest.TestCase):
    """With an obstacle in the workspace, every point of the path is clear of it."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config(obstacles=[{"position": [0.55, 0.30, 0.45], "radius": 0.10}])
        cls.simulator = FrankaSystem(cls.config)
        cls.state = rest_state(cls.simulator)
        cls.reference = np.tile(cls.state[:7], (HORIZON, 1))
        projector = TrajectoryProjector(cls.simulator, ProjectionConfig.from_mapping(cls.config), horizon=HORIZON)
        cls.source = SafeSource(cls.simulator, projector, HORIZON, 0)
        cls.paths = [cls.source.build_safe_path(cls.state, cls.reference, index) for index in range(4)]

    def test_the_start_is_clear_of_the_obstacle(self) -> None:
        self.assertTrue(self.simulator.collision.is_collision_free(self.state[:7]))

    def test_paths_are_found(self) -> None:
        self.assertTrue(any(path is not None for path in self.paths))

    def test_every_point_of_every_path_is_clear_of_the_obstacle(self) -> None:
        for index, path in enumerate(self.paths):
            if path is None:
                continue
            for segment, point in enumerate(path):
                with self.subTest(index=index, segment=segment):
                    self.assertTrue(self.simulator.collision.trajectory_is_collision_free(point))

    def test_the_source_and_the_target_are_within_the_limits_and_end_at_rest(self) -> None:
        for index, path in enumerate(self.paths):
            if path is None:
                continue
            for point in (path[0], path[-1]):
                with self.subTest(index=index):
                    _assert_within_limits_and_at_rest(self, self.simulator, self.state, point, REST_TOLERANCE)


class SafeSourceCutLineTests(unittest.TestCase):
    """A small obstacle on the middle chunk of the line between two known chunks cuts some of its interior points."""

    RADIUS = 0.02

    @classmethod
    def setUpClass(cls) -> None:
        free = FrankaSystem(pinned_config())
        cls.state = rest_state(free)
        cls.source_chunk = cls._chunk(free, joint=1, amount=-1.0)
        cls.target_chunk = cls._chunk(free, joint=2, amount=1.0)
        middle = cls.source_chunk + 0.5 * (cls.target_chunk - cls.source_chunk)
        cls.obstacle = cls._obstacle_on_the_middle(free, middle)
        cls.config = pinned_config(obstacles=[{"position": cls.obstacle.tolist(), "radius": cls.RADIUS}])
        cls.simulator = FrankaSystem(cls.config)
        cls.projection = ProjectionConfig.from_mapping(cls.config)

    @classmethod
    def _chunk(cls, simulator: FrankaSystem, joint: int, amount: float) -> np.ndarray:
        """The rest state with ``joint`` moved by ``amount`` over the horizon along a smoothstep that ends at rest."""
        tau = np.arange(1, HORIZON + 1) / HORIZON
        chunk = np.tile(cls.state[: simulator.n], (HORIZON, 1))
        chunk[:, joint] += amount * (3 * tau**2 - 2 * tau**3)
        return chunk

    @classmethod
    def _obstacle_on_the_middle(cls, simulator: FrankaSystem, middle: np.ndarray) -> np.ndarray:
        """The centre of the bounding sphere of the last row of ``middle`` that stays farthest from the start, the source and the target."""
        centers, _, radii = simulator.collision_spheres(middle[-1])
        others = [simulator.collision_spheres(cls.state[: simulator.n])[0][None]]
        for chunk in (cls.source_chunk, cls.target_chunk):
            others.append(simulator.collision_spheres_along(chunk)[0])
        others = np.concatenate(others)  # (rows, S, 3)
        clearance = [
            (np.linalg.norm(others - center, axis=-1) - radii[None] - cls.RADIUS).min() for center in centers
        ]
        return centers[int(np.argmax(clearance))]

    def setUp(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        self.source = SafeSource(self.simulator, projector, HORIZON, seed=0)
        self.label = self.target_chunk
        self.lines = [self.source_chunk + k / PATH_SEGMENTS * (self.target_chunk - self.source_chunk) for k in range(1, PATH_SEGMENTS)]
        self.cut = [not self.simulator.collision.trajectory_is_collision_free(line) for line in self.lines]

    def test_the_start_the_source_and_the_target_are_clear_of_the_obstacle(self) -> None:
        collision = self.simulator.collision

        self.assertTrue(collision.is_collision_free(self.state[:7]))
        self.assertTrue(collision.trajectory_is_collision_free(self.source_chunk))
        self.assertTrue(collision.trajectory_is_collision_free(self.target_chunk))

    def test_some_interior_points_of_the_line_are_cut_and_some_are_not(self) -> None:
        self.assertTrue(self.cut[PATH_SEGMENTS // 2 - 1])
        self.assertTrue(any(self.cut) and not all(self.cut))

    def _make_safe_of(self, replacement: np.ndarray | None):
        """A stand-in of ``_make_safe``: the known source, then the known target, then ``replacement`` for each projected point."""
        calls = []

        def make_safe(state, reference):
            calls.append((state, reference))
            if len(calls) == 1:
                return self.source_chunk
            if len(calls) == 2:
                return self.target_chunk
            return replacement

        return make_safe, calls

    def test_each_cut_point_is_projected_once_and_the_others_are_kept(self) -> None:
        replacement = self.source_chunk + 0.1
        make_safe, calls = self._make_safe_of(replacement)

        with mock.patch.object(self.source, "make_safe", side_effect=make_safe):
            path = self.source.build_safe_path(self.state, self.label, 0)

        self.assertIsNotNone(path)
        self.assertEqual(len(calls), 2 + sum(self.cut))
        projected = iter(calls[2:])
        np.testing.assert_array_equal(path[0], self.source_chunk)
        np.testing.assert_array_equal(path[-1], self.target_chunk)
        for segment, (line, cut) in enumerate(zip(self.lines, self.cut), start=1):
            with self.subTest(segment=segment, cut=cut):
                if cut:
                    state, reference = next(projected)
                    np.testing.assert_array_equal(state, self.state)
                    np.testing.assert_array_equal(reference, line)
                    np.testing.assert_array_equal(path[segment], replacement)
                else:
                    np.testing.assert_allclose(path[segment], line, atol=1e-12)

    def test_a_cut_point_whose_projection_fails_gives_no_path(self) -> None:
        make_safe, _ = self._make_safe_of(None)

        with mock.patch.object(self.source, "make_safe", side_effect=make_safe):
            self.assertIsNone(self.source.build_safe_path(self.state, self.label, 0))

    def _path_with_failing_filter(self, failure) -> np.ndarray | None:
        """The path when the filter returns the known source and target and then ``failure`` on any cut point."""
        plans = iter([self.source_chunk, self.target_chunk])

        def project(state, reference):
            try:
                positions = next(plans)
            except StopIteration:
                return failure()
            return Projection(positions, np.zeros((HORIZON, self.simulator.nu)))

        with mock.patch.object(self.source._projector, "project", project):
            return self.source.build_safe_path(self.state, self.label, 0)

    def test_reuse_safe_targets_projects_unsafe_target_that_hits_obstacle(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=HORIZON)
        source_reuse = SafeSource(
            self.simulator, projector, HORIZON, seed=0, reuse_safe_targets=True
        )
        middle = self.source_chunk + 0.5 * (self.target_chunk - self.source_chunk)
        self.assertFalse(self.simulator.collision.trajectory_is_collision_free(middle))
        calls: list[int] = []

        def fake_make_safe(state: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
            calls.append(len(calls))
            return self.source_chunk if len(calls) == 1 else self.target_chunk

        with mock.patch.object(source_reuse, "make_safe", side_effect=fake_make_safe):
            path = source_reuse.build_safe_path(self.state, middle, 0)

        self.assertIsNotNone(path)
        self.assertGreaterEqual(len(calls), 2)  # unsafe middle label could not bypass _make_safe

    def test_a_solve_error_on_a_cut_point_gives_no_path(self) -> None:
        def failure():
            raise PlannerSolveError("forced failure")

        self.assertIsNone(self._path_with_failing_filter(failure))

    def test_a_fallback_warning_on_a_cut_point_gives_no_path(self) -> None:
        def failure():
            return Projection(self.source_chunk, np.zeros((HORIZON, self.simulator.nu)), is_fallback=True)

        self.assertIsNone(self._path_with_failing_filter(failure))

    def test_surface_safe_source_allows_off_surface_chunk_while_blocking_body_penetration(self) -> None:
        from planning.config import load_and_validate_system_config

        wipe_cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml"))
        surf_sim = FrankaSystem(wipe_cfg)
        assert surf_sim.surface is not None
        surf_horizon = 16
        projector = TrajectoryProjector(surf_sim, ProjectionConfig.from_mapping(wipe_cfg), horizon=surf_horizon)
        source = SafeSource(
            surf_sim,
            projector,
            surf_horizon,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
        )
        q0 = rest_state(surf_sim)[: surf_sim.n]
        tcp0, _, jp0, _ = surf_sim.tcp_kinematics_along(q0[None])
        _, n0 = surf_sim.surface.compute_signed_distance_and_normal(tcp0[0])
        dq_away = np.linalg.lstsq(jp0[0], n0, rcond=None)[0]
        dq_away /= max(float(np.linalg.norm(dq_away)), 1e-6)
        # Chunk floating in free air well off the glass is accepted by the safety-only projector.
        off_surface = np.tile(q0, (surf_horizon, 1)) + np.linspace(0.05, 0.25, surf_horizon)[:, None] * dq_away[None, :]
        self.assertTrue(source._is_trajectory_within_safety_tolerance(off_surface))
        # A chunk whose TCP or arm spheres penetrate the glass is still rejected.
        penetrating = np.tile(q0, (surf_horizon, 1)) - np.linspace(0.4, 1.3, surf_horizon)[:, None] * dq_away[None, :]
        self.assertFalse(source._is_trajectory_within_safety_tolerance(penetrating))


class SafePairsTests(unittest.TestCase):
    N = 3

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.calls: list[tuple[int, int]] = []

    def _paths_of(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        """Paths whose value is 10 times the index of their frame plus the segment."""
        self.calls.append((first_index, len(states)))
        values = 10.0 * (first_index + np.arange(len(states), dtype=np.float32))[:, None] + np.arange(PATH_SEGMENTS + 1, dtype=np.float32)
        return np.broadcast_to(values[:, :, None, None], (len(states), PATH_SEGMENTS + 1, HORIZON, self.N)).copy()

    @staticmethod
    def _load_of(total: int):
        """The loader of a dataset of ``total`` frames: the states and labels of the frames from ``start`` on."""
        return lambda start: (np.zeros((total - start, 4)), np.zeros((total - start, HORIZON, 3)))

    META = {"seed": 7}

    def test_a_new_folder_has_no_paths(self) -> None:
        pairs = SafePairs(self.root, HORIZON, self.N, metadata=self.META)

        self.assertEqual(len(pairs), 0)
        self.assertEqual(pairs.paths.shape, (0, PATH_SEGMENTS + 1, HORIZON, self.N))

    def test_update_computes_the_frames_and_keeps_them_in_the_dataset_folder(self) -> None:
        pairs = SafePairs(self.root, HORIZON, self.N, metadata=self.META)

        computed = pairs.update(4, self._load_of(4), self._paths_of)

        self.assertEqual(computed, 4)
        self.assertEqual(len(pairs), 4)
        self.assertTrue((self.root / PAIRS_FILE).is_file())
        reloaded = SafePairs(self.root, HORIZON, self.N, metadata=self.META)
        np.testing.assert_array_equal(reloaded.paths, pairs.paths)
        np.testing.assert_array_equal(reloaded.paths[:, 0, 0, 0], [0, 10, 20, 30])

    def test_an_update_computes_only_the_frames_beyond_the_ones_kept(self) -> None:
        SafePairs(self.root, HORIZON, self.N, metadata=self.META).update(4, self._load_of(4), self._paths_of)
        self.calls.clear()
        pairs = SafePairs(self.root, HORIZON, self.N, metadata=self.META)

        computed = pairs.update(6, self._load_of(6), self._paths_of)

        self.assertEqual(computed, 2)
        self.assertEqual(self.calls, [(4, 2)])  # the frames from index 4 on, numbered from 4
        np.testing.assert_array_equal(pairs.paths[:, 0, 0, 0], [0, 10, 20, 30, 40, 50])
        np.testing.assert_array_equal(SafePairs(self.root, HORIZON, self.N, metadata=self.META).paths[:, 0, 0, 0], [0, 10, 20, 30, 40, 50])

    def test_an_update_of_a_dataset_that_has_not_grown_computes_nothing(self) -> None:
        pairs = SafePairs(self.root, HORIZON, self.N, metadata=self.META)
        pairs.update(4, self._load_of(4), self._paths_of)
        self.calls.clear()

        self.assertEqual(pairs.update(4, self._load_of(4), self._paths_of), 0)
        self.assertEqual(self.calls, [])

    def test_a_dataset_with_fewer_frames_than_the_paths_kept_is_rejected(self) -> None:
        pairs = SafePairs(self.root, HORIZON, self.N, metadata=self.META)
        pairs.update(4, self._load_of(4), self._paths_of)

        with self.assertRaises(ValueError):
            pairs.update(3, self._load_of(3), self._paths_of)

    def test_stored_paths_of_another_shape_are_rejected(self) -> None:
        SafePairs(self.root, HORIZON, self.N, metadata=self.META).update(2, self._load_of(2), self._paths_of)

        with self.assertRaises(ValueError):
            SafePairs(self.root, HORIZON + 1, self.N, metadata=self.META)
        with self.assertRaises(ValueError):
            SafePairs(self.root, HORIZON, self.N + 1, metadata=self.META)

    def test_metadata_mismatch_raises_and_matching_reloads(self) -> None:
        meta = {"seed": 7}
        SafePairs(self.root, HORIZON, self.N, metadata=meta).update(2, self._load_of(2), self._paths_of)

        reloaded = SafePairs(self.root, HORIZON, self.N, metadata=meta)
        self.assertEqual(len(reloaded), 2)
        with self.assertRaises(ValueError):
            SafePairs(self.root, HORIZON, self.N, metadata={"seed": 8})

    def test_custom_num_segments_and_manifold_metadata_isolation(self) -> None:
        wipe_cfg = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml")
        from planning.config import load_and_validate_system_config

        from learning.flow.safe_path_strategy import RiemannianGeodesicPathStrategy

        wipe_sim = FrankaSystem(load_and_validate_system_config(wipe_cfg))
        manifold = build_manifold_for_system(wipe_sim)
        meta = build_safe_source_metadata(
            7, SURFACE_SOURCE_ACTION_SCALE, SURFACE_FALLBACK_ACTION_SCALE, path_strategy=RiemannianGeodesicPathStrategy(manifold)
        )
        self.assertEqual(meta["path_construction"], "pure_geodesic")

        pairs = SafePairs(self.root, HORIZON, self.N, metadata=meta, num_segments=GEODESIC_SEGMENTS)
        self.assertEqual(pairs.paths.shape, (0, GEODESIC_SEGMENTS + 1, HORIZON, self.N))
        geo_vals = np.zeros((2, GEODESIC_SEGMENTS + 1, HORIZON, self.N), dtype=np.float32)
        pairs.update(2, self._load_of(2), lambda states, labels, first_index: geo_vals)
        reloaded = SafePairs(self.root, HORIZON, self.N, metadata=meta, num_segments=GEODESIC_SEGMENTS)
        self.assertEqual(reloaded.paths.shape, (2, GEODESIC_SEGMENTS + 1, HORIZON, self.N))
        stale_meta = dict(meta)
        stale_meta["path_construction"] = "geodesic_then_safe"
        with self.assertRaises(ValueError):
            SafePairs(self.root, HORIZON, self.N, metadata=stale_meta, num_segments=GEODESIC_SEGMENTS)
        with self.assertRaises(ValueError):
            SafePairs(
                self.root,
                HORIZON,
                self.N,
                metadata=build_safe_source_metadata(7, SURFACE_SOURCE_ACTION_SCALE, SURFACE_FALLBACK_ACTION_SCALE),
                num_segments=PATH_SEGMENTS,
            )


class PooledPairsTests(unittest.TestCase):
    def test_the_paths_of_the_pool_equal_the_serial_ones_chunk_by_chunk(self) -> None:
        config = pinned_config()
        simulator = FrankaSystem(config)
        states, labels = _states_and_labels(simulator, frames=3)
        projector = TrajectoryProjector(simulator, ProjectionConfig.from_mapping(config), horizon=HORIZON)
        serial = SafeSource(simulator, projector, HORIZON, seed=3).build_safe_paths(states, labels, 6)

        with mock.patch.object(PooledPairs, "CHUNK", 2), PooledPairs(config, HORIZON, 3, workers=2) as pooled:
            with contextlib.redirect_stdout(io.StringIO()):
                paths = pooled(states, labels, 6)

        self.assertEqual(paths.shape, (3, PATH_SEGMENTS + 1, HORIZON, simulator.n))
        self.assertTrue(np.isfinite(serial).any())
        np.testing.assert_allclose(paths, serial, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
