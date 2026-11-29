from __future__ import annotations

import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
from scipy.interpolate import CubicSpline

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from planning.timing.blended_path import BlendedPath
from planning.timing.spline_path import SplinePath
from planning.timing.timed_path import TimedPath
from planning.timing.trajectory_error import TrajectoryError

VELOCITY_LIMITS = 0.8 * np.array([2.1, 2.1, 2.1, 2.1, 2.6, 2.6, 2.6])
ACCELERATION_LIMITS = 0.7 * np.array([3.75, 3.75, 3.75, 3.75, 5.0, 5.0, 5.0])
JERK_LIMITS = 0.8 * np.array([15.0, 15.0, 15.0, 15.0, 20.0, 20.0, 20.0])
CORNER_PATH = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])


def _distance_to_polyline(point: np.ndarray, waypoints: np.ndarray) -> float:
    best = math.inf
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        direction = end - start
        fraction = np.clip((point - start) @ direction / (direction @ direction), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(point - (start + fraction * direction))))
    return best


def _samples(path: BlendedPath | SplinePath, count: int = 2000) -> np.ndarray:
    return path.evaluate_path_derivatives(np.linspace(0.0, path.length, count)).q


def _derivs_at(path: BlendedPath | SplinePath, s: float, side: str = "right"):
    d = path.evaluate_path_derivatives(np.array([s]), side=side)
    return d.q[0], d.dq_ds[0], d.d2q_ds2[0], d.d3q_ds3[0]


def _finite_differences(
    timed: TimedPath, step: float = 0.005
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Positions, velocities, accelerations, and jerks of ``timed`` on a grid of ``step`` seconds."""
    positions = timed.evaluate_positions(np.arange(0.0, timed.duration + 3.0 * step, step))
    velocities = np.diff(positions, axis=0) / step
    accelerations = np.diff(velocities, axis=0) / step
    jerks = np.diff(accelerations, axis=0) / step
    return positions, velocities, accelerations, jerks


class BlendedPathTests(unittest.TestCase):
    def test_the_path_starts_and_ends_at_the_waypoints(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)

        np.testing.assert_allclose(_derivs_at(path, 0.0)[0], CORNER_PATH[0], atol=1e-9)
        np.testing.assert_allclose(_derivs_at(path, path.length)[0], CORNER_PATH[-1], atol=1e-9)

    def test_the_blend_stays_within_the_maximum_deviation_of_every_corner(self) -> None:
        for max_deviation in (0.02, 0.1, 0.3):
            with self.subTest(max_deviation=max_deviation):
                path = BlendedPath(CORNER_PATH, max_deviation)
                samples = _samples(path, 20000)

                for corner in CORNER_PATH[1:-1]:
                    nearest = np.linalg.norm(samples - corner, axis=1).min()
                    self.assertLessEqual(nearest, max_deviation + 1e-4)
                    self.assertGreater(nearest, 0.0)

    def test_the_blend_cuts_a_corner_by_exactly_the_maximum_deviation_when_the_lines_are_long_enough(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)

        distance = np.linalg.norm(_samples(path, 20000) - CORNER_PATH[1], axis=1).min()

        self.assertAlmostEqual(distance, 0.1, places=4)

    def test_the_blended_path_stays_within_the_maximum_deviation_of_the_polyline(self) -> None:
        rng = np.random.default_rng(1)
        waypoints = rng.uniform(-1.0, 1.0, (6, 7))
        max_deviation = 0.05

        samples = _samples(BlendedPath(waypoints, max_deviation), 800)

        self.assertLessEqual(max(_distance_to_polyline(point, waypoints) for point in samples), max_deviation + 1e-9)

    def test_the_blend_is_shorter_than_the_polyline_and_longer_than_the_straight_line(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)

        polyline = float(np.linalg.norm(np.diff(CORNER_PATH, axis=0), axis=1).sum())
        curve_length = float(np.linalg.norm(np.diff(_samples(path, 4000), axis=0), axis=1).sum())

        self.assertAlmostEqual(path.length, polyline, places=12)
        self.assertLess(curve_length, polyline)
        self.assertGreater(curve_length, np.linalg.norm(CORNER_PATH[-1] - CORNER_PATH[0]))

    def test_derivatives_match_finite_differences_and_curvature_is_continuous_everywhere(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)
        step = 1e-5
        grid = np.linspace(step, path.length - step, 2500)

        # C² continuity: both first derivative q'(s) and second derivative q''(s) must have no jumps across joins.
        d_s = path.evaluate_path_derivatives(grid)
        d_next = path.evaluate_path_derivatives(grid + step)
        q1_jumps = np.linalg.norm(d_next.dq_ds - d_s.dq_ds, axis=1)
        q2_jumps = np.linalg.norm(d_next.d2q_ds2 - d_s.d2q_ds2, axis=1)
        max_q2 = float(np.linalg.norm(d_s.d2q_ds2, axis=1).max())
        max_q3 = float(np.linalg.norm(d_s.d3q_ds3, axis=1).max())
        self.assertLessEqual(float(q1_jumps.max()), 1.5 * step * max_q2)
        self.assertLessEqual(float(q2_jumps.max()), 1.5 * step * max_q3)

        # Zero curvature on straight line segments and matching finite differences away from blend midpoints.
        np.testing.assert_array_equal(_derivs_at(path, 0.2)[2], 0.0)
        for s in (0.3, 0.85, 1.05, 1.8, path.length - 0.2):
            d_plus = _derivs_at(path, s + step)
            d_minus = _derivs_at(path, s - step)
            d_cur = _derivs_at(path, s)
            fd_q1 = (d_plus[0] - d_minus[0]) / (2.0 * step)
            fd_q2 = (d_plus[1] - d_minus[1]) / (2.0 * step)
            np.testing.assert_allclose(fd_q1, d_cur[1], atol=1e-6)
            np.testing.assert_allclose(fd_q2, d_cur[2], atol=1e-4)

    def test_collinear_waypoints_need_no_blend(self) -> None:
        waypoints = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])

        path = BlendedPath(waypoints, 0.1)

        self.assertAlmostEqual(path.length, 4.0 * math.sqrt(2.0), places=9)
        for s in np.linspace(0.0, path.length, 20):
            q, _, q2, _ = _derivs_at(path, float(s))
            np.testing.assert_array_equal(q2, 0.0)
            self.assertLessEqual(_distance_to_polyline(q, waypoints), 1e-9)

    def test_a_two_waypoint_path_is_the_straight_line(self) -> None:
        path = BlendedPath(np.array([[0.0, 0.0], [3.0, 4.0]]), 0.1)

        self.assertAlmostEqual(path.length, 5.0, places=9)
        np.testing.assert_allclose(_derivs_at(path, 2.5)[0], [1.5, 2.0], atol=1e-9)
        np.testing.assert_allclose(_derivs_at(path, 1.0)[1], [0.6, 0.8], atol=1e-9)

    def test_a_blend_is_limited_by_the_half_of_a_short_segment(self) -> None:
        waypoints = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.1], [2.0, 0.1]])

        path = BlendedPath(waypoints, 1.0)

        samples = _samples(path)
        self.assertLessEqual(max(_distance_to_polyline(point, waypoints) for point in samples), 0.1 + 1e-9)
        np.testing.assert_allclose(_derivs_at(path, path.length)[0], waypoints[-1], atol=1e-9)

    def test_duplicate_waypoints_are_dropped(self) -> None:
        with_duplicates = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

        path = BlendedPath(with_duplicates, 0.1)

        self.assertAlmostEqual(path.length, BlendedPath(with_duplicates[[0, 2, 4]], 0.1).length, places=12)

    def test_a_start_equal_to_the_goal_is_no_path(self) -> None:
        with self.assertRaises(ValueError):
            BlendedPath(np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]), 0.1)

    def test_invalid_input_raises_value_error(self) -> None:
        for waypoints, max_deviation in (
            (np.zeros((1, 3)), 0.1),
            (np.zeros(3), 0.1),
            (np.array([[0.0, 0.0], [1.0, 0.0]]), 0.0),
            (np.array([[0.0, 0.0], [1.0, 0.0]]), -0.1),
            (np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]), 0.1),
        ):
            with self.subTest(waypoints=waypoints.tolist(), max_deviation=max_deviation), self.assertRaises(ValueError):
                BlendedPath(waypoints, max_deviation)


class SplinePathTests(unittest.TestCase):
    def test_interpolates_waypoints_exactly_with_c2_derivatives(self) -> None:
        knots = np.linspace(0.0, 1.0, 4)
        ctrl = np.array([[0.0, 0.0, 0.0], [0.4, 0.2, -0.1], [0.9, -0.3, 0.2], [1.2, 0.1, 0.5]])
        waypoints = CubicSpline(knots, ctrl)(np.linspace(0.0, 1.0, 20))

        path = SplinePath(waypoints)

        np.testing.assert_allclose(_derivs_at(path, 0.0)[0], waypoints[0], atol=1e-12)
        np.testing.assert_allclose(_derivs_at(path, path.length)[0], waypoints[-1], atol=1e-12)
        chord_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))])
        for s_k, wp in zip(chord_s, waypoints):
            np.testing.assert_allclose(_derivs_at(path, float(s_k))[0], wp, atol=1e-12)

        step = 1e-5
        for s in np.linspace(0.05 * path.length, 0.95 * path.length, 10):
            d_plus = _derivs_at(path, float(s) + step)
            d_minus = _derivs_at(path, float(s) - step)
            d_cur = _derivs_at(path, float(s))
            np.testing.assert_allclose((d_plus[0] - d_minus[0]) / (2.0 * step), d_cur[1], atol=1e-6)
            np.testing.assert_allclose((d_plus[1] - d_minus[1]) / (2.0 * step), d_cur[2], atol=1e-5)
        grid = path.build_discretization_grid(50)
        self.assertEqual(len(grid), 51)
        self.assertEqual((grid[0], grid[-1]), (0.0, path.length))
        self.assertGreater(float(np.diff(grid).min()), 0.0)


class TimedPathTests(unittest.TestCase):
    def test_a_short_straight_line_matches_exact_jerk_limited_scurve(self) -> None:
        # One joint, v_max=1, a_max=2, j_max=10: purely triangular acceleration/deceleration T = (32 d / j_max)^(1/3)
        distance = 0.05
        j_max = 10.0
        timed = TimedPath(BlendedPath(np.array([[0.0], [distance]]), 0.05), np.array([1.0]), np.array([2.0]), np.array([j_max]))

        exact = (32.0 * distance / j_max) ** (1.0 / 3.0)
        self.assertAlmostEqual(timed.duration, exact, delta=0.01)
        np.testing.assert_allclose(timed.evaluate_positions(np.array([timed.duration / 2.0]))[0, 0], distance / 2.0, atol=1e-3)

    def test_a_long_straight_line_matches_exact_seven_segment_scurve(self) -> None:
        # One joint, v_max=1, a_max=2, j_max=10: reaches a_max and v_max, T = d/v + v/a + a/j = 2 + 0.5 + 0.2 = 2.7 s
        distance = 2.0
        timed = TimedPath(BlendedPath(np.array([[0.0], [distance]]), 0.05), np.array([1.0]), np.array([2.0]), np.array([10.0]))

        self.assertAlmostEqual(timed.duration, 2.7, delta=0.02)
        np.testing.assert_allclose(timed.evaluate_positions(np.array([timed.duration / 2.0]))[0, 0], distance / 2.0, atol=1e-3)

    def test_the_joint_with_the_tightest_limit_decides_the_duration_of_a_straight_line(self) -> None:
        waypoints = np.array([[0.0, 0.0], [1.0, 1.0]])
        slow_second = TimedPath(
            BlendedPath(waypoints, 0.1), np.array([10.0, 0.5]), np.array([100.0, 100.0]), np.array([1000.0, 1000.0])
        )
        slow_first = TimedPath(
            BlendedPath(waypoints, 0.1), np.array([0.5, 10.0]), np.array([100.0, 100.0]), np.array([1000.0, 1000.0])
        )

        self.assertAlmostEqual(slow_second.duration, slow_first.duration, places=5)
        self.assertGreater(slow_second.duration, 1.0 / 0.5)

    def test_the_trajectory_starts_and_ends_at_rest_at_the_end_points_of_the_path(self) -> None:
        timed = TimedPath(BlendedPath(CORNER_PATH, 0.1), VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])

        np.testing.assert_allclose(timed.evaluate_positions(np.array([0.0]))[0], CORNER_PATH[0], atol=1e-9)
        np.testing.assert_allclose(timed.evaluate_positions(np.array([timed.duration]))[0], CORNER_PATH[-1], atol=1e-9)
        _, v0, a0 = timed.evaluate_path_phase(np.array([0.0]))
        _, v1, a1 = timed.evaluate_path_phase(np.array([timed.duration]))
        self.assertLess(abs(float(v0[0])), 1e-6)
        self.assertLess(abs(float(a0[0])), 1e-6)
        self.assertLess(abs(float(v1[0])), 1e-6)
        self.assertLess(abs(float(a1[0])), 1e-6)

    def test_a_time_beyond_the_duration_is_the_end_of_the_path_and_a_time_before_zero_is_the_start(self) -> None:
        timed = TimedPath(BlendedPath(CORNER_PATH, 0.1), VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])

        np.testing.assert_allclose(timed.evaluate_positions(np.array([-1.0, timed.duration + 5.0])), [CORNER_PATH[0], CORNER_PATH[-1]], atol=1e-9)
        np.testing.assert_allclose(timed.evaluate_path_parameter(np.array([-1.0, timed.duration + 5.0])), [0.0, timed.path.length], atol=1e-9)

    def test_the_arc_length_increases_monotonically_from_zero_to_the_length_of_the_path(self) -> None:
        timed = TimedPath(BlendedPath(CORNER_PATH, 0.1), VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])

        arcs = timed.evaluate_path_parameter(np.linspace(0.0, timed.duration, 500))

        self.assertGreaterEqual(float(np.diff(arcs).min()), 0.0)
        self.assertAlmostEqual(float(arcs[0]), 0.0, places=12)
        self.assertAlmostEqual(float(arcs[-1]), timed.path.length, places=9)

    def test_the_positions_follow_the_path(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)
        timed = TimedPath(path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])
        times = np.linspace(0.0, timed.duration, 50)

        positions = timed.evaluate_positions(times)

        for arc, position in zip(timed.evaluate_path_parameter(times), positions):
            np.testing.assert_allclose(position, _derivs_at(path, float(arc))[0], atol=1e-12)

    def test_blended_and_spline_trajectories_respect_velocity_acceleration_and_jerk_limits(self) -> None:
        rng = np.random.default_rng(0)
        for index in range(4):
            waypoints = rng.uniform(-1.0, 1.0, (5, 7))
            with self.subTest(kind="blend", index=index):
                timed = TimedPath(BlendedPath(waypoints, 0.05), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)
                _, velocities, accelerations, jerks = _finite_differences(timed)
                self.assertLessEqual(float((np.abs(velocities) / VELOCITY_LIMITS).max()), 1.03)
                self.assertLessEqual(float((np.abs(accelerations) / ACCELERATION_LIMITS).max()), 1.03)
                self.assertLessEqual(float((np.abs(jerks) / JERK_LIMITS).max()), 1.05)

            smooth = CubicSpline(np.linspace(0.0, 1.0, 4), rng.uniform(-1.0, 1.0, (4, 7)))(np.linspace(0.0, 1.0, 25))
            with self.subTest(kind="spline", index=index):
                timed = TimedPath(SplinePath(smooth), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)
                _, velocities, accelerations, jerks = _finite_differences(timed)
                self.assertLessEqual(float((np.abs(velocities) / VELOCITY_LIMITS).max()), 1.03)
                self.assertLessEqual(float((np.abs(accelerations) / ACCELERATION_LIMITS).max()), 1.03)
                self.assertLessEqual(float((np.abs(jerks) / JERK_LIMITS).max()), 1.05)

    def test_nonzero_moving_start_and_overspeed_recovery_converge_within_limits(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)
        moving = TimedPath(
            path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3], initial_velocity=0.5, initial_acceleration=-0.2
        )
        _, v0, a0 = moving.evaluate_path_phase(np.array([0.0]))
        self.assertAlmostEqual(float(v0[0]), 0.5, places=3)
        self.assertAlmostEqual(float(a0[0]), -0.2, places=3)
        _, vel, acc, jrk = _finite_differences(moving)
        self.assertLessEqual(float((np.abs(vel) / VELOCITY_LIMITS[:3]).max()), 1.03)
        self.assertLessEqual(float((np.abs(acc) / ACCELERATION_LIMITS[:3]).max()), 1.03)
        self.assertLessEqual(float((np.abs(jrk) / JERK_LIMITS[:3]).max()), 1.05)

        overspeed = TimedPath(
            path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3], initial_velocity=5.0, initial_acceleration=0.0
        )
        self.assertTrue(math.isfinite(overspeed.duration) and overspeed.duration > 0.0)
        np.testing.assert_allclose(overspeed.evaluate_positions(np.array([overspeed.duration]))[0], CORNER_PATH[-1], atol=1e-6)

    def test_velocity_ceiling_bounds_the_nominal_profile_and_ends_at_zero(self) -> None:
        timed = TimedPath(BlendedPath(CORNER_PATH, 0.1), VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])
        self.assertTrue(np.all(timed._s_dot_sol <= timed._s_dot_ceil + 1e-9))
        self.assertAlmostEqual(float(timed.evaluate_velocity_ceiling(timed.path.length)[0]), 0.0, places=9)

    def test_the_trajectory_is_time_optimal_one_joint_is_always_at_a_limit(self) -> None:
        waypoints = np.random.default_rng(2).uniform(-1.0, 1.0, (4, 7))
        timed = TimedPath(BlendedPath(waypoints, 0.05), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)

        _, velocities, accelerations, jerks = _finite_differences(timed)
        usage = np.maximum.reduce(
            [
                (np.abs(velocities[2:]) / VELOCITY_LIMITS).max(axis=1),
                (np.abs(accelerations[1:]) / ACCELERATION_LIMITS).max(axis=1),
                (np.abs(jerks) / JERK_LIMITS).max(axis=1),
            ]
        )
        self.assertGreater(float(np.mean(usage > 0.85)), 0.80)

    def test_the_duration_is_at_least_that_of_every_joint_alone_at_its_velocity_limit(self) -> None:
        waypoints = np.random.default_rng(3).uniform(-1.0, 1.0, (5, 7))
        timed = TimedPath(BlendedPath(waypoints, 0.05), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)

        travelled = np.abs(np.diff(timed.evaluate_positions(np.linspace(0.0, timed.duration, 4000)), axis=0)).sum(axis=0)

        self.assertTrue(np.all(timed.duration >= travelled / VELOCITY_LIMITS - 1e-6))

    def test_looser_limits_give_a_shorter_trajectory(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)

        tight = TimedPath(path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3])
        loose = TimedPath(path, 2.0 * VELOCITY_LIMITS[:3], 2.0 * ACCELERATION_LIMITS[:3], 2.0 * JERK_LIMITS[:3])

        self.assertLess(loose.duration, tight.duration)

    def test_collinear_waypoints_take_as_long_as_the_straight_line(self) -> None:
        straight = TimedPath(BlendedPath(np.array([[0.0, 0.0], [2.0, 2.0]]), 0.1), np.ones(2), np.ones(2), 5.0 * np.ones(2))
        through = TimedPath(
            BlendedPath(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), 0.1), np.ones(2), np.ones(2), 5.0 * np.ones(2)
        )

        self.assertAlmostEqual(through.duration, straight.duration, places=5)

    def test_random_seven_joint_paths_all_have_a_trajectory(self) -> None:
        rng = np.random.default_rng(42)
        for index in range(12):
            waypoints = rng.uniform(-2.0, 2.0, (rng.integers(2, 7), 7))
            with self.subTest(index=index):
                timed = TimedPath(BlendedPath(waypoints, 0.05), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)

                self.assertTrue(math.isfinite(timed.duration) and timed.duration > 0.0)
                np.testing.assert_allclose(timed.evaluate_positions(np.array([timed.duration]))[0], waypoints[-1], atol=1e-6)

    def test_limits_that_are_not_positive_raise_value_error(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.1)
        for velocity, acceleration, jerk in (
            (np.zeros(3), np.ones(3), np.ones(3)),
            (np.ones(3), np.array([1.0, -1.0, 1.0]), np.ones(3)),
            (np.ones(3), np.ones(3), np.zeros(3)),
        ):
            with self.assertRaises(ValueError):
                TimedPath(path, velocity, acceleration, jerk)

    def test_a_trajectory_error_is_a_runtime_error(self) -> None:
        self.assertTrue(issubclass(TrajectoryError, RuntimeError))


if __name__ == "__main__":
    unittest.main()


REPEATED_POINT_PATHS = [
    np.array(
        [[ 0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,
           0.000000000000e+00,  0.000000000000e+00],
         [-2.540010017846e-05, -4.393528957545e-04, -1.281569691649e-03, -1.597014818795e-03,  1.120959978761e-03,
           1.145391515870e-03,  1.484377931404e-03],
         [-7.368096854507e-04, -1.963977383259e-03, -8.399411458893e-04, -6.622555700856e-04,  2.067115496785e-06,
           2.298498651847e-03,  5.988798364718e-04],
         [-1.855935508314e-02, -1.112250355959e-02, -2.076011682930e-02,  5.781731344665e-03,  1.049529361372e-02,
          -7.536652583504e-03, -1.593718158124e-02],
         [-3.032435866735e-01, -4.323648531542e-02, -6.932187090614e-02, -2.765354534239e-01,  1.852742628527e-01,
          -2.678032059407e-02,  1.973576108052e-01]]
    ),
    np.array(
        [[ 0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,  0.000000000000e+00,
           0.000000000000e+00,  0.000000000000e+00],
         [ 1.520835175662e-04, -1.139604119985e-04, -1.164563782564e-03,  1.554745146311e-03, -3.329290213828e-04,
          -1.118775009951e-03,  7.677629406524e-04],
         [-2.751500425608e-03, -2.059361257316e-03,  9.948497803195e-03,  3.183009236104e-03,  4.864551697077e-03,
           3.556865014312e-03, -1.981393294883e-03],
         [-2.991857429491e-01,  2.777937774253e-02, -9.019882216029e-02,  7.047119509382e-02,  2.944517133093e-01,
           9.436886493404e-02, -2.782508349784e-02],
         [-3.046906173900e-01,  3.976525045232e-02, -8.267988376670e-02,  7.509548913715e-02,  2.755097339709e-01,
           1.036400519022e-01, -2.791799958534e-02]]
    ),
]


class DegenerateTrajectoryTests(unittest.TestCase):
    def test_a_path_that_repeats_a_point_of_the_forward_trajectory_is_timed(self) -> None:
        for waypoints in REPEATED_POINT_PATHS:
            with self.subTest(waypoints=waypoints[1].tolist()):
                timed = TimedPath(BlendedPath(waypoints, 0.05), VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)

                self.assertGreater(timed.duration, 0.0)
                np.testing.assert_allclose(timed.evaluate_positions(np.array([timed.duration]))[0], waypoints[-1], atol=1e-6)

    def test_an_arithmetic_error_of_the_solve_is_a_failed_solve(self) -> None:
        path = BlendedPath(CORNER_PATH, 0.05)

        with mock.patch.object(TimedPath, "_solve_nlp", side_effect=ZeroDivisionError("float division by zero")):
            with self.assertRaises(TrajectoryError):
                TimedPath(path, np.ones(3), np.ones(3), 5.0 * np.ones(3))


class Tier0PathTimingAndProgressTests(unittest.TestCase):
    def test_spline_path_third_derivative_distinguishes_left_and_right_sides(self) -> None:
        waypoints = np.array(
            [
                [0.0, 0.0],
                [0.4, 0.1],
                [0.9, 0.7],
                [1.2, 0.2],
                [1.8, 0.9],
                [2.3, 0.4],
            ]
        )
        path = SplinePath(waypoints)
        knot = float(path._cs.x[2])
        q3_left = _derivs_at(path, knot, side="left")[3]
        q3_right = _derivs_at(path, knot, side="right")[3]

        np.testing.assert_allclose(q3_left, path._cs3.c[0, 1], atol=1e-12)
        np.testing.assert_allclose(q3_right, path._cs3.c[0, 2], atol=1e-12)
        self.assertGreater(float(np.linalg.norm(q3_right - q3_left)), 1e-3)
        np.testing.assert_allclose(path.evaluate_path_derivatives(np.array([knot]), side="left").d3q_ds3[0], q3_left, atol=1e-12)

    def test_moving_start_on_sharp_curved_paths_stays_within_limits(self) -> None:
        sharp_blend = BlendedPath(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 1.2, 0.4], [0.2, 1.2, 1.0]]), 0.04)
        smooth_pts = CubicSpline(np.linspace(0.0, 1.0, 5), np.random.default_rng(11).uniform(-1.0, 1.0, (5, 3)))(
            np.linspace(0.0, 1.0, 24)
        )
        sharp_spline = SplinePath(smooth_pts)

        for name, path in (("blend", sharp_blend), ("spline", sharp_spline)):
            with self.subTest(path=name):
                timed = TimedPath(
                    path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3],
                    initial_velocity=0.5, initial_acceleration=0.4,
                )
                _, vel, acc, jrk = _finite_differences(timed)
                self.assertLessEqual(float((np.abs(vel) / VELOCITY_LIMITS[:3]).max()), 1.03)
                self.assertLessEqual(float((np.abs(acc) / ACCELERATION_LIMITS[:3]).max()), 1.03)
                self.assertLessEqual(float((np.abs(jrk) / JERK_LIMITS[:3]).max()), 1.05)

    def test_lookahead_1d_returns_none_when_reversal_slack_exceeds_threshold(self) -> None:
        from types import SimpleNamespace
        from planning.config import load_and_validate_system_config
        from planning.planners.expert_config import ExpertConfig
        from planning.timing.timed_path_progress import TimedPathProgress
        from systems.franka.franka_system import FrankaSystem

        config = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml"))
        sim = FrankaSystem(config)
        exp_cfg = ExpertConfig.from_mapping(config)
        waypoints = np.stack([np.zeros(sim.n), np.linspace(0.0, 0.3, sim.n)], axis=0)
        progress = TimedPathProgress(waypoints, sim, exp_cfg)

        rows = 8
        fake_x = np.zeros(2 * rows + 6)
        fake_x[rows] = 0.5  # xi_rev_v > 0.1 must reject and trigger nominal timed-path fallback
        with mock.patch("planning.timing.timed_path_progress.linprog", return_value=SimpleNamespace(success=True, x=fake_x)):
            self.assertIsNone(progress._lookahead_1d(0.0, 0.0, 0.0, rows, sim.dt))

        # Unmocked normal call succeeds without triggering reversal rejection.
        seq = progress._lookahead_1d(0.0, 0.0, 0.0, rows, sim.dt)
        self.assertIsNotNone(seq)
        assert seq is not None
        self.assertGreaterEqual(float(np.diff(seq).min()), -1e-9)

    def test_scalar_interval_bounds_raises_on_empty_interval(self) -> None:
        from planning.timing.timed_path_progress import _scalar_interval_bounds

        coeffs = np.array([[1.0, 1.0]])
        bias = np.array([[0.0, 10.0]])  # x in [-1, 1] and x in [-11, -9] -> empty intersection
        limit = np.array([1.0, 1.0])
        with self.assertRaises(ValueError):
            _scalar_interval_bounds(coeffs, bias, limit)

    def test_moving_start_raises_when_retry_still_exceeds_violation_tolerance(self) -> None:
        path = BlendedPath(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 1.2, 0.4]]), 0.04)
        with (
            mock.patch.object(TimedPath, "_continuous_violation_ratio", return_value=2.0),
            self.assertRaises(TrajectoryError),
        ):
            TimedPath(
                path, VELOCITY_LIMITS[:3], ACCELERATION_LIMITS[:3], JERK_LIMITS[:3],
                initial_velocity=0.5, initial_acceleration=0.4,
            )
