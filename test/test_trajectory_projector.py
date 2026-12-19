from __future__ import annotations

import os
import sys
import unittest
import warnings

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from planning.planner_solve_error import PlannerSolveError
from planning.projector.graph_solution import GraphSolution
from planning.projector.projection import Projection
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.franka.franka_system import FrankaSystem
from test.planner_fixtures import pinned_config, rest_state

HORIZON = 10


def _hold_reference(state: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """The reference (horizon, n) that stays at the configuration of ``state``."""
    return np.tile(state[:7], (horizon, 1))


def _moving_reference(simulator: FrankaSystem, state: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """A reference that starts a motion of joint 1 and does not come to rest within the horizon."""
    jerks = np.zeros((horizon, simulator.nu))
    jerks[:3, 0] = 8.0
    return simulator.rollout_positions(state, jerks)[1:]


def _rest_to_rest_reference(state: np.ndarray, amplitude: float = 0.2, horizon: int = HORIZON) -> np.ndarray:
    """A quintic move of joint 1 by ``amplitude`` rad over the horizon, from rest to rest: within the plant's limits."""
    tau = np.arange(1, horizon + 1) / horizon
    reference = _hold_reference(state, horizon)
    reference[:, 0] += amplitude * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    return reference


def _forced_failure():
    raise RuntimeError("forced failure")


class ProjectorFailClosedFallbackTests(unittest.TestCase):
    """A failed solve never returns the unprojected reference. The projector falls back to the last known-safe plan
    (SafeFlowMPC Theorem 2) whenever one exists, and at the start of an episode (Assumption 2) to holding still, which is
    safe when the arm is at rest and clear of the obstacles. Where there is no safe plan it raises PlannerSolveError.
    """

    def setUp(self) -> None:
        # A large terminal_velocity_weight makes the projector settle at rest: the terminal rest is a soft cost, and
        # these tests need a genuinely resting cached plan to fall back on
        config = pinned_config(terminal_velocity_weight=500.0)
        self.simulator = FrankaSystem(config)
        self.projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(config), horizon=HORIZON)
        self.state0 = rest_state(self.simulator)
        self.q_ref = _hold_reference(self.state0)

    def _perturbed_state(self, offset: float) -> np.ndarray:
        # Joint positions only: the terminal velocity of the cached plan stays at rest
        state = self.state0.copy()
        state[: self.simulator.n] += offset
        return state

    def test_falls_back_to_last_safe_plan_when_one_exists(self) -> None:
        self.projector.project(self.state0, self.q_ref)
        self.assertIsNotNone(self.projector._prev_U_sol)
        # the shifted plan ends with a zero jerk, which holds the rest state it ends in
        shifted_actions = np.hstack([self.projector._prev_U_sol[:, 1:], np.zeros((self.simulator.nu, 1))])
        perturbed_state = self._perturbed_state(0.005)
        expected = self.projector._revalidate_fallback(perturbed_state, shifted_actions)
        self.assertIsNotNone(expected)

        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fallback = self.projector.project(perturbed_state, self.q_ref)

        np.testing.assert_allclose(fallback.actions, shifted_actions.T)
        np.testing.assert_allclose(fallback.positions, expected[: self.simulator.n, 1:].T)
        self.assertTrue(fallback.is_fallback)
        self.assertTrue(any("last known-safe" in str(w.message) for w in caught))

    def test_a_cold_start_failure_holds_still_when_at_rest_and_clear_of_the_obstacles(self) -> None:
        # No solved plan exists (first call, or right after reset): the safe plan of Assumption 2 is holding still
        self.projector.reset()
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plan = self.projector.project(self.state0, _moving_reference(self.simulator, self.state0))

        np.testing.assert_array_equal(plan.actions, np.zeros((HORIZON, self.simulator.nu)))
        np.testing.assert_allclose(plan.positions, _hold_reference(self.state0), atol=1e-12)
        self.assertTrue(plan.is_fallback)
        self.assertTrue(any("last known-safe" in str(w.message) for w in caught))
        self.assertIsNotNone(self.projector._prev_U_sol)  # the next tick shifts the plan that was held

    def test_a_cold_start_failure_raises_when_holding_still_is_not_safe(self) -> None:
        # Holding still inside an obstacle is no safe plan
        simulator = FrankaSystem(
            pinned_config(obstacles=[{"position": self.simulator.tcp_position(self.state0[:7]).tolist(), "radius": 0.05}])
        )
        projector = TrajectoryProjector(simulator, ProjectionConfig(), horizon=HORIZON)
        projector._graph._solve_once = _forced_failure
        with self.assertRaises(PlannerSolveError):
            projector.project(self.state0, self.q_ref)

    def test_consecutive_fallbacks_stay_at_rest_instead_of_drifting_away(self) -> None:
        # Across ticks with a new x0 each time, every fallback pads its plan with zero jerk, so the terminal velocity
        # stays at rest however many fallbacks follow one another
        self.projector.project(self.state0, self.q_ref)
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(1, 6):
                self.projector.project(self._perturbed_state(0.001 * i), self.q_ref)
        terminal_velocity = self.projector._prev_X_sol[list(self.projector.sim.rest_state_indices), self.projector.N]
        # the terminal rest is a soft cost: a plan settles close to rest
        np.testing.assert_allclose(terminal_velocity, 0.0, atol=1e-2)

    def test_exceeding_max_consecutive_fallbacks_raises_instead_of_coasting_indefinitely(self) -> None:
        # A reused plan does not have to end at rest; an unbroken run of them would let the arm coast on stale plans, so one
        # more than max_consecutive_fallbacks raises
        self.assertEqual(self.projector.config.max_consecutive_fallbacks, 5)
        self.projector.project(self.state0, self.q_ref)
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(1, 6):
                self.projector.project(self._perturbed_state(0.001 * i), self.q_ref)
            with self.assertRaises(PlannerSolveError):
                self.projector.project(self._perturbed_state(0.006), self.q_ref)

    def test_repeated_same_tick_calls_do_not_each_consume_the_fallback_budget(self) -> None:
        # The flow calls project once per Euler step, several times per control tick at the same x0 (only the reference
        # is refined): none of them is more elapsed time or drift
        self.projector.project(self.state0, self.q_ref)
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(20):  # far more than max_consecutive_fallbacks (5)
                self.projector.project(self.state0, self.q_ref)
        self.assertEqual(self.projector._consecutive_fallback_count, 0)

    def test_a_held_arm_that_keeps_failing_falls_back_for_the_budget_and_then_raises(self) -> None:
        # An arm held at rest has the same state tick after tick, so only begin_tick tells the ticks apart: each of them
        # consumes the budget, and one more than max_consecutive_fallbacks raises instead of holding still forever
        self.projector.project(self.state0, self.q_ref)
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(self.projector.config.max_consecutive_fallbacks):
                self.projector.begin_tick()
                plan = self.projector.project(self.state0, self.q_ref)
                self.assertEqual((plan.positions.shape, plan.actions.shape), ((HORIZON, 7), (HORIZON, self.simulator.nu)))
            self.projector.begin_tick()
            with self.assertRaises(PlannerSolveError):
                self.projector.project(self.state0, self.q_ref)

    def test_the_flow_steps_of_a_tick_after_begin_tick_do_not_each_consume_the_budget(self) -> None:
        self.projector.project(self.state0, self.q_ref)
        self.projector._graph._solve_once = _forced_failure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.projector.begin_tick()
            for _ in range(20):  # the flow steps of one tick, the state the same
                self.projector.project(self.state0, self.q_ref)
        self.assertEqual(self.projector._consecutive_fallback_count, 1)

    def test_a_failed_solve_is_not_repeated_and_the_last_safe_plan_is_the_fallback(self) -> None:
        self.projector.project(self.state0, _moving_reference(self.simulator, self.state0))  # a plan that moves
        solves = []

        def failing_solve():
            solves.append(1)
            raise RuntimeError("forced failure")

        self.projector._graph._solve_once = failing_solve
        self.projector.begin_tick()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.projector.project(self._perturbed_state(0.001), self.q_ref)

        self.assertEqual(len(solves), 1)
        self.assertTrue(any("last known-safe" in str(w.message) for w in caught))


class FallbackRevalidationTests(unittest.TestCase):
    """_revalidate_fallback re-checks a reused plan against what the live solve enforces."""

    def setUp(self) -> None:
        config = pinned_config(terminal_velocity_weight=500.0)
        self.simulator = FrankaSystem(config)
        self.projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(config), horizon=HORIZON)
        self.state0 = rest_state(self.simulator)
        self.u_rest = np.zeros((self.simulator.nu, HORIZON))

    def test_accepts_a_resting_plan(self) -> None:
        trajectory = self.projector._revalidate_fallback(self.state0, self.u_rest)
        self.assertIsNotNone(trajectory)
        self.assertEqual(trajectory.shape, (self.simulator.nx, HORIZON + 1))

    def test_rejects_a_plan_that_penetrates_an_obstacle(self) -> None:
        simulator = FrankaSystem(
            pinned_config(obstacles=[{"position": self.simulator.tcp_position(self.state0[:7]).tolist(), "radius": 0.05}])
        )
        projector = TrajectoryProjector(simulator, ProjectionConfig(), horizon=HORIZON)

        self.assertFalse(simulator.collision.is_collision_free(self.state0[:7]))
        self.assertIsNone(projector._revalidate_fallback(self.state0, self.u_rest))

    def test_a_plan_that_ends_in_motion_is_accepted_if_it_is_within_the_limits_and_clear(self) -> None:
        moving = self.u_rest.copy()
        moving[0, :3] = 5.0  # ends in motion

        self.assertIsNotNone(self.projector._revalidate_fallback(self.state0, moving))


    def test_without_the_safety_filter_a_plan_through_an_obstacle_is_accepted(self) -> None:
        simulator = FrankaSystem(
            pinned_config(obstacles=[{"position": self.simulator.tcp_position(self.state0[:7]).tolist(), "radius": 0.05}])
        )
        no_obstacles = TrajectoryProjector(simulator, ProjectionConfig(), horizon=HORIZON, safe=False)

        self.assertIsNotNone(no_obstacles._revalidate_fallback(self.state0, self.u_rest))


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config()
        cls.projection_config = ProjectionConfig.from_mapping(cls.config)
        cls.simulator = FrankaSystem(cls.config)
        cls.projector = TrajectoryProjector(cls.simulator, cls.projection_config, horizon=HORIZON)

    def setUp(self) -> None:
        self.projector.reset()

    def test_a_projection_holds_the_positions_and_actions_of_the_plan(self) -> None:
        state = rest_state(self.simulator)

        projection = self.projector.project(state, _rest_to_rest_reference(state))

        self.assertIsInstance(projection, Projection)
        self.assertFalse(projection.is_fallback)
        self.assertEqual((projection.positions.shape, projection.actions.shape), ((HORIZON, 7), (HORIZON, self.simulator.nu)))
        np.testing.assert_allclose(projection.positions, self.simulator.rollout_positions(state, projection.actions)[1:], atol=1e-5)

    def test_the_projection_of_a_holding_reference_at_rest_stays_put(self) -> None:
        state = rest_state(self.simulator)

        projection = self.projector.project(state, _hold_reference(state))

        np.testing.assert_allclose(projection.positions, _hold_reference(state), atol=1e-4)
        np.testing.assert_allclose(projection.actions, 0.0, atol=1e-2)

    def test_a_feasible_rest_to_rest_reference_is_tracked_closely(self) -> None:
        state = rest_state(self.simulator)
        reference = _rest_to_rest_reference(state)

        projection = self.projector.project(state, reference)

        np.testing.assert_allclose(projection.positions, reference, atol=0.05)  # the soft rest at the end gives a little way

    def test_a_reference_far_from_reachable_gives_the_closest_reachable_plan_within_the_limits(self) -> None:
        simulator, tolerance = self.simulator, 1e-5
        state = rest_state(simulator)
        reference = _hold_reference(state)
        reference[:, 0] += 2.0  # a jump no jerk-limited arm makes

        projection = self.projector.project(state, reference)

        self.assertTrue(np.all(np.abs(projection.actions) <= simulator.max_action + tolerance))
        self.assertGreater(projection.positions[-1, 0], state[0])  # it goes towards the reference
        self.assertLess(projection.positions[-1, 0], reference[-1, 0] - 0.5)  # but cannot reach it
        for q in self.simulator.rollout_states(state, projection.actions)[1:]:
            self.assertTrue(np.all(q >= simulator.state_lower_bounds - tolerance) and np.all(q <= simulator.state_upper_bounds + tolerance))

    def test_projected_plans_are_feasible_for_the_plant_even_for_unreachable_references(self) -> None:
        simulator = self.simulator
        tolerance = 1e-5  # the constraints hold up to the solver's tolerance
        for seed, scale in enumerate((0.05, 0.5, 3.0)):
            rng = np.random.default_rng(seed)
            x0 = simulator.random_initial_state(rng)
            self.projector.reset()
            reference = x0[: simulator.n] + rng.normal(0.0, scale, (HORIZON, simulator.n))

            projection = self.projector.project(x0, reference)

            self.assertEqual(projection.actions.shape, (HORIZON, simulator.nu))
            self.assertTrue(np.all(np.abs(projection.actions) <= simulator.max_action + tolerance), scale)
            state = x0.copy()
            for action in projection.actions:  # the plant follows the projected actions
                state = simulator.predict_next_state(state, action)
                self.assertTrue(np.all(state >= simulator.state_lower_bounds - tolerance), scale)
                self.assertTrue(np.all(state <= simulator.state_upper_bounds + tolerance), scale)
            np.testing.assert_allclose(state[: simulator.n], projection.positions[-1], atol=1e-4)

    def test_noise_around_the_arm_is_projected_without_failing(self) -> None:
        # The flow starts from noise like this: the cold start must not begin inside the constraints, where the solver
        # ends in a locally infeasible point
        simulator = self.simulator
        state = rest_state(simulator)
        for seed in range(6):
            self.projector.reset()
            noise = np.random.default_rng(seed).normal(size=(HORIZON, simulator.n))

            projection = self.projector.project(state, state[: simulator.n] + noise)

            self.assertEqual(projection.positions.shape, noise.shape)

    def test_the_projection_stays_inside_the_joint_limits_the_reference_ignores(self) -> None:
        joint = 4
        simulator = self.simulator
        state = rest_state(simulator)
        upper = simulator.state_upper_bounds[joint]
        state[joint] = upper - 0.3
        reference = _hold_reference(state)
        reference[:, joint] = upper + 0.5  # beyond the limit

        projection = self.projector.project(state, reference)

        self.assertLessEqual(projection.positions[:, joint].max(), upper + 1e-6)

    def test_the_safety_filter_makes_the_plan_slow_down_and_the_unsafe_one_not(self) -> None:
        state = rest_state(self.simulator)
        reference = _hold_reference(state)
        reference[:, 0] += 0.15 * np.arange(1, HORIZON + 1)  # keeps moving: 1.5 rad/s
        no_rest = TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON, safe=False)

        rest_plan = self.projector.project(state, reference)
        free_plan = no_rest.project(state, reference)

        n = self.simulator.n
        rest_velocity = abs(self.projector._prev_X_sol[n, -1])
        free_velocity = abs(no_rest._prev_X_sol[n, -1])
        self.assertLess(rest_velocity, 0.5 * free_velocity)
        self.assertGreater(free_plan.positions[-1, 0], rest_plan.positions[-1, 0])

    def test_without_the_safety_filter_the_limits_are_the_only_constraints(self) -> None:
        simulator, tolerance = self.simulator, 1e-5
        limits_only = TrajectoryProjector(simulator, self.projection_config, horizon=HORIZON, safe=False)
        state = rest_state(simulator)

        plan = limits_only.project(state, _moving_reference(simulator, state))

        self.assertFalse(limits_only.safe)
        self.assertTrue(np.all(np.abs(plan.actions) <= simulator.max_action + tolerance))
        np.testing.assert_allclose(plan.positions, simulator.rollout_positions(state, plan.actions)[1:], atol=1e-5)

    def test_the_next_chunk_guess_is_the_positions_one_control_period_later(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON)
        self.assertIsNone(projector.next_chunk_guess())
        state = rest_state(self.simulator)

        projection = projector.project(state, _rest_to_rest_reference(state))
        guess = projector.next_chunk_guess()

        self.assertEqual(guess.shape, (HORIZON, self.simulator.n))
        np.testing.assert_allclose(guess[:-1], projection.positions[1:])
        expected_tail = projector._rollout_states(projector._prev_X_sol[:, -1], np.zeros((self.simulator.nu, 1)))[
            : self.simulator.n, 1:
        ].T
        np.testing.assert_allclose(guess[-1:], expected_tail)
        projector.reset()
        self.assertIsNone(projector.next_chunk_guess())

    def test_the_next_chunk_guess_is_shifted_by_the_tick_steps(self) -> None:
        tick_steps = 3
        projector = TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON, tick_steps=tick_steps)
        state = rest_state(self.simulator)

        projection = projector.project(state, _rest_to_rest_reference(state))
        guess = projector.next_chunk_guess()

        self.assertEqual(guess.shape, (HORIZON, self.simulator.n))
        np.testing.assert_allclose(guess[: HORIZON - tick_steps], projection.positions[tick_steps:])
        expected_tail = projector._rollout_states(
            projector._prev_X_sol[:, -1], np.zeros((self.simulator.nu, tick_steps))
        )[: self.simulator.n, 1:].T
        np.testing.assert_allclose(guess[HORIZON - tick_steps :], expected_tail)

    def test_the_tick_steps_are_between_one_and_the_horizon(self) -> None:
        for tick_steps in (0, -1, HORIZON + 1):
            with self.subTest(tick_steps=tick_steps), self.assertRaises(ValueError):
                TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON, tick_steps=tick_steps)
        self.assertEqual(TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON, tick_steps=HORIZON).tick_steps, HORIZON)

    def test_the_warm_start_of_a_new_tick_is_shifted_by_the_tick_steps(self) -> None:
        tick_steps = 3
        projector = TrajectoryProjector(self.simulator, self.projection_config, horizon=HORIZON, tick_steps=tick_steps)
        state = rest_state(self.simulator)
        reference = _rest_to_rest_reference(state)
        projector.project(state, reference)
        previous_states, previous_actions = projector._prev_X_sol, projector._prev_U_sol
        guesses = []
        real_set_initial = projector._graph.set_initial
        projector._graph.set_initial = lambda states, actions: guesses.append((states, actions)) or real_set_initial(states, actions)

        projector.begin_tick()
        next_state = previous_states[:, tick_steps]
        projector.project(next_state, reference)

        states, actions = guesses[0]
        np.testing.assert_allclose(states[:, : HORIZON + 1 - tick_steps], previous_states[:, tick_steps:], atol=1e-6)
        np.testing.assert_allclose(actions[:, : HORIZON - tick_steps], previous_actions[:, tick_steps:])
        np.testing.assert_array_equal(actions[:, HORIZON - tick_steps :], np.zeros((self.simulator.nu, tick_steps)))

    def test_a_reference_of_the_wrong_shape_is_rejected(self) -> None:
        state = rest_state(self.simulator)
        with self.assertRaises(ValueError):
            self.projector.project(state, _hold_reference(state).T)
        with self.assertRaises(ValueError):
            self.projector.project(state[:7], _hold_reference(state))

    def test_short_horizon_constructs_and_solves(self) -> None:
        projector = TrajectoryProjector(self.simulator, self.projection_config, horizon=2)
        state = rest_state(self.simulator)

        projection = projector.project(state, _hold_reference(state, 2))

        self.assertEqual((projection.positions.shape, projection.actions.shape), ((2, 7), (2, self.simulator.nu)))

    def test_the_projector_ignores_the_goal_of_the_simulator_it_was_built_on(self) -> None:
        # No projector cost or constraint reads the goal, so whatever goal the simulator holds must not change the plan
        other = FrankaSystem(self.config)
        other.set_goal(np.zeros_like(other.goal))
        projector = TrajectoryProjector(other, self.projection_config, horizon=HORIZON)
        state = rest_state(self.simulator)
        reference = state[:7] + np.random.default_rng(5).normal(0.0, 0.1, (HORIZON, 7))

        np.testing.assert_allclose(
            projector.project(state, reference).positions, self.projector.project(state, reference).positions, atol=1e-6
        )

    def test_a_projector_needs_a_horizon(self) -> None:
        # Its scalar settings are validated when the config is built (test_planner_config)
        with self.assertRaises(ValueError):
            TrajectoryProjector(self.simulator, self.projection_config, horizon=0)

    def test_the_weights_of_the_config_shape_the_plan(self) -> None:
        state = rest_state(self.simulator)
        reference = _rest_to_rest_reference(state, amplitude=1.0)
        heavy = TrajectoryProjector(
            self.simulator, ProjectionConfig(jerk_weight=1.0, velocity_weight=1.0, acceleration_weight=1.0), horizon=HORIZON
        )

        light_plan = self.projector.project(state, reference)
        heavy_plan = heavy.project(state, reference)

        self.assertGreater(np.abs(light_plan.positions[-1, 0] - state[0]), np.abs(heavy_plan.positions[-1, 0] - state[0]))


class ObstacleProjectionTests(unittest.TestCase):
    """With obstacles, the plan of every solve is a collision-free one, linearized along its own reference."""

    def setUp(self) -> None:
        free = FrankaSystem(pinned_config())
        self.state = rest_state(free)
        reference = _moving_reference(free, self.state)
        self.reference = reference
        self.config = pinned_config(
            terminal_velocity_weight=500.0, obstacles=[{"position": free.tcp_position(reference[-1]).tolist(), "radius": 0.05}]
        )
        self.simulator = FrankaSystem(self.config)
        self.projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON)

    def test_the_reference_runs_into_the_obstacle_and_the_plan_does_not(self) -> None:
        self.assertTrue(self.simulator.collision.is_collision_free(self.state[:7]))
        self.assertFalse(self.simulator.collision.is_collision_free(self.reference[-1]))

        plan = self.projector.project(self.state, self.reference)

        self.assertTrue(self.simulator.collision.trajectory_is_collision_free(plan.positions))
        for q in self.simulator.rollout_positions(self.state, plan.actions)[1:]:
            self.assertTrue(self.simulator.collision.is_collision_free(q))

    def test_without_the_safety_filter_the_obstacles_are_ignored(self) -> None:
        no_obstacles = TrajectoryProjector(
            self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON, safe=False
        )

        plan = no_obstacles.project(self.state, self.reference)

        self.assertFalse(self.simulator.collision.trajectory_is_collision_free(plan.positions))

    def test_the_obstacles_are_linearized_at_every_step(self) -> None:
        real_linearized_sets = self.simulator.collision.linearized_sets
        calls: list[int] = []
        self.simulator.collision.linearized_sets = lambda q_current, q: calls.append(len(q)) or real_linearized_sets(q_current, q)

        for _ in range(3):  # the Euler steps of one tick
            self.projector.project(self.state, self.reference)

        self.assertGreaterEqual(len(calls), 3)

    def test_every_projection_of_a_tick_clears_the_obstacles(self) -> None:
        for _ in range(3):
            plan = self.projector.project(self.state, self.reference)
            self.assertTrue(self.simulator.collision.trajectory_is_collision_free(plan.positions))

    def test_a_solution_that_still_penetrates_an_obstacle_is_a_failed_projection(self) -> None:
        simulator = self.simulator
        simulator.collision.obstacles[:] = [(simulator.tcp_position(self.state[: simulator.n]), 0.05)]  # on the TCP of the start
        at_start = np.tile(self.state[:, None], (1, HORIZON + 1))
        self.projector._graph.solve = lambda: GraphSolution(at_start, np.zeros((simulator.nu, HORIZON)), penetrates=True)

        with self.assertRaises(PlannerSolveError):
            self.projector.project(self.state, self.reference)


class Theorem2RecursiveFeasibilityTests(unittest.TestCase):
    """Property tests for Theorem-2 step-2 collision-row linearization along the feasible candidate."""

    @staticmethod
    def _min_buffered_clearance(sim, q_traj: np.ndarray, buffer: float) -> float:
        centers, radii = sim.collision.centers_along(q_traj)
        worst = np.inf
        for obs_pos, obs_rad in sim.collision.obstacles:
            dists = np.linalg.norm(centers - np.asarray(obs_pos)[None, None, :], axis=-1) - radii[None, :] - float(obs_rad) - buffer
            worst = min(worst, float(dists.min()))
        return worst

    def test_linearized_rows_are_exact_zero_slack_at_expansion_point(self) -> None:
        from systems.collision.sphere_collision_model import COLLISION_BUFFER
        from systems.dynamics.point_mass_system import PointMassSystem

        pm_sim = PointMassSystem({"dim": 2, "dt": 0.1, "obstacles": [{"position": [0.25, 0.0], "radius": 0.05}]})
        rng = np.random.default_rng(7)
        for _ in range(10):
            q0 = np.array([0.0, 0.0])
            step = rng.normal(0.0, 0.04, size=(HORIZON, 2))
            q_bar = q0[None] + np.cumsum(step, axis=0)
            if self._min_buffered_clearance(pm_sim, np.vstack([q0[None], q_bar]), COLLISION_BUFFER) < 0.0:
                continue
            _, a_mat, b_vec = pm_sim.collision.linearized_sets(q0, q_bar)
            margins = np.einsum("kpn,kn->kp", a_mat, q_bar) - b_vec
            self.assertGreaterEqual(float(margins.min()), -1e-10)

        free = FrankaSystem(pinned_config())
        q_start = rest_state(free)[: free.n]
        obs_pos = free.tcp_position(q_start) + np.array([0.14, 0.05, 0.0])
        sim = FrankaSystem(pinned_config(obstacles=[{"position": obs_pos.tolist(), "radius": 0.05}]))
        checked = 0
        for _ in range(25):
            q_bar = q_start[None] + np.cumsum(rng.normal(0.0, 0.015, size=(HORIZON, sim.n)), axis=0)
            q_bar = np.clip(
                q_bar, sim.state_lower_bounds[: sim.n] + 1e-3, sim.state_upper_bounds[: sim.n] - 1e-3
            )
            if self._min_buffered_clearance(sim, np.vstack([q_start[None], q_bar]), COLLISION_BUFFER) < 0.0:
                continue
            checked += 1
            _, a_mat, b_vec = sim.collision.linearized_sets(q_start, q_bar)
            margins = np.einsum("kpn,kn->kp", a_mat, q_bar) - b_vec
            self.assertGreaterEqual(float(margins.min()), -1e-10)
        self.assertGreater(checked, 0)

    def test_linearized_collision_jacobian_matches_finite_differences(self) -> None:
        from systems.dynamics.point_mass_system import PointMassSystem

        pm_sim = PointMassSystem({"dim": 2, "dt": 0.1, "obstacles": [{"position": [0.4, 0.1], "radius": 0.08}]})
        free = FrankaSystem(pinned_config())
        q_start = rest_state(free)[: free.n]
        obs_pos = free.tcp_position(q_start) + np.array([0.18, 0.06, -0.04])
        franka_sim = FrankaSystem(pinned_config(obstacles=[{"position": obs_pos.tolist(), "radius": 0.05}]))

        eps = 1e-6
        for sim, q0 in ((pm_sim, np.zeros(2)), (franka_sim, q_start)):
            q_bar = np.tile(q0, (3, 1))
            sets, a_mat, _ = sim.collision.linearized_sets(q0, q_bar)
            normals, _ = sets
            k = 1
            num_spheres, set_size, _ = normals[k].shape
            fd = np.zeros_like(a_mat[k])
            for j in range(sim.n):
                dq = np.zeros(sim.n)
                dq[j] = eps
                c_plus, _ = sim.collision.centers_along((q_bar[k] + dq)[None])
                c_minus, _ = sim.collision.centers_along((q_bar[k] - dq)[None])
                dc = (c_plus[0] - c_minus[0]) / (2.0 * eps)  # (S, d)
                fd[:, j] = np.einsum("ski,si->sk", normals[k], dc).reshape(num_spheres * set_size)
            np.testing.assert_allclose(a_mat[k], fd, atol=1e-5, rtol=1e-5)

    def test_shifted_candidate_is_feasible_under_adversarial_jumping_reference(self) -> None:
        from planning.projector.linearization_strategy import FeasibleCandidateLinearization
        from systems.collision.sphere_collision_model import COLLISION_BUFFER

        free = FrankaSystem(pinned_config())
        state0 = rest_state(free)
        ref = _moving_reference(free, state0)
        q_adv = np.tile(
            np.clip(ref[-1] + 0.35, free.state_lower_bounds[: free.n], free.state_upper_bounds[: free.n]),
            (HORIZON, 1),
        )

        # 1. Exact zero-slack candidate feasibility when plan0 clears the 5 mm COLLISION_BUFFER and ends near rest.
        obs_clear = (free.tcp_position(ref[-1]) + np.array([0.0, 0.08, 0.0])).tolist()
        cfg = pinned_config(terminal_velocity_weight=500.0, obstacles=[{"position": obs_clear, "radius": 0.05}])
        sim = FrankaSystem(cfg)
        projector = TrajectoryProjector(
            sim,
            ProjectionConfig.from_mapping(cfg),
            horizon=HORIZON,
            linearization_strategy=FeasibleCandidateLinearization(),
        )
        plan0 = projector.project(state0, ref)
        self.assertFalse(plan0.is_fallback)
        state1 = sim.step(state0, plan0.actions[0])
        u_cand = np.hstack([plan0.actions.T[:, 1:], np.zeros((sim.nu, 1))])
        x_cand = projector._rollout_states(state1, u_cand)
        q_cand = x_cand[: sim.n, 1:].T

        a_d, b_d, c_d = sim.discrete_dynamics_matrices()
        for k in range(HORIZON):
            np.testing.assert_allclose(x_cand[:, k + 1], a_d @ x_cand[:, k] + b_d @ u_cand[:, k] + c_d, atol=1e-10)
        self.assertTrue(np.all(x_cand[:, 1:] >= np.asarray(sim.state_lower_bounds)[:, None] - 1e-6))
        self.assertTrue(np.all(x_cand[:, 1:] <= np.asarray(sim.state_upper_bounds)[:, None] + 1e-6))
        self.assertTrue(np.all(np.abs(u_cand) <= np.asarray(sim.max_action)[:, None] + 1e-10))
        self.assertGreaterEqual(
            self._min_buffered_clearance(sim, np.vstack([state1[: sim.n][None], q_cand]), COLLISION_BUFFER),
            0.0,
        )
        _, a_mat, b_vec = sim.collision.linearized_sets(state1[: sim.n], q_cand)
        margins = np.einsum("kpn,kn->kp", a_mat, q_cand) - b_vec
        self.assertGreaterEqual(float(margins.min()), -1e-6)

        projector.begin_tick()
        plan1 = projector.project(state1, q_adv)
        self.assertFalse(plan1.is_fallback)
        self.assertTrue(sim.collision.trajectory_is_collision_free(plan1.positions))

        # 2. Head-on obstacle: pass-2 buffered refinement keeps plan0 within SLACK_TOLERANCE of the 5 mm buffer.
        from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE
        from planning.projector.refinement_criterion import BufferedObstacleCriterion

        obs_head_on = free.tcp_position(ref[-1]).tolist()
        head_cfg = pinned_config(terminal_velocity_weight=500.0, obstacles=[{"position": obs_head_on, "radius": 0.05}])
        head_sim = FrankaSystem(head_cfg)
        head_proj = TrajectoryProjector(
            head_sim,
            ProjectionConfig.from_mapping(head_cfg),
            horizon=HORIZON,
            linearization_strategy=FeasibleCandidateLinearization(),
            refinement_criterion=BufferedObstacleCriterion(),
        )
        head_plan0 = head_proj.project(state0, ref)
        head_state1 = head_sim.step(state0, head_plan0.actions[0])
        head_u_cand = np.hstack([head_plan0.actions.T[:, 1:], np.zeros((head_sim.nu, 1))])
        head_q_cand = np.vstack(
            [
                head_proj._prev_X_sol[: head_sim.n, 2:].T,
                head_proj._rollout_states(head_proj._prev_X_sol[:, -1], np.zeros((head_sim.nu, 1)))[: head_sim.n, 1:].T,
            ]
        )
        _, head_a, head_b = head_sim.collision.linearized_sets(head_state1[: head_sim.n], head_q_cand)
        head_margins = np.einsum("kpn,kn->kp", head_a, head_q_cand) - head_b
        self.assertGreaterEqual(float(head_margins.min()), -SLACK_TOLERANCE - 1e-4)
        self.assertEqual(head_u_cand.shape, (head_sim.nu, HORIZON))
        head_proj.begin_tick()
        head_plan1 = head_proj.project(head_state1, q_adv)
        self.assertFalse(head_plan1.is_fallback)
        self.assertTrue(head_sim.collision.trajectory_is_collision_free(head_plan1.positions))

        # 3. Soft terminal rest (w_term=10) under the same adversarial jump remains collision-free.
        soft_cfg = pinned_config(terminal_velocity_weight=10.0, obstacles=[{"position": obs_head_on, "radius": 0.05}])
        soft_sim = FrankaSystem(soft_cfg)
        soft_proj = TrajectoryProjector(
            soft_sim,
            ProjectionConfig.from_mapping(soft_cfg),
            horizon=HORIZON,
            linearization_strategy=FeasibleCandidateLinearization(),
        )
        soft_plan0 = soft_proj.project(state0, ref)
        soft_state1 = soft_sim.step(state0, soft_plan0.actions[0])
        soft_proj.begin_tick()
        soft_plan1 = soft_proj.project(soft_state1, q_adv)
        self.assertTrue(soft_sim.collision.trajectory_is_collision_free(soft_plan1.positions))

    def test_reference_linearization_skips_buffered_refinement_and_next_chunk_matches_candidate(self) -> None:
        from planning.projector.linearization_strategy import FeasibleCandidateLinearization
        from planning.projector.refinement_criterion import BufferedObstacleCriterion, LinearizedSlackOnlyCriterion

        free = FrankaSystem(pinned_config())
        state0 = rest_state(free)
        ref = _moving_reference(free, state0)
        obs_pos = free.tcp_position(ref[-1]).tolist()
        cfg = pinned_config(terminal_velocity_weight=10.0, obstacles=[{"position": obs_pos, "radius": 0.05}])
        sim = FrankaSystem(cfg)
        slack_only = LinearizedSlackOnlyCriterion()
        buffered = BufferedObstacleCriterion()

        # Expert (LinearizedSlackOnlyCriterion) skips buffered obstacle violation checks (zero extra FK pass/label change).
        proj = TrajectoryProjector(
            sim,
            ProjectionConfig.from_mapping(cfg),
            horizon=HORIZON,
            linearization_strategy=FeasibleCandidateLinearization(),
            refinement_criterion=buffered,
        )
        plan0 = proj.project(state0, ref)
        self.assertEqual(slack_only.compute_violation(sim, ref), 0.0)
        self.assertGreater(buffered.compute_violation(sim, ref), 0.0)

        # next_chunk_guess matches the dynamically rolled-out shifted candidate positions identically.
        state1 = sim.step(state0, plan0.actions[0])
        u_cand = np.hstack([plan0.actions.T[:, 1:], np.zeros((sim.nu, 1))])
        x_cand = proj._rollout_states(state1, u_cand)
        np.testing.assert_allclose(proj.next_chunk_guess(), x_cand[: sim.n, 1:].T, atol=1e-6)

    def test_surface_projector_candidate_stays_feasible_and_factory_wires_strategies(self) -> None:
        from learning.dagger.utils import sample_initial_state
        from learning.policy_factory import PolicyFactory
        from learning.policy_spec import PolicySpec
        from planning.config import load_and_validate_system_config
        from planning.planner_factory import PlannerFactory
        from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE
        from planning.projector.linearization_strategy import FeasibleCandidateLinearization, ReferenceLinearization
        from planning.projector.refinement_criterion import BufferedObstacleCriterion, LinearizedSlackOnlyCriterion
        from planning.projector.surface_constraints import TILT_CONSTRAINT_SCALE
        from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector

        cfg = load_and_validate_system_config(
            os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")
        )
        sim = FrankaSystem(cfg)
        state0 = sample_initial_state(sim, 0)
        surf_proj = SurfaceTrajectoryProjector(
            sim,
            ProjectionConfig.from_mapping(cfg),
            horizon=16,
            linearization_strategy=FeasibleCandidateLinearization(),
        )
        q_hold = np.tile(state0[: sim.n], (16, 1))
        plan0 = surf_proj.project(state0, q_hold)
        state1 = sim.step(state0, plan0.actions[0])
        u_cand = np.hstack([plan0.actions.T[:, 1:], np.zeros((sim.nu, 1))])
        q_cand = surf_proj._rollout_states(state1, u_cand)[: sim.n, 1:].T
        self.assertFalse(
            sim.surface_violated(q_cand, extra_pos_tol=SLACK_TOLERANCE, extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE)
        )
        q_adv = q_cand + 0.3
        surf_proj.begin_tick()
        plan1 = surf_proj.project(state1, q_adv)
        self.assertTrue(sim.collision.trajectory_is_collision_free(plan1.positions))

        expert = PlannerFactory.create(cfg["expert"], sim, cfg)
        self.assertIsInstance(expert._tracker.linearization_strategy, ReferenceLinearization)
        self.assertIsInstance(expert._tracker.refinement_criterion, LinearizedSlackOnlyCriterion)

        for ptype in ("surfacesafeflow", "obstaclemaniflow"):
            policy = PolicyFactory.create(
                PolicySpec(
                    policy_type=ptype,
                    position_dim=sim.n,
                    cond_dim=sim.environment_dim + 3 * sim.n,
                    history_length=3,
                    execution_horizon=1,
                    prediction_horizon=16,
                    position_scale=tuple(sim.position_scale.tolist()),
                    policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
                ),
                sim,
                cfg,
            )
            self.assertIsInstance(policy.projector.linearization_strategy, FeasibleCandidateLinearization)
            self.assertIsInstance(policy.projector.refinement_criterion, BufferedObstacleCriterion)

    def test_feasible_candidate_linearization_clamps_only_penetrating_tail_knots(self) -> None:
        from planning.projector.linearization_strategy import FeasibleCandidateLinearization, ReferenceLinearization

        horizon, pos_dim = 6, 2
        q_ref = np.full((horizon, pos_dim), 9.0, dtype=float)
        positions = np.arange(horizon + 1, dtype=float)[:, None] * np.array([[1.0, 2.0]])
        candidate_states = np.zeros((3 * pos_dim, horizon + 1), dtype=float)
        candidate_states[:pos_dim, :] = positions.T

        feasible_strategy = FeasibleCandidateLinearization()
        ref_strategy = ReferenceLinearization()

        # Collision-free tail stays unchanged.
        q_free = feasible_strategy.select_linearization_trajectory(
            q_ref, candidate_states, pos_dim, is_feasible=lambda tail: True, tail_steps=2
        )
        np.testing.assert_array_equal(q_free, positions[1:])

        # Penetrating tail is clamped to the last safe terminal knot (index 3 -> position 4).
        seen_tails: list[np.ndarray] = []

        def check_tail(tail: np.ndarray) -> bool:
            seen_tails.append(tail.copy())
            return False

        q_clamped = feasible_strategy.select_linearization_trajectory(
            q_ref, candidate_states, pos_dim, is_feasible=check_tail, tail_steps=2
        )
        self.assertEqual(len(seen_tails), 1)
        np.testing.assert_array_equal(seen_tails[0], positions[5:])
        expected = positions[1:].copy()
        expected[4:] = expected[3]
        np.testing.assert_array_equal(q_clamped, expected)

        # ReferenceLinearization ignores is_feasible completely (no extra FK check on the expert).
        q_ref_out = ref_strategy.select_linearization_trajectory(
            q_ref, candidate_states, pos_dim, is_feasible=check_tail, tail_steps=2
        )
        self.assertEqual(len(seen_tails), 1)
        np.testing.assert_array_equal(q_ref_out, q_ref)


if __name__ == "__main__":
    unittest.main()
