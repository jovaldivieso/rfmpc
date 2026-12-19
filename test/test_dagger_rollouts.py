from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from systems.franka.franka_system import FrankaSystem
from learning.data_utils import build_dataset_features
from learning.dagger.collection import collect_dagger_rollouts
from learning.dagger.episode_starts import _setup_episode_start
from learning.dagger.evaluation import evaluate_policy_rollouts
from learning.dagger.policy_action import apply_execution_noise, build_policy_action_chunk, make_policy_action_chunk_fn
from learning.dagger.rollout_evaluator import rollout_policy_with_action_fn
from learning.dagger.rollout_pool import RolloutWorkerSpec
from learning.flow.flow_policy import FlowPolicy
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.plan import Plan
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from planning.planner_solve_error import PlannerSolveError
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from test.planner_fixtures import pinned_config, pose_goal, rest_state
from systems.rollout.seed_utils import (
    action_noise_seed_for_rollout,
    initial_state_seed_for_rollout,
    torch_inference_seed_for_rollout,
)

PREDICTION_HORIZON = 2  # the chunk length of the fake system's labels (and of the arm's, in the arm tests)
HISTORY_LENGTH = 3
EXECUTION_HORIZON = 2  # control periods the first jerks of a chunk are executed for, in the arm tests


class _FakeSimulator:
    """Minimal 1-D stand-in exercising only what collect_dagger_rollouts needs."""

    task_description = "reach target"

    def __init__(self, collision_threshold: float = 1e9, goal_threshold: float = 1.0, done_hold_steps: int = 1) -> None:
        self.goal = np.array([0.0], dtype=float)
        self.nx = 1
        self.n = 1
        self.nu = 1
        self.dt = 0.05
        self.max_action = np.array([1e9], dtype=float)
        self.collision_threshold = collision_threshold
        self.goal_threshold = goal_threshold
        self.done_hold_steps = done_hold_steps
        self.state: np.ndarray | None = None
        self.step_call_count = 0

    @property
    def goal_dim(self) -> int:
        return 1

    def set_goal(self, goal: np.ndarray) -> None:
        self.goal = np.asarray(goal, dtype=float).copy()

    def randomize_goal_for_reset(self, rng: np.random.Generator) -> None:
        self.goal = np.array([rng.uniform(-1.0, 1.0)], dtype=float)

    def random_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.uniform(-1.0, 1.0)], dtype=float)

    def reset(self, state: np.ndarray) -> np.ndarray:
        self.state = np.asarray(state, dtype=float).copy()
        return self.state.copy()

    def observe(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(state, dtype=float).copy()

    def invert_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=float).copy()

    def predict_next_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        return np.asarray(state, dtype=float) + np.asarray(action, dtype=float)

    def step(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        self.step_call_count += 1
        return self.predict_next_state(state, action)

    def is_done(self, state: np.ndarray) -> bool:
        return bool(np.asarray(state, dtype=float)[0] >= self.goal_threshold)

    def collides(self, state: np.ndarray) -> bool:
        return bool(np.asarray(state, dtype=float)[0] >= self.collision_threshold)

    def policy_observation(self, obs: np.ndarray, history: np.ndarray) -> dict[str, np.ndarray]:
        """Mirrors SystemSimulator.policy_observation: the dataset's three observation keys, float32."""
        return {
            "observation.environment_state": self.goal.astype(np.float32),
            "observation.state": np.asarray(obs, dtype=np.float32),
            "observation.history": np.asarray(history, dtype=np.float32),
        }


PLAN_ROWS = PREDICTION_HORIZON + 1  # the rows the fake expert plans, one more than the policy's chunk


class _FakePlantPlanner(Planner):
    """A planner of the 1-D fake plant (state += action) whose plan moves on at the scripted action of this call: row k
    is the state k + 1 steps ahead. A subclass chooses the action (or fails)."""

    def __init__(self) -> None:
        self.call_count = 0
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def plan(self, observation: np.ndarray) -> Plan:
        self.call_count += 1
        action = self._action_of_call()
        steps = np.arange(1, PLAN_ROWS + 1)[:, None]
        return Plan(positions=observation + steps * action, actions=np.tile(action, (PLAN_ROWS, 1)))

    def _action_of_call(self) -> np.ndarray:
        raise NotImplementedError


class _FailThenSucceedPlanner(_FakePlantPlanner):
    """Raises PlannerSolveError (a genuine solve failure) on its first call, then
    plans a constant safe action."""

    def __init__(self, safe_action: list[float]) -> None:
        super().__init__()
        self.safe_action = np.asarray(safe_action, dtype=float)

    def _action_of_call(self) -> np.ndarray:
        if self.call_count == 1:
            raise PlannerSolveError("forced solver failure for test")
        return self.safe_action


class _FailOnCallPlanner(_FakePlantPlanner):
    """Raises PlannerSolveError on the specified call number(s), otherwise plans a constant action."""

    def __init__(self, action: list[float], fail_calls: set[int]) -> None:
        super().__init__()
        self.action = np.asarray(action, dtype=float)
        self.fail_calls = fail_calls

    def _action_of_call(self) -> np.ndarray:
        if self.call_count in self.fail_calls:
            raise PlannerSolveError("forced solver failure for test")
        return self.action


class _ConstantPlanner(_FakePlantPlanner):
    def __init__(self, action: list[float]) -> None:
        super().__init__()
        self.action = np.asarray(action, dtype=float)

    def _action_of_call(self) -> np.ndarray:
        return self.action


class _FakeDatasetWriter:
    def __init__(self) -> None:
        self.frames: list[dict[str, object]] = []
        self.episode_boundaries: list[int] = []

    def add_frame(self, frame: dict[str, object]) -> None:
        self.frames.append(frame)

    def save_episode(self) -> None:
        self.episode_boundaries.append(len(self.frames))


def _assert_label_is_the_plan_of_the_action(test: unittest.TestCase, frame: dict[str, object], action: float) -> None:
    """The label of a frame is the first ``PREDICTION_HORIZON`` rows of the expert's plan from its state."""
    state = float(frame["observation.state"][0])
    test.assertEqual(len(frame["action"]), PREDICTION_HORIZON)
    np.testing.assert_allclose(
        frame["action"].reshape(PREDICTION_HORIZON, 1),
        [[state + (k + 1) * action] for k in range(PREDICTION_HORIZON)],
        atol=1e-6,
    )


class _AlwaysFailingPlanner(_FakePlantPlanner):
    """Every solve raises PlannerSolveError (an expert that can never solve)."""

    def _action_of_call(self) -> np.ndarray:
        raise PlannerSolveError("forced solver failure for test")


def _collect(
    simulator, planner, writer, *, trajectories=1, steps=3, beta=1.0, policy_action_fn=None, initial_states=None, execution_horizon=1
):
    """collect_dagger_rollouts with the boilerplate arguments fixed; returns (metrics, captured stdout)."""
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        metrics = collect_dagger_rollouts(
            simulator=simulator,
            expert_planner=planner,
            dataset_writer=writer,
            trajectories_per_iteration=trajectories,
            steps_per_trajectory=steps,
            action_noise_std=0.0,
            action_noise_seed=0,
            initial_state_seed=0,
            expert_mixing_beta=beta,
            prediction_horizon=PREDICTION_HORIZON,
            history_length=HISTORY_LENGTH,
            execution_horizon=execution_horizon,
            policy_action_fn=policy_action_fn,
            initial_states=initial_states,
            goal_states=None,
        )
    return metrics, stdout.getvalue()


class InitialStateSeedTests(unittest.TestCase):
    def test_round_seeds_are_distinct_and_reproducible(self) -> None:
        first_round_seed = initial_state_seed_for_rollout(0, rollout_index=1, round_index=0)
        second_round_seed = initial_state_seed_for_rollout(0, rollout_index=1, round_index=1)

        self.assertNotEqual(first_round_seed, second_round_seed)
        self.assertEqual(
            first_round_seed,
            initial_state_seed_for_rollout(0, rollout_index=1, round_index=0),
        )


class _CountingPlanner(_ConstantPlanner):
    """A planner with cumulative counters, like the expert with an OMPL path (``Planner.statistics``)."""

    EARLIER_CALLS = 3  # what it did before the collection

    @property
    def statistics(self) -> dict[str, int]:
        return {"calls": self.EARLIER_CALLS + self.call_count}


class CollectionStatisticsTests(unittest.TestCase):
    def test_the_experts_statistics_are_the_change_over_the_collection(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=-10.0)
        planner = _CountingPlanner(action=[1.0])

        metrics, _ = _collect(simulator, planner, _FakeDatasetWriter(), trajectories=2, initial_states=[[0.0]])

        self.assertEqual(planner.statistics, {"calls": 3 + 2})
        self.assertEqual(metrics.expert_statistics, {"calls": 2})

    def test_a_planner_without_statistics_reports_none(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=-10.0)

        metrics, _ = _collect(simulator, _ConstantPlanner(action=[1.0]), _FakeDatasetWriter(), initial_states=[[0.0]])

        self.assertEqual(metrics.expert_statistics, {})


class CollectDaggerRolloutsDropAndRetryTests(unittest.TestCase):
    """An episode whose expert fails at its first state is dropped and retried from a fresh initial state; one that fails
    later ends there and keeps the states it labeled.

    The fake simulator's first attempt starts from the explicit initial state [0.0]; every later attempt
    starts from a sampled state in [-1, 1] and reaches the goal after one step (goal_threshold=-10), so a
    retry is recognisable by its start state and by the number of planner calls.
    """

    def test_planner_solve_failure_at_the_first_state_drops_the_episode_and_the_retry_is_saved(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=-10.0)
        planner = _FailThenSucceedPlanner(safe_action=[1.0])
        writer = _FakeDatasetWriter()

        metrics, output = _collect(simulator, planner, writer, initial_states=[[0.0]])

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(planner.call_count, 2)
        self.assertEqual(len(writer.frames), 1)
        _assert_label_is_the_plan_of_the_action(self, writer.frames[0], 1.0)
        self.assertFalse(np.allclose(writer.frames[0]["observation.state"], [0.0]))
        self.assertIn("Planner failed to solve", output)
        self.assertIn("Discarding DAgger episode", output)
        self.assertEqual(
            (metrics.attempted_episodes, metrics.discarded_episodes, metrics.planner_failures, metrics.policy_solve_fallbacks),
            (2, 1, 1, 0),
        )
        self.assertEqual((metrics.truncated_episodes, dict(metrics.expert_failure_causes)), (0, {"forced solver failure for test": 1}))

    def test_an_episode_whose_expert_fails_later_keeps_the_states_it_labeled(self) -> None:
        # The planner fails on its third call: the two states labeled before it stay, and the episode is not retried
        simulator = _FakeSimulator(collision_threshold=2.5, goal_threshold=100.0)
        planner = _FailOnCallPlanner(action=[1.0], fail_calls={3})
        writer = _FakeDatasetWriter()

        metrics, output = _collect(simulator, planner, writer, steps=5, initial_states=[[0.0]])

        self.assertEqual(len(writer.frames), 2)
        self.assertEqual(writer.episode_boundaries, [2])
        self.assertEqual(planner.call_count, 3)
        self.assertEqual(
            (metrics.num_episodes, metrics.success_rate, metrics.attempted_episodes, metrics.discarded_episodes),
            (1, 0.0, 1, 0),
        )
        self.assertEqual((metrics.truncated_episodes, metrics.planner_failures), (1, 1))
        self.assertNotIn("Discarding DAgger episode", output)

    def test_the_label_of_a_state_is_the_first_rows_of_the_experts_plan(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        writer = _FakeDatasetWriter()

        _collect(simulator, _ConstantPlanner(action=[1.0]), writer, steps=2, initial_states=[[0.0]])

        self.assertLess(PREDICTION_HORIZON, PLAN_ROWS)
        np.testing.assert_allclose([frame["action"] for frame in writer.frames], [[1.0, 2.0], [2.0, 3.0]], atol=1e-6)

    def test_every_frame_carries_the_history_of_the_rollout_so_far(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        writer = _FakeDatasetWriter()

        _collect(simulator, _ConstantPlanner(action=[1.0]), writer, steps=4, initial_states=[[0.0]])

        np.testing.assert_allclose(
            [frame["observation.history"] for frame in writer.frames],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]],
            atol=1e-6,
        )

    def test_the_history_of_the_policy_query_is_that_of_the_frame(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        writer = _FakeDatasetWriter()
        queried: list[list[float]] = []

        def policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            queried.append(history.tolist())
            return np.array([[1.0]])

        _collect(simulator, _ConstantPlanner(action=[1.0]), writer, steps=3, beta=0.0, policy_action_fn=policy, initial_states=[[0.0]])

        np.testing.assert_allclose(queried, [frame["observation.history"] for frame in writer.frames], atol=1e-6)

    def test_gives_up_after_three_times_the_requested_episodes(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=-10.0)
        planner = _AlwaysFailingPlanner()
        writer = _FakeDatasetWriter()

        with self.assertRaisesRegex(RuntimeError, "Too many failed DAgger rollout attempts.*0/2"):
            _collect(simulator, planner, writer, trajectories=2)

        self.assertEqual(planner.call_count, 6)  # 3 * trajectories_per_iteration attempts, one solve each
        self.assertEqual(writer.frames, [])

    def test_the_steps_of_a_truncated_episode_are_counted_in_the_execution_mixing_stats(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=0.7)
        # Step 1: the policy moves 0.0 -> 0.4, short of the goal; the expert's solve at step 2 fails, which ends the episode
        planner = _FailOnCallPlanner(action=[0.5], fail_calls={2})
        policy_calls = 0

        def policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            nonlocal policy_calls
            policy_calls += 1
            return np.array([[0.4]])

        writer = _FakeDatasetWriter()

        metrics, output = _collect(simulator, planner, writer, beta=0.0, policy_action_fn=policy, initial_states=[[0.0]])

        self.assertEqual((metrics.num_episodes, metrics.truncated_episodes), (1, 1))
        self.assertEqual(policy_calls, 1)
        self.assertIn("realized_expert_fraction=0.000", output)
        self.assertIn("executed_steps=1", output)
        # The dataset carries the expert's relabelled plan (a step of 0.5), not what the policy executed (0.4)
        _assert_label_is_the_plan_of_the_action(self, writer.frames[0], 0.5)

    def test_policy_solve_failure_falls_back_to_the_expert_instead_of_dropping_the_episode(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=0.5)
        planner = _ConstantPlanner(action=[1.0])
        writer = _FakeDatasetWriter()

        def failing_policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            raise PlannerSolveError("projector failed")

        metrics, output = _collect(
            simulator, planner, writer, beta=0.0, policy_action_fn=failing_policy, initial_states=[[0.0]]
        )

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(metrics.success_rate, 1.0)
        self.assertEqual(planner.reset_count, 1)  # no retry
        np.testing.assert_allclose(writer.frames[0]["observation.state"], [0.0], atol=1e-6)
        self.assertIn("Policy actions unavailable, falling back to the expert for the block", output)
        self.assertNotIn("Discarding DAgger episode", output)
        self.assertEqual((metrics.discarded_episodes, metrics.planner_failures, metrics.policy_solve_fallbacks), (0, 0, 1))
        # The executed step was the expert's, and is recorded as such
        self.assertIn("realized_expert_fraction=1.000", output)
        self.assertIn("executed_steps=1", output)

    def test_an_episode_that_runs_out_of_steps_is_kept_as_a_failure_not_dropped(self) -> None:
        # The expert can stall short of the goal; such an episode is valid data (a timeout), not a retry
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        planner = _ConstantPlanner(action=[0.0])
        writer = _FakeDatasetWriter()

        metrics, output = _collect(simulator, planner, writer, steps=3, initial_states=[[0.0]])

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(metrics.success_rate, 0.0)
        self.assertEqual((metrics.min_steps, metrics.max_steps), (3, 3))
        self.assertEqual(len(writer.frames), 3)
        self.assertEqual(writer.episode_boundaries, [3])
        self.assertEqual(planner.reset_count, 1)
        self.assertNotIn("Discarding DAgger episode", output)

    def test_initial_only_episode_still_randomizes_goal(self) -> None:
        """Regression guard: an explicit initial state without a paired goal must
        still honor randomize_goal_for_reset, matching what a fallback-sampled
        episode gets, instead of silently freezing at whatever goal the
        simulator started with for as many initial states as were provided.
        """
        simulator = _FakeSimulator(collision_threshold=100.0, goal_threshold=100.0)
        planner = _ConstantPlanner(action=[0.0])
        writer = _FakeDatasetWriter()
        self.assertEqual(simulator.goal.tolist(), [0.0])

        _collect(simulator, planner, writer, steps=1, initial_states=[[0.0]])

        self.assertNotEqual(simulator.goal.tolist(), [0.0])

    def test_fallback_frames_are_executed_but_skipped_from_recorded_dataset(self) -> None:
        class _FallbackOnCallPlanner(_FakePlantPlanner):
            def __init__(self, action: list[float], fallback_calls: set[int]) -> None:
                super().__init__()
                self.action = np.asarray(action, dtype=float)
                self.fallback_calls = fallback_calls

            def _action_of_call(self) -> np.ndarray:
                return self.action

            def plan(self, observation: np.ndarray) -> Plan:
                self.call_count += 1
                action = self._action_of_call()
                steps = np.arange(1, PLAN_ROWS + 1)[:, None]
                return Plan(
                    positions=observation + steps * action,
                    actions=np.tile(action, (PLAN_ROWS, 1)),
                    is_fallback=(self.call_count in self.fallback_calls),
                )

        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        planner = _FallbackOnCallPlanner(action=[1.0], fallback_calls={2})
        writer = _FakeDatasetWriter()

        metrics, _ = _collect(simulator, planner, writer, steps=3, initial_states=[[0.0]])

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(metrics.skipped_fallback_frames, 1)
        self.assertEqual(len(writer.frames), 2)
        np.testing.assert_allclose([frame["observation.state"][0] for frame in writer.frames], [0.0, 2.0], atol=1e-6)

    def test_episode_with_only_fallback_frames_is_discarded_and_retried(self) -> None:
        class _AllFallbackThenNormalPlanner(_FakePlantPlanner):
            def __init__(self, action: list[float], first_steps: int) -> None:
                super().__init__()
                self.action = np.asarray(action, dtype=float)
                self.first_steps = first_steps

            def _action_of_call(self) -> np.ndarray:
                return self.action

            def plan(self, observation: np.ndarray) -> Plan:
                self.call_count += 1
                action = self._action_of_call()
                steps = np.arange(1, PLAN_ROWS + 1)[:, None]
                return Plan(
                    positions=observation + steps * action,
                    actions=np.tile(action, (PLAN_ROWS, 1)),
                    is_fallback=(self.call_count <= self.first_steps),
                )

        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        planner = _AllFallbackThenNormalPlanner(action=[1.0], first_steps=2)
        writer = _FakeDatasetWriter()

        metrics, output = _collect(simulator, planner, writer, steps=2, initial_states=[[0.0]])

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(metrics.discarded_episodes, 1)
        self.assertEqual(metrics.skipped_fallback_frames, 2)
        self.assertEqual(len(writer.frames), 2)
        self.assertIn("every step of the episode used a fallback plan", output)


class CollectionBlockTests(unittest.TestCase):
    """The policy is asked once per block of ``execution_horizon`` steps and executes its jerks one after the other, the
    expert plans and labels at every step, and a block is the expert's or the policy's as a whole.

    On the fake plant (state += action) the expert's jerk is 1.0, so a block can be told from the step it takes.
    """

    BLOCK = 3
    POLICY_JERKS = np.array([[0.1], [0.2], [0.3]])

    def _policy(self, queries: list[list[float]]):
        def policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            queries.append(history.tolist())
            return self.POLICY_JERKS

        return policy

    def _run(self, *, steps=6, beta=0.0, policy=None, trajectories=1):
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        planner, writer = _ConstantPlanner(action=[1.0]), _FakeDatasetWriter()
        metrics, output = _collect(
            simulator, planner, writer, trajectories=trajectories, steps=steps, beta=beta, policy_action_fn=policy,
            initial_states=[[0.0]], execution_horizon=self.BLOCK,
        )
        return planner, writer, metrics, output

    def test_the_policy_is_asked_once_per_block_and_its_jerks_are_executed_in_order(self) -> None:
        queries: list[list[float]] = []

        _, writer, _, _ = self._run(policy=self._policy(queries))

        self.assertEqual(len(queries), 2)
        states = [float(frame["observation.state"][0]) for frame in writer.frames]
        np.testing.assert_allclose(states, [0.0, 0.1, 0.3, 0.6, 0.7, 0.9], atol=1e-6)  # the jerks 0.1, 0.2, 0.3 twice

    def test_the_expert_labels_every_step_of_a_block_the_policy_executes(self) -> None:
        _, writer, _, _ = self._run(policy=self._policy([]))

        for frame in writer.frames:
            _assert_label_is_the_plan_of_the_action(self, frame, 1.0)

    def test_the_expert_plans_at_every_step(self) -> None:
        planner, _, _, _ = self._run(policy=self._policy([]))

        self.assertEqual(planner.call_count, 6)

    def test_the_history_slides_at_every_step_of_a_block(self) -> None:
        queries: list[list[float]] = []

        _, writer, _, _ = self._run(policy=self._policy(queries))

        histories = [frame["observation.history"] for frame in writer.frames]
        np.testing.assert_allclose(histories[:4], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.1, 0.3], [0.1, 0.3, 0.6]], atol=1e-6)
        np.testing.assert_allclose(queries, [histories[0], histories[3]], atol=1e-6)  # asked at the first step of each block

    def test_a_block_is_the_experts_or_the_policys_as_a_whole_and_both_occur(self) -> None:
        _, writer, _, _ = self._run(steps=6, beta=0.5, policy=self._policy([]), trajectories=8)

        states = np.array([float(frame["observation.state"][0]) for frame in writer.frames]).reshape(8, 6)
        by_the_expert = np.isclose(np.diff(states, axis=1), 1.0)  # the jerks of steps 1 to 5; the expert's is 1.0
        blocks = [by_the_expert[:, :3], by_the_expert[:, 3:]]
        for block in blocks:
            self.assertTrue(np.all(block == block[:, :1]))  # one actor per block
        self.assertTrue(any(block.any() for block in blocks) and not all(block.all() for block in blocks))

    def test_the_realized_expert_fraction_counts_every_step_of_the_blocks_the_expert_executes(self) -> None:
        _, _, _, output = self._run(steps=6, beta=1.0, policy=self._policy([]))

        self.assertIn("realized_expert_fraction=1.000", output)
        self.assertIn("executed_steps=6", output)

    def test_a_failed_policy_solve_makes_the_block_the_experts_and_the_episode_goes_on(self) -> None:
        calls = 0

        def policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise PlannerSolveError("projector failed")
            return self.POLICY_JERKS

        _, writer, metrics, output = self._run(policy=policy)

        self.assertEqual(calls, 2)  # asked again at the next block
        states = [float(frame["observation.state"][0]) for frame in writer.frames]
        np.testing.assert_allclose(states, [0.0, 1.0, 2.0, 3.0, 3.1, 3.3], atol=1e-6)  # the expert's block, then the policy's
        self.assertEqual((metrics.num_episodes, metrics.discarded_episodes, metrics.policy_solve_fallbacks), (1, 0, 1))
        self.assertIn("realized_expert_fraction=0.500", output)

    def test_nothing_is_queried_with_only_the_expert_acting(self) -> None:
        def policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            raise AssertionError("the policy must not be queried")

        _, writer, _, _ = self._run(beta=1.0, policy=policy)

        np.testing.assert_allclose([float(frame["observation.state"][0]) for frame in writer.frames], np.arange(6.0), atol=1e-6)

    def test_the_policy_is_not_asked_again_after_the_episode_ends_inside_a_block(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=0.25)
        queries: list[list[float]] = []
        writer = _FakeDatasetWriter()

        metrics, _ = _collect(
            simulator, _ConstantPlanner(action=[1.0]), writer, steps=6, beta=0.0, policy_action_fn=self._policy(queries),
            initial_states=[[0.0]], execution_horizon=self.BLOCK,
        )

        self.assertEqual(len(queries), 1)  # the goal is reached with the second jerk
        self.assertEqual((metrics.success_rate, metrics.max_steps), (1.0, 2))


class EvaluatePolicyRolloutsTorchSeedingTests(unittest.TestCase):
    """A flow/safeflow policy's inference draws from an unseeded torch.randn
    for its ODE initial noise, so without pinning torch's RNG per episode,
    the exact same checkpoint on the exact same scenario can succeed or fail
    from pure sampling luck -- evaluate_policy_rollouts must call
    torch.manual_seed with a value derived only from that episode's own seed
    spec, so re-evaluating the same scenario reproduces the same draw.
    """

    def test_manual_seed_is_called_once_per_episode_with_the_derived_seed(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        with mock.patch("learning.dagger.rollout_evaluator.torch.manual_seed") as manual_seed:
            evaluate_policy_rollouts(
                simulator=simulator,
                num_episodes=3,
                num_steps=2,
                seed_start=100,
                action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
            )
        # evaluation_seed_specs yields plain ints seed_start, seed_start+1,
        # ... ; the torch seed is the *derived* (stream-ID-mixed) value, not
        # that raw int -- see torch_inference_seed_for_rollout.
        manual_seed.assert_has_calls([
            mock.call(torch_inference_seed_for_rollout(0, seed_spec=100)),
            mock.call(torch_inference_seed_for_rollout(0, seed_spec=101)),
            mock.call(torch_inference_seed_for_rollout(0, seed_spec=102)),
        ])

    def test_torch_seed_is_decorrelated_from_the_action_noise_seed(self) -> None:
        """Regression guard for the exact bug this stream ID exists to
        prevent: both seeds are derived from the same seed_spec, but must
        not collide or trivially track each other.
        """
        seed_spec = 100
        torch_seed = torch_inference_seed_for_rollout(0, seed_spec=seed_spec)
        noise_seed = action_noise_seed_for_rollout(0, seed_spec=seed_spec)
        self.assertNotEqual(torch_seed, noise_seed)

    def test_reevaluating_the_same_scenario_reproduces_the_same_seed(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        seeds_seen: list[list[int]] = [[], []]
        for run_idx in range(2):
            with mock.patch("learning.dagger.rollout_evaluator.torch.manual_seed", side_effect=seeds_seen[run_idx].append):
                evaluate_policy_rollouts(
                    simulator=simulator,
                    num_episodes=2,
                    num_steps=2,
                    seed_start=7,
                    action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
                )
        self.assertEqual(seeds_seen[0], seeds_seen[1])

    def test_the_action_fn_is_given_the_history_of_the_rollout(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        seen: list[list[float]] = []

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            seen.append(history.tolist())
            return np.array([[1.0]])

        evaluate_policy_rollouts(
            simulator=simulator, num_episodes=1, num_steps=4, seed_start=0, action_fn=action_fn,
            history_length=HISTORY_LENGTH, initial_states=[[0.0]],
        )

        self.assertEqual(seen, [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])

    def test_global_torch_rng_state_is_restored_after_evaluation(self) -> None:
        """Regression guard: torch.manual_seed(...) mutates the same
        process-wide generator(s) DAgger training's own compute_loss draws
        from (e.g. FlowPolicy.compute_loss's torch.randn_like/torch.rand) --
        pinning eval's own seed for reproducibility must not leak into the
        next round's training noise sequence.
        """
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        torch.manual_seed(12345)
        before_state = torch.get_rng_state().clone()
        evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=3,
            num_steps=2,
            seed_start=100,
            action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
        )
        after_state = torch.get_rng_state()
        self.assertTrue(torch.equal(before_state, after_state))


class RestartInitialStateRoundTests(unittest.TestCase):
    """Coverage for restart_initial_state_round: it must make initial-state/goal
    sampling reproducible across rounds that key off the same seed, without
    changing anything when left at its default.
    """

    @staticmethod
    def _sample_via_collect(*, round_index: int, restart_initial_state_round: bool) -> tuple[list[float], list[float]]:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        planner = _ConstantPlanner(action=[0.0])
        writer = _FakeDatasetWriter()
        collect_dagger_rollouts(
            simulator=simulator,
            expert_planner=planner,
            dataset_writer=writer,
            trajectories_per_iteration=1,
            steps_per_trajectory=1,
            action_noise_std=0.0,
            action_noise_seed=0,
            initial_state_seed=7,
            expert_mixing_beta=1.0,
            prediction_horizon=PREDICTION_HORIZON,
            history_length=HISTORY_LENGTH,
            execution_horizon=1,
            policy_action_fn=None,
            initial_states=None,
            goal_states=None,
            round_index=round_index,
            restart_initial_state_round=restart_initial_state_round,
        )
        # action=[0.0] never moves the state, so simulator.state is still exactly
        # the sampled initial state after the one recorded step.
        return simulator.goal.tolist(), simulator.state.tolist()

    def test_restart_true_makes_rounds_sharing_a_seed_sample_identically(self) -> None:
        round0 = self._sample_via_collect(round_index=0, restart_initial_state_round=True)
        round1 = self._sample_via_collect(round_index=1, restart_initial_state_round=True)
        self.assertEqual(round0, round1)

    def test_restart_false_preserves_todays_behavior_of_varying_by_round(self) -> None:
        round0 = self._sample_via_collect(round_index=0, restart_initial_state_round=False)
        round1 = self._sample_via_collect(round_index=1, restart_initial_state_round=False)
        self.assertNotEqual(round0, round1)


class EvaluatePolicyRolloutsSourceSplitTests(unittest.TestCase):
    """evaluate_policy_rollouts must report config- and random-sourced episode
    outcomes separately (DaggerEvalMetrics.config_*/random_*), not just the
    pooled success_rate -- the curriculum's explicit initial_states/goal_states
    are the leading `usable_count` episodes, everything after that falls back
    to simulator RNG sampling (see its own usable_count logic).
    """

    def test_config_and_random_successes_are_counted_separately(self) -> None:
        # goal_threshold=1000.0 with a constant zero action means:
        # - a config-sourced episode starting exactly at the threshold
        #   terminates instantly (reached_goal=True, 0 steps) every time.
        # - a random-sourced episode starts uniformly in [-1, 1] (see
        #   _FakeSimulator.random_initial_state) and a zero action never
        #   moves it, so it can never reach 1000.0 -- always a timeout.
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1000.0)
        metrics = evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=5,
            num_steps=3,
            seed_start=0,
            action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
            initial_states=[[1000.0], [1000.0]],
            goal_states=[[0.0], [0.0]],
        )
        assert metrics is not None
        self.assertEqual(metrics.num_episodes, 5)
        self.assertEqual(metrics.config_num_episodes, 2)
        self.assertEqual(metrics.config_successes, 2)
        self.assertEqual(metrics.random_num_episodes, 3)
        self.assertEqual(metrics.random_successes, 0)
        # Pooled rate still reflects both groups combined.
        self.assertAlmostEqual(metrics.success_rate, 2.0 / 5.0)

    def test_no_explicit_states_leaves_config_bucket_empty(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1000.0)
        metrics = evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=3,
            num_steps=2,
            seed_start=0,
            action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
        )
        assert metrics is not None
        self.assertEqual(metrics.config_num_episodes, 0)
        self.assertEqual(metrics.config_successes, 0)
        self.assertEqual(metrics.random_num_episodes, 3)


class EvaluatePolicyRolloutsFailureBreakdownTests(unittest.TestCase):
    """evaluate_policy_rollouts must report *why* a failed episode failed --
    collision, timeout, or solve_failure -- not just a pooled success_rate.
    A policy that times out while actively avoiding is a different (and
    better) outcome than one that collides outright, which success_rate
    alone can't distinguish.
    """

    def test_timeout_and_solve_failure_are_counted_separately(self) -> None:
        simulator = _FakeSimulator(goal_threshold=1000.0)

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            if float(np.asarray(observation)[0]) == 5.0:
                raise PlannerSolveError("forced failure for test")
            return np.array([[0.0]])

        metrics = evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=2,
            num_steps=3,
            seed_start=0,
            action_fn=action_fn,
            history_length=HISTORY_LENGTH,
            initial_states=[[0.0], [5.0]],
        )

        assert metrics is not None
        self.assertEqual(metrics.success_rate, 0.0)
        self.assertEqual(metrics.timeout_failures, 1)
        self.assertEqual(metrics.solve_failures, 1)

    def test_the_mean_inference_time_pools_the_calls_that_returned_an_action(self) -> None:
        simulator = _FakeSimulator(goal_threshold=1000.0)
        durations = iter([0.010, 0.030, 0.020])  # the call that fails is not timed

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            if float(np.asarray(observation)[0]) == 5.0:
                raise PlannerSolveError("forced failure for test")
            return np.array([[0.0]])

        clock = mock.patch("learning.dagger.rollout_evaluator.time.perf_counter", side_effect=self._clock(durations))
        with clock:
            metrics = evaluate_policy_rollouts(
                simulator=simulator, num_episodes=2, num_steps=3, seed_start=0, action_fn=action_fn,
                history_length=HISTORY_LENGTH, initial_states=[[0.0], [5.0]],
            )

        assert metrics is not None
        self.assertAlmostEqual(metrics.mean_inference_ms, 20.0)

    @staticmethod
    def _clock(durations):
        """A perf_counter whose consecutive (start, end) readings are ``durations`` apart."""
        readings: list[float] = []
        now = 0.0
        for duration in durations:
            readings += [now, now + duration]
            now += duration + 1.0
        return iter(readings + [now] * 20).__next__

    def test_an_evaluation_in_which_every_call_fails_has_no_inference_time(self) -> None:
        def failing(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            raise PlannerSolveError("forced failure for test")

        metrics = evaluate_policy_rollouts(
            simulator=_FakeSimulator(goal_threshold=1000.0), num_episodes=1, num_steps=2, seed_start=0,
            action_fn=failing, history_length=HISTORY_LENGTH, initial_states=[[0.0]],
        )

        assert metrics is not None
        self.assertIsNone(metrics.mean_inference_ms)

    def test_an_episode_that_touches_an_obstacle_fails_as_a_collision_even_at_the_goal(self) -> None:
        # the state steps to 1.0, which is both at the goal and inside the obstacle
        simulator = _FakeSimulator(goal_threshold=1.0, collision_threshold=1.0)

        metrics = evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=2,
            num_steps=3,
            seed_start=0,
            action_fn=lambda observation, history: np.array([[1.0]]),
            history_length=HISTORY_LENGTH,
            initial_states=[[0.0], [-5.0]],
        )

        assert metrics is not None
        self.assertEqual(metrics.collision_failures, 1)
        self.assertEqual(metrics.timeout_failures, 1)  # the second never gets near
        self.assertEqual(metrics.success_rate, 0.0)

    def test_successful_episodes_are_not_counted_as_any_failure(self) -> None:
        simulator = _FakeSimulator(goal_threshold=0.0)
        metrics = evaluate_policy_rollouts(
            simulator=simulator,
            num_episodes=2,
            num_steps=3,
            seed_start=0,
            action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
            initial_states=[[0.0], [0.0]],
        )
        assert metrics is not None
        self.assertEqual(metrics.success_rate, 1.0)
        self.assertEqual(metrics.timeout_failures, 0)
        self.assertEqual(metrics.solve_failures, 0)


class RolloutPolicyWithActionFnBlockTests(unittest.TestCase):
    """All the actions an ``action_fn`` call returns are executed one after the other before it is called again."""

    @staticmethod
    def _rollout(action_fn, *, num_steps=6, goal_threshold=1e9, collision_threshold=1e9, call_times=None):
        simulator = _FakeSimulator(collision_threshold=collision_threshold, goal_threshold=goal_threshold)
        outcome = rollout_policy_with_action_fn(
            simulator, np.array([0.0]), num_steps, action_fn, HISTORY_LENGTH, call_times=call_times
        )
        return simulator, outcome

    def test_every_returned_action_is_executed_and_the_calls_are_counted_not_the_steps(self) -> None:
        histories: list[list[float]] = []

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            histories.append(history.tolist())
            return np.array([[1.0], [2.0], [3.0]])

        call_times: list[float] = []
        simulator, outcome = self._rollout(action_fn, call_times=call_times)

        self.assertEqual(outcome, (False, 6, "timeout"))
        self.assertEqual((simulator.step_call_count, len(call_times)), (6, 2))
        self.assertEqual(histories, [[0.0, 0.0, 0.0], [1.0, 3.0, 6.0]])  # the history slid through the block

    def test_the_rollout_stops_at_num_steps_inside_a_block(self) -> None:
        simulator, outcome = self._rollout(lambda observation, history: np.ones((3, 1)), num_steps=4)

        self.assertEqual(outcome, (False, 4, "timeout"))
        self.assertEqual(simulator.step_call_count, 4)

    def test_the_rollout_stops_at_a_collision_inside_a_block(self) -> None:
        simulator, outcome = self._rollout(lambda observation, history: np.ones((3, 1)), collision_threshold=2.0)

        self.assertEqual(outcome, (False, 2, "collision"))
        self.assertEqual(simulator.step_call_count, 2)

    def test_the_rollout_stops_at_the_goal_inside_a_block(self) -> None:
        simulator, outcome = self._rollout(lambda observation, history: np.ones((3, 1)), goal_threshold=2.0)

        self.assertEqual(outcome, (True, 2, None))
        self.assertEqual(simulator.step_call_count, 2)

    def test_a_solve_failure_reports_the_steps_executed_before_the_failing_call(self) -> None:
        calls = 0

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise PlannerSolveError("forced failure for test")
            return np.ones((3, 1))

        call_times: list[float] = []
        with contextlib.redirect_stdout(io.StringIO()):
            _, outcome = self._rollout(action_fn, num_steps=10, call_times=call_times)

        self.assertEqual(outcome, (False, 3, "solve_failure"))
        self.assertEqual(len(call_times), 1)  # the failed call is not timed

    def test_evaluation_metrics_count_the_calls_of_the_inference_time_not_the_steps(self) -> None:
        durations = iter([0.010, 0.030])
        clock = mock.patch("learning.dagger.rollout_evaluator.time.perf_counter", side_effect=EvaluatePolicyRolloutsFailureBreakdownTests._clock(durations)
        )

        with clock:
            metrics = evaluate_policy_rollouts(
                simulator=_FakeSimulator(goal_threshold=1e9), num_episodes=1, num_steps=6, seed_start=0,
                action_fn=lambda observation, history: np.ones((3, 1)), history_length=HISTORY_LENGTH, initial_states=[[0.0]],
            )

        assert metrics is not None
        self.assertAlmostEqual(metrics.mean_inference_ms, 20.0)  # two calls for six steps
        self.assertEqual(metrics.max_steps, 6)


class SetupEpisodeStartTests(unittest.TestCase):
    """Collection and evaluation start an episode through the one helper ``_setup_episode_start``."""

    def setUp(self) -> None:
        self.simulator = _FakeSimulator()
        self.baseline = np.array([0.25])
        self.simulator.set_goal(self.baseline)
        self.states = [np.array([0.5]), np.array([0.6])]
        self.goals = [np.array([0.7]), np.array([0.8])]

    def _start(self, index: int, usable: int, goals: list, seed: int = 3):
        return _setup_episode_start(self.simulator, index, usable, self.states, goals, self.baseline, seed)

    def test_a_provided_episode_takes_its_state_and_its_goal_from_the_lists(self) -> None:
        state = self._start(1, usable=2, goals=self.goals)

        np.testing.assert_array_equal(state, [0.6])
        np.testing.assert_array_equal(self.simulator.goal, [0.8])

    def test_a_provided_state_without_goals_draws_the_goal_from_the_seed(self) -> None:
        state = self._start(0, usable=2, goals=[], seed=3)
        first_goal = self.simulator.goal.copy()
        self._start(0, usable=2, goals=[], seed=3)

        np.testing.assert_array_equal(state, [0.5])
        np.testing.assert_array_equal(self.simulator.goal, first_goal)  # the same seed, the same goal
        self.assertNotEqual(float(first_goal[0]), float(self.baseline[0]))

    def test_an_episode_beyond_the_provided_ones_restores_the_baseline_goal_and_samples_a_start(self) -> None:
        self.simulator.set_goal(np.array([9.0]))  # what an earlier explicit episode left behind

        with mock.patch("learning.dagger.episode_starts.sample_initial_state", return_value=np.array([0.1])) as sample:
            state = self._start(2, usable=2, goals=self.goals, seed=5)

        np.testing.assert_array_equal(state, [0.1])
        np.testing.assert_array_equal(self.simulator.goal, self.baseline)
        self.assertEqual(sample.call_args.args[1], 5)


class ApplyExecutionNoiseTests(unittest.TestCase):
    """apply_execution_noise perturbs the executed action with seeded Gaussian noise."""

    def test_zero_noise_returns_the_action_unchanged(self) -> None:
        action = np.array([0.3])
        self.assertIs(apply_execution_noise(action, 0.0), action)

    def test_noise_perturbs_the_action_and_is_reproducible_for_the_same_rng_seed(self) -> None:
        action = np.array([0.3])

        first = apply_execution_noise(action, 0.1, np.random.default_rng(5))
        second = apply_execution_noise(action, 0.1, np.random.default_rng(5))

        np.testing.assert_array_equal(first, second)
        self.assertNotEqual(first[0], action[0])


class _StubPolicy:
    """Records the policy input it is queried with and returns a fixed action tensor."""

    def __init__(self, output: torch.Tensor, execution_horizon: int = 1) -> None:
        self.output = output
        self.execution_horizon = execution_horizon
        self.received: dict[str, torch.Tensor] | None = None
        self.queried_in_inference_mode: bool | None = None

    def select_action(self, observation_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        self.received = dict(observation_dict)
        self.queried_in_inference_mode = torch.is_inference_mode_enabled()
        return self.output


class BuildPolicyActionChunkTests(unittest.TestCase):
    """build_policy_action_chunk queries the policy once, on a batch of one built from simulator.policy_observation, and hands
    back the full predicted action chunk ``(horizon, nu)``.
    """

    HISTORY = np.array([0.1, 0.3, 0.5])

    def test_returns_the_full_action_chunk(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)
        chunk = torch.tensor([[[0.5, 0.25], [3.0, 4.0], [5.0, 6.0]]])  # (batch, horizon, nu)

        actions = build_policy_action_chunk(
            simulator, _StubPolicy(chunk, execution_horizon=2), np.array([0.5]), self.HISTORY, torch.device("cpu")
        )

        self.assertEqual(actions.shape, (3, 2))
        np.testing.assert_allclose(actions, [[0.5, 0.25], [3.0, 4.0], [5.0, 6.0]])

    def test_an_execution_horizon_of_one_returns_the_full_chunk(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)

        actions = build_policy_action_chunk(
            simulator, _StubPolicy(torch.ones(1, 3, 2)), np.array([0.5]), self.HISTORY, torch.device("cpu")
        )

        self.assertEqual(actions.shape, (3, 2))

    def test_policy_input_is_a_batch_of_one_with_exactly_the_three_observation_keys(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)
        simulator.set_goal(np.array([0.25]))
        policy = _StubPolicy(torch.zeros(1, 3, 2))

        build_policy_action_chunk(simulator, policy, np.array([0.5]), self.HISTORY, torch.device("cpu"))

        assert policy.received is not None
        self.assertEqual(
            set(policy.received), {"observation.environment_state", "observation.state", "observation.history"}
        )
        expected = {
            "observation.environment_state": [[0.25]],
            "observation.state": [[0.5]],
            "observation.history": [self.HISTORY.tolist()],
        }
        for name, values in expected.items():
            self.assertEqual(policy.received[name].dtype, torch.float32, name)
            np.testing.assert_allclose(policy.received[name].numpy(), values, err_msg=name)
        self.assertTrue(policy.queried_in_inference_mode)

    def test_malformed_policy_output_is_rejected(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)
        # Not a batch of chunks, too many dimensions, or a chunk without an action
        for output in (torch.zeros(2), torch.zeros(1, 2), torch.zeros(1, 2, 3, 4), torch.zeros(1, 0, 2)):
            with self.subTest(shape=tuple(output.shape)):
                with self.assertRaises(ValueError):
                    build_policy_action_chunk(
                        simulator, _StubPolicy(output), np.array([0.5]), self.HISTORY, torch.device("cpu")
                    )

    def test_a_chunk_shorter_than_the_execution_horizon_is_rejected(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)

        with self.assertRaises(ValueError):
            build_policy_action_chunk(
                simulator, _StubPolicy(torch.zeros(1, 2, 2), execution_horizon=3), np.array([0.5]), self.HISTORY, torch.device("cpu")
            )

    def test_the_policy_action_chunk_function_is_the_same_query_on_the_cpu(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=1.0)
        chunk = torch.tensor([[[0.5], [1.5], [2.5]]])

        actions = make_policy_action_chunk_fn(simulator, _StubPolicy(chunk, execution_horizon=2))(np.array([0.5]), self.HISTORY)

        np.testing.assert_allclose(actions, [[0.5], [1.5], [2.5]])


class DefaultFrameBuilderTests(unittest.TestCase):
    """collect_dagger_rollouts formats frames with
    data_utils.format_dataset_frame -- ONE mapping per step (the arm is a
    single robot) -- and adds the LeRobot ``task`` string: the simulator's task_description.
    """

    @staticmethod
    def _collect(simulator: _FakeSimulator) -> _FakeDatasetWriter:
        writer = _FakeDatasetWriter()
        collect_dagger_rollouts(
            simulator=simulator,
            expert_planner=_ConstantPlanner(action=[1.0]),
            dataset_writer=writer,
            trajectories_per_iteration=1,
            steps_per_trajectory=1,
            action_noise_std=0.0,
            action_noise_seed=0,
            initial_state_seed=0,
            expert_mixing_beta=1.0,
            prediction_horizon=PREDICTION_HORIZON,
            history_length=HISTORY_LENGTH,
            execution_horizon=1,
            policy_action_fn=None,
            initial_states=[[0.0]],
            goal_states=None,
        )
        return writer

    def test_frames_are_the_formatted_dataset_frames_with_the_simulators_task_description(self) -> None:
        simulator = _FakeSimulator(collision_threshold=10.0, goal_threshold=100.0)
        simulator.task_description = "reach fake target"

        writer = self._collect(simulator)

        self.assertEqual(len(writer.frames), 1)
        frame = writer.frames[0]
        self.assertEqual(
            set(frame),
            {"observation.environment_state", "observation.state", "observation.history", "action", "task"},
        )
        self.assertEqual(frame["task"], "reach fake target")
        np.testing.assert_allclose(frame["observation.state"], [0.0])
        np.testing.assert_allclose(frame["observation.history"], [0.0] * HISTORY_LENGTH)  # the start repeated
        # The first prediction_horizon rows of the expert's plan (the states 1 and 2 steps ahead), flattened row by row
        np.testing.assert_allclose(frame["action"], [1.0, 2.0])
        self.assertEqual(writer.episode_boundaries, [1])


class RolloutsWithTheArmTests(unittest.TestCase):
    """The same entry points on the real FrankaSystem and its OMPL + 3rd-order path-timing expert instead of the 1-D fake: a few steps
    from a start near the ready pose towards a nearby goal pose, so this stays fast and deterministic -- what it checks is
    the interfaces (frame schema, the 12-dim goal, the history, the policy input), not task success.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.initial_state = rest_state(cls.simulator)
        cls.goal = pose_goal(cls.simulator, cls.initial_state[: cls.simulator.n] + 0.1)

    def _collect(self, simulator: FrankaSystem, config: dict, writer: _FakeDatasetWriter, **kwargs) -> object:
        settings = dict(
            trajectories_per_iteration=1,
            steps_per_trajectory=3,
            action_noise_std=0.0,
            action_noise_seed=0,
            initial_state_seed=0,
            expert_mixing_beta=1.0,
            prediction_horizon=PREDICTION_HORIZON,
            history_length=HISTORY_LENGTH,
            execution_horizon=EXECUTION_HORIZON,
            policy_action_fn=None,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return collect_dagger_rollouts(
                simulator=simulator,
                expert_planner=PlannerFactory.create(config["expert"], simulator, config),
                dataset_writer=writer,
                **{**settings, **kwargs},
            )

    def test_collect_dagger_rollouts_writes_frames_matching_the_dataset_schema(self) -> None:
        simulator = self.simulator
        writer = _FakeDatasetWriter()

        metrics = self._collect(
            simulator, self.config, writer, initial_states=[self.initial_state.tolist()], goal_states=[self.goal.tolist()]
        )

        self.assertEqual(metrics.num_episodes, 1)
        self.assertEqual(len(writer.frames), 3)
        self.assertEqual(writer.episode_boundaries, [3])
        features = build_dataset_features(simulator, PREDICTION_HORIZON, HISTORY_LENGTH)
        self.assertEqual(set(features), {"observation.environment_state", "observation.state", "observation.history", "action"})
        for frame in writer.frames:
            self.assertEqual(set(frame), set(features) | {"task"})
            for name, feature in features.items():
                self.assertEqual(frame[name].shape, tuple(feature["shape"]), name)
            self.assertEqual(frame["task"], simulator.task_description)
            # the goal in the TCP frame: the goal comes back from it and the state
            np.testing.assert_allclose(
                simulator.observation_from_policy(
                    frame["observation.environment_state"].astype(float), frame["observation.state"].astype(float)
                )[: simulator.goal_dim],
                self.goal,
                atol=1e-4,
            )
        np.testing.assert_allclose(writer.frames[0]["observation.state"], self.initial_state, atol=1e-6)

    def test_the_history_of_a_frame_ends_at_its_state_and_slides_with_the_rollout(self) -> None:
        simulator, n = self.simulator, self.simulator.n
        writer = _FakeDatasetWriter()

        self._collect(
            simulator, self.config, writer, initial_states=[self.initial_state.tolist()], goal_states=[self.goal.tolist()]
        )

        histories = [frame["observation.history"].astype(float).reshape(HISTORY_LENGTH, n) for frame in writer.frames]
        np.testing.assert_allclose(histories[0], np.tile(self.initial_state[:n], (HISTORY_LENGTH, 1)), atol=1e-6)
        for frame, history in zip(writer.frames, histories):
            np.testing.assert_allclose(history[-1], frame["observation.state"][:n], atol=1e-6)
        for previous, history in zip(histories, histories[1:]):
            np.testing.assert_allclose(history[:-1], previous[1:], atol=1e-6)

    def test_the_label_of_a_frame_is_the_experts_positions_plan_that_the_arm_follows(self) -> None:
        simulator, n = self.simulator, self.simulator.n
        writer = _FakeDatasetWriter()

        self._collect(
            simulator, self.config, writer, initial_states=[self.initial_state.tolist()], goal_states=[self.goal.tolist()]
        )

        for step, frame in enumerate(writer.frames[:-1]):
            plan = frame["action"].reshape(PREDICTION_HORIZON, n)
            self.assertTrue(np.all(np.isfinite(plan)))
            # the expert's step tracks the first row of its plan
            np.testing.assert_allclose(plan[0], writer.frames[step + 1]["observation.state"][:n], atol=0.05)

    def test_evaluate_policy_rollouts_queries_the_policy_through_build_policy_action_chunk(self) -> None:
        simulator = self.simulator
        policy = PolicyFactory.create(
            PolicySpec(
                policy_type="flow",
                position_dim=simulator.n,
                cond_dim=simulator.environment_dim + HISTORY_LENGTH * simulator.n,
                history_length=HISTORY_LENGTH,
                execution_horizon=EXECUTION_HORIZON,
                prediction_horizon=4,
                position_scale=tuple(simulator.position_scale.tolist()),
                policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
            ),
            simulator,
            self.config,
        )
        policy.network.eval()
        actions: list[np.ndarray] = []
        histories: list[np.ndarray] = []

        def action_fn(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            histories.append(history)
            action = build_policy_action_chunk(simulator, policy, observation, history, torch.device("cpu"))[: policy.execution_horizon]
            actions.append(action)
            return action

        with contextlib.redirect_stdout(io.StringIO()):
            metrics = evaluate_policy_rollouts(
                simulator=simulator,
                num_episodes=2,
                num_steps=2,
                seed_start=0,
                action_fn=action_fn,
                history_length=HISTORY_LENGTH,
                reset_fn=policy.reset,
                initial_states=[self.initial_state.tolist()],
                goal_states=[self.goal.tolist()],
            )

        assert metrics is not None
        self.assertEqual(metrics.num_episodes, 2)
        # The first episode is sourced from the explicit initial state/goal pose, the second from
        # the simulator's own random sampling.
        self.assertEqual((metrics.config_num_episodes, metrics.random_num_episodes), (1, 1))
        failures = metrics.timeout_failures + metrics.solve_failures
        self.assertEqual(failures + round(metrics.success_rate * metrics.num_episodes), metrics.num_episodes)
        self.assertGreaterEqual(len(actions), 2)
        for action in actions:
            self.assertEqual(action.shape, (EXECUTION_HORIZON, simulator.nu))
            self.assertTrue(np.all(np.isfinite(action)))
        np.testing.assert_allclose(histories[0], np.tile(self.initial_state[: simulator.n], HISTORY_LENGTH), atol=1e-6)

    def test_parallel_workers_produce_the_same_frames_and_metrics_as_one_process(self) -> None:
        config = {**self.config, "randomize_goal": True}
        worker_spec = RolloutWorkerSpec(config=config, need_expert=True)
        writers = [_FakeDatasetWriter(), _FakeDatasetWriter()]
        metrics_by_workers = []
        for num_workers, writer in zip((1, 2), writers):
            metrics_by_workers.append(
                self._collect(
                    FrankaSystem(config), config, writer,
                    trajectories_per_iteration=2, steps_per_trajectory=2, num_workers=num_workers, worker_spec=worker_spec,
                )
            )

        self.assertEqual(metrics_by_workers[0], metrics_by_workers[1])
        self.assertEqual(writers[0].episode_boundaries, writers[1].episode_boundaries)
        for frame_single, frame_multi in zip(writers[0].frames, writers[1].frames):
            for key in ("observation.environment_state", "observation.state", "observation.history", "action"):
                np.testing.assert_allclose(frame_single[key], frame_multi[key], atol=1e-6)

    def test_evaluate_policy_rollouts_reports_surface_metrics_only_on_surface_systems(self) -> None:
        fake_sim = _FakeSimulator(collision_threshold=1e9, goal_threshold=1000.0)
        non_surface_metrics = evaluate_policy_rollouts(
            simulator=fake_sim,
            num_episodes=2,
            num_steps=2,
            seed_start=0,
            action_fn=lambda observation, history: np.array([[0.0]]),
            history_length=HISTORY_LENGTH,
        )
        assert non_surface_metrics is not None
        self.assertIsNone(non_surface_metrics.surface)
        self.assertNotIn("eval_surface", non_surface_metrics.to_dict())

        from planning.config import load_and_validate_system_config

        wipe_cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml"))
        surface_sim = FrankaSystem(wipe_cfg)
        zero_action = np.zeros((1, surface_sim.nu), dtype=float)
        surface_metrics = evaluate_policy_rollouts(
            simulator=surface_sim,
            num_episodes=2,
            num_steps=2,
            seed_start=0,
            action_fn=lambda observation, history: zero_action,
            history_length=HISTORY_LENGTH,
        )
        assert surface_metrics is not None and surface_metrics.surface is not None
        self.assertLessEqual(surface_metrics.surface.worst_standoff_mm, 5.0 + 1e-6)
        surface_dict = surface_metrics.to_dict()["eval_surface"]
        self.assertIn("mean_sum_standoff_mm", surface_dict)
        self.assertIn("mean_integrated_standoff_mm_s", surface_dict)
        self.assertIn("strict_success_rate", surface_dict)

    def test_collection_single_vs_multi_worker_stochastic_policy_parity_and_rng_isolation(self) -> None:
        horizon = 4
        policy_spec = PolicySpec(
            policy_type="flow",
            position_dim=self.simulator.n,
            cond_dim=self.simulator.environment_dim + HISTORY_LENGTH * self.simulator.n,
            history_length=HISTORY_LENGTH,
            execution_horizon=EXECUTION_HORIZON,
            prediction_horizon=horizon,
            position_scale=tuple(self.simulator.position_scale.tolist()),
            policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
        )
        policy = PolicyFactory.create(policy_spec, self.simulator, self.config)
        policy.network.eval()
        action_fn = make_policy_action_chunk_fn(self.simulator, policy)
        worker_spec = RolloutWorkerSpec(
            config=self.config,
            policy_spec=policy_spec,
            policy_state_dict={k: v.detach().cpu().numpy() for k, v in policy.network.state_dict().items()},
            need_expert=True,
        )

        # Reference sequence from caller RNG that must be untouched by 1-worker collection.
        torch.manual_seed(999)
        expected_caller_draw = torch.rand(6)

        torch.manual_seed(999)
        w1 = _FakeDatasetWriter()
        m1 = self._collect(
            self.simulator, self.config, w1,
            trajectories_per_iteration=2, steps_per_trajectory=3, prediction_horizon=horizon,
            expert_mixing_beta=0.0, policy_action_fn=action_fn, policy_reset_fn=policy.reset,
            num_workers=1,
            initial_states=[self.initial_state.tolist()], goal_states=[self.goal.tolist()],
        )
        actual_caller_draw = torch.rand(6)
        torch.testing.assert_close(actual_caller_draw, expected_caller_draw)

        w2 = _FakeDatasetWriter()
        m2 = self._collect(
            self.simulator, self.config, w2,
            trajectories_per_iteration=2, steps_per_trajectory=3, prediction_horizon=horizon,
            expert_mixing_beta=0.0, policy_action_fn=action_fn, policy_reset_fn=policy.reset,
            num_workers=2, worker_spec=worker_spec,
            initial_states=[self.initial_state.tolist()], goal_states=[self.goal.tolist()],
        )
        self.assertEqual(m1, m2)
        for f1, f2 in zip(w1.frames, w2.frames):
            np.testing.assert_allclose(f1["observation.state"], f2["observation.state"], atol=1e-6)
            np.testing.assert_allclose(f1["action"], f2["action"], atol=1e-6)

    def test_expert_drawn_blocks_never_query_policy_or_inflate_fallbacks(self) -> None:
        simulator = _FakeSimulator(collision_threshold=1e9, goal_threshold=1e9)
        planner = _ConstantPlanner(action=[1.0])
        writer = _FakeDatasetWriter()
        queried_states: list[float] = []

        def strict_policy(observation: np.ndarray, history: np.ndarray) -> np.ndarray:
            queried_states.append(float(observation[0]))
            return np.full((2, 1), 0.1, dtype=float)

        metrics, _ = _collect(
            simulator, planner, writer, trajectories=4, steps=6, beta=0.5,
            policy_action_fn=strict_policy, initial_states=[[0.0]], execution_horizon=2,
        )
        self.assertEqual(metrics.policy_solve_fallbacks, 0)
        # Check every block across 4 episodes of 6 steps (3 blocks per episode = 12 blocks):
        # if a block starts at state s_0, expert acts iff s_1 - s_0 == 1.0, policy acts iff s_1 - s_0 == 0.1.
        states = np.array([float(f["observation.state"][0]) for f in writer.frames]).reshape(4, 6)
        policy_block_starts: list[float] = []
        for ep in range(4):
            for block_idx in range(3):
                s0, s1 = float(states[ep, 2 * block_idx]), float(states[ep, 2 * block_idx + 1])
                if np.isclose(s1 - s0, 0.1):
                    policy_block_starts.append(s0)
        np.testing.assert_allclose(queried_states, policy_block_starts, atol=1e-12)

    def test_mixed_collection_clears_projector_warm_start_on_expert_blocks(self) -> None:
        horizon = 4
        policy_spec = PolicySpec(
            policy_type="flow",
            position_dim=self.simulator.n,
            cond_dim=self.simulator.environment_dim + HISTORY_LENGTH * self.simulator.n,
            history_length=HISTORY_LENGTH,
            execution_horizon=EXECUTION_HORIZON,
            prediction_horizon=horizon,
            position_scale=tuple(self.simulator.position_scale.tolist()),
            policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
        )
        inner = PolicyFactory.create(policy_spec, self.simulator, self.config)
        assert isinstance(inner, FlowPolicy)
        policy = SafeFlowMPCPolicy(
            FlowPolicy(inner.velocity_net, inner.manifold, None, inner.history_length, inner.execution_horizon),
            TrajectoryProjector(
                self.simulator, ProjectionConfig.from_mapping(self.config), horizon=horizon, tick_steps=EXECUTION_HORIZON
            ),
        )
        policy.network.eval()
        self.simulator.set_goal(self.goal)

        def _fake_step_action(obs: np.ndarray, hist: np.ndarray) -> np.ndarray:
            return build_policy_action_chunk(self.simulator, policy, obs, hist, torch.device("cpu"))

        guess_before_query: list[bool] = []
        after_expert_count = 0
        consecutive_policy_count = 0
        prev_was_expert = False

        original_notify = policy.notify_external_step
        original_reset = policy.reset

        def tracked_reset() -> None:
            nonlocal prev_was_expert
            prev_was_expert = False
            original_reset()

        def tracked_notify() -> None:
            nonlocal prev_was_expert
            prev_was_expert = True
            original_notify()
            self.assertIsNone(policy.projector.next_chunk_guess())

        def tracked_action(obs: np.ndarray, hist: np.ndarray) -> np.ndarray:
            nonlocal prev_was_expert, after_expert_count, consecutive_policy_count
            has_guess = policy.projector.next_chunk_guess() is not None
            if prev_was_expert:
                after_expert_count += 1
                self.assertFalse(has_guess)
            elif guess_before_query:
                consecutive_policy_count += 1
            guess_before_query.append(has_guess)
            prev_was_expert = False
            return _fake_step_action(obs, hist)

        writer = _FakeDatasetWriter()
        metrics = self._collect(
            self.simulator, self.config, writer,
            trajectories_per_iteration=6, steps_per_trajectory=6, prediction_horizon=horizon,
            expert_mixing_beta=0.5,
            policy_action_fn=tracked_action,
            policy_reset_fn=tracked_reset,
            policy_external_step_fn=tracked_notify,
            initial_states=[self.initial_state.tolist()] * 6, goal_states=[self.goal.tolist()] * 6,
        )
        self.assertGreater(after_expert_count, 0)
        self.assertGreater(consecutive_policy_count, 0)
        self.assertEqual(metrics.policy_solve_fallbacks, 0)
        self.assertTrue(any(guess_before_query))


class MujocoEvaluationPlantTests(unittest.TestCase):
    """DAgger Franka evaluation runs in 1 kHz MuJoCo, ignoring virtual collides and failing on contact/cup_drop."""

    def _franka_sim(self, **overrides):
        from planning.config import validate_system_config

        cfg = {**pinned_config(), **overrides}
        return FrankaSystem(validate_system_config(cfg))

    def test_mujoco_eval_ignores_virtual_collides_when_physical_contact_is_zero(self) -> None:
        sim = self._franka_sim()
        state0 = rest_state(sim)
        zero_chunk = np.zeros((4, sim.nu), dtype=float)
        with mock.patch.object(sim, "collides", return_value=True):
            metrics = evaluate_policy_rollouts(
                simulator=sim,
                num_episodes=1,
                num_steps=2,
                seed_start=0,
                action_fn=lambda obs, hist: zero_chunk,
                history_length=HISTORY_LENGTH,
                initial_states=[state0.tolist()],
                goal_states=[pose_goal(sim, state0[: sim.n] + 0.25).tolist()],
                execution_horizon=1,
            )
        assert metrics is not None and metrics.physics is not None
        self.assertEqual(metrics.collision_failures, 0)
        self.assertEqual(metrics.physics.physical_collision_episodes, 0)
        self.assertEqual(metrics.timeout_failures, 1)

    def test_mujoco_eval_terminates_on_physical_obstacle_contact(self) -> None:
        base_sim = self._franka_sim()
        state0 = rest_state(base_sim)
        tcp = base_sim.tcp_position(state0[: base_sim.n]).tolist()
        obs_sim = self._franka_sim(obstacles=[{"position": tcp, "radius": 0.15}])
        zero_chunk = np.zeros((4, obs_sim.nu), dtype=float)
        metrics = evaluate_policy_rollouts(
            simulator=obs_sim,
            num_episodes=1,
            num_steps=3,
            seed_start=0,
            action_fn=lambda obs, hist: zero_chunk,
            history_length=HISTORY_LENGTH,
            initial_states=[state0.tolist()],
            goal_states=[pose_goal(obs_sim, state0[: obs_sim.n] + 0.25).tolist()],
            execution_horizon=1,
        )
        assert metrics is not None and metrics.physics is not None
        self.assertEqual(metrics.collision_failures, 1)
        self.assertEqual(metrics.physics.physical_collision_episodes, 1)
        self.assertEqual(metrics.success_rate, 0.0)

    def test_mujoco_eval_records_cup_drop_failure_even_at_goal(self) -> None:
        from systems.mujoco.mujoco_pd_simulator import PhysicsStepTelemetry
        from learning.dagger.evaluation_plant import MujocoEvaluationPlant
        from learning.dagger.rollout_evaluator import rollout_policy_with_action_fn

        sim = self._franka_sim()
        state0 = rest_state(sim)
        goal = pose_goal(sim, state0[: sim.n])
        sim.reset(state0)
        sim.set_goal(goal)
        fake_mj = mock.Mock()
        fake_mj.has_cup = True
        fake_mj.reset.return_value = state0.copy()
        fake_mj.step_control_period.return_value = (
            state0.copy(),
            PhysicsStepTelemetry(
                rms_joint_tracking_error_rad=0.001,
                max_joint_tracking_error_rad=0.002,
                peak_torque_utilization=0.3,
                peak_torque_rate_utilization=0.5,
                obstacle_contact_substeps=0,
                surface_contact_substeps=0,
                max_obstacle_force_n=0.0,
                max_surface_force_n=0.0,
                has_cup=True,
                max_cup_tilt_deg=45.0,
                max_cup_slip_m=0.08,
                cup_dropped=True,
            ),
        )
        plant = MujocoEvaluationPlant(sim, physics_sim=fake_mj)
        outcome = rollout_policy_with_action_fn(
            sim,
            state0 + np.concatenate([np.full(sim.n, 0.5), np.zeros(2 * sim.n)]),
            num_steps=3,
            action_fn=lambda obs, hist: np.zeros((2, sim.nu), dtype=float),
            history_length=HISTORY_LENGTH,
            plant=plant,
            execution_horizon=1,
        )
        self.assertEqual(outcome, (False, 1, "cup_drop"))
        phys = plant.episode_physics()
        self.assertTrue(phys.has_cup and phys.cup_dropped)

    def test_mujoco_eval_parallel_workers_populate_physics_matching_serial(self) -> None:
        cfg = pinned_config()
        sim = FrankaSystem(cfg)
        state0 = rest_state(sim)
        goal = pose_goal(sim, state0[: sim.n] + 0.15)
        policy_spec = PolicySpec(
            policy_type="flow",
            position_dim=sim.n,
            cond_dim=sim.environment_dim + HISTORY_LENGTH * sim.n,
            history_length=HISTORY_LENGTH,
            execution_horizon=EXECUTION_HORIZON,
            prediction_horizon=4,
            position_scale=tuple(sim.position_scale.tolist()),
            policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
        )
        policy = PolicyFactory.create(policy_spec, sim, cfg)
        policy.network.eval()
        state_dict = {k: v.detach().cpu().numpy() for k, v in policy.network.state_dict().items()}
        worker_spec = RolloutWorkerSpec(
            config=cfg, policy_spec=policy_spec, policy_state_dict=state_dict, need_expert=False
        )
        results = []
        for num_workers in (1, 2):
            with contextlib.redirect_stdout(io.StringIO()):
                results.append(
                    evaluate_policy_rollouts(
                        simulator=sim,
                        num_episodes=2,
                        num_steps=2,
                        seed_start=0,
                        history_length=HISTORY_LENGTH,
                        initial_states=[state0.tolist(), state0.tolist()],
                        goal_states=[goal.tolist(), goal.tolist()],
                        num_workers=num_workers,
                        worker_spec=worker_spec,
                        execution_horizon=EXECUTION_HORIZON,
                        policy=policy,
                    )
                )
        m1, m2 = results
        assert m1 is not None and m2 is not None and m1.physics is not None and m2.physics is not None
        self.assertEqual(m1.success_rate, m2.success_rate)
        self.assertEqual(m1.collision_failures, m2.collision_failures)
        self.assertEqual(m1.cup_drop_failures, m2.cup_drop_failures)
        self.assertEqual(m1.physics.physical_collision_episodes, m2.physics.physical_collision_episodes)
        self.assertAlmostEqual(
            m1.physics.mean_rms_tracking_error_rad, m2.physics.mean_rms_tracking_error_rad, places=5
        )

    def test_single_process_evaluate_policy_rollouts_forwards_planned_state(self) -> None:
        from learning.dagger.evaluation_plant import MujocoEvaluationPlant
        from systems.mujoco.mujoco_pd_simulator import PhysicsStepTelemetry

        sim = self._franka_sim()
        state0 = rest_state(sim)
        goal = pose_goal(sim, state0[: sim.n] + 0.15)
        action_chunk = np.zeros((4, sim.nu), dtype=float)
        action_chunk[0, 0] = 0.5
        measured1 = state0.copy()
        measured1[0] += 0.005  # within PLANNED_STATE_RESEED_TOL (0.02 rad), differs from planned state
        fake_mj = mock.Mock()
        fake_mj.has_cup = False
        fake_mj.reset.return_value = state0.copy()
        fake_mj.step_control_period.return_value = (
            measured1.copy(),
            PhysicsStepTelemetry(0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0),
        )
        plant = MujocoEvaluationPlant(sim, physics_sim=fake_mj)

        seen_states: list[np.ndarray] = []

        class RecordingPolicy:
            execution_horizon = 1

            def reset(self) -> None:
                pass

            def select_action(self, obs_batch: dict[str, torch.Tensor]) -> torch.Tensor:
                seen_states.append(obs_batch["observation.state"][0].detach().cpu().numpy().copy())
                return torch.from_numpy(action_chunk).float().unsqueeze(0)

        evaluate_policy_rollouts(
            simulator=sim,
            num_episodes=1,
            num_steps=2,
            seed_start=0,
            history_length=HISTORY_LENGTH,
            initial_states=[state0.tolist()],
            goal_states=[goal.tolist()],
            num_workers=1,
            plant=plant,
            policy=RecordingPolicy(),
        )
        expected_planned1 = sim.step(state0, action_chunk[0])
        self.assertEqual(len(seen_states), 2)
        np.testing.assert_allclose(seen_states[0], state0, atol=1e-6)
        np.testing.assert_allclose(seen_states[1], expected_planned1, atol=1e-6)
        self.assertGreater(float(np.max(np.abs(seen_states[1] - measured1))), 1e-3)

    def test_mujoco_eval_plant_advances_planned_state_and_reseeds_on_large_tracking_error(self) -> None:
        from learning.dagger.evaluation_plant import PLANNED_STATE_RESEED_TOL, MujocoEvaluationPlant
        from systems.mujoco.mujoco_pd_simulator import PhysicsStepTelemetry

        sim = self._franka_sim()
        state0 = rest_state(sim)
        action_chunk = np.zeros((4, sim.nu), dtype=float)
        action_chunk[0, 0] = 0.5

        plant = MujocoEvaluationPlant(sim)
        measured0 = plant.reset(state0)
        np.testing.assert_allclose(plant.current_planner_state(), measured0)
        expected_planned = sim.step(measured0, action_chunk[0])
        measured1, failure = plant.step(measured0, action_chunk)
        self.assertIsNone(failure)
        np.testing.assert_allclose(plant.current_planner_state(), expected_planned, atol=1e-10)
        self.assertGreater(float(np.max(np.abs(measured1[: sim.n] - expected_planned[: sim.n]))), 0.0)

        drifted = expected_planned.copy()
        drifted[0] += PLANNED_STATE_RESEED_TOL + 0.01
        fake_mj = mock.Mock()
        fake_mj.has_cup = False
        fake_mj.reset.return_value = state0.copy()
        fake_mj.step_control_period.return_value = (
            drifted,
            PhysicsStepTelemetry(0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0),
        )
        reseed_plant = MujocoEvaluationPlant(sim, physics_sim=fake_mj)
        reseed_plant.reset(state0)
        next_meas, _ = reseed_plant.step(state0, action_chunk)
        np.testing.assert_allclose(reseed_plant.current_planner_state(), next_meas)


if __name__ == "__main__":
    unittest.main()
