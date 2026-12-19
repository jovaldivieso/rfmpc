from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import meshcat.geometry as g
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from systems.franka.franka_system import Q_READY, FrankaSystem
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.planner_factory import PlannerFactory
from learning.checkpoint_loader import load_policy
from scripts.meshcat_dataset import episode_summary, load_episodes, plan_positions, read_frames
from scripts.meshcat_utils import (
    TUBE_SIDES,
    WORKSPACE_RADIUS,
    draw_collision_spheres,
    draw_plan,
    draw_workspace_box,
    move_collision_spheres,
    plan_tcp_points,
    tube_geometry,
)
from scripts.meshcat_policy import rollout_policy
from systems.franka.workspace_sampler import WORKSPACE_BOX
from systems.rollout.position_history import PositionHistory
from test.planner_fixtures import pinned_config, pose_goal

PLAN_HORIZON = 4  # of the synthetic dataset
CHUNK = 8  # of the policies built here
EXECUTION = 3  # control periods the first jerks of a chunk are executed for, of the policies built here
HISTORY = 3  # of the policies and the synthetic dataset
N = 7


def _rest_state(simulator: FrankaSystem) -> np.ndarray:
    q = Q_READY.copy()
    return np.concatenate([q, np.zeros(2 * simulator.n)])


def _episode_rows(
    index: int, frames: int, environment: np.ndarray, history: np.ndarray, q: np.ndarray, moving_plan: bool
) -> pd.DataFrame:
    """Frames of a synthetic episode: the arm stays at ``q``; the labelled plan holds still or moves 0.1 rad per row
    of every joint away from it."""
    rows = []
    for frame in range(frames):
        plan = q + (0.1 * np.arange(1, PLAN_HORIZON + 1)[:, None] if moving_plan else 0.0)
        rows.append(
            {
                "episode_index": index,
                "frame_index": frame,
                "observation.state": np.concatenate([q, np.zeros(2 * N)]).astype(np.float32),
                "observation.environment_state": environment.astype(np.float32),
                "observation.history": history.astype(np.float32),
                "action": plan.reshape(-1).astype(np.float32),
            }
        )
    return pd.DataFrame(rows)


class DatasetViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.simulator = FrankaSystem(pinned_config())
        cls.q = _rest_state(cls.simulator)[:N]
        cls.goal = pose_goal(cls.simulator, cls.q + 0.1)
        cls.simulator.set_goal(cls.goal)
        state = np.concatenate([cls.q, np.zeros(2 * N)])
        history = PositionHistory(N, HISTORY)
        history.reset(state)
        observed = cls.simulator.policy_observation(cls.simulator.observe(state), history.flat)
        cls.environment, cls.history = observed["observation.environment_state"], observed["observation.history"]

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        chunk = self.root / "data" / "chunk-000"
        chunk.mkdir(parents=True)
        _episode_rows(0, 5, self.environment, self.history, self.q, moving_plan=True).to_parquet(chunk / "file-000.parquet")
        pd.concat(
            [
                _episode_rows(1, 4, self.environment, self.history, self.q, moving_plan=False),
                _episode_rows(2, 6, self.environment, self.history, self.q, moving_plan=True),
            ]
        ).to_parquet(chunk / "file-001.parquet")
        # the file a running DAgger job is still writing: no parquet footer yet
        (chunk / "file-002.parquet").write_bytes(b"PAR1 not finished")

    def _load(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return load_episodes(self.root, self.simulator, *args, **kwargs)

    def test_an_unfinished_file_is_skipped_and_the_rest_read(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            frames = read_frames(self.root)

        self.assertEqual(sorted(frames["episode_index"].unique().tolist()), [0, 1, 2])
        self.assertIn("file-002.parquet", output.getvalue())

    def test_a_dataset_without_a_readable_file_is_an_error(self) -> None:
        empty = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (empty / "data" / "chunk-000").mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            read_frames(empty)

    def test_the_first_episodes_come_in_order_with_their_chunks_reshaped(self) -> None:
        episodes = self._load(2, seed=0, first=True)

        self.assertEqual([episode.index for episode in episodes], [0, 1])
        episode = episodes[0]
        self.assertEqual(episode.positions.shape, (5, N))
        self.assertEqual(episode.plans.shape, (5, PLAN_HORIZON, N))
        self.assertEqual(episode.velocities.shape, (5, N))
        np.testing.assert_allclose(episode.goal, self.goal, atol=1e-5)  # recovered from the goal in the TCP frame
        plans = plan_positions(episode)
        self.assertEqual(plans.shape, (5, PLAN_HORIZON + 1, N))
        np.testing.assert_allclose(plans[0, 0], episode.positions[0], atol=1e-6)  # row 0 is the frame's own q
        np.testing.assert_allclose(plans[0, 1:], episode.plans[0])
        np.testing.assert_allclose(plans[0, -1], self.q + 0.1 * PLAN_HORIZON, atol=1e-5)

    def test_explicit_indices_are_loaded_and_unknown_ones_rejected(self) -> None:
        self.assertEqual([episode.index for episode in self._load(10, seed=0, indices=[2, 0])], [2, 0])
        with self.assertRaises(ValueError):
            self._load(10, seed=0, indices=[7])

    def test_random_episodes_are_reproducible_by_seed(self) -> None:
        first = [episode.index for episode in self._load(2, seed=5)]
        self.assertEqual(first, [episode.index for episode in self._load(2, seed=5)])
        self.assertEqual(len(first), 2)

    def test_the_summary_tells_a_moving_episode_from_a_stalled_one(self) -> None:
        moving, stalled = self._load(3, seed=0, first=True)[0], self._load(3, seed=0, first=True)[1]

        moving_summary = episode_summary(self.simulator, moving)
        stalled_summary = episode_summary(self.simulator, stalled)

        self.assertEqual(moving_summary["frames"], 5)
        self.assertEqual(moving_summary["stay_label_fraction"], 0.0)
        self.assertAlmostEqual(moving_summary["plan_excursion"], 0.1 * PLAN_HORIZON, places=5)
        self.assertEqual(stalled_summary["stay_label_fraction"], 1.0)
        self.assertEqual(stalled_summary["at_rest_fraction"], 1.0)
        self.assertGreater(stalled_summary["final_position_error"], 0.0)  # it never got to the goal

    def test_plan_tcp_points_are_the_forward_kinematics_of_the_plan(self) -> None:
        plan = np.stack([self.q, self.q + 0.1])
        points = plan_tcp_points(self.simulator, plan)

        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points[1], self.simulator.tcp_placement(self.q + 0.1).translation)


class _RecordingNode:
    """Stands in for a Meshcat scene node: records what is set at each path."""

    def __init__(self, objects: dict, transforms: dict, path: str = "") -> None:
        self.objects, self.transforms, self.path = objects, transforms, path

    def __getitem__(self, key) -> "_RecordingNode":
        return _RecordingNode(self.objects, self.transforms, f"{self.path}/{key}")

    def set_object(self, geometry, material=None) -> None:
        self.objects[self.path] = geometry

    def set_transform(self, matrix) -> None:
        self.transforms[self.path] = np.asarray(matrix)

    def delete(self) -> None:
        self.objects.clear()


class CollisionGeometryDrawingTests(unittest.TestCase):
    def test_the_spheres_are_created_with_their_radii_and_move_to_the_centers(self) -> None:
        objects, transforms = {}, {}
        viz = type("Viewer", (), {"viewer": _RecordingNode(objects, transforms)})()
        simulator = FrankaSystem(pinned_config())
        centers, _, radii = simulator.collision_spheres(Q_READY)

        draw_collision_spheres(viz, radii)
        move_collision_spheres(viz, centers)

        self.assertEqual(len(objects), len(radii))
        self.assertEqual(sorted(round(sphere.radius, 6) for sphere in objects.values()), sorted(np.round(radii, 6)))
        for index, center in enumerate(centers):
            np.testing.assert_allclose(transforms[f"/collision_spheres/{index}"][:3, 3], center)


class WorkspaceBoxDrawingTests(unittest.TestCase):
    def test_the_box_is_twelve_edges_spanning_the_sampling_box(self) -> None:
        objects, transforms = {}, {}
        viz = type("Viewer", (), {"viewer": _RecordingNode(objects, transforms)})()

        draw_workspace_box(viz)

        mesh = objects["/workspace"]
        self.assertEqual(len(mesh.vertices), 12 * 2 * TUBE_SIDES)
        extent = np.array([[WORKSPACE_BOX[axis][0], WORKSPACE_BOX[axis][1]] for axis in "xyz"])
        vertices = mesh.vertices.astype(float)
        np.testing.assert_allclose(vertices.min(axis=0), extent[:, 0], atol=WORKSPACE_RADIUS)
        np.testing.assert_allclose(vertices.max(axis=0), extent[:, 1], atol=WORKSPACE_RADIUS)


class ThickPathDrawingTests(unittest.TestCase):
    def test_a_tube_surrounds_each_segment_at_its_radius_and_skips_empty_segments(self) -> None:
        starts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        ends = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])

        geometry = tube_geometry(starts, ends, 0.01)

        self.assertEqual(len(geometry.vertices), 2 * 2 * TUBE_SIDES)
        self.assertEqual(len(geometry.faces), 2 * 2 * TUBE_SIDES)
        first = geometry.vertices[: 2 * TUBE_SIDES].astype(float)
        axis = np.array([1.0, 0.0, 0.0])
        offsets = first - np.where(np.arange(2 * TUBE_SIDES)[:, None] < TUBE_SIDES, starts[0], ends[0])
        np.testing.assert_allclose(offsets @ axis, 0.0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 0.01, atol=1e-6)

    def test_segment_colors_follow_the_kept_segments(self) -> None:
        starts, ends = np.zeros((2, 3)), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        geometry = tube_geometry(starts, ends, 0.01, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

        np.testing.assert_allclose(geometry.color, np.tile([0.0, 1.0, 0.0], (2 * TUBE_SIDES, 1)))

    def test_a_plan_is_one_thick_mesh_and_a_single_point_removes_it(self) -> None:
        objects, transforms = {}, {}
        viz = type("Viewer", (), {"viewer": _RecordingNode(objects, transforms)})()

        draw_plan(viz, "plan", np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0]]), 0x00D0FF)
        self.assertIsInstance(objects["/plan"], g.TriangularMeshGeometry)

        draw_plan(viz, "plan", np.zeros((1, 3)), 0x00D0FF)
        self.assertEqual(objects, {})


def _spec(simulator: FrankaSystem, **overrides) -> PolicySpec:
    fields = dict(
        policy_type="flow",
        position_dim=N,
        cond_dim=simulator.environment_dim + HISTORY * N,
        history_length=HISTORY,
        execution_horizon=EXECUTION,
        prediction_horizon=CHUNK,
        position_scale=tuple(simulator.position_scale.tolist()),
        policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
    )
    return PolicySpec(**{**fields, **overrides})


class PolicyRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.state = _rest_state(cls.simulator)
        cls.simulator.set_goal(pose_goal(cls.simulator, cls.state[:N] + 0.3))
        torch.manual_seed(0)
        cls.policy = PolicyFactory.create(_spec(cls.simulator), cls.simulator, cls.config)
        cls.policy.network.eval()

    def test_a_rollout_records_the_visited_states_and_the_chunk_planned_at_each(self) -> None:
        rollout = rollout_policy(self.simulator, self.policy, self.state, 3, torch.device("cpu"))

        steps = len(rollout.chunks)
        self.assertEqual(rollout.states.shape, (steps + 1, 3 * N))
        self.assertEqual(rollout.chunks.shape, (steps, CHUNK, N))
        self.assertIsNone(rollout.expert_plans)
        self.assertIn(rollout.outcome, {"timeout", "collision", "reached", "solve failure"})
        np.testing.assert_allclose(rollout.states[0], self.state)

    def test_the_policy_is_asked_once_per_block_and_the_other_steps_of_it_have_no_chunk(self) -> None:
        rollout = rollout_policy(self.simulator, self.policy, self.state, 7, torch.device("cpu"))

        self.assertEqual(rollout.outcome, "timeout")
        asked = ~np.isnan(rollout.chunks).any(axis=(1, 2))
        self.assertEqual(asked.tolist(), [step % EXECUTION == 0 for step in range(7)])
        self.assertEqual(np.isnan(rollout.chunks[~asked]).all(axis=(1, 2)).tolist(), [True] * 4)

    def test_the_steps_of_a_block_apply_the_rows_of_its_chunk_in_order(self) -> None:
        rollout = rollout_policy(self.simulator, self.policy, self.state, 5, torch.device("cpu"))

        for step in range(5):
            chunk = rollout.chunks[step - step % EXECUTION]  # the chunk selected at the first step of the block
            np.testing.assert_allclose(
                rollout.states[step + 1], self.simulator.predict_next_state(rollout.states[step], chunk[step % EXECUTION])
            )

    def test_the_policy_is_given_the_history_of_the_rollout(self) -> None:
        seen = []
        select_action = self.policy.select_action

        def record(observation):
            seen.append(observation["observation.history"][0].numpy())
            return select_action(observation)

        with mock.patch.object(self.policy, "select_action", side_effect=record):
            rollout = rollout_policy(self.simulator, self.policy, self.state, EXECUTION + 1, torch.device("cpu"))

        self.assertEqual(len(seen), 2)  # the first step of each of the two blocks
        np.testing.assert_allclose(seen[0], np.tile(self.state[:N], HISTORY), atol=1e-6)  # the start repeated
        expected = np.concatenate([state[:N] for state in rollout.states[EXECUTION - HISTORY + 1 : EXECUTION + 1]])
        np.testing.assert_allclose(seen[1], expected, atol=1e-6)  # slid at every step of the block

    def test_the_expert_plans_from_every_visited_state_when_asked_to(self) -> None:
        planner = PlannerFactory.create(self.config["expert"], self.simulator, self.config)

        rollout = rollout_policy(self.simulator, self.policy, self.state, 4, torch.device("cpu"), planner)

        self.assertEqual(rollout.expert_plans.shape, rollout.chunks.shape)
        self.assertTrue(np.isfinite(rollout.expert_plans).all())  # recorded at every step, also where the policy is not asked
        first = PlannerFactory.create(self.config["expert"], self.simulator, self.config).plan(self.simulator.observe(self.state))
        np.testing.assert_allclose(rollout.expert_plans[0][0], first.actions[0], atol=1e-6)  # the plan starts at the state

    def test_a_rollout_that_starts_at_the_goal_is_reached_without_steps(self) -> None:
        simulator = FrankaSystem(pinned_config(done_hold_steps=1))  # one check at the goal and at rest is enough
        simulator.set_goal(pose_goal(simulator, self.state[:N]))

        rollout = rollout_policy(simulator, self.policy, self.state, 5, torch.device("cpu"))

        self.assertEqual((rollout.outcome, len(rollout.chunks)), ("reached", 0))


class LoadPolicyTests(unittest.TestCase):
    def _checkpoint(self, simulator: FrankaSystem, template, averaged: dict, **overrides) -> dict:
        return {
            "model_state_dict": template.network.state_dict(),
            "ema_model_state_dict": averaged,
            "cond_dim": simulator.environment_dim + HISTORY * N,
            "action_dim": N,
            "prediction_horizon": CHUNK,
            "history_length": HISTORY,
            "execution_horizon": EXECUTION,
            "unet": {"dim": 8, "dim_mults": [1, 2]},
            "policy_type": "flow",
            "flow_config": {"num_inference_steps": 2, "position_scale": [1.0] * N},
            **overrides,
        }

    def test_the_policy_of_a_checkpoint_runs_with_its_ema_weights_in_eval_mode(self) -> None:
        config = pinned_config()
        simulator = FrankaSystem(config)
        template = PolicyFactory.create(_spec(simulator, position_scale=(1.0,) * N), simulator, config)
        averaged = {name: torch.full_like(tensor, 0.25) for name, tensor in template.network.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pt")
            torch.save(self._checkpoint(simulator, template, averaged), path)

            policy = load_policy("flow", path, simulator, config, torch.device("cpu"))

        self.assertFalse(policy.network.training)
        self.assertEqual((policy.history_length, policy.execution_horizon), (HISTORY, EXECUTION))
        for name, tensor in policy.network.state_dict().items():
            torch.testing.assert_close(tensor, averaged[name])

    def test_a_checkpoint_without_an_execution_horizon_executes_one_step_per_call(self) -> None:
        config = pinned_config()
        simulator = FrankaSystem(config)
        template = PolicyFactory.create(_spec(simulator, position_scale=(1.0,) * N), simulator, config)
        checkpoint = self._checkpoint(simulator, template, template.network.state_dict())
        del checkpoint["execution_horizon"]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pt")
            torch.save(checkpoint, path)

            policy = load_policy("flow", path, simulator, config, torch.device("cpu"))

        self.assertEqual(policy.execution_horizon, 1)

    def test_a_policy_config_yaml_overrides_execution_horizon_and_inference_steps(self) -> None:
        config = pinned_config()
        simulator = FrankaSystem(config)
        template = PolicyFactory.create(_spec(simulator, position_scale=(1.0,) * N), simulator, config)
        checkpoint = self._checkpoint(simulator, template, template.network.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            ckpt_path = os.path.join(directory, "checkpoint.pt")
            torch.save(checkpoint, ckpt_path)
            sibling_yaml = Path(directory) / "policy_config.yaml"
            sibling_yaml.write_text(
                "model:\n  execution_horizon: 5\n  flow:\n    num_inference_steps: 4\n",
                encoding="utf-8",
            )
            override_yaml = Path(directory) / "override.yaml"
            override_yaml.write_text(
                "model:\n  execution_horizon: 1\n  flow:\n    num_inference_steps: 9\n",
                encoding="utf-8",
            )

            sibling_policy = load_policy("flow", ckpt_path, simulator, config, torch.device("cpu"))
            override_policy = load_policy("flow", ckpt_path, simulator, config, torch.device("cpu"), policy_config=override_yaml)

        self.assertEqual(sibling_policy.execution_horizon, 5)
        self.assertEqual(sibling_policy.velocity_net.num_inference_steps, 4)
        self.assertEqual(override_policy.execution_horizon, 1)
        self.assertEqual(override_policy.velocity_net.num_inference_steps, 9)


if __name__ == "__main__":
    unittest.main()
