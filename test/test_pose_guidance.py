from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pinocchio as pin
import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from learning.flow.pose_guidance import MAX_GUIDANCE_STEP, PoseGuidance
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from planning.config import load_and_validate_system_config, validate_system_config
from systems.dynamics.point_mass_system import PointMassSystem
from systems.franka.franka_system import Q_READY, FrankaSystem
from test.planner_fixtures import pose_goal

CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml")
HORIZON = 10
Q_GOAL = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5])


def _arm(goal: np.ndarray) -> FrankaSystem:
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    return FrankaSystem(validate_system_config(raw_config={**raw_config, "goal": list(goal)}))


def _arm_goal() -> np.ndarray:
    return pose_goal(_arm(np.concatenate([[0.4, 0.0, 0.4], np.eye(3).ravel()])), Q_GOAL)


HISTORY = 3


def _rest_at(simulator, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The policy observation (goal relative to the TCP, state) of the arm at rest in ``q``."""
    state = np.concatenate([q, np.zeros(2 * simulator.n)])
    observation = simulator.policy_observation(simulator.observe(state), np.tile(q, HISTORY))
    return observation["observation.environment_state"].astype(float), observation["observation.state"].astype(float)


def _hold(q: np.ndarray) -> np.ndarray:
    """The chunk of positions (HORIZON, n) that stays in ``q``."""
    return np.tile(q, (HORIZON, 1))


class PoseGuidanceOnTheArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.goal = _arm_goal()
        cls.simulator = _arm(cls.goal)

    def test_the_jacobian_of_the_task_error_is_its_derivative_whatever_the_orientation_error(self) -> None:
        rng = np.random.default_rng(1)
        for angle in (0.05, 0.5, 1.5, 2.8):
            q = Q_GOAL + 0.1 * rng.standard_normal(7)
            placement = self.simulator.tcp_placement(q)
            axis = rng.standard_normal(3)
            rotated = pin.exp3(angle * axis / np.linalg.norm(axis)) @ placement.rotation
            goal = np.concatenate([placement.translation + 0.1, rotated.ravel()])

            error, jacobian, distance = self.simulator.compute_goal_task_error(q, goal)

            relative = placement.actInv(pin.SE3(rotated, goal[:3]))
            np.testing.assert_allclose(error, pin.log6(relative).vector, atol=1e-12)
            self.assertAlmostEqual(distance, float(np.linalg.norm(goal[:3] - placement.translation)))

            step = 1e-6
            derivative = np.zeros((6, 7))
            for joint in range(7):
                delta = np.zeros(7)
                delta[joint] = step
                derivative[:, joint] = (
                    self.simulator.compute_goal_task_error(q + delta, goal)[0]
                    - self.simulator.compute_goal_task_error(q - delta, goal)[0]
                ) / (2 * step)
            np.testing.assert_allclose(derivative, -jacobian, atol=1e-6, err_msg=f"orientation error of {angle} rad")

    def test_batched_goal_task_errors_match_pinocchio_across_small_and_large_rotations(self) -> None:
        rng = np.random.default_rng(19)
        q_batch = np.vstack(
            [
                Q_GOAL,
                Q_GOAL + 1e-8 * rng.standard_normal(7),
                Q_GOAL + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.pi]),
                Q_GOAL + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.pi - 1e-5]),
                Q_GOAL + 0.35 * rng.standard_normal((6, 7)),
            ]
        )
        errors, jacobians, distances = self.simulator.compute_goal_task_errors_along(q_batch, self.goal)
        ref = [self.simulator.compute_goal_task_error(q, self.goal) for q in q_batch]
        ref_errors = np.array([row[0] for row in ref])
        ref_jacobians = np.array([row[1] for row in ref])
        ref_distances = np.array([row[2] for row in ref])

        np.testing.assert_allclose(errors, ref_errors, atol=1e-12)
        np.testing.assert_allclose(jacobians, ref_jacobians, atol=1e-12)
        np.testing.assert_allclose(distances, ref_distances, atol=1e-12)

    def test_close_to_the_goal_the_positions_move_toward_it_the_more_the_later_they_are(self) -> None:
        guidance = PoseGuidance(self.simulator, HORIZON)
        q = Q_GOAL + 0.03 * np.random.default_rng(0).standard_normal(7)
        environment_state, state = _rest_at(self.simulator, q)
        guidance._start_distance = 0.5  # the episode started far away: the goal is close
        proposal = _hold(q)

        guided = guidance.guide(environment_state, state, proposal)

        self.assertEqual(guided.shape, (HORIZON, 7))
        self.assertLess(
            self.simulator.compute_goal_errors(guided[-1])[0],
            0.5 * self.simulator.compute_goal_errors(q)[0],
        )
        moves = np.linalg.norm(guided - proposal, axis=1)
        self.assertLess(moves[0], 0.5 * moves[-1])

    def test_a_proposal_at_the_goal_pose_is_left_as_proposed(self) -> None:
        guidance = PoseGuidance(self.simulator, HORIZON)
        environment_state, state = _rest_at(self.simulator, Q_GOAL + 0.03)
        guidance._start_distance = 0.5

        guided = guidance.guide(environment_state, state, _hold(Q_GOAL))

        self.assertLess(np.abs(guided - _hold(Q_GOAL)).max(), 1e-3)

    def test_far_from_the_goal_the_positions_are_left_as_proposed(self) -> None:
        guidance = PoseGuidance(self.simulator, HORIZON)
        environment_state, state = _rest_at(self.simulator, Q_READY)
        proposal = _hold(Q_READY) + 0.1 * np.random.default_rng(1).standard_normal((HORIZON, 7))

        guided = guidance.guide(environment_state, state, proposal)

        self.assertLess(np.abs(guided - proposal).max(), 1e-2)

    def test_the_start_distance_is_the_one_of_the_first_call_of_an_episode(self) -> None:
        guidance = PoseGuidance(self.simulator, HORIZON)
        proposal = _hold(Q_READY)
        far = _rest_at(self.simulator, Q_READY)
        near = _rest_at(self.simulator, Q_GOAL + 0.05)

        guidance.guide(*far, proposal)
        first = guidance._start_distance
        guidance.guide(*near, proposal)
        self.assertEqual(guidance._start_distance, first)

        guidance.reset()
        guidance.guide(*near, proposal)
        self.assertLess(guidance._start_distance, first)

    def test_it_reads_no_goal_of_the_simulator(self) -> None:
        # The goal comes from the observation (the goal in the TCP frame): two simulators holding other goals guide alike
        observation = _rest_at(self.simulator, Q_GOAL + 0.03)
        other = _arm(pose_goal(self.simulator, np.array([0.2, -0.7, 0.1, -1.8, -0.2, 1.3, 0.8])))
        proposal = _hold(Q_GOAL + 0.03)
        chunks = []
        for simulator in (self.simulator, other):
            guidance = PoseGuidance(simulator, HORIZON)
            guidance._start_distance = 0.5
            chunks.append(guidance.guide(*observation, proposal))

        np.testing.assert_allclose(chunks[0], chunks[1])

    def test_far_current_state_suppresses_tail_knot_snap(self) -> None:
        guidance = PoseGuidance(self.simulator, HORIZON)
        environment_state, state = _rest_at(self.simulator, Q_READY)
        proposal = _hold(Q_READY)
        proposal[-3:] = Q_GOAL + 0.01

        guided = guidance.guide(environment_state, state, proposal)

        self.assertLess(np.abs(guided - proposal).max(), 1e-2)

    def test_manifold_guidance_projects_step_onto_tangent_cone_and_caps_norm(self) -> None:
        wipe_cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml"))
        wipe_sim = FrankaSystem(wipe_cfg)
        scale = torch.tensor(wipe_sim.position_scale, dtype=torch.float64)
        base_manifold = ManifoldFactory.create_for_system(wipe_sim)
        assert isinstance(base_manifold, SurfaceConstraintManifold)
        q_start = sample_initial_state(wipe_sim, 0)[: wipe_sim.n]
        q_on = base_manifold.project(torch.as_tensor(q_start / wipe_sim.position_scale, dtype=torch.float64)[None], scale)[0].numpy() * wipe_sim.position_scale

        lower = wipe_sim.state_lower_bounds[: wipe_sim.n].copy()
        upper = wipe_sim.state_upper_bounds[: wipe_sim.n].copy()
        upper[3] = float(q_on[3])
        limited = ManifoldFactory.create_surface_manifold(wipe_sim.model, wipe_sim.tcp_id, wipe_sim.surface, lower, upper)
        wipe_sim.set_goal(pose_goal(wipe_sim, q_on + np.array([0.35, 0.25, -0.2, 0.6, 0.2, -0.3, 0.2])))
        env_state, state = _rest_at(wipe_sim, q_on)

        guidance = PoseGuidance(wipe_sim, HORIZON, manifold=limited, position_scale=scale)
        guidance.reset(start_distance=5.0)
        proposal = _hold(q_on)

        guided = guidance.guide(env_state, state, proposal)
        dq = guided - proposal
        self.assertGreater(float(np.linalg.norm(dq[-1])), 1e-3)
        self.assertLessEqual(float(np.linalg.norm(dq, axis=1).max()), MAX_GUIDANCE_STEP + 1e-9)
        _, j_h = limited.compute_constraint_and_jacobian(torch.as_tensor(proposal, dtype=torch.float64))
        residual = np.einsum("kmn,kn->km", j_h.numpy(), dq)
        self.assertLess(float(np.abs(residual).max()), 1e-5)
        self.assertLessEqual(float(dq[:, 3].max()), 1e-7)


class PoseGuidanceOnThePointMassTests(unittest.TestCase):
    def test_the_positions_move_toward_the_goal(self) -> None:
        simulator = PointMassSystem({"goal": [0.03, 0.0]})
        guidance = PoseGuidance(simulator, HORIZON)
        guidance._start_distance = 0.3
        state = np.zeros(6)
        observation = simulator.policy_observation(simulator.observe(state), np.zeros(HISTORY * 2))

        guided = guidance.guide(observation["observation.environment_state"], observation["observation.state"], np.zeros((HORIZON, 2)))

        self.assertEqual(guided.shape, (HORIZON, 2))
        self.assertLess(np.linalg.norm(guided[-1] - [0.03, 0.0]), 0.015)
        self.assertTrue(np.all(guided[:, 0] >= 0.0))
        np.testing.assert_allclose(guided[:, 1], 0.0, atol=1e-12)

if __name__ == "__main__":
    unittest.main()