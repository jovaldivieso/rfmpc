from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from learning.flow.flow_policy import FlowPolicy
from learning.flow.nullspace_conflict_resolver import (
    NULLSPACE_ESCAPE_STEP,
    STALEMATE_WINDOW,
    NullspaceConflictResolver,
)
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.config import load_and_validate_system_config, validate_system_config
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.point_mass_system import PointMassSystem
from systems.franka.franka_system import Q_READY, FrankaSystem

HORIZON = 6
HISTORY = 2
EXECUTION = 1


class NullspaceConflictResolverTests(unittest.TestCase):
    def test_free_space_leaves_proposal_unchanged(self) -> None:
        pm = PointMassSystem({"goal": [0.5, 0.0], "obstacles": [{"position": [0.0, 0.8], "radius": 0.05}]})
        resolver = NullspaceConflictResolver(pm, EuclideanManifold(), pm.position_scale)
        x_on = np.zeros((HORIZON, pm.n))
        x_task = np.tile([0.04, 0.02], (HORIZON, 1))
        goal = np.array([0.5, 0.0])

        resolved = resolver.resolve_proposal(x_on, x_task, goal)
        np.testing.assert_allclose(resolved, x_task, atol=1e-12)

        franka = FrankaSystem(load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml")))
        franka_resolver = NullspaceConflictResolver(franka, EuclideanManifold(), franka.position_scale)
        q_chunk = np.tile(Q_READY, (HORIZON, 1))
        q_task = q_chunk + 0.02
        np.testing.assert_allclose(
            franka_resolver.resolve_proposal(q_chunk, q_task, franka.goal), q_task, atol=1e-12
        )

    def test_active_obstacle_removes_opposing_component_and_preserves_retreat(self) -> None:
        obs_radius = 0.08
        obs_pos = np.array([0.1, 0.0])
        pm = PointMassSystem({"goal": [0.5, 0.0], "obstacles": [{"position": obs_pos.tolist(), "radius": obs_radius}]})
        resolver = NullspaceConflictResolver(pm, EuclideanManifold(), pm.position_scale)
        # Position exactly on collision-buffer boundary (m_obs == 0 -> full projection alpha == 1.0).
        x_edge = obs_pos[0] - obs_radius - COLLISION_BUFFER
        x_on = np.tile([x_edge, 0.0], (HORIZON, 1))
        goal = np.array([0.5, 0.0])

        # Pushing into the obstacle (+x) while moving sideways (+y): +x is removed, +y is preserved.
        x_push = np.tile([x_edge + 0.04, 0.03], (HORIZON, 1))
        resolved_push = resolver.resolve_proposal(x_on, x_push, goal)
        np.testing.assert_allclose(resolved_push[:, 0], x_edge, atol=1e-7)
        np.testing.assert_allclose(resolved_push[:, 1], 0.03, atol=1e-7)

        # Retreating away from the obstacle (-x) is aligned with safety normal (+dot) and left untouched.
        x_retreat = np.tile([x_edge - 0.04, 0.03], (HORIZON, 1))
        resolved_retreat = resolver.resolve_proposal(x_on, x_retreat, goal)
        np.testing.assert_allclose(resolved_retreat, x_retreat, atol=1e-12)

    def test_surface_manifold_conflict_stays_on_manifold_and_within_limits(self) -> None:
        cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sink_wipe_config.yaml"))
        sim = FrankaSystem(cfg)
        q_start = sample_initial_state(sim, 0)[: sim.n]
        manifold = ManifoldFactory.create_for_system(sim)
        assert isinstance(manifold, SurfaceConstraintManifold)
        scale = torch.as_tensor(sim.position_scale, dtype=torch.float32)
        q_on = manifold.project(torch.as_tensor(q_start / sim.position_scale, dtype=torch.float32)[None], scale)[0].numpy() * sim.position_scale

        # Place a virtual obstacle 0.5 cm inside SAFETY_ACTIVATION_MARGIN from the TCP bounding sphere along +x.
        centers, _, radii = sim.collision_spheres(q_on)
        tcp_idx = len(centers) - 1
        obs_cfg = validate_system_config(
            {
                **cfg,
                "obstacles": [{"position": (centers[tcp_idx] + np.array([radii[tcp_idx] + 0.05 + COLLISION_BUFFER + 0.004, 0.0, 0.0])).tolist(), "radius": 0.05}],
            }
        )
        obs_sim = FrankaSystem(obs_cfg)
        obs_manifold = ManifoldFactory.create_for_system(obs_sim)
        resolver = NullspaceConflictResolver(obs_sim, obs_manifold, scale)

        x_on = np.tile(q_on, (HORIZON, 1))
        # Build an on-manifold step that tries to push the TCP toward +x (into the obstacle).
        goal_toward_obs = obs_sim.goal.copy()
        goal_toward_obs[:3] = obs_sim.tcp_position(q_on) + np.array([0.05, 0.0, 0.0])
        err, jac, _ = obs_sim.compute_goal_task_error(q_on, goal_toward_obs)
        dq = obs_sim.compute_goal_step(err[None], jac[None])[0]
        x_task = obs_manifold.project_positions(x_on + 0.3 * dq[None, :], scale)

        resolved = resolver.resolve_proposal(x_on, x_task, goal_toward_obs[:3])
        h_res, _ = manifold.compute_constraint_and_jacobian(torch.as_tensor(resolved, dtype=torch.float64))
        self.assertLess(float(h_res.abs().max()), 1e-4)
        self.assertTrue(bool((resolved >= obs_sim.state_lower_bounds[: obs_sim.n] - 1e-6).all()))
        self.assertTrue(bool((resolved <= obs_sim.state_upper_bounds[: obs_sim.n] + 1e-6).all()))

    def test_stalemate_escape_hysteresis_and_orthogonal_exploration(self) -> None:
        obs_pos = np.array([0.1, 0.0])
        pm = PointMassSystem({"goal": [0.5, 0.0], "obstacles": [{"position": obs_pos.tolist(), "radius": 0.08}]})
        resolver = NullspaceConflictResolver(pm, EuclideanManifold(), pm.position_scale)
        x_edge = 0.1 - 0.08 - COLLISION_BUFFER
        x_on = np.tile([x_edge, 0.0], (HORIZON, 1))
        x_prop = np.tile([x_edge + 0.04, 0.0], (HORIZON, 1))
        x_proj = x_on.copy()  # safety projector pushes directly backward (-x, cos = -1.0)
        goal = np.array([0.5, 0.0])
        stalled_state = np.array([x_edge, 0.0, 0.0, 0.0, 0.0, 0.0])

        for _ in range(STALEMATE_WINDOW - 1):
            resolver.begin_tick(stalled_state, goal)
            self.assertFalse(resolver.is_escaping)
            resolver.record_projection(x_on, x_prop, x_proj)
            resolver.end_tick()

        resolver.begin_tick(stalled_state, goal)
        self.assertTrue(resolver.is_escaping)

        # Escape step must explore orthogonally to the obstacle normal [-1, 0] (+-y) with magnitude NULLSPACE_ESCAPE_STEP.
        resolved = resolver.resolve_proposal(x_on, x_prop, goal)
        delta = resolved[0] - x_on[0]
        self.assertAlmostEqual(float(delta[0]), 0.0, places=5)
        self.assertAlmostEqual(abs(float(delta[1])), NULLSPACE_ESCAPE_STEP, places=5)

        # Inside hysteresis band (move=0.020 in [0.015, 0.030], cos=-0.3 in [-0.5, -0.2]), escape stays active.
        resolver.record_projection(x_on, x_prop, x_prop - np.array([0.012, 0.038])[None, :])  # cos < -0.2
        resolver.end_tick()
        mid_state = np.array([x_edge, 0.020, 0.0, 0.0, 0.0, 0.0])
        resolver.begin_tick(mid_state, goal)
        self.assertTrue(resolver.is_escaping)

        # Passing exit move threshold (> 0.030 m) cleanly exits escape mode.
        moved_state = np.array([x_edge, 0.035, 0.0, 0.0, 0.0, 0.0])
        resolver.begin_tick(moved_state, goal)
        self.assertFalse(resolver.is_escaping)

    def test_policy_factory_wires_resolver_on_safe_policies_only(self) -> None:
        cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml"))
        sim = FrankaSystem(cfg)
        cond_dim = sim.environment_dim + HISTORY * sim.n
        for ptype, expect_safe, expect_manifold in (
            ("flow", False, EuclideanManifold),
            ("maniflow", False, SurfaceConstraintManifold),
            ("safeflow", True, EuclideanManifold),
            ("safemaniflow", True, SurfaceConstraintManifold),
        ):
            spec = PolicySpec(
                policy_type=ptype,
                position_dim=sim.n,
                cond_dim=cond_dim,
                history_length=HISTORY,
                execution_horizon=EXECUTION,
                prediction_horizon=HORIZON,
                position_scale=tuple(sim.position_scale.tolist()),
                policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
            )
            policy = PolicyFactory.create(spec, sim, cfg)
            if expect_safe:
                assert isinstance(policy, SafeFlowMPCPolicy)
                self.assertIsInstance(policy.conflict_resolver, NullspaceConflictResolver)
                self.assertIsInstance(policy.inner_policy.manifold, expect_manifold)
            else:
                assert isinstance(policy, FlowPolicy)
                self.assertIsInstance(policy.manifold, expect_manifold)


if __name__ == "__main__":
    unittest.main()
