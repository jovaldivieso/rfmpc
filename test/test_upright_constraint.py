"""Tests for ``TaskConstraint``, ``UprightConstraint``, and ``ConstrainedOmplPathGenerator``."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.obstacle_surface_manifold import ObstacleSurfaceManifold
from planning.config import load_and_validate_system_config
from planning.planner_factory import PlannerFactory
from planning.planners.constrained_ompl_path_generator import ConstrainedOmplPathGenerator
from planning.planners.expert_config import ExpertConfig
from planning.planners.kinetic_geodesic_smoother import KineticGeodesicSmoother
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from planning.projector.surface_constraints import (
    TILT_CONSTRAINT_SCALE,
    linearize_surface_body_constraints,
    linearize_tcp_surface_constraints,
    num_tcp_slacks,
    tcp_slack_indices,
)
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.timing.spline_path import SplinePath
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.configuration_error import ConfigurationError
from systems.franka.franka_model import Q_READY
from systems.franka.franka_system import FrankaSystem
from systems.manifolds.task_constraint_factory import TaskConstraintFactory
from systems.manifolds.upright_constraint import UprightConstraint
from systems.mujoco.franka_mujoco_builder import (
    CUP_GEOM_NAME,
    OBSTACLE_GEOM_PREFIX,
    SURFACE_GEOM_PREFIX,
    TRAY_GEOM_NAME,
    FrankaMujocoBuilder,
)

UPRIGHT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")


class UprightConstraintMathTests(unittest.TestCase):
    """Exact residual identities, Jacobians, sampling, and validation for ``UprightConstraint``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_and_validate_system_config(UPRIGHT_CONFIG_PATH)
        cls.sim = FrankaSystem(cls.config)

    def test_factory_validation_normalizes_axis_and_rejects_bad_configs(self) -> None:
        cfg = TaskConstraintFactory.validate_config({"type": "upright", "tcp_axis": "x", "axis": [0.0, 0.0, 3.0]})
        np.testing.assert_allclose(cfg["axis"], [0.0, 0.0, 1.0], atol=1e-12)
        self.assertEqual(cfg["tcp_axis"], "x")
        constraint = TaskConstraintFactory.create(cfg)
        self.assertIsInstance(constraint, UprightConstraint)
        self.assertEqual(constraint.constraint_dim, 2)
        self.assertEqual(constraint.tcp_axis_index, 0)
        self.assertFalse(constraint.has_standoff)
        self.assertFalse(constraint.has_body_clearance)
        self.assertEqual(constraint.surface_tolerance, 0.0)

        for bad in (
            {"type": "upright", "tcp_axis": "w"},
            {"type": "upright", "axis": [0.0, 0.0, 0.0]},
            {"type": "upright", "max_tilt_angle": 0.0},
            {"type": "upright", "max_tilt_angle": float(np.pi / 2)},
            {"type": "upright", "roll_limit": 0.0},
            {"type": "upright", "workspace_box": {"x": [0.5, 0.2], "y": [-0.1, 0.1], "z": [0.2, 0.4]}},
            {"type": "upright", "standoff_distance": 0.05},
        ):
            with self.subTest(bad=bad), self.assertRaises(ConfigurationError):
                TaskConstraintFactory.validate_config(bad)

    def test_residual_norm_identity_matches_half_angle_formula(self) -> None:
        rng = np.random.default_rng(7)
        for tcp_axis, axis_idx in (("x", 0), ("y", 1), ("z", 2)):
            for axis in ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 1.0, -2.0]):
                constraint = UprightConstraint(tcp_axis=tcp_axis, axis=axis, max_tilt_angle=0.2)
                unit_axis = constraint.build_mesh_spec()["axis"]
                for _ in range(6):
                    q = rng.uniform(self.sim.kinematics.lower, self.sim.kinematics.upper)
                    pos, rot, j_pos, j_ax = self.sim.tcp_kinematics_along(q[None], axis_index=axis_idx)
                    h, _ = constraint.compute_equality_constraint_and_jacobian(pos, rot, j_pos, j_ax)
                    h_only = constraint.compute_equality_constraint(pos, rot)
                    np.testing.assert_allclose(h_only, h, atol=1e-12)

                    e_tcp = rot[0, :, axis_idx]
                    cos_theta = float(np.clip(np.dot(unit_axis, e_tcp), -1.0, 1.0))
                    if cos_theta < -0.95:
                        continue
                    theta = float(np.arccos(cos_theta))
                    np.testing.assert_allclose(float(np.linalg.norm(h[0])), 2.0 * np.sin(0.5 * theta), atol=1e-5)

    def test_jacobian_matches_central_finite_differences_in_numpy_and_torch(self) -> None:
        rng = np.random.default_rng(19)
        torch_kin = TorchSerialChainKinematics(self.sim.model, self.sim.tcp_id)
        for tcp_axis, axis_idx in (("x", 0), ("y", 1), ("z", 2)):
            constraint = UprightConstraint(tcp_axis=tcp_axis, axis=[0.2, -0.1, 1.0], max_tilt_angle=0.15)
            q0 = Q_READY + rng.normal(0.0, 0.15, size=self.sim.n)
            pos, rot, j_pos, j_ax = self.sim.tcp_kinematics_along(q0[None], axis_index=axis_idx)
            pos_t, rot_t, j_pos_t, j_ax_t = torch_kin.tcp_kinematics(
                torch.tensor(q0[None], dtype=torch.float64), axis_index=axis_idx
            )
            np.testing.assert_allclose(j_ax_t.numpy(), j_ax, atol=1e-11)

            h_np, jac_np = constraint.compute_equality_constraint_and_jacobian(pos, rot, j_pos, j_ax, xp=np)
            h_t, jac_t = constraint.compute_equality_constraint_and_jacobian(
                pos_t, rot_t, j_pos_t, j_ax_t, xp=torch
            )
            np.testing.assert_allclose(h_t.numpy(), h_np, atol=1e-11)
            np.testing.assert_allclose(jac_t.numpy(), jac_np, atol=1e-11)

            eps = 1e-6
            fd = np.zeros_like(jac_np[0])
            for j in range(self.sim.n):
                dq = np.zeros(self.sim.n)
                dq[j] = eps
                p_p, r_p, _, _ = self.sim.tcp_kinematics_along((q0 + dq)[None], axis_index=axis_idx)
                p_m, r_m, _, _ = self.sim.tcp_kinematics_along((q0 - dq)[None], axis_index=axis_idx)
                h_p = constraint.compute_equality_constraint(p_p, r_p)
                h_m = constraint.compute_equality_constraint(p_m, r_m)
                fd[:, j] = (h_p[0] - h_m[0]) / (2.0 * eps)
            np.testing.assert_allclose(jac_np[0], fd, atol=1e-7)

    def test_sample_pose_and_violation_checks(self) -> None:
        box = {"x": [0.35, 0.65], "y": [-0.30, 0.30], "z": [0.25, 0.55]}
        rng = np.random.default_rng(3)
        for tcp_axis, axis_idx in (("x", 0), ("y", 1), ("z", 2)):
            constraint = UprightConstraint(tcp_axis=tcp_axis, axis=[0.0, 0.0, 1.0], max_tilt_angle=0.15, workspace_box=box)
            positions, rotations = [], []
            for _ in range(12):
                pos, rot = constraint.sample_pose(rng)
                self.assertTrue(np.all(pos >= np.array([box["x"][0], box["y"][0], box["z"][0]])))
                self.assertTrue(np.all(pos <= np.array([box["x"][1], box["y"][1], box["z"][1]])))
                np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
                np.testing.assert_allclose(rot[:, axis_idx], constraint.build_mesh_spec()["axis"], atol=1e-12)
                positions.append(pos)
                rotations.append(rot)

            pos_arr = np.stack(positions)
            rot_arr = np.stack(rotations)
            pos_err, tilt_err = constraint.compute_tcp_surface_errors(pos_arr, rot_arr)
            np.testing.assert_allclose(pos_err, 0.0, atol=1e-12)
            np.testing.assert_allclose(tilt_err, 0.0, atol=1e-7)
            dummy_centers = np.zeros((len(pos_arr), 4, 3))
            dummy_radii = np.full(4, 0.1)
            self.assertFalse(constraint.body_penetrates(dummy_centers, dummy_radii))
            self.assertFalse(constraint.violates(pos_arr, rot_arr, dummy_centers, dummy_radii))

        # Tilted rotation larger than max_tilt_angle triggers violates on tcp_axis='x'
        c_x = UprightConstraint(tcp_axis="x", axis=[0.0, 0.0, 1.0], max_tilt_angle=0.15, workspace_box=box)
        angle = 0.25
        rot_bad = np.array(
            [[[np.sin(angle), 0.0, np.cos(angle)], [0.0, 1.0, 0.0], [np.cos(angle), 0.0, -np.sin(angle)]]],
            dtype=float,
        )
        rot_bad[0, :, 1] = np.cross(rot_bad[0, :, 2], rot_bad[0, :, 0])
        self.assertTrue(c_x.violates(np.array([[0.45, 0.0, 0.4]]), rot_bad, np.zeros((1, 1, 3)), np.zeros(1)))


class UprightManifoldProjectorPlannerTests(unittest.TestCase):
    """Integration across ``ObstacleSurfaceManifold``, acados projectors, MuJoCo builder, and ``ConstrainedOmplPathGenerator``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_and_validate_system_config(UPRIGHT_CONFIG_PATH)
        cls.sim = FrankaSystem(cls.config)
        cls.horizon = int(cls.config["horizon"])

    def test_surface_constraints_omit_standoff_and_body_rows(self) -> None:
        assert self.sim.surface is not None
        self.assertEqual(num_tcp_slacks(self.sim.surface), 1)
        np.testing.assert_array_equal(tcp_slack_indices(self.sim.surface), [0, 0])

        q_traj = np.tile(Q_READY, (self.horizon, 1))
        a_tcp, lb_tcp, ub_tcp = linearize_tcp_surface_constraints(self.sim, q_traj)
        self.assertEqual(a_tcp.shape, (self.horizon, 2, self.sim.n))
        self.assertEqual(lb_tcp.shape, (self.horizon, 2))
        self.assertEqual(ub_tcp.shape, (self.horizon, 2))

        a_body, lb_body, ub_body = linearize_surface_body_constraints(self.sim, q_traj)
        self.assertEqual(a_body.shape, (self.horizon, 0, self.sim.n))
        self.assertEqual(lb_body.shape, (self.horizon, 0))
        self.assertEqual(ub_body.shape, (self.horizon, 0))

    def test_obstacle_surface_manifold_geodesic_and_projection_on_upright_constraint(self) -> None:
        manifold = ManifoldFactory.create_for_system(
            self.sim,
            trajectory_metric="sobolev_mass",
            include_obstacles=True,
            geodesic_interpolation="pchip_cone",
        )
        self.assertIsInstance(manifold, ObstacleSurfaceManifold)
        self.assertEqual(manifold.base_manifold.constraint_dim, 2)

        q0 = sample_initial_state(self.sim, 1)[: self.sim.n]
        q1 = sample_initial_state(self.sim, 2)[: self.sim.n]
        scale = torch.from_numpy(self.sim.position_scale).to(torch.float64)

        x_start = torch.from_numpy(np.tile(q0, (self.horizon, 1))).unsqueeze(0) / scale
        x_end = torch.from_numpy(np.tile(q1, (self.horizon, 1))).unsqueeze(0) / scale

        x_proj = manifold.project(x_start + 0.05 * torch.randn_like(x_start), scale)
        h_proj, j_proj = manifold.compute_constraint_and_jacobian(x_proj * scale)
        self.assertLess(float(torch.linalg.norm(h_proj, dim=-1).max()), 2e-5)

        v = torch.randn_like(x_proj)
        v_tan = manifold.project_tangent(x_proj, v, scale)
        jv = torch.einsum("bhmn,bhn->bhm", j_proj * scale, v_tan)
        self.assertLess(float(jv.abs().max()), 1e-5)

        x_ret = manifold.retract(x_proj + 0.03 * v_tan, scale)
        h_ret, _ = manifold.compute_constraint_and_jacobian(x_ret * scale)
        self.assertLess(float(torch.linalg.norm(h_ret, dim=-1).max()), 2e-5)

        knots = manifold.compute_geodesic_knots(x_start, x_end, scale)
        slopes = manifold.precompute_geodesic_slopes(knots, scale)
        s = torch.tensor([0.5], dtype=torch.float64)
        target_mid = manifold.evaluate_geodesic_target(knots, s, scale, knot_slopes=slopes)
        x_mid, u_mid = target_mid.x_t, target_mid.target_velocity
        self.assertEqual(x_mid.shape, (1, self.horizon, self.sim.n))
        self.assertEqual(u_mid.shape, (1, self.horizon, self.sim.n))
        h_mid, _ = manifold.compute_constraint_and_jacobian(x_mid * scale)
        self.assertLess(float(torch.linalg.norm(h_mid, dim=-1).max()), 1e-4)

    def test_projectors_and_mujoco_builder_support_upright_constraint(self) -> None:
        proj_cfg = ProjectionConfig.from_mapping(self.config)
        state = sample_initial_state(self.sim, 0)
        q_ref = np.tile(state[: self.sim.n], (self.horizon, 1))

        surf_proj = SurfaceTrajectoryProjector(self.sim, proj_cfg, horizon=self.horizon)
        obs_proj = TrajectoryProjector(self.sim, proj_cfg, horizon=self.horizon)
        for projector in (surf_proj, obs_proj):
            projector.reset()
            projector.begin_tick()
            out = projector.project(state, q_ref)
            self.assertEqual(out.positions.shape, (self.horizon, self.sim.n))
            self.assertEqual(out.actions.shape, (self.horizon, self.sim.nu))
            _, tilt_errs = self.sim.surface_errors_along(out.positions)
            self.assertLessEqual(
                float(np.max(tilt_errs)),
                self.sim.surface.max_tilt_angle + 1e-3 / TILT_CONSTRAINT_SCALE,
            )

        mj_model = FrankaMujocoBuilder.build_model(self.sim)
        geom_names = [mj_model.geom(i).name for i in range(mj_model.ngeom)]
        self.assertFalse(any(name.startswith(SURFACE_GEOM_PREFIX) for name in geom_names))
        self.assertTrue(any(name.startswith(OBSTACLE_GEOM_PREFIX) for name in geom_names))
        self.assertIn(TRAY_GEOM_NAME, geom_names)
        self.assertIn(CUP_GEOM_NAME, geom_names)
        self.assertEqual(mj_model.nq, 14)
        self.assertEqual(mj_model.nv, 13)

    def test_kinetic_geodesic_smoother_gradient_smoothing_and_determinism(self) -> None:
        smoother = KineticGeodesicSmoother(self.sim)
        expert_cfg = ExpertConfig.from_mapping(self.config)
        generator = ConstrainedOmplPathGenerator(self.sim, expert_cfg, smoother=smoother)

        state0 = sample_initial_state(self.sim, 0)
        obs0 = self.sim.observe(state0)
        waypoints = generator.generate_waypoints(obs0, state0, self.sim.goal)
        self.assertGreaterEqual(len(waypoints), 6)

        # Check exact analytical kinetic-energy gradient against central finite differences.
        knots = waypoints[:8].copy()
        energy, grad = smoother.compute_energy_and_gradient(knots)
        self.assertGreater(energy, 0.0)
        eps = 1e-6
        fd = np.zeros_like(grad)
        for k_i in range(len(grad)):
            for j_i in range(self.sim.n):
                kp = knots.copy()
                km = knots.copy()
                kp[k_i + 1, j_i] += eps
                km[k_i + 1, j_i] -= eps
                e_p = smoother.compute_kinetic_energy(kp)
                e_m = smoother.compute_kinetic_energy(km)
                fd[k_i, j_i] = (e_p - e_m) / (2.0 * eps)
        np.testing.assert_allclose(grad, fd, atol=1e-6)

        # Perturb interior knots smoothly inside ker(J_h) while staying feasible on M_obs, then smooth.
        wiggled = knots.copy()
        lower, upper = self.sim.path_lower, self.sim.path_upper
        for idx in range(1, len(wiggled) - 1):
            amp = 0.12 * np.sin(np.pi * idx / (len(wiggled) - 1))
            pos_k, rot_k, j_pos_k, j_ax_k = self.sim.tcp_kinematics_along(wiggled[idx : idx + 1])
            _, j_h = self.sim.surface.compute_equality_constraint_and_jacobian(pos_k, rot_k, j_pos_k, j_ax_k)
            jac = j_h[0]
            delta = np.array([amp, -0.5 * amp, amp, 0.5 * amp, -amp, 0.5 * amp, 0.0], dtype=float)
            dq_tan = delta - jac.T @ np.linalg.solve(jac @ jac.T + 1e-9 * np.eye(jac.shape[0]), jac @ delta)
            cand = np.clip(wiggled[idx] + dq_tan, lower, upper)
            for _ in range(8):
                pos_c, rot_c, jp_c, ja_c = self.sim.tcp_kinematics_along(cand[None])
                h_c, j_c = self.sim.surface.compute_equality_constraint_and_jacobian(pos_c, rot_c, jp_c, ja_c)
                if float(np.linalg.norm(h_c[0])) <= 1e-6:
                    break
                cand = np.clip(cand - j_c[0].T @ np.linalg.solve(j_c[0] @ j_c[0].T + 1e-9 * np.eye(2), h_c[0]), lower, upper)
            wiggled[idx] = cand
        e_before = smoother.compute_kinetic_energy(wiggled)
        smoothed = smoother.smooth(wiggled, lower, upper)
        e_after = smoother.compute_kinetic_energy(smoothed)
        self.assertLess(e_after, e_before)
        np.testing.assert_allclose(smoothed[0], wiggled[0], atol=1e-12)
        np.testing.assert_allclose(smoothed[-1], wiggled[-1], atol=1e-12)
        self.assertTrue(self.sim.collision.trajectory_is_collision_free(smoothed))
        _, tilt_smoothed = self.sim.surface_errors_along(smoothed)
        self.assertLess(float(np.max(tilt_smoothed)), 1e-3)

        # Deterministic direct geodesic gives bit-for-bit identical output when direct chord is clear.
        free_cfg = {**self.config, "obstacles": []}
        free_sim = FrankaSystem(free_cfg)
        free_gen = ConstrainedOmplPathGenerator(free_sim, expert_cfg)
        free_state = sample_initial_state(free_sim, 2)
        free_obs = free_sim.observe(free_state)
        wp_a = free_gen.generate_waypoints(free_obs, free_state, free_sim.goal)
        wp_b = free_gen.generate_waypoints(free_obs, free_state, free_sim.goal)
        np.testing.assert_allclose(wp_a, wp_b, atol=1e-10)

    def test_constrained_ompl_rejects_post_projection_collision_before_rrt(self) -> None:
        from planning.planner_solve_error import PlannerSolveError

        expert_cfg = ExpertConfig.from_mapping(self.config)
        free_cfg = {**self.config, "obstacles": []}
        free_sim = FrankaSystem(free_cfg)
        free_gen = ConstrainedOmplPathGenerator(free_sim, expert_cfg)
        lower, upper = free_sim.path_lower, free_sim.path_upper

        q_up = sample_initial_state(free_sim, 0)[: free_sim.n]
        q_raw = q_up.copy()
        q_raw[5] = float(np.clip(q_raw[5] - 0.55, lower[5], upper[5]))
        self.assertTrue(free_sim.in_workspace(q_raw))
        pos_raw, rot_raw, _, _ = free_sim.tcp_kinematics_along(q_raw[None])
        h_raw = free_sim.surface.compute_equality_constraint(pos_raw, rot_raw)[0]
        self.assertGreater(float(np.linalg.norm(h_raw)), 0.05)

        q_proj = free_gen._prepare_endpoint(q_raw, lower, upper)
        centers_raw, radii = free_sim.collision.centers_along(q_raw[None])
        centers_proj, _ = free_sim.collision.centers_along(q_proj[None])
        obs_radius = 0.01
        obs_center = None
        best_raw_clearance = -np.inf
        for sphere_idx in range(len(radii)):
            delta = centers_proj[0, sphere_idx] - centers_raw[0, sphere_idx]
            dist = float(np.linalg.norm(delta))
            if dist <= 0.015:
                continue
            cand = centers_proj[0, sphere_idx] + (delta / dist) * (float(radii[sphere_idx]) + obs_radius - 0.005)
            raw_clr = float(np.min(np.linalg.norm(centers_raw[0] - cand, axis=-1) - radii - obs_radius))
            proj_clr = float(np.min(np.linalg.norm(centers_proj[0] - cand, axis=-1) - radii - obs_radius))
            if raw_clr > 0.0 and proj_clr < 0.0 and raw_clr > best_raw_clearance:
                best_raw_clearance = raw_clr
                obs_center = cand
        self.assertIsNotNone(obs_center)
        coll_cfg = {**self.config, "obstacles": [{"position": obs_center.tolist(), "radius": obs_radius}]}
        coll_sim = FrankaSystem(coll_cfg)
        self.assertTrue(coll_sim.collision.is_collision_free(q_raw))
        self.assertFalse(coll_sim.collision.is_collision_free(q_proj))

        coll_gen = ConstrainedOmplPathGenerator(coll_sim, expert_cfg)
        state_raw = np.zeros(coll_sim.nx, dtype=float)
        state_raw[: coll_sim.n] = q_raw
        obs_raw = coll_sim.observe(state_raw)
        with self.assertRaises(PlannerSolveError) as ctx:
            coll_gen.path(obs_raw, coll_sim.goal)
        self.assertIn("projected start", str(ctx.exception))
        self.assertIn("hitting an obstacle", str(ctx.exception))
        self.assertNotIn("RRT-Connect found no manifold path", str(ctx.exception))

        # Tight bounds trapping q_raw off the manifold must fail before entering OMPL.
        tight_lower = np.minimum(q_raw, q_up)
        tight_lower[5] = q_raw[5] - 0.01
        tight_upper = q_raw + 0.01
        with self.assertRaises(PlannerSolveError) as proj_ctx:
            free_gen._prepare_endpoint(q_raw, tight_lower, tight_upper)
        self.assertIn("could not be projected onto the task manifold", str(proj_ctx.exception))

    def test_constrained_ompl_generator_and_closed_loop_rollout(self) -> None:
        expert_cfg = ExpertConfig.from_mapping(self.config)
        generator = ConstrainedOmplPathGenerator(self.sim, expert_cfg)
        state = sample_initial_state(self.sim, 0)
        obs = self.sim.observe(state)
        waypoints = generator.generate_waypoints(obs, state, self.sim.goal)
        self.assertGreaterEqual(len(waypoints), 2)
        self.assertIsInstance(generator.geometry(waypoints), SplinePath)
        self.assertTrue(self.sim.collision.trajectory_is_collision_free(waypoints))
        _, tilt_errs = self.sim.surface_errors_along(waypoints)
        self.assertLess(float(np.max(tilt_errs)), 0.02)

        planner = PlannerFactory.create("constrained_ompl_casadi", self.sim, self.config)
        planner.reset()
        max_tilt = 0.0
        for _ in range(150):
            obs = self.sim.observe(state)
            plan = planner.plan(obs)
            action = plan.actions[0]
            state = self.sim.step(state, action)
            self.assertFalse(self.sim.collides(state))
            _, step_tilt = self.sim.surface_errors_along(state[: self.sim.n][None])
            max_tilt = max(max_tilt, float(step_tilt[0]))
            if self.sim.is_done(state):
                break
        self.assertTrue(self.sim.is_done(state))
        self.assertLessEqual(max_tilt, self.sim.surface.max_tilt_angle + 0.02)


if __name__ == "__main__":
    unittest.main()
