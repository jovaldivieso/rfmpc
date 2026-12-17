from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from learning.flow.safe_source import (
    PATH_SEGMENTS,
    SURFACE_FALLBACK_ACTION_SCALE,
    SURFACE_SOURCE_ACTION_SCALE,
    SafeSource,
)
from learning.manifolds.manifold_factory import build_manifold_for_system
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from planning.config import load_and_validate_system_config, validate_system_config
from planning.planner_solve_error import PlannerSolveError
from planning.planners.expert_config import ExpertConfig
from planning.planners.path_tracking_planner import PathTrackingPlanner
from planning.planners.surface_path_generator import SurfacePathGenerator
from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE, AcadosKinematicGraph
from planning.projector.projection_config import ProjectionConfig
from planning.projector.surface_acados_kinematic_graph import SurfaceAcadosKinematicGraph
from planning.projector.surface_constraints import TILT_CONSTRAINT_SCALE
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.projector.tracking_cost import TrackingCost
from planning.projector.trajectory_projector import TrajectoryProjector
from planning.timing.trajectory_error import TrajectoryError
from systems.configuration_error import ConfigurationError
from systems.franka.franka_system import FrankaSystem
from systems.manifolds.plane_surface import PlaneSurface
from systems.manifolds.sink_surface import SINK_WALL_THICKNESS, SinkSurface
from systems.rollout.rollout_termination_tracker import RolloutTerminationTracker
from systems.manifolds.sphere_surface import SphereSurface
from systems.manifolds.task_constraint_factory import TaskConstraintFactory
from systems.manifolds.surface_model import SurfaceModel
import torch

WINDOW_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml")
SPHERE_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sphere_wipe_config.yaml")
SINK_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sink_wipe_config.yaml")
COST = TrackingCost(velocity_weight=1e-3, acceleration_weight=1e-3, jerk_weight=1e-4, terminal_weight=10.0)


def _surface_expert(simulator: FrankaSystem, config: dict) -> PathTrackingPlanner:
    expert_cfg = ExpertConfig.from_mapping(config)
    tracker = SurfaceTrajectoryProjector(simulator, ProjectionConfig.from_mapping(config), horizon=expert_cfg.horizon)
    return PathTrackingPlanner(simulator, expert_cfg, SurfacePathGenerator(simulator), tracker)


def _wipe_config() -> dict:
    return load_and_validate_system_config(WINDOW_WIPE_CONFIG)


def _sphere_config() -> dict:
    return load_and_validate_system_config(SPHERE_WIPE_CONFIG)


def _sink_config() -> dict:
    return load_and_validate_system_config(SINK_WIPE_CONFIG)


class PlaneSurfaceGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.surface = TaskConstraintFactory.create(_wipe_config()["surface"])
        self.assertIsInstance(self.surface, PlaneSurface)

    def test_signed_distance_normal_and_bounds(self) -> None:
        points = np.array(
            [
                [0.62, 0.0, 0.60],
                [0.57, 0.2, 0.60],
                [0.67, 0.0, 0.60],
                [0.57, 0.40, 0.60],  # outside width/2 = 0.35
            ]
        )
        distances, normals = self.surface.compute_signed_distance_and_normal(points)
        np.testing.assert_allclose(distances, [0.0, 0.05, -0.05, 0.05], atol=1e-12)
        np.testing.assert_allclose(normals, np.tile([-1.0, 0.0, 0.0], (4, 1)), atol=1e-12)
        np.testing.assert_array_equal(self.surface.in_bounds(points), [True, True, True, False])
        np.testing.assert_array_equal(self.surface.in_bounds(points, margin=0.06), [True, True, True, True])

    def test_pose_sampling_and_geodesic_interpolation_stay_on_standoff_plane(self) -> None:
        rng = np.random.default_rng(7)
        p0, R0 = self.surface.sample_pose(rng)
        p1, R1 = self.surface.sample_pose(rng)
        positions, rotations = self.surface.interpolate_poses(p0, R0, p1, R1, spacing=0.03)
        pos_errs, tilt_errs = self.surface.compute_tcp_surface_errors(positions, rotations)
        np.testing.assert_allclose(positions[0], p0, atol=1e-12)
        np.testing.assert_allclose(positions[-1], p1, atol=1e-12)
        np.testing.assert_allclose(rotations[0], R0, atol=1e-12)
        np.testing.assert_allclose(rotations[-1], R1, atol=1e-12)
        np.testing.assert_allclose(pos_errs, 0.0, atol=1e-12)
        np.testing.assert_allclose(tilt_errs, 0.0, atol=1e-12)
        self.assertTrue(self.surface.in_bounds(positions).all())


class TaskConstraintFactoryValidationTests(unittest.TestCase):
    def _base(self) -> dict:
        return {
            "type": "plane",
            "center": [0.60, 0.0, 0.475],
            "normal": [-1.0, 0.0, 0.0],
            "width": 0.70,
            "height": 0.45,
        }

    def test_rejects_invalid_surface_configs(self) -> None:
        bad_configs = [
            {**self._base(), "type": "cone"},
            {**self._base(), "normal": [0.0, 0.0, 0.0]},
            {**self._base(), "width": 0.0},
            {**self._base(), "height": -0.1},
            {**self._base(), "surface_tolerance": 0.0},
            {**self._base(), "max_tilt_angle": 0.0},
            {**self._base(), "max_tilt_angle": float(np.pi / 2)},
            {**self._base(), "standoff_distance": -0.01},
            {**self._base(), "unknown_key": 1.0},
            {"type": "plane", "center": [0.6, 0.0, 0.4]},
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg), self.assertRaises(ConfigurationError):
                TaskConstraintFactory.validate_config(cfg)


class TcpKinematicsAlongTests(unittest.TestCase):
    def test_tcp_kinematics_along_matches_fk_and_finite_differences(self) -> None:
        simulator = FrankaSystem(_wipe_config())
        rng = np.random.default_rng(1)
        q_traj = rng.uniform(-0.5, 0.5, size=(6, simulator.n))
        positions, rotations, pos_jac, z_jac = simulator.tcp_kinematics_along(q_traj)
        self.assertEqual(positions.shape, (6, 3))
        self.assertEqual(rotations.shape, (6, 3, 3))
        self.assertEqual(pos_jac.shape, (6, 3, simulator.n))
        self.assertEqual(z_jac.shape, (6, 3, simulator.n))

        eps = 1e-6
        idx = 3
        p_single, R_single = simulator.kinematics.fk(q_traj[idx])
        np.testing.assert_allclose(positions[idx], np.array(p_single).ravel(), atol=1e-12)
        np.testing.assert_allclose(rotations[idx], np.array(R_single), atol=1e-12)

        fd_pos = np.zeros((3, simulator.n))
        fd_z = np.zeros((3, simulator.n))
        for joint in range(simulator.n):
            dq = np.zeros(simulator.n)
            dq[joint] = eps
            p_plus, R_plus = simulator.kinematics.fk(q_traj[idx] + dq)
            p_minus, R_minus = simulator.kinematics.fk(q_traj[idx] - dq)
            fd_pos[:, joint] = (np.array(p_plus).ravel() - np.array(p_minus).ravel()) / (2.0 * eps)
            fd_z[:, joint] = (np.array(R_plus)[:, 2] - np.array(R_minus)[:, 2]) / (2.0 * eps)
        np.testing.assert_allclose(pos_jac[idx], fd_pos, atol=1e-7)
        np.testing.assert_allclose(z_jac[idx], fd_z, atol=1e-7)


class SurfaceProjectionAndPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _wipe_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.projection = ProjectionConfig.from_mapping(cls.config)

    def test_acados_graph_enforces_surface_body_clearance(self) -> None:
        start = sample_initial_state(self.simulator, 0)
        q0 = start[: self.simulator.n]
        num_spheres = len(self.simulator.collision_spheres(np.zeros(self.simulator.n))[2])
        graph = AcadosKinematicGraph(self.simulator, horizon=8, cost=COST, with_obstacles=True)
        no_surface_sim = FrankaSystem(validate_system_config({k: v for k, v in self.config.items() if k not in ("surface", "expert")}))
        no_surface_graph = AcadosKinematicGraph(no_surface_sim, horizon=8, cost=COST, with_obstacles=True)
        self.assertEqual((no_surface_graph.num_halfspaces, no_surface_graph.num_slacks), (0, 0))
        self.assertEqual((graph.num_halfspaces, graph.num_slacks), (num_spheres, num_spheres))

        # Push into the glass: the graph keeps every arm bounding sphere clear of the surface.
        tcp0, _, jp0, _ = self.simulator.tcp_kinematics_along(q0[None])
        assert self.simulator.surface is not None
        _, n0 = self.simulator.surface.compute_signed_distance_and_normal(tcp0[0])
        dq_away = np.linalg.lstsq(jp0[0], n0, rcond=None)[0]
        dq_away /= max(float(np.linalg.norm(dq_away)), 1e-6)
        reference = np.tile(q0, (8, 1)) - np.linspace(0.04, 0.35, 8)[:, None] * dq_away[None, :]
        graph.set_state(start)
        graph.set_reference(reference)
        graph.set_initial(np.tile(start[:, None], (1, 9)), np.zeros((self.simulator.nu, 8)))
        graph.update_collision_halfspaces(reference)

        solution = graph.solve()
        self.assertFalse(solution.penetrates)
        q_plan = solution.states[: self.simulator.n, 1:].T
        self.assertFalse(self.simulator.surface_body_penetrates(q_plan))

    def test_projector_enforces_surface_body_clearance(self) -> None:
        start = sample_initial_state(self.simulator, 1)
        q0 = start[: self.simulator.n]
        projector = TrajectoryProjector(self.simulator, self.projection, horizon=16, safe=True)
        tcp0, _, jp0, _ = self.simulator.tcp_kinematics_along(q0[None])
        assert self.simulator.surface is not None
        _, n0 = self.simulator.surface.compute_signed_distance_and_normal(tcp0[0])
        dq_away = np.linalg.lstsq(jp0[0], n0, rcond=None)[0]
        dq_away /= max(float(np.linalg.norm(dq_away)), 1e-6)
        reference = np.tile(q0, (16, 1)) - np.linspace(0.04, 0.35, 16)[:, None] * dq_away[None, :]

        projector.begin_tick()
        proj = projector.project(start, reference)
        self.assertFalse(self.simulator.surface_body_penetrates(proj.positions))

    def test_surface_graph_and_projector_hold_tcp_on_window_manifold(self) -> None:
        start = sample_initial_state(self.simulator, 0)
        q0 = start[: self.simulator.n]
        graph = SurfaceAcadosKinematicGraph(self.simulator, horizon=8, cost=COST, with_obstacles=True)
        reference = np.tile(q0, (8, 1))
        reference[:, 1] += np.linspace(0.02, 0.12, 8)
        graph.set_state(start)
        graph.set_reference(reference)
        graph.set_initial(np.tile(start[:, None], (1, 9)), np.zeros((self.simulator.nu, 8)))
        graph.update_collision_halfspaces(reference)

        solution = graph.solve()
        self.assertFalse(solution.penetrates)
        q_plan = solution.states[: self.simulator.n, 1:].T
        pos_errs, tilt_errs = self.simulator.surface_errors_along(q_plan)
        assert self.simulator.surface is not None
        self.assertLessEqual(float(pos_errs.max()), self.simulator.surface.surface_tolerance + SLACK_TOLERANCE)
        self.assertLessEqual(float(tilt_errs.max()), self.simulator.surface.max_tilt_angle + SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE)

        projector = SurfaceTrajectoryProjector(self.simulator, self.projection, horizon=16, safe=True)
        off_ref = np.tile(q0, (16, 1))
        off_ref[:, 0] += 0.10
        off_ref[:, 3] -= 0.10
        projector.begin_tick()
        proj = projector.project(start, off_ref)
        self.assertFalse(
            self.simulator.surface_violated(
                proj.positions,
                extra_pos_tol=SLACK_TOLERANCE,
                extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
            )
        )

    def test_surface_planner_reaches_goals_without_leaving_surface(self) -> None:
        planner = _surface_expert(self.simulator, self.config)
        assert self.simulator.surface is not None
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                initial = sample_initial_state(self.simulator, seed)
                state = self.simulator.reset(initial)
                planner.reset()
                termination = RolloutTerminationTracker(self.simulator)
                states = [state.copy()]
                for _ in range(150):
                    plan = planner.plan(self.simulator.observe(state))
                    np.testing.assert_allclose(
                        plan.positions, self.simulator.rollout_positions(state, plan.actions)[1:], atol=1e-5
                    )
                    self.assertFalse(
                        self.simulator.surface_violated(
                            plan.positions,
                            extra_pos_tol=SLACK_TOLERANCE,
                            extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
                        )
                    )
                    state = self.simulator.step(state, plan.actions[0])
                    states.append(state.copy())
                    self.assertFalse(self.simulator.collides(state))
                    if termination.update(state):
                        break
                self.assertTrue(self.simulator.is_done(state))
                pos_errs, tilt_errs = self.simulator.surface_errors_along(np.asarray(states)[:, : self.simulator.n])
                self.assertLessEqual(float(pos_errs.max()), self.simulator.surface.surface_tolerance + SLACK_TOLERANCE)
                self.assertLessEqual(
                    float(tilt_errs.max()), self.simulator.surface.max_tilt_angle + SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE
                )

    def test_safe_source_generates_surface_safe_paths(self) -> None:
        planner = _surface_expert(self.simulator, self.config)
        state = sample_initial_state(self.simulator, 0)
        self.simulator.reset(state)
        planner.reset()
        label = planner.plan(self.simulator.observe(state)).positions

        projector = TrajectoryProjector(self.simulator, self.projection, horizon=self.config["horizon"])
        source = SafeSource(
            self.simulator,
            projector,
            horizon=self.config["horizon"],
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
        )
        path = source.build_safe_path(state, label, index=0)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path.shape, (PATH_SEGMENTS + 1, self.config["horizon"], self.simulator.n))
        for segment in range(len(path)):
            self.assertTrue(self.simulator.collision.trajectory_is_collision_free(path[segment]))
            self.assertFalse(self.simulator.surface_body_penetrates(path[segment]))


class SphereSurfaceGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.surface = TaskConstraintFactory.create(_sphere_config()["surface"])
        self.assertIsInstance(self.surface, SphereSurface)

    def test_full_sphere_has_no_lateral_bounds_and_antipodal_interpolation_is_smooth(self) -> None:
        assert isinstance(self.surface, SphereSurface)
        self.assertIsNone(self.surface.max_polar_angle)
        self.assertEqual(self.surface.num_lateral_constraints, 0)
        self.assertIsNone(self.surface.build_mesh_spec()["max_polar_angle"])

        center = self.surface.center
        axis = self.surface.cap_axis
        r = self.surface.radius
        r_tcp = r + self.surface.standoff_distance
        points = np.stack([center + r * axis, center + r_tcp * axis, center - r_tcp * axis])
        distances, normals = self.surface.compute_signed_distance_and_normal(points)
        np.testing.assert_allclose(distances, [0.0, self.surface.standoff_distance, self.surface.standoff_distance], atol=1e-12)
        np.testing.assert_allclose(normals[0], axis, atol=1e-12)
        np.testing.assert_allclose(normals[2], -axis, atol=1e-12)
        np.testing.assert_array_equal(self.surface.in_bounds(points), [True, True, True])

        rng = np.random.default_rng(11)
        p0, R0 = self.surface.sample_pose(rng)
        p1, R1 = self.surface.sample_pose(rng)
        positions, rotations = self.surface.interpolate_poses(p0, R0, p1, R1, spacing=0.03)
        pos_errs, tilt_errs = self.surface.compute_tcp_surface_errors(positions, rotations)
        np.testing.assert_allclose(positions[0], p0, atol=1e-12)
        np.testing.assert_allclose(positions[-1], p1, atol=1e-12)
        np.testing.assert_allclose(rotations[0], R0, atol=1e-12)
        np.testing.assert_allclose(rotations[-1], R1, atol=1e-12)
        np.testing.assert_allclose(pos_errs, 0.0, atol=1e-12)
        np.testing.assert_allclose(tilt_errs, 0.0, atol=1e-12)

        # Antipodal endpoints must interpolate smoothly along a great circle without NaNs.
        p_a = center + r_tcp * self.surface.u
        R_a = self.surface._rotation_for_normal_and_roll(self.surface.u, 0.1)
        p_b = center - r_tcp * self.surface.u
        R_b = self.surface._rotation_for_normal_and_roll(-self.surface.u, -0.2)
        pos_anti, rot_anti = self.surface.interpolate_poses(p_a, R_a, p_b, R_b, spacing=0.05)
        pos_errs_a, tilt_errs_a = self.surface.compute_tcp_surface_errors(pos_anti, rot_anti)
        self.assertTrue(np.all(np.isfinite(pos_anti)))
        self.assertTrue(np.all(np.isfinite(rot_anti)))
        np.testing.assert_allclose(pos_errs_a, 0.0, atol=1e-12)
        np.testing.assert_allclose(tilt_errs_a, 0.0, atol=1e-6)

    def test_equality_jacobian_on_full_sphere_matches_finite_differences(self) -> None:
        simulator = FrankaSystem(_sphere_config())
        assert isinstance(simulator.surface, SphereSurface)
        q_off = sample_initial_state(simulator, 0)[: simulator.n].copy()
        q_off[0] += 0.04
        q_off[2] -= 0.03
        q_batch = q_off[None]

        positions, rotations, pos_jac, z_jac = simulator.tcp_kinematics_along(q_batch)
        _, j_h = simulator.surface.compute_equality_constraint_and_jacobian(positions, rotations, pos_jac, z_jac)
        A_lat, lb_lat, ub_lat = simulator.surface.linearize_lateral_constraints(positions, pos_jac, q_batch)
        self.assertEqual((A_lat.shape, lb_lat.shape, ub_lat.shape), ((1, 0, simulator.n), (1, 0), (1, 0)))

        eps = 1e-6
        fd_h = np.zeros((3, simulator.n))
        for joint in range(simulator.n):
            dq = np.zeros(simulator.n)
            dq[joint] = eps
            p_p, r_p, jp_p, jz_p = simulator.tcp_kinematics_along((q_off + dq)[None])
            p_m, r_m, jp_m, jz_m = simulator.tcp_kinematics_along((q_off - dq)[None])
            h_p, _ = simulator.surface.compute_equality_constraint_and_jacobian(p_p, r_p, jp_p, jz_p)
            h_m, _ = simulator.surface.compute_equality_constraint_and_jacobian(p_m, r_m, jp_m, jz_m)
            fd_h[:, joint] = (h_p[0] - h_m[0]) / (2.0 * eps)
        np.testing.assert_allclose(j_h[0], fd_h, atol=1e-6)

    def test_bounded_cap_bounds_basis_and_lateral_jacobian(self) -> None:
        capped_cfg = _sphere_config()
        capped_cfg["surface"] = {
            **capped_cfg["surface"],
            "cap_axis": [-0.80, 0.0, 0.60],
            "max_polar_angle": 0.75,
        }
        simulator = FrankaSystem(capped_cfg)
        surface = simulator.surface
        assert isinstance(surface, SphereSurface)
        self.assertEqual(surface.num_lateral_constraints, 1)
        assert surface.max_polar_angle is not None

        axis = surface.cap_axis
        r_tcp = surface.radius + surface.standoff_distance
        theta_out = surface.max_polar_angle + 0.10
        n_out = np.cos(theta_out) * axis + np.sin(theta_out) * surface.v
        n_out /= np.linalg.norm(n_out)
        points = np.stack([
            surface.center + surface.radius * axis,
            surface.center + r_tcp * axis,
            surface.center + (surface.radius + 0.12) * axis,
            surface.center + r_tcp * n_out,
        ])
        np.testing.assert_array_equal(surface.in_bounds(points), [True, True, True, False])

        # Parallel-transport frame stays orthonormal and right-handed across the cap, even where |n_z| > 0.9.
        thetas = np.linspace(0.0, surface.max_polar_angle, 8)
        sample_normals = np.cos(thetas)[:, None] * axis + np.sin(thetas)[:, None] * surface.v
        t1, t2 = surface._parallel_tangent_basis(sample_normals)
        np.testing.assert_allclose(np.linalg.norm(t1, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(t2, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("hc,hc->h", t1, sample_normals), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("hc,hc->h", t2, sample_normals), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("hc,hc->h", t1, t2), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.cross(t1, t2), sample_normals, atol=1e-12)

        q_off = sample_initial_state(simulator, 0)[: simulator.n].copy()
        q_off[0] += 0.04
        q_batch = q_off[None]
        positions, _, pos_jac, _ = simulator.tcp_kinematics_along(q_batch)
        A_lat, lb_lat, ub_lat = surface.linearize_lateral_constraints(positions, pos_jac, q_batch)
        self.assertEqual(A_lat.shape, (1, 1, simulator.n))
        self.assertTrue(np.all(np.isposinf(ub_lat)))

        eps = 1e-6
        fd_lat = np.zeros(simulator.n)
        for joint in range(simulator.n):
            dq = np.zeros(simulator.n)
            dq[joint] = eps
            p_p, _, _, _ = simulator.tcp_kinematics_along((q_off + dq)[None])
            p_m, _, _, _ = simulator.tcp_kinematics_along((q_off - dq)[None])
            _, n_p = surface.compute_signed_distance_and_normal(p_p)
            _, n_m = surface.compute_signed_distance_and_normal(p_m)
            c_p = r_tcp * float(n_p[0] @ surface.cap_axis - np.cos(surface.max_polar_angle))
            c_m = r_tcp * float(n_m[0] @ surface.cap_axis - np.cos(surface.max_polar_angle))
            fd_lat[joint] = (c_p - c_m) / (2.0 * eps)
        np.testing.assert_allclose(A_lat[0, 0], fd_lat, atol=1e-6)
        _, n0 = surface.compute_signed_distance_and_normal(positions)
        c0 = r_tcp * float(n0[0] @ surface.cap_axis - np.cos(surface.max_polar_angle))
        np.testing.assert_allclose(float(A_lat[0, 0] @ q_off - lb_lat[0, 0]), c0, atol=1e-12)


class SphereSurfaceValidationTests(unittest.TestCase):
    def _base(self) -> dict:
        return {
            "type": "sphere",
            "center": [0.76, 0.0, 0.34],
            "radius": 0.30,
        }

    def test_accepts_valid_and_rejects_invalid_sphere_configs(self) -> None:
        validated_full = TaskConstraintFactory.validate_config(self._base())
        self.assertEqual(validated_full["type"], "sphere")
        self.assertIsNone(validated_full["cap_axis"])
        self.assertIsNone(validated_full["max_polar_angle"])

        validated_capped = TaskConstraintFactory.validate_config(
            {**self._base(), "cap_axis": [-0.80, 0.0, 0.60], "max_polar_angle": 0.75}
        )
        self.assertAlmostEqual(float(np.linalg.norm(validated_capped["cap_axis"])), 1.0, places=12)
        self.assertAlmostEqual(validated_capped["max_polar_angle"], 0.75)

        bad_configs = [
            {**self._base(), "radius": 0.0},
            {**self._base(), "cap_axis": [0.0, 0.0, 0.0]},
            {**self._base(), "max_polar_angle": 0.0},
            {**self._base(), "max_polar_angle": float(0.5 * np.pi + 0.1)},
            {**self._base(), "max_polar_angle": float(np.pi)},
            {**self._base(), "unknown_key": 1.0},
            {"type": "sphere", "center": [0.76, 0.0, 0.34]},
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg), self.assertRaises(ConfigurationError):
                TaskConstraintFactory.validate_config(cfg)

        hemisphere = TaskConstraintFactory.create(
            TaskConstraintFactory.validate_config({**self._base(), "max_polar_angle": float(0.5 * np.pi)})
        )
        assert isinstance(hemisphere, SphereSurface)
        self.assertAlmostEqual(hemisphere.max_polar_angle, 0.5 * np.pi)

    def test_plane_patch_body_penetration_ignores_spheres_outside_finite_patch(self) -> None:
        surface = TaskConstraintFactory.create(_wipe_config()["surface"])
        assert isinstance(surface, PlaneSurface)
        radii = np.array([0.05])
        # Center behind the infinite plane (d = -0.02), inside patch -> penetrates
        inside_pt = surface.center + (-0.02) * surface.normal
        self.assertTrue(surface.body_penetrates(inside_pt[None, None], radii))
        # Center behind the infinite plane (d = -0.02), well outside patch width -> does not penetrate finite patch
        outside_pt = inside_pt + (0.5 * surface.width + 0.20) * surface.u
        self.assertFalse(surface.body_penetrates(outside_pt[None, None], radii))

    def test_franka_last_collision_contact_tracks_surface_and_resets_stale_obstacle(self) -> None:
        cfg = _wipe_config()
        q_obs = np.zeros(7)
        simulator = FrankaSystem(cfg)
        obs_pos = simulator.collision_spheres(q_obs)[0][-1]
        cfg_with_obs = {**cfg, "obstacles": [{"position": obs_pos.tolist(), "radius": 0.05}]}
        sim = FrankaSystem(cfg_with_obs)
        self.assertTrue(sim.collides(np.concatenate([q_obs, np.zeros(14)])))
        self.assertNotEqual(sim.last_collision_contact(), ("?", -1))
        self.assertNotEqual(sim.last_collision_contact(), ("surface", -1))

        # Now test a surface penetration without obstacle collision: last_collision_contact must report ("surface", -1), not stale obstacle
        sim.collision.obstacles = []
        with (
            mock.patch.object(sim, "collision_centers_along", return_value=(np.array([[cfg["surface"]["center"]]]), np.array([0.05]))),
        ):
            self.assertTrue(sim.collides(np.concatenate([q_obs, np.zeros(14)])))
            self.assertEqual(sim.last_collision_contact(), ("surface", -1))
        # And clearing both resets to ("?", -1)
        with mock.patch.object(sim, "collision_centers_along", return_value=(np.zeros((1, 0, 3)), np.zeros(0))):
            self.assertFalse(sim.collides(np.concatenate([q_obs, np.zeros(14)])))
            self.assertEqual(sim.last_collision_contact(), ("?", -1))


class SphereSurfacePlannerTests(unittest.TestCase):
    def test_surface_planner_reaches_goals_on_sphere_within_tolerance(self) -> None:
        config = _sphere_config()
        simulator = FrankaSystem(config)
        planner = _surface_expert(simulator, config)
        assert isinstance(simulator.surface, SphereSurface)

        solved = 0
        for seed in (0, 1, 2, 4, 5):
            initial = sample_initial_state(simulator, seed)
            state = simulator.reset(initial)
            planner.reset()
            try:
                first_plan = planner.plan(simulator.observe(state))
            except (PlannerSolveError, TrajectoryError):
                continue
            termination = RolloutTerminationTracker(simulator)
            states = [state.copy()]
            action = first_plan.actions[0]
            for step in range(150):
                if step > 0:
                    plan = planner.plan(simulator.observe(state))
                    np.testing.assert_allclose(
                        plan.positions, simulator.rollout_positions(state, plan.actions)[1:], atol=1e-5
                    )
                    action = plan.actions[0]
                state = simulator.step(state, action)
                states.append(state.copy())
                self.assertFalse(simulator.collides(state))
                if termination.update(state):
                    break
            self.assertTrue(simulator.is_done(state))
            pos_errs, tilt_errs = simulator.surface_errors_along(np.asarray(states)[:, : simulator.n])
            self.assertLessEqual(float(pos_errs.max()), simulator.surface.surface_tolerance + SLACK_TOLERANCE)
            self.assertLessEqual(
                float(tilt_errs.max()), simulator.surface.max_tilt_angle + SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE
            )
            solved += 1
        self.assertGreaterEqual(solved, 3)

    def test_surface_planner_moving_replan_stays_feasible_and_on_surface(self) -> None:
        config = _sphere_config()
        simulator = FrankaSystem(config)
        planner = _surface_expert(simulator, config)
        initial = sample_initial_state(simulator, 0)
        state = simulator.reset(initial)
        planner.reset()
        first = planner.plan(simulator.observe(state))
        # Advance several steps so the arm is moving along the surface, then invalidate progress to force a moving replan.
        for _ in range(5):
            state = simulator.step(state, first.actions[0])
            first = planner.plan(simulator.observe(state))
        planner._progress = None
        replan = planner.plan(simulator.observe(state))
        self.assertEqual(planner.statistics["surface_paths"], 2)
        np.testing.assert_allclose(replan.positions, simulator.rollout_positions(state, replan.actions)[1:], atol=1e-5)
        self.assertTrue(np.all(np.abs(replan.actions) <= simulator.max_action + 1e-5))
        self.assertFalse(
            simulator.surface_violated(
                replan.positions,
                extra_pos_tol=SLACK_TOLERANCE,
                extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
            )
        )


class SafetyOnlyProjectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _wipe_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.projection = ProjectionConfig.from_mapping(cls.config)

    def test_projector_omits_tcp_rows_and_blocks_body_penetration(self) -> None:
        num_spheres = len(self.simulator.collision_spheres(np.zeros(self.simulator.n))[2])
        proj_surface = SurfaceTrajectoryProjector(self.simulator, self.projection, horizon=16, safe=True)
        proj_safety_only = TrajectoryProjector(self.simulator, self.projection, horizon=16, safe=True)

        self.assertGreater(proj_surface._graph.num_halfspaces, num_spheres)
        self.assertEqual(proj_safety_only._graph.num_halfspaces, num_spheres)

        start = sample_initial_state(self.simulator, 1)
        q0 = start[: self.simulator.n]
        tcp0, _, jp0, _ = self.simulator.tcp_kinematics_along(q0[None])
        # Compute a joint perturbation pulling the TCP outward into free air (+normal = -X, away from the pane).
        assert self.simulator.surface is not None
        _, n0 = self.simulator.surface.compute_signed_distance_and_normal(tcp0[0])
        dq_away = np.linalg.lstsq(jp0[0], n0, rcond=None)[0]
        dq_away /= max(float(np.linalg.norm(dq_away)), 1e-6)
        ref_away = np.tile(q0, (16, 1)) + np.linspace(0.02, 0.22, 16)[:, None] * dq_away[None, :]

        proj_surface.begin_tick()
        sol_surf = proj_surface.project(start, ref_away)
        proj_safety_only.begin_tick()
        sol_safe = proj_safety_only.project(start, ref_away)

        errs_surf, _ = self.simulator.surface_errors_along(sol_surf.positions)
        errs_safe, _ = self.simulator.surface_errors_along(sol_safe.positions)
        self.assertLessEqual(float(errs_surf.max()), self.simulator.surface.surface_tolerance + SLACK_TOLERANCE)
        # Without TCP surface enforcement the TCP is free to pull away off the glass into safe free space.
        self.assertGreater(float(errs_safe.max()), 0.02)
        self.assertFalse(self.simulator.surface_body_penetrates(sol_safe.positions))

        # Conversely, pushing straight into the glass (+X) must still be stopped before arm spheres penetrate the pane.
        ref_into = np.tile(q0, (16, 1)) - np.linspace(0.04, 0.35, 16)[:, None] * dq_away[None, :]
        proj_safety_only.reset()
        proj_safety_only.begin_tick()
        sol_blocked = proj_safety_only.project(start, ref_into)
        self.assertFalse(self.simulator.surface_body_penetrates(sol_blocked.positions))


class SurfaceResidualGeometryAndGoalTests(unittest.TestCase):
    def test_sphere_south_antipode_jacobian_is_finite_and_exact(self) -> None:
        surface = SphereSurface(
            center=[0.5, 0.0, 0.4],
            radius=0.25,
            cap_axis=[0.0, 0.0, 1.0],
            max_polar_angle=None,
            standoff_distance=0.05,
            surface_tolerance=0.005,
            max_tilt_angle=0.15,
            sphere_margin=0.005,
        )
        # Exact south antipode n = -cap_axis with 20 deg tool tilt, perturbed in R^3 x SO(3).
        import pinocchio as pin

        p0 = surface.center - (surface.radius + surface.standoff_distance) * surface.cap_axis
        tilt = np.deg2rad(20.0)
        z0 = np.array([np.sin(tilt), 0.0, np.cos(tilt)], dtype=float)
        R0 = np.column_stack([np.array([np.cos(tilt), 0.0, -np.sin(tilt)]), np.array([0.0, 1.0, 0.0]), z0])
        # Spatial twist [dp, omega] gives dp/dq = [I_3, 0] and dz/dq = [0, e_k x z0].
        jp_full = np.concatenate([np.eye(3)[None], np.zeros((1, 3, 3))], axis=-1)
        jz_rot = np.column_stack([np.cross(np.eye(3)[k], z0) for k in range(3)])
        jz_full = np.concatenate([np.zeros((1, 3, 3)), jz_rot[None]], axis=-1)

        h0, j0 = surface.compute_equality_constraint_and_jacobian(p0[None], R0[None], jp_full, jz_full)
        self.assertTrue(np.all(np.isfinite(h0)) and np.all(np.isfinite(j0)))
        self.assertLess(float(np.linalg.norm(j0)), 100.0)

        eps = 1e-7
        fd = np.zeros((3, 6))
        for i in range(6):
            dp = np.zeros(3)
            dw = np.zeros(3)
            if i < 3:
                dp[i] = eps
            else:
                dw[i - 3] = eps
            R_p = pin.exp3(dw) @ R0
            R_m = pin.exp3(-dw) @ R0
            h_p, _ = surface.compute_equality_constraint_and_jacobian((p0 + dp)[None], R_p[None], jp_full, jz_full)
            h_m, _ = surface.compute_equality_constraint_and_jacobian((p0 - dp)[None], R_m[None], jp_full, jz_full)
            fd[:, i] = (h_p[0] - h_m[0]) / (2.0 * eps)
        np.testing.assert_allclose(j0[0], fd, atol=1e-6)

    def test_half_angle_residual_beats_inverted_sheet_trap(self) -> None:
        config = _sphere_config()
        simulator = FrankaSystem(config)
        assert isinstance(simulator.surface, SphereSurface)
        manifold = build_manifold_for_system(simulator)
        assert isinstance(manifold, SurfaceConstraintManifold)

        q0 = sample_initial_state(simulator, 0)[: simulator.n].copy()
        # Rotate wrist pitch past 90 degrees so the tool z-axis is strongly inverted (n . z > 0).
        for sign in (1.0, -1.0):
            cand = q0.copy()
            cand[5] = np.clip(cand[5] + sign * 2.1, simulator.model.lowerPositionLimit[5], simulator.model.upperPositionLimit[5])
            p_c, r_c, _, _ = simulator.tcp_kinematics_along(cand[None])
            _, n_c = simulator.surface.compute_signed_distance_and_normal(p_c[0])
            if float(n_c @ r_c[0, :, 2]) > 0.2:
                q_inv = cand
                break
        else:
            self.fail("Could not construct an inverted-tilt FR3 configuration")

        p_i, r_i, jp_i, jz_i = simulator.tcp_kinematics_along(q_inv[None])
        h_inv, j_inv = simulator.surface.compute_equality_constraint_and_jacobian(p_i, r_i, jp_i, jz_i)
        _, n_i = simulator.surface.compute_signed_distance_and_normal(p_i[0])
        theta_i = float(np.arccos(np.clip(-n_i @ r_i[0, :, 2], -1.0, 1.0)))
        self.assertAlmostEqual(float(np.linalg.norm(h_inv[0, 1:])), 2.0 * np.sin(0.5 * theta_i), places=5)

        scale = torch.tensor(simulator.position_scale, dtype=torch.float64)
        q_ret = (manifold.project(torch.tensor(q_inv, dtype=torch.float64)[None] / scale, scale)[0] * scale).numpy()
        p_r, r_r, _, _ = simulator.tcp_kinematics_along(q_ret[None])
        _, n_r = simulator.surface.compute_signed_distance_and_normal(p_r[0])
        # Projects strictly to the upright standoff sheet (-n . z ~ +1), never the inverted +n sheet.
        self.assertGreater(float((-n_r) @ r_r[0, :, 2]), 0.99)

    def test_base_surface_model_equality_jacobian_includes_curvature(self) -> None:
        import pinocchio as pin

        class _CylinderSurface(SurfaceModel):
            @classmethod
            def config_keys(cls) -> set[str]:
                return set()

            @classmethod
            def validate_config(cls, raw_surface):
                return dict(raw_surface)

            @classmethod
            def from_config(cls, surface_config):
                raise NotImplementedError

            def compute_signed_distance_and_normal(self, points: np.ndarray, xp=np) -> tuple[np.ndarray, np.ndarray]:
                d, n, _ = self.compute_signed_distance_normal_and_shape(points)
                return d, n

            def compute_signed_distance_normal_and_shape(
                self, points: np.ndarray, xp=np
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                pts = np.asarray(points, dtype=float)
                x, y = pts[..., 0], pts[..., 1]
                r = np.maximum(np.hypot(x, y), 1e-9)
                d = r - 0.25
                n = np.stack([x / r, y / r, np.zeros_like(r)], axis=-1)
                shape = np.zeros((*pts.shape, 3), dtype=float)
                shape[..., 0, 0] = (1.0 - n[..., 0] ** 2) / r
                shape[..., 0, 1] = shape[..., 1, 0] = -(n[..., 0] * n[..., 1]) / r
                shape[..., 1, 1] = (1.0 - n[..., 1] ** 2) / r
                return d, n, shape

            def in_bounds(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
                return np.ones(points.shape[:-1], dtype=bool)

            @property
            def num_lateral_constraints(self) -> int:
                return 0

            def linearize_lateral_constraints(self, tcp_positions, tcp_pos_jacobians, q_traj):
                raise NotImplementedError

            def sample_pose(self, rng):
                raise NotImplementedError

            def interpolate_poses(self, start_pos, start_rot, goal_pos, goal_rot, spacing: float = 0.03):
                raise NotImplementedError

            def build_mesh_spec(self):
                return {}

        surface = _CylinderSurface(standoff_distance=0.05, surface_tolerance=0.01, max_tilt_angle=0.2, sphere_margin=0.0)
        p0 = np.array([0.3, -0.25, 0.15], dtype=float)
        tilt = 0.4
        z0 = np.array([-np.cos(tilt) * 0.8, np.cos(tilt) * 0.6, np.sin(tilt)])
        z0 /= np.linalg.norm(z0)
        x0 = np.cross(np.array([0.0, 0.0, 1.0]), z0)
        x0 /= np.linalg.norm(x0)
        R0 = np.column_stack([x0, np.cross(z0, x0), z0])
        jp_full = np.concatenate([np.eye(3)[None], np.zeros((1, 3, 3))], axis=-1)
        jz_rot = np.column_stack([np.cross(np.eye(3)[k], z0) for k in range(3)])
        jz_full = np.concatenate([np.zeros((1, 3, 3)), jz_rot[None]], axis=-1)

        _, jac = surface.compute_equality_constraint_and_jacobian(p0[None], R0[None], jp_full, jz_full)
        eps = 1e-7
        fd = np.zeros((3, 6))
        for i in range(6):
            dp = np.zeros(3)
            dw = np.zeros(3)
            if i < 3:
                dp[i] = eps
            else:
                dw[i - 3] = eps
            R_p = pin.exp3(dw) @ R0
            R_m = pin.exp3(-dw) @ R0
            h_p, _ = surface.compute_equality_constraint_and_jacobian((p0 + dp)[None], R_p[None], jp_full, jz_full)
            h_m, _ = surface.compute_equality_constraint_and_jacobian((p0 - dp)[None], R_m[None], jp_full, jz_full)
            fd[:, i] = (h_p[0] - h_m[0]) / (2.0 * eps)
        np.testing.assert_allclose(jac[0], fd, atol=1e-6)

    def test_surface_planner_follows_observation_goal_when_sim_goal_differs(self) -> None:
        config = _wipe_config()
        simulator = FrankaSystem(config)
        planner = _surface_expert(simulator, config)
        state = sample_initial_state(simulator, 0)
        obs = simulator.observe(state)
        obs_goal = obs[: simulator.goal_dim].copy()

        # Mutate simulator.goal to another pose: planner.plan(obs) must still track obs_goal, not simulator.goal.
        other_state = sample_initial_state(simulator, 2)
        simulator.set_goal(simulator.encode_pose_vector(simulator.tcp_placement(other_state[: simulator.n])))
        plan = planner.plan(obs)

        final_state = np.concatenate([plan.positions[-1], np.zeros(2 * simulator.n)])
        start_err = simulator.compute_goal_errors(state, goal=obs_goal)[0]
        end_err = simulator.compute_goal_errors(final_state, goal=obs_goal)[0]
        self.assertLess(end_err, start_err)


def _basin_brute_force_distance(surface: SinkSurface, points: np.ndarray) -> np.ndarray:
    """Distance from ``points`` to the nearest of a dense sample of the basin (sub-millimetre spacing)."""
    theta, phi = np.meshgrid(np.linspace(0.5 * np.pi, np.pi, 500), np.linspace(0.0, 2.0 * np.pi, 2000), indexing="ij")
    directions = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)
    basin, _ = surface.surface_point_and_normal(directions.reshape(-1, 3))
    return cKDTree(basin).query(points)[0]


class SinkSurfaceGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.surface = TaskConstraintFactory.create(_sink_config()["surface"])
        self.assertIsInstance(self.surface, SinkSurface)

    def test_signed_distance_normal_bounds_and_body_clearance(self) -> None:
        assert isinstance(self.surface, SinkSurface)
        c, r = self.surface.center, self.surface.radii
        st = self.surface.standoff_distance

        floor_pt = c + np.array([0.0, 0.0, -r[2]])
        floor_standoff = floor_pt + np.array([0.0, 0.0, st])
        side_wall_pt = c + np.array([0.0, r[1], 0.0])
        pts = np.stack([floor_pt, floor_standoff, side_wall_pt])
        d, n = self.surface.compute_signed_distance_and_normal(pts)
        np.testing.assert_allclose(d, [0.0, st, 0.0], atol=1e-12)
        np.testing.assert_allclose(n[0], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(n[1], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(n[2], [0.0, -1.0, 0.0], atol=1e-12)

        z_max = c[2] - self.surface.rim_margin
        bound_pts = np.array([[c[0], c[1], z_max - 0.02], [c[0], c[1], z_max + 0.02]])
        np.testing.assert_array_equal(self.surface.in_bounds(bound_pts), [True, False])
        np.testing.assert_array_equal(self.surface.in_bounds(bound_pts, margin=0.03), [True, True])

        # Body clearance handles cavity interior, inner ceramic wall, exterior beside the basin, and above-rim lip.
        gap = 0.2
        in_cavity = floor_standoff
        in_wall = floor_pt - np.array([0.0, 0.0, 0.25 * SINK_WALL_THICKNESS])
        exterior = c - np.array([r[0] + SINK_WALL_THICKNESS + gap, 0.0, 0.0])
        above_rim_lip = c + np.array([r[0] + 0.5 * SINK_WALL_THICKNESS, 0.0, 0.05])
        clr, clr_n = self.surface.compute_body_clearance_and_normal(np.stack([in_cavity, in_wall, exterior, above_rim_lip]))
        self.assertAlmostEqual(float(clr[0]), st, places=10)
        np.testing.assert_allclose(clr_n[0], [0.0, 0.0, 1.0], atol=1e-10)
        self.assertAlmostEqual(float(clr[1]), -0.25 * SINK_WALL_THICKNESS, places=10)
        np.testing.assert_allclose(clr_n[1], [0.0, 0.0, 1.0], atol=1e-10)
        self.assertAlmostEqual(float(clr[2]), gap, places=10)
        np.testing.assert_allclose(clr_n[2], [-1.0, 0.0, 0.0], atol=1e-10)
        self.assertAlmostEqual(float(clr[3]), 0.05, places=10)
        np.testing.assert_allclose(clr_n[3], [0.0, 0.0, 1.0], atol=1e-10)

    def test_clearance_over_the_opening_of_a_shallow_basin_matches_brute_force(self) -> None:
        shallow = SinkSurface(
            center=[0.5, 0.0, 0.4],
            radii=[0.30, 0.25, 0.06],
            exponent=3.0,
            rim_margin=0.0,
            standoff_distance=0.03,
            surface_tolerance=0.005,
            max_tilt_angle=0.15,
            sphere_margin=0.005,
        )
        rng = np.random.default_rng(3)
        u_xy = rng.uniform(-0.7, 0.7, size=(200, 2))
        points = np.column_stack(
            [shallow.center[:2] + u_xy * shallow.radii[:2], shallow.center[2] + rng.uniform(0.005, 0.06, 200)]
        )
        brute = _basin_brute_force_distance(shallow, points)

        clearance, normals = shallow.compute_body_clearance_and_normal(points)
        np.testing.assert_allclose(clearance, brute, atol=2e-3)
        self.assertTrue(np.all(clearance <= brute + 1e-9))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-12)

    def test_interior_distance_matches_brute_force_nearest_basin_point(self) -> None:
        assert isinstance(self.surface, SinkSurface)
        c, r = self.surface.center, self.surface.radii
        points = c + np.random.default_rng(4).uniform(-1.0, 1.0, size=(20000, 3)) * r
        points[:, 2] = np.minimum(points[:, 2], c[2])
        inside = np.sum(np.abs((points - c) / r) ** self.surface.exponent, axis=-1) < 1.0
        points = points[inside][:3000]
        brute = _basin_brute_force_distance(self.surface, points)
        distances, _ = self.surface.compute_signed_distance_and_normal(points)
        self.assertLess(float(np.max(distances - brute)), 0.01)
        near = brute < 0.5 * float(np.min(r))
        np.testing.assert_allclose(distances[near], brute[near], atol=1e-3)

    def test_equality_and_lateral_jacobians_match_finite_differences(self) -> None:
        simulator = FrankaSystem(_sink_config())
        assert isinstance(simulator.surface, SinkSurface)
        q_off = sample_initial_state(simulator, 0)[: simulator.n].copy()
        q_off[0] += 0.03
        q_off[3] -= 0.02
        q_batch = q_off[None]

        positions, rotations, pos_jac, z_jac = simulator.tcp_kinematics_along(q_batch)
        h_np, j_h = simulator.surface.compute_equality_constraint_and_jacobian(positions, rotations, pos_jac, z_jac)
        h_pt, j_pt = simulator.surface.compute_equality_constraint_and_jacobian(
            torch.tensor(positions, dtype=torch.float64),
            torch.tensor(rotations, dtype=torch.float64),
            torch.tensor(pos_jac, dtype=torch.float64),
            torch.tensor(z_jac, dtype=torch.float64),
            xp=torch,
        )
        np.testing.assert_allclose(h_pt.numpy(), h_np, atol=1e-12)
        np.testing.assert_allclose(j_pt.numpy(), j_h, atol=1e-12)

        A_lat, lb_lat, ub_lat = simulator.surface.linearize_lateral_constraints(positions, pos_jac, q_batch)
        self.assertEqual(simulator.surface.num_lateral_constraints, 1)
        self.assertEqual(A_lat.shape, (1, 1, simulator.n))
        self.assertTrue(np.all(np.isneginf(lb_lat)))

        eps = 1e-6
        fd_h = np.zeros((3, simulator.n))
        fd_lat = np.zeros(simulator.n)
        for joint in range(simulator.n):
            dq = np.zeros(simulator.n)
            dq[joint] = eps
            p_p, r_p, jp_p, jz_p = simulator.tcp_kinematics_along((q_off + dq)[None])
            p_m, r_m, jp_m, jz_m = simulator.tcp_kinematics_along((q_off - dq)[None])
            h_p, _ = simulator.surface.compute_equality_constraint_and_jacobian(p_p, r_p, jp_p, jz_p)
            h_m, _ = simulator.surface.compute_equality_constraint_and_jacobian(p_m, r_m, jp_m, jz_m)
            fd_h[:, joint] = (h_p[0] - h_m[0]) / (2.0 * eps)
            fd_lat[joint] = (p_p[0, 2] - p_m[0, 2]) / (2.0 * eps)
        np.testing.assert_allclose(j_h[0], fd_h, atol=1e-6)
        np.testing.assert_allclose(A_lat[0, 0], fd_lat, atol=1e-6)
        z_max = simulator.surface.center[2] - simulator.surface.rim_margin
        np.testing.assert_allclose(float(ub_lat[0, 0] - A_lat[0, 0] @ q_off), z_max - float(positions[0, 2]), atol=1e-12)

    def test_pose_sampling_and_interpolation_stay_on_standoff_basin(self) -> None:
        assert isinstance(self.surface, SinkSurface)
        rng = np.random.default_rng(17)
        p0, R0 = self.surface.sample_pose(rng)
        p1, R1 = self.surface.sample_pose(rng)
        positions, rotations = self.surface.interpolate_poses(p0, R0, p1, R1, spacing=0.03)
        pos_errs, tilt_errs = self.surface.compute_tcp_surface_errors(positions, rotations)
        np.testing.assert_allclose(positions[0], p0, atol=1e-10)
        np.testing.assert_allclose(positions[-1], p1, atol=1e-10)
        np.testing.assert_allclose(rotations[0], R0, atol=1e-10)
        np.testing.assert_allclose(rotations[-1], R1, atol=1e-10)
        np.testing.assert_allclose(pos_errs, 0.0, atol=1e-10)
        np.testing.assert_allclose(tilt_errs, 0.0, atol=1e-6)
        self.assertTrue(self.surface.in_bounds(positions).all())


class SinkSurfaceValidationTests(unittest.TestCase):
    def _base(self) -> dict:
        return {
            "type": "sink",
            "center": [0.54, 0.0, 0.43],
            "radii": [0.23, 0.32, 0.22],
        }

    def test_accepts_valid_and_rejects_invalid_sink_configs(self) -> None:
        validated = TaskConstraintFactory.validate_config(self._base())
        self.assertEqual(validated["type"], "sink")
        self.assertAlmostEqual(validated["exponent"], 4.0)
        self.assertAlmostEqual(validated["rim_margin"], 0.04)

        bad_configs = [
            {**self._base(), "radii": [0.23, 0.0, 0.22]},
            {**self._base(), "radii": [0.23, -0.1, 0.22]},
            {**self._base(), "exponent": 1.5},
            {**self._base(), "rim_margin": -0.01},
            {**self._base(), "rim_margin": 0.22},
            {**self._base(), "standoff_distance": 0.22},
            {**self._base(), "unknown_key": 1.0},
            {"type": "sink", "center": [0.54, 0.0, 0.43]},
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg), self.assertRaises(ConfigurationError):
                TaskConstraintFactory.validate_config(cfg)


class SinkSurfacePlannerTests(unittest.TestCase):
    def test_surface_planner_reaches_goals_in_sink_avoiding_faucet_and_basin(self) -> None:
        config = _sink_config()
        simulator = FrankaSystem(config)
        planner = _surface_expert(simulator, config)
        assert isinstance(simulator.surface, SinkSurface)
        self.assertGreater(len(simulator.collision.obstacles), 0)

        solved = 0
        for seed in (0, 3, 5, 6, 7):
            initial = sample_initial_state(simulator, seed)
            state = simulator.reset(initial)
            planner.reset()
            try:
                first_plan = planner.plan(simulator.observe(state))
            except (PlannerSolveError, TrajectoryError):
                continue
            termination = RolloutTerminationTracker(simulator)
            states = [state.copy()]
            action = first_plan.actions[0]
            for step in range(150):
                if step > 0:
                    plan = planner.plan(simulator.observe(state))
                    np.testing.assert_allclose(
                        plan.positions, simulator.rollout_positions(state, plan.actions)[1:], atol=1e-5
                    )
                    action = plan.actions[0]
                state = simulator.step(state, action)
                states.append(state.copy())
                self.assertFalse(simulator.collides(state))
                if termination.update(state):
                    break
            self.assertTrue(simulator.is_done(state))
            pos_errs, tilt_errs = simulator.surface_errors_along(np.asarray(states)[:, : simulator.n])
            self.assertLessEqual(float(pos_errs.max()), simulator.surface.surface_tolerance + SLACK_TOLERANCE)
            self.assertLessEqual(float(tilt_errs.max()), simulator.surface.max_tilt_angle + SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE)
            solved += 1
        self.assertGreaterEqual(solved, 3)


if __name__ == "__main__":
    unittest.main()
