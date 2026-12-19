from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from scipy.optimize import minimize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.dagger_config import DaggerConfig
from learning.dagger.dagger_trainer import DaggerTrainer
from learning.dagger.dataset_repository import DatasetRepository
from learning.dagger.utils import sample_initial_state
from learning.flow.conditional_samples import (
    TRAJECTORIES_PER_FRAME,
    ConditionalSamples,
    simulate_conditional_samples,
)
from learning.flow.pooled_conditional_samples import PooledConditionalSamples
from learning.flow.pooled_pairs import PooledPairs
from learning.flow.safe_source import (
    PATH_SEGMENTS,
    SURFACE_FALLBACK_ACTION_SCALE,
    SURFACE_SOURCE_ACTION_SCALE,
    SafeSource,
)
from learning.action_policy import PreparedTrainingData
from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS, GEODESIC_TOL
from learning.manifolds.manifold_tangent_projector import compute_box_step_limit
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.flow.flow_policy import CorrectionResult, FlowPolicy
from learning.flow.safe_path_strategy import RiemannianGeodesicPathStrategy
from learning.manifolds.manifold_factory import ManifoldFactory, build_manifold_for_system
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.manifolds.obstacle_surface_manifold import ObstacleSurfaceManifold
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from planning.config import load_and_validate_system_config, validate_system_config
from planning.planners.expert_config import ExpertConfig
from planning.planners.path_tracking_planner import PathTrackingPlanner
from planning.planners.surface_path_generator import SurfacePathGenerator
from planning.projector.projection_config import ProjectionConfig
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.projector.trajectory_projector import TrajectoryProjector
from learning.checkpoint_loader import resolve_checkpoint_observation_dimensions
from systems.franka.franka_system import FrankaSystem
from systems.manifolds.plane_surface import PlaneSurface
from systems.manifolds.sink_surface import SinkSurface
from systems.rollout.position_history import PositionHistory
from systems.manifolds.sphere_surface import SphereSurface

WINDOW_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml")
SPHERE_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sphere_wipe_config.yaml")
SINK_WIPE_CONFIG = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sink_wipe_config.yaml")
HORIZON = 16
HISTORY = 4
EXECUTION = 1


def _wipe_config() -> dict:
    return load_and_validate_system_config(WINDOW_WIPE_CONFIG)


def _sphere_config() -> dict:
    return load_and_validate_system_config(SPHERE_WIPE_CONFIG)


def _sink_config() -> dict:
    return load_and_validate_system_config(SINK_WIPE_CONFIG)


def _policy_spec(
    simulator: FrankaSystem,
    policy_type: str,
    num_inference_steps: int = 4,
) -> PolicySpec:
    cond_dim = simulator.environment_dim + HISTORY * simulator.n
    return PolicySpec(
        policy_type=policy_type,
        position_dim=simulator.n,
        cond_dim=cond_dim,
        history_length=HISTORY,
        execution_horizon=EXECUTION,
        prediction_horizon=HORIZON,
        position_scale=tuple(simulator.position_scale.tolist()),
        policy_params={
            "unet_dim": 8,
            "unet_dim_mults": (1, 2),
            "num_inference_steps": num_inference_steps,
        },
    )


def _policy_batch(simulator: FrankaSystem, planner: PathTrackingPlanner, seeds: tuple[int, ...]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    env_list, state_list, hist_list, pos_list = [], [], [], []
    for seed in seeds:
        state = sample_initial_state(simulator, seed)
        simulator.reset(state)
        planner.reset()
        plan = planner.plan(simulator.observe(state))
        history = PositionHistory(simulator.n, HISTORY)
        history.reset(state)
        obs = simulator.policy_observation(simulator.observe(state), history.flat)
        env_list.append(obs["observation.environment_state"])
        state_list.append(obs["observation.state"])
        hist_list.append(obs["observation.history"])
        pos_list.append(plan.positions.astype(np.float32))
    obs_dict = {
        "observation.environment_state": torch.as_tensor(np.stack(env_list), dtype=torch.float32),
        "observation.state": torch.as_tensor(np.stack(state_list), dtype=torch.float32),
        "observation.history": torch.as_tensor(np.stack(hist_list), dtype=torch.float32),
    }
    return obs_dict, torch.as_tensor(np.stack(pos_list), dtype=torch.float32)


class TorchKinematicsAndManifoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _wipe_config()
        cls.simulator = FrankaSystem(cls.config)
        assert isinstance(cls.simulator.surface, PlaneSurface)
        cls.surface = cls.simulator.surface
        cls.manifold = build_manifold_for_system(cls.simulator)
        assert isinstance(cls.manifold, SurfaceConstraintManifold)
        expert_cfg = ExpertConfig.from_mapping(cls.config)
        cls.planner = PathTrackingPlanner(
            cls.simulator,
            expert_cfg,
            SurfacePathGenerator(cls.simulator),
            SurfaceTrajectoryProjector(cls.simulator, ProjectionConfig.from_mapping(cls.config), horizon=expert_cfg.horizon),
        )

    def test_torch_kinematics_matches_casadi(self) -> None:
        torch_kin = TorchSerialChainKinematics(self.simulator.model, self.simulator.tcp_id)
        rng = np.random.default_rng(7)
        q_np = rng.uniform(-0.8, 0.8, size=(12, self.simulator.n))
        p_ca, r_ca, jp_ca, jz_ca = self.simulator.tcp_kinematics_along(q_np)
        p_pt, r_pt, jp_pt, jz_pt = torch_kin.tcp_kinematics(torch.tensor(q_np, dtype=torch.float64))
        np.testing.assert_allclose(p_pt.numpy(), p_ca, atol=1e-12)
        np.testing.assert_allclose(r_pt.numpy(), r_ca, atol=1e-12)
        np.testing.assert_allclose(jp_pt.numpy(), jp_ca, atol=1e-12)
        np.testing.assert_allclose(jz_pt.numpy(), jz_ca, atol=1e-12)

    def test_torch_equality_constraint_matches_numpy_and_finite_differences(self) -> None:
        q_np = sample_initial_state(self.simulator, 0)[: self.simulator.n][None]
        p_ca, r_ca, jp_ca, jz_ca = self.simulator.tcp_kinematics_along(q_np)
        h_np, jh_np = self.surface.compute_equality_constraint_and_jacobian(p_ca, r_ca, jp_ca, jz_ca)
        h_pt, jh_pt = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_np, dtype=torch.float64))
        np.testing.assert_allclose(h_pt.numpy(), h_np, atol=1e-12)
        np.testing.assert_allclose(jh_pt.numpy(), jh_np, atol=1e-12)

        eps = 1e-6
        fd = np.zeros((3, self.simulator.n))
        for joint in range(self.simulator.n):
            dq = np.zeros((1, self.simulator.n))
            dq[0, joint] = eps
            h_plus, _ = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_np + dq, dtype=torch.float64))
            h_minus, _ = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_np - dq, dtype=torch.float64))
            fd[:, joint] = (h_plus[0].numpy() - h_minus[0].numpy()) / (2.0 * eps)
        np.testing.assert_allclose(jh_pt[0].numpy(), fd, atol=1e-7)

    def test_tangent_projector_is_orthogonal_idempotent_and_symmetric(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        q_phys = torch.tensor(sample_initial_state(self.simulator, 1)[: self.simulator.n], dtype=torch.float64)
        q_norm = (q_phys / scale).unsqueeze(0).unsqueeze(0).expand(2, 4, self.simulator.n)
        rng = torch.Generator().manual_seed(0)
        u = torch.randn(2, 4, self.simulator.n, generator=rng, dtype=torch.float64)
        w = torch.randn(2, 4, self.simulator.n, generator=rng, dtype=torch.float64)

        pu = self.manifold.project_tangent(q_norm, u, scale)
        ppu = self.manifold.project_tangent(q_norm, pu, scale)
        pw = self.manifold.project_tangent(q_norm, w, scale)

        torch.testing.assert_close(ppu, pu, atol=1e-5, rtol=1e-5)
        lhs = (pu * w).sum(dim=-1)
        rhs = (u * pw).sum(dim=-1)
        torch.testing.assert_close(lhs, rhs, atol=1e-5, rtol=1e-5)

        _, j_h = self.manifold.compute_constraint_and_jacobian(q_norm * scale)
        residual = torch.einsum("...mn,...n->...m", j_h * scale, pu)
        self.assertLess(float(residual.abs().max()), 1e-5)

    def test_projection_restores_perturbed_configurations_onto_manifold_within_limits(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        q_phys = torch.tensor(sample_initial_state(self.simulator, 2)[: self.simulator.n], dtype=torch.float32)
        q_norm = (q_phys / scale).unsqueeze(0).unsqueeze(0).expand(3, 5, self.simulator.n)
        rng = torch.Generator().manual_seed(3)
        perturbed = q_norm + 0.08 * torch.randn(3, 5, self.simulator.n, generator=rng)

        projected = self.manifold.project(perturbed, scale)
        q_ret = projected * scale
        h, _ = self.manifold.compute_constraint_and_jacobian(q_ret)
        lo_f32, hi_f32 = self.manifold.bounds_tensors(torch.float32, torch.device("cpu"))
        self.assertLess(float(h.abs().max()), 1e-5)
        self.assertTrue(bool((q_ret >= lo_f32 - 1e-6).all()))
        self.assertTrue(bool((q_ret <= hi_f32 + 1e-6).all()))

    def test_projection_is_the_closest_point_on_the_manifold_within_joint_limits(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        on_manifold = self.manifold.project(
            torch.tensor(sample_initial_state(self.simulator, 2)[: self.simulator.n], dtype=torch.float64)[None] / scale,
            scale,
        )[0]
        lower = self.simulator.state_lower_bounds[: self.simulator.n].copy()
        upper = self.simulator.state_upper_bounds[: self.simulator.n].copy()
        upper[3] = float(on_manifold[3] * scale[3]) - 0.03  # a joint limit that cuts the manifold next to the point
        limited = ManifoldFactory.create_surface_manifold(
            self.simulator.model, self.simulator.tcp_id, self.simulator.surface, lower, upper
        )
        rng = np.random.default_rng(4)
        offset = torch.as_tensor(0.05 * rng.standard_normal(self.simulator.n))

        for manifold in (self.manifold, limited):
            x = (on_manifold + offset).numpy()
            lo, hi = (bound.numpy() / scale.numpy() for bound in manifold.bounds_tensors(torch.float64, torch.device("cpu")))

            def constraint(y: np.ndarray, manifold=manifold) -> np.ndarray:
                return manifold.compute_constraint_and_jacobian(torch.as_tensor(y)[None] * scale)[0][0].numpy()

            def constraint_jacobian(y: np.ndarray, manifold=manifold) -> np.ndarray:
                return (manifold.compute_constraint_and_jacobian(torch.as_tensor(y)[None] * scale)[1][0] * scale).numpy()

            reference = minimize(
                lambda y, x=x: 0.5 * float(np.sum((y - x) ** 2)),
                np.clip(x, lo, hi),
                jac=lambda y, x=x: y - x,
                constraints=[{"type": "eq", "fun": constraint, "jac": constraint_jacobian}],
                bounds=list(zip(lo, hi)),
                method="SLSQP",
                options={"ftol": 1e-15, "maxiter": 500},
            )
            self.assertTrue(reference.success, reference.message)
            projected = manifold.project(torch.as_tensor(x)[None], scale)[0].numpy()
            np.testing.assert_allclose(projected, reference.x, atol=1e-7)
            # KKT optimality: feasibility h(y) = 0, free-joint stationarity, and dual sign on active bounds.
            y_t = torch.as_tensor(projected, dtype=torch.float64)[None]
            x_t = torch.as_tensor(x, dtype=torch.float64)[None]
            h_y, j_h = manifold.compute_constraint_and_jacobian(y_t * scale)
            self.assertLess(float(h_y.abs().max()), 1e-8)
            j_tilde = j_h * scale
            lo_t, hi_t = torch.as_tensor(lo, dtype=torch.float64), torch.as_tensor(hi, dtype=torch.float64)
            at_lo = y_t[0] <= lo_t + 1e-9
            at_hi = y_t[0] >= hi_t - 1e-9
            free = ~(at_lo | at_hi)
            j_free = j_tilde[0] * free.to(dtype=torch.float64).unsqueeze(0)
            lam = torch.linalg.lstsq(j_free.T, ((y_t - x_t)[0] * free.to(dtype=torch.float64)).unsqueeze(-1)).solution[:, 0]
            stationarity = (y_t - x_t)[0] - j_tilde[0].T @ lam
            self.assertLess(float(stationarity[free].abs().max()), 1e-7)
            if bool(at_lo.any()):
                self.assertTrue(bool((stationarity[at_lo] >= -1e-7).all()))
            if bool(at_hi.any()):
                self.assertTrue(bool((stationarity[at_hi] <= 1e-7).all()))
        self.assertAlmostEqual(float(projected[3]), float(hi[3]), places=10)

    def test_geodesic_knots_minimize_energy_and_have_uniform_speed_on_manifold(self) -> None:
        """Chen & Lipman (ICLR 2024), Sec. 3.1, Eq. (10): discrete geodesic knots minimize curve energy on M."""
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        _, targets = _policy_batch(self.simulator, self.planner, (0,))
        state0 = sample_initial_state(self.simulator, 0)[: self.simulator.n]
        anchor = torch.tensor(state0, dtype=torch.float64).unsqueeze(0).expand(3, HORIZON, self.simulator.n) / scale
        torch.manual_seed(0)
        x_0 = self.manifold.sample_base(anchor, scale)
        x_0_snapshot = x_0.clone()
        x_1 = self.manifold.project(targets[:1].to(torch.float64).expand(3, -1, -1) / scale, scale)

        knots = self.manifold.compute_geodesic_knots(x_0, x_1, scale)
        torch.testing.assert_close(x_0, x_0_snapshot)
        self.assertEqual(tuple(knots.shape), (3, GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))
        torch.testing.assert_close(knots[:, 0], x_0, atol=1e-12, rtol=0.0)
        torch.testing.assert_close(knots[:, -1], x_1, atol=1e-12, rtol=0.0)

        h, _ = self.manifold.compute_constraint_and_jacobian(knots * scale)
        self.assertLess(float(h.abs().max()), 1e-6)
        lo_phys, hi_phys = self.manifold.bounds_tensors(torch.float64, torch.device("cpu"))
        self.assertTrue(bool((knots * scale >= lo_phys - 1e-9).all()))
        self.assertTrue(bool((knots * scale <= hi_phys + 1e-9).all()))

        diffs = knots[:, 1:] - knots[:, :-1]
        geo_energy = 0.5 * GEODESIC_SEGMENTS * (diffs * diffs).sum(dim=(1, -1))
        alpha = torch.linspace(0.0, 1.0, GEODESIC_SEGMENTS + 1, dtype=torch.float64).view(1, -1, 1, 1)
        chord_knots = self.manifold.project((1.0 - alpha) * x_0.unsqueeze(1) + alpha * x_1.unsqueeze(1), scale)
        chord_diffs = chord_knots[:, 1:] - chord_knots[:, :-1]
        chord_energy = 0.5 * GEODESIC_SEGMENTS * (chord_diffs * chord_diffs).sum(dim=(1, -1))
        self.assertTrue(bool((geo_energy <= chord_energy + 1e-9).all()))

        # Interior curves stay away from joint limits on this scene, so segment lengths are nearly uniform and
        # discrete covariant acceleration P(q_{k+1} - 2 q_k + q_{k-1}) is small.
        seg_lens = torch.linalg.norm(diffs, dim=-1)
        significant = seg_lens.sum(dim=1) > 0.05
        self.assertTrue(bool(significant.any()))
        cv = seg_lens.std(dim=1) / seg_lens.mean(dim=1).clamp(min=1e-12)
        self.assertLess(float(cv[significant].median()), 0.05)

        cov_accel = self.manifold.project_tangent(knots[:, 1:-1], knots[:, 2:] - 2.0 * knots[:, 1:-1] + knots[:, :-2], scale)
        self.assertLess(float(torch.linalg.norm(cov_accel, dim=-1).max()), 1e-2)

        # EuclideanManifold reproduces exact straight-line and piecewise-linear flows.
        euclidean = EuclideanManifold()
        e_knots = euclidean.compute_geodesic_knots(x_0, x_1, scale)
        self.assertEqual(tuple(e_knots.shape), (3, 2, HORIZON, self.simulator.n))
        t_eu = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
        tgt_eu = euclidean.evaluate_geodesic_target(e_knots, t_eu, scale)
        x_eu, v_eu = tgt_eu.x_t, tgt_eu.target_velocity
        t_view = t_eu.view(3, 1, 1)
        torch.testing.assert_close(x_eu, (1.0 - t_view) * x_0 + t_view * x_1)
        torch.testing.assert_close(v_eu, x_1 - x_0)
        self.assertIsNone(tgt_eu.proj_jacobian)
        self.assertIsNone(tgt_eu.proj_left_op)

    def test_evaluate_geodesic_respects_boundary_tangent_cone_and_matches_finite_differences(self) -> None:
        """Verify tangent-cone boundary property (Chen & Lipman, App. G.2), finite t = 1.0, and FD consistency."""
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        _, targets = _policy_batch(self.simulator, self.planner, (1,))
        x_1 = self.manifold.project(targets[:1].to(torch.float64) / scale, scale)
        torch.manual_seed(1)
        x_0 = self.manifold.sample_base(x_1[:, :1].expand_as(x_1), scale)
        knots = self.manifold.compute_geodesic_knots(x_0, x_1, scale)

        for t_val in (0.0, 0.35, 0.7, 1.0):
            t_t = torch.tensor([t_val], dtype=torch.float64)
            tgt = self.manifold.evaluate_geodesic_target(knots, t_t, scale)
            x_t, u_t = tgt.x_t, tgt.target_velocity
            self.assertTrue(torch.isfinite(x_t).all() and torch.isfinite(u_t).all())
            h, j_h = self.manifold.compute_constraint_and_jacobian(x_t * scale)
            self.assertLess(float(h.abs().max()), 1e-6)
            self.assertLess(float(torch.einsum("...mn,...n->...m", j_h * scale, u_t).abs().max()), 1e-5)
            assert tgt.proj_jacobian is not None and tgt.proj_left_op is not None
            proj_u_t = ManifoldTangentProjector.apply_projector_factors(u_t, tgt.proj_jacobian, tgt.proj_left_op)
            torch.testing.assert_close(proj_u_t, u_t, atol=1e-6, rtol=1e-6)

        # Central finite differences of x(t) along a smooth interior segment match the target velocity.
        t_mid = torch.tensor([0.3125], dtype=torch.float64)
        eps = 1e-4
        tgt_mid = self.manifold.evaluate_geodesic_target(knots, t_mid, scale)
        u_mid = tgt_mid.target_velocity
        x_plus = self.manifold.evaluate_geodesic_target(knots, t_mid + eps, scale).x_t
        x_minus = self.manifold.evaluate_geodesic_target(knots, t_mid - eps, scale).x_t
        dx_dt = (x_plus - x_minus) / (2.0 * eps)
        torch.testing.assert_close(u_mid, dx_dt, atol=5e-3, rtol=5e-2)

        # Active-bound tangent-cone projection against SLSQP reference and non-outward geodesic boundary velocity.
        lower = self.simulator.state_lower_bounds[: self.simulator.n].copy()
        upper = self.simulator.state_upper_bounds[: self.simulator.n].copy()
        q_anchor = x_1[0, 0].clone()
        upper[3] = float(q_anchor[3] * scale[3]) - 0.02
        limited = ManifoldFactory.create_surface_manifold(
            self.simulator.model, self.simulator.tcp_id, self.simulator.surface, lower, upper
        )
        lo_l, hi_l = (b / scale for b in limited.bounds_tensors(torch.float64, torch.device("cpu")))
        x_bound = limited.project((q_anchor + torch.tensor([0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0], dtype=torch.float64))[None], scale)
        self.assertAlmostEqual(float(x_bound[0, 3]), float(hi_l[3]), places=9)

        # SLSQP optimality of project_tangent_cone on an outward-pushing vector at x_bound.
        v_out = torch.tensor([[0.2, -0.3, 0.1, 0.8, -0.1, 0.4, -0.2]], dtype=torch.float64)
        u_cone = limited.project_tangent_cone(x_bound, v_out, scale)
        self.assertLessEqual(float(u_cone[0, 3]), 1e-9)
        _, j_b = limited.compute_constraint_and_jacobian(x_bound * scale)
        j_b_tilde = (j_b[0] * scale).numpy()
        v_np = v_out[0].numpy()
        ref_cone = minimize(
            lambda u: 0.5 * float(np.sum((u - v_np) ** 2)),
            np.zeros(self.simulator.n),
            jac=lambda u: u - v_np,
            constraints=[{"type": "eq", "fun": lambda u: j_b_tilde @ u, "jac": lambda u: j_b_tilde}],
            bounds=[(-10.0, 0.0 if i == 3 else 10.0) for i in range(self.simulator.n)],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 200},
        )
        self.assertTrue(ref_cone.success, ref_cone.message)
        np.testing.assert_allclose(u_cone[0].numpy(), ref_cone.x, atol=1e-6)

        # Geodesic touching the active bound has zero outward boundary flux across t in [0, 1].
        x_b0 = limited.project(x_bound + torch.tensor([[0.12, 0.04, -0.05, 0.02, 0.06, -0.03, 0.02]], dtype=torch.float64), scale)
        x_b1 = limited.project(x_bound + torch.tensor([[-0.12, -0.04, 0.05, 0.02, -0.06, 0.03, -0.02]], dtype=torch.float64), scale)
        b_knots = limited.compute_geodesic_knots(x_b0, x_b1, scale)
        for t_check in (0.05, 0.25, 0.5, 0.75, 0.95):
            tgt_b = limited.evaluate_geodesic_target(b_knots, torch.tensor([t_check], dtype=torch.float64), scale)
            xb_t, ub_t = tgt_b.x_t, tgt_b.target_velocity
            at_lo = xb_t[0] <= lo_l + 1e-6
            at_hi = xb_t[0] >= hi_l - 1e-6
            if bool(at_lo.any()):
                self.assertTrue(bool((ub_t[0][at_lo] >= -1e-6).all()))
            if bool(at_hi.any()):
                self.assertTrue(bool((ub_t[0][at_hi] <= 1e-6).all()))

    def test_compute_box_step_limit_blocks_exact_boundary_and_marks_hit_coords(self) -> None:
        lo = torch.tensor([-1.0, -2.0, 0.0], dtype=torch.float64)
        hi = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        x = torch.tensor(
            [
                [0.0, 0.0, 1.0],  # interior, no hit at max_alpha=0.5
                [0.8, 0.0, 1.0],  # hits hi[0]=1.0 at alpha=0.2/0.8=0.25
                [-0.5, -1.7, 0.0],  # hits lo[1]=-2.0 at alpha=0.3/1.0=0.3; x[2]=0 with step[2]=0 must not block
                [0.5, 1.5, 2.5],  # simultaneous hit on coord 0 & 1 at alpha=0.5 < max_alpha=0.8
            ],
            dtype=torch.float64,
        )
        step = torch.tensor(
            [
                [0.2, -0.4, 0.5],
                [0.8, 0.1, 0.1],
                [-0.1, -1.0, 0.0],
                [1.0, 1.0, 0.2],
            ],
            dtype=torch.float64,
        )
        max_alpha = torch.tensor([0.5, 0.5, 0.5, 0.8], dtype=torch.float64)
        alpha, hit = compute_box_step_limit(x, step, lo, hi, max_alpha=max_alpha)
        torch.testing.assert_close(alpha[:, 0], torch.tensor([0.5, 0.25, 0.3, 0.5], dtype=torch.float64))
        expected_hit = torch.tensor(
            [
                [False, False, False],
                [True, False, False],
                [False, True, False],
                [True, True, False],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(hit, expected_hit))
        y = x + alpha * step
        self.assertTrue(bool((y >= lo - 1e-12).all() and (y <= hi + 1e-12).all()))
        self.assertAlmostEqual(float(y[1, 0]), float(hi[0]), places=12)
        self.assertAlmostEqual(float(y[2, 1]), float(lo[1]), places=12)

    def test_restore_step_to_boundary_preserves_linearized_feasibility_on_bound_crossing(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        state0 = sample_initial_state(self.simulator, 0)[: self.simulator.n]
        q_on = self.manifold.project((torch.tensor(state0, dtype=torch.float64) / scale).unsqueeze(0), scale)
        lower = self.simulator.state_lower_bounds[: self.simulator.n].copy()
        upper = self.simulator.state_upper_bounds[: self.simulator.n].copy()
        upper[3] = float(q_on[0, 3] * scale[3]) + 0.01  # tight upper bound crossed during restoration
        limited = ManifoldFactory.create_surface_manifold(
            self.simulator.model, self.simulator.tcp_id, self.simulator.surface, lower, upper
        )
        lo_l, hi_l = (b / scale for b in limited.bounds_tensors(torch.float64, torch.device("cpu")))
        _, j_h = limited.compute_constraint_and_jacobian(q_on * scale)
        j_tilde = j_h * scale
        # Perturb off-manifold along an outward normal direction pushing joint 3 above upper[3].
        q_pert = q_on + 0.05 * j_tilde[:, 0]
        q_pert = torch.clamp(q_pert, lo_l, hi_l)
        restored, h_res, _ = limited.closest_point_projector.restore(q_pert, scale, lo_l, hi_l, tol=1e-9)
        self.assertLess(float(h_res.abs().max()), 1e-9)
        self.assertTrue(bool((restored >= lo_l - 1e-12).all() and (restored <= hi_l + 1e-12).all()))

    def test_discrete_geodesic_bound_crossing_satisfies_kkt_and_monotone_energy(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        _, targets = _policy_batch(self.simulator, self.planner, (1,))
        x_mid = self.manifold.project(targets[:1, 0].to(torch.float64) / scale, scale)[0]
        lower = self.simulator.state_lower_bounds[: self.simulator.n].copy()
        upper = self.simulator.state_upper_bounds[: self.simulator.n].copy()
        upper[3] = float(x_mid[3] * scale[3]) + 0.005  # interior geodesic path crosses upper[3] bound
        limited = ManifoldFactory.create_surface_manifold(
            self.simulator.model, self.simulator.tcp_id, self.simulator.surface, lower, upper
        )
        lo_l, hi_l = (b / scale for b in limited.bounds_tensors(torch.float64, torch.device("cpu")))
        x_0 = limited.project((x_mid + torch.tensor([0.14, 0.05, -0.06, -0.01, 0.05, -0.02, 0.02], dtype=torch.float64))[None], scale)
        x_1 = limited.project((x_mid + torch.tensor([-0.14, -0.05, 0.06, -0.01, -0.05, 0.02, -0.02], dtype=torch.float64))[None], scale)
        knots = limited.compute_geodesic_knots(x_0, x_1, scale)
        self.assertTrue(torch.isfinite(knots).all())
        h_knots, j_h = limited.compute_constraint_and_jacobian(knots * scale)
        self.assertLess(float(h_knots.abs().max()), 1e-6)
        self.assertTrue(bool((knots >= lo_l - 1e-12).all() and (knots <= hi_l + 1e-12).all()))

        q_int = knots[0, 1:-1]
        j_int = j_h[0, 1:-1] * scale
        lap = knots[0, :-2] + knots[0, 2:] - 2.0 * q_int
        kkt_grad = limited.tangent_projector.project_tangent_cone(q_int, j_int, lap, lo_l, hi_l)
        chord = float(torch.linalg.norm(x_1[0] - x_0[0]).clamp(min=1e-4))
        self.assertLess(float(kkt_grad.abs().max()), GEODESIC_TOL * chord)

        diffs = knots[0, 1:] - knots[0, :-1]
        geo_energy = 0.5 * GEODESIC_SEGMENTS * float((diffs * diffs).sum())
        alpha = torch.linspace(0.0, 1.0, GEODESIC_SEGMENTS + 1, dtype=torch.float64).view(-1, 1)
        chord_knots = limited.project((1.0 - alpha) * x_0 + alpha * x_1, scale)
        chord_diffs = chord_knots[1:] - chord_knots[:-1]
        chord_energy = 0.5 * GEODESIC_SEGMENTS * float((chord_diffs * chord_diffs).sum())
        self.assertLessEqual(geo_energy, chord_energy + 1e-9)

    def test_flow_policy_integrate_uses_tangent_cone_at_active_bound(self) -> None:
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow", num_inference_steps=2), self.simulator, self.config)
        maniflow.network.eval()
        assert isinstance(maniflow, FlowPolicy)
        obs_dict, _ = _policy_batch(self.simulator, self.planner, (0,))
        single_obs = {k: v[:1] for k, v in obs_dict.items()}
        with mock.patch.object(
            maniflow.manifold.tangent_projector,
            "project_tangent_cone",
            wraps=maniflow.manifold.tangent_projector.project_tangent_cone,
        ) as cone_spy:
            maniflow.integrate(single_obs, lambda p: CorrectionResult(positions=p))
        self.assertEqual(cone_spy.call_count, 2)

    def test_flow_policy_integrate_evaluates_velocity_and_tangent_cone_on_manifold(self) -> None:
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow", num_inference_steps=2), self.simulator, self.config)
        maniflow.network.eval()
        assert isinstance(maniflow, FlowPolicy)
        assert isinstance(maniflow.manifold, SurfaceConstraintManifold)
        obs_dict, pos_batch = _policy_batch(self.simulator, self.planner, (0,))
        single_obs = {k: v[:1] for k, v in obs_dict.items()}
        init_off = pos_batch[0].numpy() + 0.08
        h_init, _ = maniflow.manifold.compute_constraint_and_jacobian(torch.as_tensor(init_off, dtype=torch.float32))
        self.assertGreater(float(h_init.abs().max()), 1e-3)

        scale = maniflow.velocity_net.position_scale
        lo_f32, hi_f32 = maniflow.manifold.bounds_tensors(torch.float32, torch.device("cpu"))
        net_inputs: list[torch.Tensor] = []
        cone_inputs: list[torch.Tensor] = []
        orig_predict = maniflow.velocity_net.predict_velocity
        orig_project_for_step = maniflow.manifold.project_for_step

        def spy_predict(x_flat: torch.Tensor, obs_cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            net_inputs.append(x_flat.detach().view(1, HORIZON, self.simulator.n).clone())
            return orig_predict(x_flat, obs_cond, t)

        def spy_project_for_step(x_in: torch.Tensor, scale_t: torch.Tensor, *, tol: float | None = None):
            x_on, proj_cone = orig_project_for_step(x_in, scale_t, tol=tol)

            def wrapped_cone(vel: torch.Tensor) -> torch.Tensor:
                cone_inputs.append(x_on.detach().clone())
                return proj_cone(vel)

            return x_on, wrapped_cone

        with (
            mock.patch.object(maniflow.velocity_net, "predict_velocity", side_effect=spy_predict),
            mock.patch.object(maniflow.manifold, "project_for_step", side_effect=spy_project_for_step),
        ):
            maniflow.integrate(single_obs, lambda prop: CorrectionResult(positions=prop + 0.08), initial=init_off)

        self.assertEqual(len(net_inputs), 2)
        self.assertEqual(len(cone_inputs), 2)
        for x_net, x_cone in zip(net_inputs, cone_inputs):
            torch.testing.assert_close(x_net, x_cone)
            q_phys = x_cone * scale
            h_eval, _ = maniflow.manifold.compute_constraint_and_jacobian(q_phys)
            self.assertLess(float(h_eval.abs().max()), 1e-4)
            self.assertTrue(bool((q_phys >= lo_f32 - 1e-6).all()))
            self.assertTrue(bool((q_phys <= hi_f32 + 1e-6).all()))

    def test_conditional_samples_diversity_pooling_and_nan_filtering(self) -> None:
        obs_batch, pos_batch = _policy_batch(self.simulator, self.planner, (0, 1))
        states = obs_batch["observation.state"].numpy().astype(float)
        labels = pos_batch.numpy().astype(float)
        scale = torch.as_tensor(self.simulator.position_scale, dtype=torch.float32)

        torch.manual_seed(123)
        expected_after = torch.randn(4)
        torch.manual_seed(123)
        knots_s = simulate_conditional_samples(self.manifold, scale, states, labels, first_index=0, seed=7)
        torch.testing.assert_close(torch.randn(4), expected_after)
        self.assertEqual(knots_s.shape, (2, TRAJECTORIES_PER_FRAME, GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))
        self.assertTrue(np.isfinite(knots_s).all())

        # Independent base draws per frame have distinct starting knots x_0.
        self.assertGreater(float(np.linalg.norm(knots_s[0, 0, 0] - knots_s[0, 1, 0])), 1e-3)

        # Riemannian SafeSource produces (GEODESIC_SEGMENTS + 1) finite knots directly without a second cache.
        state0 = obs_batch["observation.state"][0].numpy().astype(float)
        label0 = pos_batch[0].numpy().astype(float)
        projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON)
        source = SafeSource(
            self.simulator,
            projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(self.manifold),
        )
        safe_path = source.build_safe_path(state0, label0, index=1)
        assert safe_path is not None
        self.assertEqual(safe_path.shape, (GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))
        self.assertTrue(np.isfinite(safe_path).all())

        # Pooled worker output matches single-process geodesic computation.
        with PooledConditionalSamples(self.config, seed=7, workers=2) as pooled:
            knots_p = pooled(states, labels, first_index=0)
        np.testing.assert_allclose(knots_p, knots_s, atol=1e-6)

        # DatasetRepository.build_train_loader drops frames with non-finite ConditionalSamples.
        with tempfile.TemporaryDirectory() as tmpdir:
            samples = ConditionalSamples(
                Path(tmpdir), HORIZON, self.simulator.n, metadata={"seed": 7}
            )
            samples.knots = knots_s.copy()
            samples.knots[1] = np.nan
            class _HfFakeDataset:
                hf_dataset = None

                def __init__(self) -> None:
                    self.hf_dataset = self
                    self._table = {
                        "observation.environment_state": obs_batch["observation.environment_state"][:2].numpy(),
                        "observation.state": obs_batch["observation.state"][:2].numpy(),
                        "observation.history": obs_batch["observation.history"][:2].numpy(),
                        "action": pos_batch[:2].reshape(2, -1).numpy(),
                        "index": np.arange(2, dtype=np.int64),
                    }

                def with_format(self, fmt: str) -> _HfFakeDataset:
                    del fmt
                    return self

                def __getitem__(self, item: object) -> dict[str, np.ndarray]:
                    return {key: val[item] for key, val in self._table.items()}

                def __len__(self) -> int:
                    return 2

            repo = DatasetRepository("local/test", Path(tmpdir), HORIZON, self.simulator.n)
            prepared = PreparedTrainingData(
                usable_mask=np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1),
            )
            _, num_usable = repo.build_train_loader(
                _HfFakeDataset(), batch_size=2, seed=0, policy_type="maniflow", prepared=prepared
            )
            self.assertEqual(num_usable, 1)

    def test_evaluate_geodesic_matches_cpu_when_called_from_accelerator(self) -> None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        scale_cpu = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        _, targets = _policy_batch(self.simulator, self.planner, (0, 1))
        x_1 = self.manifold.project(targets / scale_cpu, scale_cpu)
        torch.manual_seed(4)
        x_0 = self.manifold.sample_base(x_1[:, :1].expand_as(x_1), scale_cpu)
        knots_cpu = self.manifold.compute_geodesic_knots(x_0, x_1, scale_cpu)
        t_cpu = torch.tensor([0.22, 0.78], dtype=torch.float32)

        tgt_ref = self.manifold.evaluate_geodesic_target(knots_cpu, t_cpu, scale_cpu)
        x_ref, v_ref = tgt_ref.x_t, tgt_ref.target_velocity

        manifold_dev = build_manifold_for_system(self.simulator)
        assert isinstance(manifold_dev, SurfaceConstraintManifold)
        scale_dev = scale_cpu.to(device)
        tgt_dev = manifold_dev.evaluate_geodesic_target(knots_cpu, t_cpu.to(device), scale_dev)
        x_dev, v_dev = tgt_dev.x_t, tgt_dev.target_velocity
        assert tgt_dev.proj_jacobian is not None and tgt_dev.proj_left_op is not None
        proj_v_dev = ManifoldTangentProjector.apply_projector_factors(v_dev, tgt_dev.proj_jacobian, tgt_dev.proj_left_op)
        self.assertEqual(x_dev.device.type, device.type)
        self.assertEqual(v_dev.device.type, device.type)
        self.assertEqual(proj_v_dev.device.type, device.type)
        self.assertTrue(torch.isfinite(x_dev).all() and torch.isfinite(v_dev).all())
        torch.testing.assert_close(x_dev.cpu(), x_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(v_dev.cpu(), v_ref, atol=1e-4, rtol=1e-4)
        h_dev, _ = self.manifold.compute_constraint_and_jacobian(x_dev.cpu() * scale_cpu)
        self.assertLess(float(h_dev.abs().max()), 1e-3)


class RiemannianFlowMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _wipe_config()
        cls.simulator = FrankaSystem(cls.config)
        expert_cfg = ExpertConfig.from_mapping(cls.config)
        cls.planner = PathTrackingPlanner(
            cls.simulator,
            expert_cfg,
            SurfacePathGenerator(cls.simulator),
            SurfaceTrajectoryProjector(cls.simulator, ProjectionConfig.from_mapping(cls.config), horizon=expert_cfg.horizon),
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 1, 2, 3))

    def test_factory_builds_all_variants_with_interchangeable_state_dicts(self) -> None:
        flow = PolicyFactory.create(_policy_spec(self.simulator, "flow"), self.simulator, self.config)
        surfacesafeflow = PolicyFactory.create(_policy_spec(self.simulator, "surfacesafeflow"), self.simulator, self.config)
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        obstaclemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "obstaclemaniflow"), self.simulator, self.config)

        self.assertIsInstance(maniflow, FlowPolicy)
        self.assertIsInstance(obstaclemaniflow, SafeFlowMPCPolicy)
        self.assertIsInstance(flow.manifold, EuclideanManifold)
        self.assertIsInstance(maniflow.manifold, SurfaceConstraintManifold)
        self.assertIsInstance(obstaclemaniflow.inner_policy.manifold, ObstacleSurfaceManifold)
        self.assertEqual(set(maniflow.network.state_dict()), set(flow.network.state_dict()))
        self.assertEqual(set(obstaclemaniflow.network.state_dict()), set(surfacesafeflow.network.state_dict()))

        maniflow.network.load_state_dict(surfacesafeflow.network.state_dict())
        flow.network.load_state_dict(maniflow.network.state_dict())
        obstaclemaniflow.network.load_state_dict(flow.network.state_dict())

        no_surface_sim = FrankaSystem({k: v for k, v in self.config.items() if k not in ("surface", "expert")})
        self.assertIsInstance(build_manifold_for_system(no_surface_sim), EuclideanManifold)

    def test_maniflow_compute_loss_backprops_and_overfits_surface_batch(self) -> None:
        torch.manual_seed(0)
        policy = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        policy.network.train()
        optimizer = torch.optim.AdamW(policy.network.parameters(), lr=5e-3)

        initial_loss = None
        final_loss = None
        for step in range(30):
            optimizer.zero_grad()
            loss = policy.compute_loss(self.obs_batch, self.pos_batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if step == 0:
                initial_loss = float(loss.item())
                grad_norms = [float(p.grad.abs().max()) for p in policy.network.parameters() if p.grad is not None]
                self.assertGreater(max(grad_norms), 0.0)
            optimizer.step()
            final_loss = float(loss.item())

        assert initial_loss is not None and final_loss is not None
        self.assertLess(final_loss, 0.5 * initial_loss)

    def test_maniflow_and_obstaclemaniflow_select_action_stay_on_manifold(self) -> None:
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        maniflow.network.eval()
        obstaclemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "obstaclemaniflow"), self.simulator, self.config)
        obstaclemaniflow.network.eval()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)

        assert isinstance(maniflow, FlowPolicy)
        projected_proposals: list[np.ndarray] = []
        orig_integrate = maniflow.integrate

        def spy_integrate(observation_dict, correct, *args, **kwargs):
            def wrapped(prop):
                out = correct(prop)
                projected_proposals.append(out.positions.copy())
                return out

            return orig_integrate(observation_dict, wrapped, *args, **kwargs)

        with mock.patch.object(maniflow, "integrate", side_effect=spy_integrate):
            maniflow_actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(maniflow_actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(maniflow_actions).all())
        self.assertEqual(len(projected_proposals), maniflow.velocity_net.num_inference_steps)
        assert isinstance(maniflow.manifold, SurfaceConstraintManifold)
        for prop in projected_proposals:
            h_prop, _ = maniflow.manifold.compute_constraint_and_jacobian(torch.tensor(prop, dtype=torch.float32))
            self.assertLess(float(h_prop.abs().max()), 1e-4)

        safe_actions = obstaclemaniflow.select_action(single_obs)
        self.assertEqual(tuple(safe_actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(safe_actions).all())
        positions = self.simulator.rollout_positions(state0, safe_actions[0].numpy().astype(float))[1:]
        self.assertTrue(self.simulator.collision.trajectory_is_collision_free(positions))
        self.assertFalse(self.simulator.surface_body_penetrates(positions))

    def test_obstaclemaniflow_loss_uses_safe_source_paths(self) -> None:
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        label0 = self.pos_batch[0].numpy().astype(float)
        obstaclemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "obstaclemaniflow"), self.simulator, self.config)
        assert isinstance(obstaclemaniflow, SafeFlowMPCPolicy)
        source = SafeSource(
            self.simulator,
            obstaclemaniflow.projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(obstaclemaniflow.inner_policy.manifold),
        )
        path = source.build_safe_path(state0, label0, index=1)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path.shape, (GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))

        obstaclemaniflow.network.train()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        paths_t = torch.as_tensor(path[None], dtype=torch.float32)
        loss = obstaclemaniflow.compute_loss(single_obs, self.pos_batch[:1], {"paths": paths_t})
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_safe_source_pure_geodesic_knots_stay_on_manifold(self) -> None:
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        label0 = self.pos_batch[0].numpy().astype(float)
        manifold = build_manifold_for_system(self.simulator)
        assert isinstance(manifold, SurfaceConstraintManifold)
        projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON)
        source = SafeSource(
            self.simulator,
            projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(manifold),
        )
        with mock.patch.object(
            manifold, "compute_geodesic_knots", wraps=manifold.compute_geodesic_knots
        ) as geo_spy, mock.patch.object(source, "make_safe", wraps=source.make_safe) as safe_spy:
            path = source.build_safe_path(state0, label0, index=1)
        geo_spy.assert_called_once()
        self.assertLessEqual(safe_spy.call_count, 2)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertTrue(np.isfinite(path).all())
        self.assertEqual(path.shape, (GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))

        scale = torch.as_tensor(self.simulator.position_scale, dtype=torch.float32)
        knots_t = torch.as_tensor(path, dtype=torch.float32) / scale
        self.assertTrue(bool(manifold.is_feasible(knots_t, scale).all().item()))
        h_knots, _ = manifold.compute_constraint_and_jacobian(knots_t * scale)
        self.assertLess(float(h_knots.abs().max()), 1e-4)
        for knot in path:
            self.assertTrue(self.simulator.collision.trajectory_is_collision_free(knot))
            self.assertFalse(self.simulator.surface_body_penetrates(knot))

        t = torch.tensor([0.37], dtype=torch.float32)
        tgt_t = manifold.evaluate_geodesic_target(knots_t.unsqueeze(0), t, scale)
        x_t, v_t = tgt_t.x_t, tgt_t.target_velocity
        self.assertTrue(torch.isfinite(x_t).all() and torch.isfinite(v_t).all())
        h_t, _ = manifold.compute_constraint_and_jacobian(x_t * scale)
        self.assertLess(float(h_t.abs().max()), 1e-4)
        assert tgt_t.proj_jacobian is not None and tgt_t.proj_left_op is not None
        proj_v_t = ManifoldTangentProjector.apply_projector_factors(v_t, tgt_t.proj_jacobian, tgt_t.proj_left_op)
        torch.testing.assert_close(proj_v_t, v_t, atol=1e-4, rtol=1e-4)

    def test_safe_source_obstacle_manifold_avoids_obstacle_on_pure_geodesic(self) -> None:
        import copy

        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        label0 = self.pos_batch[0].numpy().astype(float)
        manifold = build_manifold_for_system(self.simulator)
        base_projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON)
        base_source = SafeSource(
            self.simulator,
            base_projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(manifold),
        )
        base_path = base_source.build_safe_path(state0, label0, index=1)
        assert base_path is not None

        # Place an obstacle in front of an interior geodesic knot so the unconstrained geodesic collides.
        mid_knot = base_path[len(base_path) // 2]
        obs_pos = self.simulator.tcp_position(mid_knot[-1]) + np.array([0.045, 0.0, 0.0])
        obs_cfg = copy.deepcopy(dict(self.config))
        obs_cfg["obstacles"] = [{"position": obs_pos.tolist(), "radius": 0.03}]
        obs_cfg = validate_system_config(raw_config=obs_cfg)
        obs_sim = FrankaSystem(obs_cfg)
        self.assertFalse(obs_sim.collision.trajectory_is_collision_free(mid_knot))
        obs_manifold = build_manifold_for_system(obs_sim, include_obstacles=True)
        assert isinstance(obs_manifold, ObstacleSurfaceManifold)
        obs_projector = TrajectoryProjector(obs_sim, ProjectionConfig.from_mapping(obs_cfg), horizon=HORIZON)
        obs_source = SafeSource(
            obs_sim,
            obs_projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(obs_manifold),
        )
        with mock.patch.object(obs_source, "make_safe", wraps=obs_source.make_safe) as safe_spy:
            obs_path = obs_source.build_safe_path(state0, label0, index=1)
        self.assertIsNotNone(obs_path)
        assert obs_path is not None
        self.assertLessEqual(safe_spy.call_count, 2)
        scale = torch.as_tensor(obs_sim.position_scale, dtype=torch.float32)
        knots_t = torch.as_tensor(obs_path, dtype=torch.float32) / scale
        self.assertTrue(bool(obs_manifold.is_feasible(knots_t, scale).all().item()))
        h_knots, _ = obs_manifold.compute_constraint_and_jacobian(knots_t * scale)
        self.assertLess(float(h_knots.abs().max()), 1e-4)
        for knot in obs_path:
            self.assertTrue(obs_sim.collision.trajectory_is_collision_free(knot))
            self.assertFalse(obs_sim.surface_body_penetrates(knot))
        obstaclemaniflow = PolicyFactory.create(_policy_spec(obs_sim, "obstaclemaniflow"), obs_sim, obs_cfg)
        obstaclemaniflow.network.train()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        loss = obstaclemaniflow.compute_loss(single_obs, self.pos_batch[:1], {"paths": torch.as_tensor(obs_path[None], dtype=torch.float32)})
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_pooled_pairs_riemannian_matches_serial(self) -> None:
        states = self.obs_batch["observation.state"][:3].numpy().astype(float)
        labels = self.pos_batch[:3].numpy().astype(float)
        manifold = build_manifold_for_system(self.simulator)
        projector = TrajectoryProjector(self.simulator, ProjectionConfig.from_mapping(self.config), horizon=HORIZON)
        serial = SafeSource(
            self.simulator,
            projector,
            HORIZON,
            seed=0,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            path_strategy=RiemannianGeodesicPathStrategy(manifold),
        ).build_safe_paths(states, labels, 1)

        with mock.patch.object(PooledPairs, "CHUNK", 2), PooledPairs(
            self.config, HORIZON, seed=0, workers=2, use_manifold=True
        ) as pooled:
            with contextlib.redirect_stdout(io.StringIO()):
                paths = pooled(states, labels, 1)

        self.assertEqual(paths.shape, (3, GEODESIC_SEGMENTS + 1, HORIZON, self.simulator.n))
        np.testing.assert_allclose(paths, serial, atol=1e-5)

    def test_dagger_trainer_safe_pairs_and_checkpoint_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cases = (
                ("maniflow", False, True, None),
                ("surfacesafeflow", True, False, PATH_SEGMENTS),
                ("obstaclemaniflow", True, False, GEODESIC_SEGMENTS),
            )
            for policy_type, expects_pairs, expects_samples, expected_segments in cases:
                cfg = DaggerConfig(
                    experiment_config=self.config,
                    dataset_root=root / f"ds_{policy_type}",
                    checkpoint_dir=root / f"ckpt_{policy_type}",
                    repo_id=f"local/test_{policy_type}",
                    start_with_aggregation=True,
                    dagger_iterations=1,
                    trajectories_per_iteration=(1,),
                    steps_per_trajectory=2,
                    action_noise_std=0.0,
                    expert_beta_per_iteration=(1.0,),
                    target_epochs_per_round=(1.0,),
                    eval_episodes=1,
                    eval_steps=2,
                    eval_seed_start=100,
                    eval_action_noise_std=0.0,
                    batch_size=4,
                    learning_rate=1e-4,
                    seed=0,
                    max_train_steps=1,
                    policy_type=policy_type,
                    prediction_horizon=HORIZON,
                    execution_horizon=EXECUTION,
                    history_length=HISTORY,
                    policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2},
                    training_curriculum=None,
                    round_seeds=None,
                    restart_round_seed=False,
                    initial_states=None,
                    goal_states=None,
                    tolerance_overrides=None,
                    eval_tolerance_overrides=None,
                    num_workers=1,
                    init_checkpoint=None,
                )
                trainer = DaggerTrainer(cfg)
                with (
                    mock.patch("torch.cuda.is_available", return_value=False),
                    mock.patch("torch.backends.mps.is_available", return_value=False),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    trainer.setup()
                fake_pairs = mock.MagicMock()
                fake_pairs.__len__.return_value = 1
                num_seg = GEODESIC_SEGMENTS if expected_segments is None else expected_segments
                fake_pairs.paths = np.zeros((1, num_seg + 1, HORIZON, 7), dtype=np.float32)
                fake_samples = mock.MagicMock()
                fake_samples.__len__.return_value = 1
                fake_samples.knots = np.zeros((1, 1, GEODESIC_SEGMENTS + 1, HORIZON, 7), dtype=np.float32)
                with (
                    mock.patch("learning.flow.flow_training_preparer.SafePairs", return_value=fake_pairs) as pairs_cls,
                    mock.patch("learning.flow.safe_path_strategy.ConditionalSamples", return_value=fake_samples) as samples_cls,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    trainer.policy.prepare_training_data(
                        1, lambda start: (np.zeros((1, 21)), np.zeros((1, HORIZON, 7))), root, 7, 1, 0
                    )
                if expects_pairs:
                    pairs_cls.assert_called_once()
                    self.assertEqual(pairs_cls.call_args.kwargs["num_segments"], expected_segments)
                else:
                    pairs_cls.assert_not_called()
                if expects_samples:
                    samples_cls.assert_called_once()
                else:
                    samples_cls.assert_not_called()

        ckpt = {
            "history_length": HISTORY,
            "prediction_horizon": HORIZON,
            "policy_type": "maniflow",
        }
        for target_type in ("flow", "maniflow", "surfacesafeflow", "obstaclemaniflow"):
            with self.subTest(target_type=target_type):
                cond_dim, action_dim, history_len = resolve_checkpoint_observation_dimensions(
                    ckpt, self.simulator, target_type
                )
                self.assertEqual((cond_dim, action_dim, history_len), (self.simulator.environment_dim + HISTORY * 7, 7, HISTORY))


class SphereManifoldAndPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _sphere_config()
        cls.simulator = FrankaSystem(cls.config)
        assert isinstance(cls.simulator.surface, SphereSurface)
        cls.surface = cls.simulator.surface
        cls.manifold = build_manifold_for_system(cls.simulator)
        assert isinstance(cls.manifold, SurfaceConstraintManifold)
        expert_cfg = ExpertConfig.from_mapping(cls.config)
        cls.planner = PathTrackingPlanner(
            cls.simulator,
            expert_cfg,
            SurfacePathGenerator(cls.simulator),
            SurfaceTrajectoryProjector(cls.simulator, ProjectionConfig.from_mapping(cls.config), horizon=expert_cfg.horizon),
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 1))

    def test_sphere_torch_constraint_jacobian_projection_and_maniflow_action(self) -> None:
        q_np = sample_initial_state(self.simulator, 0)[: self.simulator.n].copy()
        q_np[0] += 0.04
        q_batch = q_np[None]
        p_ca, r_ca, jp_ca, jz_ca = self.simulator.tcp_kinematics_along(q_batch)
        h_np, jh_np = self.surface.compute_equality_constraint_and_jacobian(p_ca, r_ca, jp_ca, jz_ca)
        h_pt, jh_pt = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_batch, dtype=torch.float64))
        np.testing.assert_allclose(h_pt.numpy(), h_np, atol=1e-12)
        np.testing.assert_allclose(jh_pt.numpy(), jh_np, atol=1e-12)

        eps = 1e-6
        fd = np.zeros((3, self.simulator.n))
        for joint in range(self.simulator.n):
            dq = np.zeros((1, self.simulator.n))
            dq[0, joint] = eps
            h_p, _ = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_batch + dq, dtype=torch.float64))
            h_m, _ = self.manifold.compute_constraint_and_jacobian(torch.tensor(q_batch - dq, dtype=torch.float64))
            fd[:, joint] = (h_p[0].numpy() - h_m[0].numpy()) / (2.0 * eps)
        np.testing.assert_allclose(jh_pt[0].numpy(), fd, atol=1e-6)

        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        rng = torch.Generator().manual_seed(3)
        perturbed = self.pos_batch[:1] / scale + 0.06 * torch.randn(1, HORIZON, self.simulator.n, generator=rng)
        projected = self.manifold.project(perturbed, scale)
        h_ret, _ = self.manifold.compute_constraint_and_jacobian(projected * scale)
        self.assertLess(float(h_ret.abs().max()), 1e-4)

        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        maniflow.network.eval()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        loss = maniflow.compute_loss(single_obs, self.pos_batch[:1])
        self.assertTrue(torch.isfinite(loss))
        knots = self.manifold.compute_geodesic_knots(
            self.manifold.sample_base((self.pos_batch[:1, :1] / scale.to(torch.float64)).expand_as(self.pos_batch[:1]).to(torch.float64), scale.to(torch.float64)),
            self.manifold.project((self.pos_batch[:1] / scale).to(torch.float64), scale.to(torch.float64)),
            scale.to(torch.float64),
        )
        h_knots, _ = self.manifold.compute_constraint_and_jacobian(knots * scale.to(torch.float64))
        self.assertLess(float(h_knots.abs().max()), 1e-6)
        actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(actions).all())

    def test_surfacesafeflow_projector_enforces_surface_and_body_safety(self) -> None:
        num_spheres = len(self.simulator.collision_spheres(np.zeros(self.simulator.n))[2])
        safe_surf = PolicyFactory.create(_policy_spec(self.simulator, "surfacesafeflow"), self.simulator, self.config)
        safe_surf.network.eval()
        assert isinstance(safe_surf, SafeFlowMPCPolicy)

        self.assertEqual(safe_surf.projector._graph.num_halfspaces, num_spheres + 3 + self.simulator.surface.num_lateral_constraints)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        actions = safe_surf.select_action(single_obs)
        positions = self.simulator.rollout_positions(state0, actions[0].numpy().astype(float))[1:]
        self.assertFalse(self.simulator.surface_body_penetrates(positions))

    def test_projection_uses_normalized_metric_orthogonal_to_tangent_space(self) -> None:
        q_phys = sample_initial_state(self.simulator, 0)[: self.simulator.n].copy()
        q_t = torch.tensor(q_phys, dtype=torch.float64).unsqueeze(0)
        scale = torch.tensor([2.0, 0.5, 1.5, 0.4, 1.2, 0.7, 1.1], dtype=torch.float64)
        q_tilde = self.manifold.project(q_t / scale, scale)

        _, j_h = self.manifold.compute_constraint_and_jacobian(q_tilde * scale)
        j_tilde = j_h * scale
        dn = torch.einsum("...mn,...m->...n", j_tilde, torch.full((1, 3), 2e-3, dtype=torch.float64))
        q_ret = self.manifold.project(q_tilde + dn, scale)
        tangent_drift = float(torch.linalg.norm(self.manifold.project_tangent(q_tilde, q_ret - q_tilde, scale)))
        self.assertLess(tangent_drift, 1e-4)

    def test_float64_bounds_preserved_without_truncation(self) -> None:
        lo_f64, hi_f64 = self.manifold.bounds_tensors(torch.float64, torch.device("cpu"))
        self.assertEqual(lo_f64.dtype, torch.float64)
        np.testing.assert_allclose(lo_f64.numpy(), self.simulator.state_lower_bounds[: self.simulator.n], atol=1e-15)
        np.testing.assert_allclose(hi_f64.numpy(), self.simulator.state_upper_bounds[: self.simulator.n], atol=1e-15)

    def test_obstaclemaniflow_projects_flow_iterates_onto_manifold(self) -> None:
        obs_mf = PolicyFactory.create(
            _policy_spec(self.simulator, "obstaclemaniflow", num_inference_steps=3),
            self.simulator,
            self.config,
        )
        obs_mf.network.eval()
        assert isinstance(obs_mf, SafeFlowMPCPolicy)

        recorded_refs: list[np.ndarray] = []
        real_project = obs_mf.projector.project

        def recording_project(state: np.ndarray, ref: np.ndarray):
            recorded_refs.append(ref.copy())
            return real_project(state, ref)

        manifold_project_calls = 0
        real_manifold_project = obs_mf.inner_policy.manifold.project_for_step

        def spying_manifold_project(*args, **kwargs):
            nonlocal manifold_project_calls
            manifold_project_calls += 1
            return real_manifold_project(*args, **kwargs)

        manifold_retract_calls = 0
        real_manifold_retract = obs_mf.inner_policy.manifold.retract

        def spying_manifold_retract(*args, **kwargs):
            nonlocal manifold_retract_calls
            manifold_retract_calls += 1
            return real_manifold_retract(*args, **kwargs)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        with (
            mock.patch.object(obs_mf.projector, "project", side_effect=recording_project),
            mock.patch.object(obs_mf.inner_policy.manifold, "project_for_step", side_effect=spying_manifold_project),
            mock.patch.object(obs_mf.inner_policy.manifold, "retract", side_effect=spying_manifold_retract),
        ):
            obs_mf.select_action(single_obs)

        # 3 ODE x_on exact Eq. 27 projects + 3 tangent-step retractions before dynamics projection
        self.assertGreaterEqual(manifold_project_calls, 3)
        self.assertGreaterEqual(manifold_project_calls + manifold_retract_calls, 6)
        for ref in recorded_refs:
            pos_errs, tilt_errs = self.simulator.surface_errors_along(ref)
            self.assertLess(float(pos_errs.max()), 5e-3)
            self.assertLess(float(tilt_errs.max()), 0.05)

    def test_manifold_policies_reject_systems_without_surface(self) -> None:
        no_surface_sim = FrankaSystem({k: v for k, v in self.config.items() if k not in ("surface", "expert")})
        for policy_type in ("maniflow", "surfacesafeflow", "obstaclemaniflow"):
            with self.subTest(policy_type=policy_type), self.assertRaises(ValueError):
                PolicyFactory.create(_policy_spec(no_surface_sim, policy_type), no_surface_sim, self.config)


class SinkManifoldPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _sink_config()
        cls.simulator = FrankaSystem(cls.config)
        assert isinstance(cls.simulator.surface, SinkSurface)
        cls.surface = cls.simulator.surface
        cls.manifold = build_manifold_for_system(cls.simulator)
        assert isinstance(cls.manifold, SurfaceConstraintManifold)
        expert_cfg = ExpertConfig.from_mapping(cls.config)
        cls.planner = PathTrackingPlanner(
            cls.simulator,
            expert_cfg,
            SurfacePathGenerator(cls.simulator),
            SurfaceTrajectoryProjector(cls.simulator, ProjectionConfig.from_mapping(cls.config), horizon=expert_cfg.horizon),
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 3))

    def test_sink_projection_maniflow_and_safemaniflow_actions(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        rng = torch.Generator().manual_seed(5)
        perturbed = self.pos_batch[:1] / scale + 0.05 * torch.randn(1, HORIZON, self.simulator.n, generator=rng)
        projected = self.manifold.project(perturbed, scale)
        h_ret, _ = self.manifold.compute_constraint_and_jacobian(projected * scale)
        self.assertLess(float(h_ret.abs().max()), 1e-4)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        maniflow.network.eval()
        loss = maniflow.compute_loss(single_obs, self.pos_batch[:1])
        self.assertTrue(torch.isfinite(loss))
        knots = self.manifold.compute_geodesic_knots(
            self.manifold.sample_base((self.pos_batch[:1, :1] / scale.to(torch.float64)).expand_as(self.pos_batch[:1]).to(torch.float64), scale.to(torch.float64)),
            self.manifold.project((self.pos_batch[:1] / scale).to(torch.float64), scale.to(torch.float64)),
            scale.to(torch.float64),
        )
        h_knots, _ = self.manifold.compute_constraint_and_jacobian(knots * scale.to(torch.float64))
        self.assertLess(float(h_knots.abs().max()), 1e-6)
        actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(actions).all())

        obstaclemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "obstaclemaniflow"), self.simulator, self.config)
        obstaclemaniflow.network.eval()
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        safe_actions = obstaclemaniflow.select_action(single_obs)
        self.assertEqual(tuple(safe_actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(safe_actions).all())
        positions = self.simulator.rollout_positions(state0, safe_actions[0].numpy().astype(float))[1:]
        self.assertFalse(self.simulator.surface_body_penetrates(positions))
        self.assertTrue(self.simulator.collision.trajectory_is_collision_free(positions))


if __name__ == "__main__":
    unittest.main()
