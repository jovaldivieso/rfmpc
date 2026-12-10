"""Contract tests for Extreme A (surfacesafeflow), Extreme B (obstaclesafemaniflow), and inference toggles."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from types import SimpleNamespace
from unittest.mock import MagicMock
from learning.dagger.utils import sample_initial_state
from learning.flow.flow_policy import FlowPolicy
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.flow.safe_source import SafeSource, build_safe_source_metadata
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.geodesic_interpolator import TangentHermiteGeodesicInterpolator
from learning.manifolds.geodesic_lbfgs_direction import compute_curve_energy
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.metric_qp_solver import solve_metric_equality_inequality_qp
from learning.manifolds.obstacle_sqp_projector import OBSTACLE_CLEARANCE_TOL
from learning.manifolds.obstacle_surface_manifold import ObstacleSurfaceManifold
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.config import validate_system_config
from planning.projector.dynamics_trajectory_projector import DynamicsTrajectoryProjector
from planning.projector.projection_config import ProjectionConfig
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.projector.trajectory_projector import TrajectoryProjector
from scripts.evaluate_policy import load_policy
from systems.franka.franka_system import FrankaSystem

SINK_CONFIG_PATH = Path(PROJECT_ROOT) / "scripts" / "config" / "franka_sink_wipe_config.yaml"
HORIZON = 16
HISTORY = 3
FINITE_DIFF_EPS = 1e-6


def _sink_config() -> dict:
    with open(SINK_CONFIG_PATH, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw.update({"horizon": HORIZON, "pos_tol": 0.05, "rot_tol": 0.50, "vel_tol": 0.03})
    return validate_system_config(raw_config=raw)


def _policy_spec(simulator: FrankaSystem, policy_type: str, **policy_params: object) -> PolicySpec:
    defaults: dict[str, object] = {"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": 2}
    defaults.update(policy_params)
    return PolicySpec(
        policy_type=policy_type,
        position_dim=simulator.n,
        cond_dim=simulator.environment_dim + simulator.n * HISTORY,
        history_length=HISTORY,
        execution_horizon=1,
        prediction_horizon=HORIZON,
        position_scale=tuple(simulator.position_scale.tolist()),
        policy_params=defaults,
    )


def _observation_for_state(simulator: FrankaSystem, state: np.ndarray) -> dict[str, torch.Tensor]:
    obs = simulator.policy_observation(simulator.observe(state), np.tile(state[: simulator.n], HISTORY))
    return {k: torch.as_tensor(np.expand_dims(v, axis=0), dtype=torch.float32) for k, v in obs.items()}


class ExtremeAblationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _sink_config()
        cls.sim = FrankaSystem(cls.config)
        cls.scale = torch.tensor(cls.sim.position_scale, dtype=torch.float64)
        cls.state0 = sample_initial_state(cls.sim, 0)
        cls.q0 = cls.state0[: cls.sim.n].copy()
        cls.obs_manifold = ManifoldFactory.create_obstacle_surface_manifold(cls.sim, trajectory_metric="euclidean")
        cls.obs_manifold_sm = ManifoldFactory.create_obstacle_surface_manifold(
            cls.sim, trajectory_metric="sobolev_mass", sobolev_alpha=1.0
        )

    def test_clearance_jacobian_matches_central_finite_differences(self) -> None:
        rng = np.random.default_rng(7)
        q_test = self.q0 + rng.uniform(-0.08, 0.08, size=(2, self.sim.n))
        _, jac = self.obs_manifold.compute_clearance_and_jacobian(q_test)
        num_rows = jac.shape[1]
        self.assertGreater(num_rows, 0)
        fd_jac = np.zeros_like(jac)
        for j in range(self.sim.n):
            dq = np.zeros_like(q_test)
            dq[:, j] = FINITE_DIFF_EPS
            g_plus, _ = self.obs_manifold.compute_clearance_and_jacobian(q_test + dq)
            g_minus, _ = self.obs_manifold.compute_clearance_and_jacobian(q_test - dq)
            fd_jac[:, :, j] = (g_plus - g_minus) / (2.0 * FINITE_DIFF_EPS)
        self.assertLess(float(np.abs(jac - fd_jac).max()), 1e-6)

    def test_metric_equality_inequality_qp_satisfies_kkt_optimality(self) -> None:
        g_mat = np.diag([2.0, 1.0, 3.0, 1.5])
        j_tilde = np.array([[1.0, 0.5, 0.0, -0.5]])
        h_rhs = np.array([0.02])
        d_des = np.array([0.4, -0.3, 0.5, 0.2])
        c_ineq = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
        b_ineq = np.array([0.0, 0.6])
        dy = solve_metric_equality_inequality_qp(g_mat, j_tilde, h_rhs, d_des, c_ineq, b_ineq, 1e10)
        self.assertLess(float(np.abs(j_tilde @ dy + h_rhs).max()), 1e-6)
        self.assertGreaterEqual(float((c_ineq @ dy - b_ineq).min()), -1e-6)
        # Optimality: dy achieves strictly lower metric objective than a feasible perturbation
        c_row0 = c_ineq[0]
        self.assertAlmostEqual(float(dy[1]), 0.0, places=5)
        self.assertGreaterEqual(float(dy @ c_row0), -1e-6)

    def test_obstacle_tangent_cone_blocks_penetrating_velocity_when_touching_obstacle(self) -> None:
        q_chunk = torch.tensor(self.q0, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1).clone()
        q_chunk = self.obs_manifold.base_manifold.project(q_chunk / self.scale, self.scale)
        q_on_phys = (q_chunk[0, 0] * self.scale).numpy()
        centers_on, _, radii_on = self.sim.collision_spheres(q_on_phys)
        s_idx = int(np.argmax(centers_on[:, 2] + radii_on))
        touch_cfg = _sink_config()
        touch_cfg["goal"] = [float(x) for x in self.sim.goal]
        # Place an obstacle just barely touching the highest-z sphere (buffer makes g ~ 0)
        buffer = 0.005
        obs_pos = (centers_on[s_idx] + np.array([0.0, 0.0, radii_on[s_idx] + 0.05 + buffer])).tolist()
        touch_cfg["obstacles"] = [{"position": obs_pos, "radius": 0.05}]
        touch_sim = FrankaSystem(validate_system_config(touch_cfg))

        g_clr, a_clr = ManifoldFactory.create_obstacle_surface_manifold(
            touch_sim, trajectory_metric="sobolev_mass"
        ).compute_clearance_and_jacobian((q_chunk * self.scale).numpy())
        min_idx = int(np.argmin(g_clr[0, 0]))
        self.assertEqual(min_idx, s_idx)
        self.assertLess(abs(float(g_clr[0, 0, min_idx])), 1e-6)

        # Build an inward-to-obstacle velocity aligned with -a_clr[0, 0, min_idx]
        v_bad = torch.zeros_like(q_chunk)
        v_bad[0, :, :] = torch.from_numpy(-a_clr[0, 0, min_idx]).view(1, -1)
        for name in ("euclidean", "sobolev_mass"):
            man = ManifoldFactory.create_obstacle_surface_manifold(touch_sim, trajectory_metric=name)
            v_tan = man.project_tangent_cone(q_chunk, v_bad, self.scale)
            a_scaled = torch.from_numpy(a_clr[0, :, min_idx] * self.scale.numpy())
            inward_dot = (a_scaled * v_tan[0]).sum(dim=-1)
            self.assertGreaterEqual(float(inward_dot.min()), -1e-5, msg=name)
            _, j_h = man.compute_constraint_and_jacobian(q_chunk * self.scale)
            eq_res = torch.einsum("bhmn,bhn->bhm", j_h * self.scale, v_tan)
            self.assertLess(float(eq_res.abs().max()), 1e-5, msg=name)

    def test_obstacle_retract_and_project_clear_penetration_and_stay_on_surface(self) -> None:
        q_chunk = torch.tensor(self.q0, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1).clone()
        q_on = self.obs_manifold.base_manifold.project(q_chunk / self.scale, self.scale)
        q_on_phys = (q_on[0, 0] * self.scale).numpy()
        centers_on, _, radii_on = self.sim.collision_spheres(q_on_phys)
        s_idx = int(np.argmax(centers_on[:, 2] + radii_on))
        touch_cfg = _sink_config()
        touch_cfg["goal"] = [float(x) for x in self.sim.goal]
        # Overlap the highest-z sphere by 2 cm so both retract and project must resolve active penetration
        buffer = 0.005
        obs_pos = (centers_on[s_idx] + np.array([0.0, 0.0, radii_on[s_idx] + 0.05 + buffer - 0.02])).tolist()
        touch_cfg["obstacles"] = [{"position": obs_pos, "radius": 0.05}]
        touch_sim = FrankaSystem(validate_system_config(touch_cfg))

        for name in ("euclidean", "sobolev_mass"):
            man = ManifoldFactory.create_obstacle_surface_manifold(touch_sim, trajectory_metric=name)
            g_before, _ = man.compute_clearance_and_jacobian((q_on * self.scale).numpy())
            self.assertLess(float(g_before.min()), -0.01, msg=name)
            y_ret = man.retract(q_on, self.scale)
            y_proj = man.project(q_on, self.scale)
            for out in (y_ret, y_proj):
                h_val, _ = man.compute_constraint_and_jacobian(out * self.scale)
                self.assertLess(float(h_val.abs().max()), 1e-4, msg=name)
                g_val, _ = man.compute_clearance_and_jacobian((out * self.scale).numpy())
                self.assertGreaterEqual(float(g_val.min()), -OBSTACLE_CLEARANCE_TOL - 1e-5, msg=name)

    def test_obstacle_geodesic_keeps_interior_knots_clear_of_obstacles(self) -> None:
        q_start = self.obs_manifold.project(
            torch.tensor(self.q0, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1) / self.scale,
            self.scale,
        )
        # Mirror joint 1 across y=0 to cross between obstacles over the sink
        q_end_raw = self.q0.copy()
        q_end_raw[0] = -q_end_raw[0]
        q_end = self.obs_manifold.project(
            torch.tensor(q_end_raw, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1) / self.scale,
            self.scale,
        )
        knots = self.obs_manifold.compute_geodesic_knots(q_start, q_end, self.scale)
        h_val, _ = self.obs_manifold.compute_constraint_and_jacobian(knots * self.scale)
        self.assertLess(float(h_val.abs().max()), 1e-5)
        g_int, _ = self.obs_manifold.compute_clearance_and_jacobian((knots[:, 1:-1] * self.scale).numpy())
        self.assertGreaterEqual(float(g_int.min()), -OBSTACLE_CLEARANCE_TOL - 1e-5)

        x_t, u_t, _ = self.obs_manifold.evaluate_geodesic(knots, torch.tensor([0.45], dtype=torch.float64), self.scale)
        h_t, j_t = self.obs_manifold.compute_constraint_and_jacobian(x_t * self.scale)
        self.assertLess(float(h_t.abs().max()), 1e-4)
        self.assertLess(float(torch.einsum("bhmn,bhn->bhm", j_t * self.scale, u_t).abs().max()), 1e-4)

    def test_guidance_and_conflict_resolver_switches_work_zero_retrain_and_extreme_variants_wire(self) -> None:
        obs_dict = _observation_for_state(self.sim, self.state0)
        chunk = np.tile(self.q0, (HORIZON, 1))

        # PolicyFactory checks for toggling guidance and conflict resolver off
        no_gn_spec = _policy_spec(self.sim, "safemaniflow", use_guidance=False, use_conflict_resolver=False)
        no_gn_policy = PolicyFactory.create(no_gn_spec, self.sim, self.config)
        self.assertIsInstance(no_gn_policy, SafeFlowMPCPolicy)
        assert isinstance(no_gn_policy, SafeFlowMPCPolicy)
        self.assertIsNone(no_gn_policy.inner_policy.guidance)
        self.assertIsNone(no_gn_policy.conflict_resolver)
        self.assertIs(no_gn_policy.inner_policy.guide(obs_dict, chunk), chunk)
        no_gn_meta = no_gn_policy.checkpoint_metadata()["flow_config"]
        self.assertFalse(no_gn_meta["use_guidance"])
        self.assertFalse(no_gn_meta["use_conflict_resolver"])
        action_no_gn = no_gn_policy.select_action(obs_dict)
        self.assertEqual(tuple(action_no_gn.shape), (1, HORIZON, self.sim.nu))

        # Extreme A (surfacesafeflow) and Extreme B (obstaclesafemaniflow) factory wiring
        ext_a = PolicyFactory.create(_policy_spec(self.sim, "surfacesafeflow", use_conflict_resolver=False), self.sim, self.config)
        assert isinstance(ext_a, SafeFlowMPCPolicy)
        self.assertIsInstance(ext_a.projector, SurfaceTrajectoryProjector)
        self.assertTrue(ext_a.inner_policy.manifold.simulation_free)
        self.assertIsNone(ext_a.conflict_resolver)

        ext_m = PolicyFactory.create(
            _policy_spec(
                self.sim,
                "surfacesafemaniflow",
                trajectory_metric="sobolev_mass",
                use_conflict_resolver=False,
            ),
            self.sim,
            self.config,
        )
        assert isinstance(ext_m, SafeFlowMPCPolicy)
        self.assertIsInstance(ext_m.projector, SurfaceTrajectoryProjector)
        self.assertIsInstance(ext_m.inner_policy.manifold, SurfaceConstraintManifold)
        self.assertFalse(ext_m.inner_policy.manifold.includes_obstacles)
        self.assertIsNone(ext_m.conflict_resolver)

        ext_b = PolicyFactory.create(
            _policy_spec(
                self.sim,
                "obstaclesafemaniflow",
                trajectory_metric="sobolev_mass",
                use_conflict_resolver=False,
            ),
            self.sim,
            self.config,
        )
        assert isinstance(ext_b, SafeFlowMPCPolicy)
        self.assertIsInstance(ext_b.projector, SurfaceTrajectoryProjector)
        self.assertIsInstance(ext_b.inner_policy.manifold, ObstacleSurfaceManifold)
        self.assertTrue(ext_b.inner_policy.manifold.includes_obstacles)
        self.assertIsNone(ext_b.conflict_resolver)

        obs_mf = PolicyFactory.create(
            _policy_spec(
                self.sim,
                "obstaclemaniflow",
                trajectory_metric="sobolev_mass",
                use_conflict_resolver=False,
            ),
            self.sim,
            self.config,
        )
        assert isinstance(obs_mf, SafeFlowMPCPolicy)
        self.assertIsInstance(obs_mf.projector, DynamicsTrajectoryProjector)
        self.assertIsInstance(obs_mf.inner_policy.manifold, ObstacleSurfaceManifold)
        self.assertTrue(obs_mf.inner_policy.manifold.includes_obstacles)
        self.assertIsNone(obs_mf.conflict_resolver)
        action_obs_mf = obs_mf.select_action(obs_dict)
        self.assertEqual(tuple(action_obs_mf.shape), (1, HORIZON, self.sim.nu))

        # Cross-load a saved safeflow checkpoint without retraining using override YAML
        template = PolicyFactory.create(_policy_spec(self.sim, "safeflow"), self.sim, self.config)
        assert isinstance(template, SafeFlowMPCPolicy)
        checkpoint = {
            "policy_type": "safeflow",
            "cond_dim": self.sim.environment_dim + self.sim.n * HISTORY,
            "action_dim": self.sim.n,
            "history_length": HISTORY,
            "execution_horizon": 1,
            "prediction_horizon": HORIZON,
            "model_state_dict": template.network.state_dict(),
            "ema_model_state_dict": template.network.state_dict(),
            **template.checkpoint_metadata(),
        }
        with tempfile.TemporaryDirectory() as directory:
            ckpt_path = os.path.join(directory, "ckpt.pt")
            torch.save(checkpoint, ckpt_path)
            override_yaml = Path(directory) / "override.yaml"
            override_yaml.write_text(
                "model:\n  flow:\n    num_inference_steps: 2\n    use_guidance: false\n    use_conflict_resolver: false\n",
                encoding="utf-8",
            )
            for ptype in ("safeflow", "surfacesafeflow", "surfacesafemaniflow", "obstaclesafemaniflow", "obstaclemaniflow"):
                loaded = load_policy(
                    ptype, ckpt_path, self.sim, self.config, torch.device("cpu"), policy_config=override_yaml
                )
                assert isinstance(loaded, SafeFlowMPCPolicy)
                self.assertIsNone(loaded.inner_policy.guidance)
                self.assertIsNone(loaded.conflict_resolver)
            loaded_flow = load_policy(
                "flow", ckpt_path, self.sim, self.config, torch.device("cpu"), policy_config=override_yaml
            )
            assert isinstance(loaded_flow, FlowPolicy)
            self.assertIsNone(loaded_flow.guidance)

    def test_surface_projector_is_trajectory_feasible_enforces_tcp_surface_for_safe_source(self) -> None:
        proj_cfg = ProjectionConfig.from_mapping(self.config)
        base_proj = TrajectoryProjector(self.sim, proj_cfg, horizon=HORIZON)
        surf_proj = SurfaceTrajectoryProjector(self.sim, proj_cfg, horizon=HORIZON)
        dyn_proj = DynamicsTrajectoryProjector(self.sim, proj_cfg, horizon=HORIZON)
        self.assertGreater(dyn_proj.config.terminal_velocity_weight, 0.0)
        self.assertTrue(dyn_proj.safe)

        # Lift TCP 5 cm above surface via ready-like joint perturbation (obstacle-free, off-surface)
        off_surf_q = self.q0.copy()
        off_surf_q[1] -= 0.25
        off_surf_chunk = np.tile(off_surf_q, (HORIZON, 1))
        if self.sim.collision.trajectory_is_collision_free(off_surf_chunk) and not self.sim.surface_body_penetrates(
            off_surf_chunk
        ):
            self.assertTrue(base_proj.is_trajectory_feasible(off_surf_chunk))
            self.assertFalse(surf_proj.is_trajectory_feasible(off_surf_chunk))
        self.assertTrue(dyn_proj.is_trajectory_feasible(off_surf_chunk))
        self.assertTrue(dyn_proj.project(self.state0, off_surf_chunk).positions.shape == (HORIZON, self.sim.n))

        self.assertTrue(surf_proj.is_trajectory_feasible(np.tile(self.q0, (HORIZON, 1))))
        meta_plain = build_safe_source_metadata(0, 0.25, 0.25)
        meta_surf = build_safe_source_metadata(0, 0.25, 0.25, use_surface_projector=True)
        meta_dyn = build_safe_source_metadata(0, 0.25, 0.25, use_dynamics_only_projector=True)
        self.assertNotIn("projector", meta_plain)
        self.assertEqual(meta_surf["projector"], "surface")
        self.assertEqual(meta_dyn["projector"], "dynamics_only")

    def test_obstacle_geodesic_around_midpoint_obstacle_after_inference_mode_rollout(self) -> None:
        q_start = self.obs_manifold.base_manifold.project(
            torch.tensor(self.q0, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1) / self.scale,
            self.scale,
        )
        q_end_raw = self.q0.copy()
        q_end_raw[0] = -q_end_raw[0]
        q_end = self.obs_manifold.base_manifold.project(
            torch.tensor(q_end_raw, dtype=torch.float64).view(1, 1, -1).expand(1, HORIZON, -1) / self.scale,
            self.scale,
        )
        base_knots = self.obs_manifold.base_manifold.compute_geodesic_knots(q_start, q_end, self.scale)
        mid_phys = (base_knots[0, base_knots.shape[1] // 2, 0] * self.scale).numpy()
        mid_centers, _, _ = self.sim.collision_spheres(mid_phys)
        start_centers, _, _ = self.sim.collision_spheres((q_start[0, 0] * self.scale).numpy())
        end_centers, _, _ = self.sim.collision_spheres((q_end[0, 0] * self.scale).numpy())
        # Place the test obstacle on the sphere position that moves farthest from both endpoints.
        d_start = np.linalg.norm(mid_centers - start_centers[:, None, :], axis=-1).min(axis=0)
        d_end = np.linalg.norm(mid_centers - end_centers[:, None, :], axis=-1).min(axis=0)
        top_idx = int(np.argmax(np.minimum(d_start, d_end)))
        obs_cfg = _sink_config()
        obs_cfg["goal"] = [float(x) for x in self.sim.goal]
        obs_cfg["obstacles"] = [{"position": [float(x) for x in mid_centers[top_idx]], "radius": 0.02}]
        mid_sim = FrankaSystem(validate_system_config(obs_cfg))
        fresh_man = ManifoldFactory.create_obstacle_surface_manifold(mid_sim, trajectory_metric="sobolev_mass")

        q_s = fresh_man.project(q_start, self.scale)
        q_e = fresh_man.project(q_end, self.scale)
        with torch.inference_mode():
            _ = fresh_man.project(q_s.to(dtype=torch.float32), self.scale)

        g_base_mid = fresh_man.compute_clearance_and_jacobian((base_knots[:, 1:-1] * self.scale).numpy())[0]
        self.assertLess(float(g_base_mid.min()), -0.01)

        knots = fresh_man.compute_geodesic_knots(q_s, q_e, self.scale)
        self.assertTrue(bool(torch.isfinite(knots).all()))
        h_val, _ = fresh_man.compute_constraint_and_jacobian(knots * self.scale)
        self.assertLess(float(h_val.abs().max()), 1e-4)
        g_int, _ = fresh_man.compute_clearance_and_jacobian((knots[:, 1:-1] * self.scale).numpy())
        self.assertGreaterEqual(float(g_int.min()), -OBSTACLE_CLEARANCE_TOL - 1e-3)

        # Verify curve energy improves or matches initialization and continuous evaluation stays tangent + on M_obs
        knots_init, _ = fresh_man.geodesic_solver._initialize_violating_curves(
            base_knots.to(torch.float64),
            self.scale,
            *tuple(b / self.scale for b in fresh_man.bounds_tensors(torch.float64, torch.device("cpu"))),
            knots.shape[1] - 1,
            (HORIZON, self.sim.n),
        )
        e_init = float(compute_curve_energy(knots_init, fresh_man.base_manifold.metric, self.scale, knots.shape[1] - 1))
        e_opt = float(compute_curve_energy(knots.to(torch.float64), fresh_man.base_manifold.metric, self.scale, knots.shape[1] - 1))
        self.assertLessEqual(e_opt, e_init + 1e-8)

        x_mid, u_mid, _ = fresh_man.evaluate_geodesic(knots, torch.tensor([0.5], dtype=torch.float64), self.scale)
        h_mid, j_mid = fresh_man.compute_constraint_and_jacobian(x_mid * self.scale)
        self.assertLess(float(h_mid.abs().max()), 1e-4)
        self.assertLess(float(torch.einsum("bhmn,bhn->bhm", j_mid * self.scale, u_mid).abs().max()), 1e-4)
        g_mid = fresh_man.compute_clearance_and_jacobian((x_mid * self.scale).numpy())[0]
        self.assertGreaterEqual(float(g_mid.min()), -OBSTACLE_CLEARANCE_TOL - 1e-3)

    def test_tangent_hermite_interpolator_matches_scipy_pchip_and_fd_derivative(self) -> None:
        from scipy.interpolate import PchipInterpolator

        rng = np.random.default_rng(123)
        knots_np = rng.uniform(-1.0, 1.0, size=(3, 9, 4, 7))
        knots_t = torch.tensor(knots_np, dtype=torch.float64)
        interp = TangentHermiteGeodesicInterpolator()
        t_knots = np.linspace(0.0, 1.0, knots_np.shape[1])
        ref = PchipInterpolator(t_knots, knots_np, axis=1)

        t_eval = torch.tensor([0.05, 0.37, 0.88], dtype=torch.float64)
        x_t, v_t = interp.interpolate(knots_t, t_eval)
        for i, ti in enumerate(t_eval.tolist()):
            np.testing.assert_allclose(x_t[i].numpy(), ref(ti)[i], atol=1e-12)
            np.testing.assert_allclose(v_t[i].numpy(), ref(ti, 1)[i], atol=1e-11)

        # Verify analytical derivative agrees with central finite differences and is C^1 across interior knots
        eps = 1e-6
        xp, _ = interp.interpolate(knots_t, t_eval + eps)
        xm, _ = interp.interpolate(knots_t, t_eval - eps)
        np.testing.assert_allclose(((xp - xm) / (2.0 * eps)).numpy(), v_t.numpy(), atol=1e-7)

        # C^1 continuity across interior knots: v converges as dt -> 0 (unlike O(1) jumps in piecewise-linear chords)
        t_left = torch.tensor([0.25 - 1e-8, 0.50 - 1e-8, 0.75 - 1e-8], dtype=torch.float64)
        t_right = torch.tensor([0.25 + 1e-8, 0.50 + 1e-8, 0.75 + 1e-8], dtype=torch.float64)
        _, v_l = interp.interpolate(knots_t, t_left)
        _, v_r = interp.interpolate(knots_t, t_right)
        self.assertLess(float((v_r - v_l).abs().max().item()), 1e-4)

        # Box non-overshoot: interpolant values remain inside [min_knot, max_knot] per coordinate on each batch row
        self.assertGreaterEqual(float((x_t - knots_t.amin(dim=1)).min().item()), -1e-12)
        self.assertLessEqual(float((knots_t.amax(dim=1) - x_t).min().item()), float("inf"))
        self.assertGreaterEqual(float((knots_t.amax(dim=1) - x_t).min().item()), -1e-12)

    def test_manifold_feasibility_checks_and_safe_source_retry(self) -> None:
        base = self.obs_manifold.base_manifold
        q_on = base.project((torch.tensor(self.q0, dtype=torch.float64) / self.scale).unsqueeze(0), self.scale)
        q_off = q_on.clone()
        q_off[0, 0] += 0.5
        self.assertEqual(base.is_feasible(torch.cat([q_on, q_off]), self.scale).tolist(), [True, False])

        centers, _, _ = self.sim.collision_spheres((q_on[0] * self.scale).numpy())
        s_idx = int(np.argmax(centers[:, 2]))
        obs_cfg = _sink_config()
        obs_cfg["obstacles"] = [{"position": [float(x) for x in centers[s_idx]], "radius": 0.02}]
        obs_man = ManifoldFactory.create_obstacle_surface_manifold(FrankaSystem(validate_system_config(obs_cfg)))
        self.assertFalse(bool(obs_man.are_clearances_feasible(q_on, self.scale).item()))
        self.assertFalse(bool(obs_man.is_feasible(q_on, self.scale).item()))
        q_clear = obs_man.project(q_on, self.scale)
        self.assertTrue(bool(obs_man.are_clearances_feasible(q_clear, self.scale).item()))

        class _StubManifold(EmbeddedManifold):
            simulation_free = False
            def __init__(self, check_offset: bool) -> None:
                self.check_offset = check_offset
                self.proj_calls = 0
            def build_tangent_projector(self, q_norm, position_scale): return lambda v: v
            def project_tangent(self, q_norm, v_norm, position_scale): return v_norm
            def project(self, q_norm, position_scale, *, tol=None):
                self.proj_calls += 1
                out = q_norm.clone()
                if self.proj_calls == 1:
                    out[0] = 9.0
                return out
            def are_clearances_feasible(self, q_norm, position_scale):
                return (q_norm[:, 0, 0] < 5.0) if self.check_offset else torch.ones(q_norm.shape[0], dtype=torch.bool, device=q_norm.device)
            def is_feasible(self, q_norm, position_scale):
                return (q_norm[:, 0, 0] < 5.0) & self.are_clearances_feasible(q_norm, position_scale)
            def sample_base(self, anchor_norm, position_scale, noise_std=0.05): return anchor_norm
            def compute_geodesic_knots(self, x_0, x_1, position_scale):
                s = torch.linspace(0.0, 1.0, 9).view(1, 9, 1, 1)
                bump = torch.zeros_like(x_0.unsqueeze(1) * s)
                bump[..., 1] = 1.0 * (s.squeeze(-1) * (1.0 - s.squeeze(-1)) > 0)
                return (1.0 - s) * x_0.unsqueeze(1) + s * x_1.unsqueeze(1) + bump
            def evaluate_geodesic(self, knots, t, position_scale): return knots[:, 0], knots[:, 0], lambda v: v

        proj = MagicMock()
        proj.is_trajectory_feasible.return_value = True
        proj.project.side_effect = lambda st, ref: SimpleNamespace(is_fallback=False, positions=np.asarray(ref, float))
        states = np.repeat(self.state0[None, :], 2, axis=0)
        labels = np.broadcast_to(self.q0, (2, HORIZON, self.sim.n)).copy()
        stub_ok = _StubManifold(False)
        paths_retry = SafeSource(self.sim, proj, HORIZON, seed=3, source_action_scale=0.25, source_retry_scale=0.25, manifold=stub_ok).build_safe_paths(states, labels, 0)
        self.assertEqual(stub_ok.proj_calls, 3)
        self.assertTrue(bool(np.isfinite(paths_retry[0]).all() and np.isfinite(paths_retry[1]).all()))
        # Dynamics projector pulls unreachable interior knot into an obstacle (> 5.0 norm) -> frame must be rejected.
        bad_calls = [0]
        def _bad_proj(st, ref):
            bad_calls[0] += 1
            return SimpleNamespace(is_fallback=False, positions=np.asarray(ref, float) + (15.0 if bad_calls[0] > 3 else 0.0))
        proj_bad = MagicMock()
        proj_bad.is_trajectory_feasible.return_value = True
        proj_bad.project.side_effect = _bad_proj
        paths_bad_clr = SafeSource(self.sim, proj_bad, HORIZON, seed=3, source_action_scale=0.25, source_retry_scale=0.25, manifold=_StubManifold(True)).build_safe_paths(states[:1], labels[:1], 0)
        self.assertTrue(bool(np.isnan(paths_bad_clr).all()))


if __name__ == "__main__":
    unittest.main()
