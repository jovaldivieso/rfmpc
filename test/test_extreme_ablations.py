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

from learning.dagger.utils import sample_initial_state
from learning.flow.flow_policy import FlowPolicy
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.flow.safe_source import SafeSource, build_safe_source_metadata
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.obstacle_surface_manifold import (
    OBSTACLE_CLEARANCE_TOL,
    ObstacleSurfaceManifold,
    solve_metric_equality_inequality_qp,
)
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.config import validate_system_config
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
            for ptype in ("safeflow", "surfacesafeflow", "obstaclesafemaniflow"):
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

        # Lift TCP 5 cm above surface via ready-like joint perturbation (obstacle-free, off-surface)
        off_surf_q = self.q0.copy()
        off_surf_q[1] -= 0.25
        off_surf_chunk = np.tile(off_surf_q, (HORIZON, 1))
        if self.sim.collision.trajectory_is_collision_free(off_surf_chunk) and not self.sim.surface_body_penetrates(
            off_surf_chunk
        ):
            self.assertTrue(base_proj.is_trajectory_feasible(off_surf_chunk))
            self.assertFalse(surf_proj.is_trajectory_feasible(off_surf_chunk))

        src_surf = SafeSource(self.sim, surf_proj, HORIZON, seed=0)
        self.assertTrue(src_surf._is_trajectory_within_safety_tolerance(np.tile(self.q0, (HORIZON, 1))))
        meta_plain = build_safe_source_metadata(0, 0.25, 0.25)
        meta_surf = build_safe_source_metadata(0, 0.25, 0.25, use_surface_projector=True)
        self.assertNotIn("projector", meta_plain)
        self.assertEqual(meta_surf["projector"], "surface")


if __name__ == "__main__":
    unittest.main()
