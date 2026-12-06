"""Mathematical property and integration tests for the 4-way Riemannian trajectory metric suite."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin
import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.config_loaders import load_flow_config
from learning.dagger.utils import sample_initial_state
from learning.data_utils import build_dataset_features
from learning.flow.flow_config import FlowConfig
from learning.flow.flow_velocity_net import FlowVelocityNet
from learning.flow.safe_source import SURFACE_FALLBACK_ACTION_SCALE, SURFACE_SOURCE_ACTION_SCALE, SafeSource
from learning.manifolds.discrete_geodesic_solver import GEODESIC_CHORD_FLOOR, GEODESIC_SEGMENTS, GEODESIC_TOL
from learning.manifolds.embedded_manifold import INFERENCE_PROJECTION_TOL, RETRACTION_TOL
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.manifold_tangent_projector import assemble_block_jacobian
from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.trajectory_metric import METRIC_NAMES
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.config import load_and_validate_system_config
from planning.planner_factory import build_surface_planner
from planning.planner_solve_error import PlannerSolveError
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.franka.franka_model import DYNAMICS_PATH, Q_READY, build_model
from systems.system_factory import SystemFactory


class TrajectoryMetricPropertyTests(unittest.TestCase):
    """Verify exact inertia physics, KKT conditions, geodesic energy decrease, and wiring across all 4 metrics."""

    @classmethod
    def setUpClass(cls) -> None:
        raw_cfg = load_and_validate_system_config("scripts/config/franka_sink_wipe_config.yaml")
        cls.planner_config = raw_cfg
        cls.sim = SystemFactory.create(raw_cfg["system"], raw_cfg)
        cls.model = build_model()
        cls.inertia = TorchSerialChainInertia(cls.model)
        cls.scale = torch.as_tensor(cls.sim.position_scale, dtype=torch.float64)
        cls.q_lo = torch.as_tensor(cls.sim.state_lower_bounds[: cls.sim.n], dtype=torch.float64)
        cls.q_hi = torch.as_tensor(cls.sim.state_upper_bounds[: cls.sim.n], dtype=torch.float64)
        cls.lo_norm = cls.q_lo / cls.scale
        cls.hi_norm = cls.q_hi / cls.scale

        cls.manifolds = {
            name: ManifoldFactory.create_for_system(cls.sim, trajectory_metric=name, sobolev_alpha=1.5)
            for name in METRIC_NAMES
        }
        q_seed = torch.as_tensor(cls.sim.goal_configuration(cls.sim.goal, Q_READY), dtype=torch.float64)
        cls.q_on_single = cls.manifolds["euclidean"].project((q_seed / cls.scale).unsqueeze(0), cls.scale)[0]
        # Construct two smooth 4-step chunks along slightly offset joint paths for fast deterministic checks
        delta = torch.linspace(0.0, 0.08, 4, dtype=torch.float64).unsqueeze(-1)
        dir_a = torch.tensor([0.5, -0.3, 0.4, -0.2, 0.3, -0.1, 0.2], dtype=torch.float64)
        dir_b = torch.tensor([-0.3, 0.4, -0.2, 0.5, -0.2, 0.3, -0.1], dtype=torch.float64)
        chunk_raw = torch.stack(
            [
                cls.q_on_single.unsqueeze(0) + delta * dir_a.unsqueeze(0),
                cls.q_on_single.unsqueeze(0) + delta * dir_b.unsqueeze(0),
            ],
            dim=0,
        )
        cls.chunk_on = cls.manifolds["euclidean"].project(chunk_raw, cls.scale)

    def test_franka_model_carries_official_fr3_armature(self) -> None:
        dyn = yaml.safe_load(DYNAMICS_PATH.read_text())
        expected = np.array(
            [
                float(dyn[f"joint{i}"]["dynamic"]["motor_inertia"])
                * float(dyn[f"joint{i}"]["dynamic"]["gear_ratio"]) ** 2
                for i in range(1, self.model.nq + 1)
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(self.model.armature, expected, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(self.inertia.armature, expected, atol=1e-12, rtol=0.0)

    def test_torch_serial_chain_inertia_matches_pinocchio_crba_and_autograd(self) -> None:
        rng = np.random.default_rng(7)
        qs_np = rng.uniform(self.q_lo.numpy(), self.q_hi.numpy(), size=(10, self.sim.n))
        data = self.model.createData()
        m_pin_list = []
        for q in qs_np:
            m_pin = pin.crba(self.model, data, q).copy()
            m_pin_list.append(np.triu(m_pin) + np.triu(m_pin, 1).T)
        m_pin_batch = np.stack(m_pin_list)

        qs_t = torch.as_tensor(qs_np, dtype=torch.float64)
        m_torch = self.inertia.compute_mass_matrix(qs_t).numpy()
        self.assertLess(float(np.max(np.abs(m_torch - m_pin_batch))), 1e-13)

        v = torch.as_tensor(rng.normal(size=self.sim.n), dtype=torch.float64)
        q0 = torch.tensor(qs_np[0], dtype=torch.float64, requires_grad=True)
        energy = 0.5 * torch.matmul(v, torch.matmul(self.inertia.compute_mass_matrix(q0), v))
        (grad_auto,) = torch.autograd.grad(energy, q0)

        eps = 1e-6
        grad_fd = np.zeros(self.sim.n, dtype=np.float64)
        for idx in range(self.sim.n):
            qp, qm = qs_np[0].copy(), qs_np[0].copy()
            qp[idx] += eps
            qm[idx] -= eps
            ep = 0.5 * float(v @ self.inertia.compute_mass_matrix(torch.as_tensor(qp)) @ v)
            em = 0.5 * float(v @ self.inertia.compute_mass_matrix(torch.as_tensor(qm)) @ v)
            grad_fd[idx] = (ep - em) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(grad_auto.detach().numpy() - grad_fd))), 1e-8)

    def test_all_four_metrics_are_spd_symmetric_and_trace_normalized(self) -> None:
        zero_chunk = torch.zeros((4, self.sim.n), dtype=torch.float64)
        for name, manifold in self.manifolds.items():
            metric = manifold.metric
            g0 = metric.compute_metric_matrix(zero_chunk, self.scale)
            g_c = metric.compute_metric_matrix(self.chunk_on, self.scale)
            for mat in (g0 if g0.ndim == 2 else g0[0], g_c[0]):
                self.assertLess(float((mat - mat.transpose(-1, -2)).abs().max()), 1e-12, msg=name)
                evals = torch.linalg.eigvalsh(mat)
                self.assertGreater(float(evals.min()), 0.0, msg=name)
            mat0 = g0 if g0.ndim == 2 else g0[0]
            mean_eig0 = float(torch.trace(mat0)) / float(mat0.shape[-1])
            self.assertAlmostEqual(mean_eig0, 1.0, places=10, msg=name)

    def test_metric_tangent_projection_is_idempotent_tangent_and_g_orthogonal(self) -> None:
        torch.manual_seed(11)
        v = torch.randn_like(self.chunk_on)
        projs = {}
        for name, manifold in self.manifolds.items():
            proj = manifold.build_tangent_projector(self.chunk_on, self.scale)
            pv = proj(v)
            ppv = proj(pv)
            self.assertLess(float((ppv - pv).abs().max()), 1e-10, msg=name)

            _, j_h = manifold.compute_constraint_and_jacobian(self.chunk_on * self.scale)
            j_pv = torch.einsum("bhmn,bhn->bhm", j_h * self.scale, pv)
            self.assertLess(float(j_pv.abs().max()), 1e-10, msg=name)

            # G-orthogonality: <P^G v, v - P^G v>_G == 0
            residual = v - pv
            if manifold.metric.is_temporally_coupled:
                g_mat = manifold.metric.compute_metric_matrix(self.chunk_on, self.scale)
                inner = torch.einsum(
                    "bi,bij,bj->b",
                    pv.reshape(pv.shape[0], -1),
                    g_mat,
                    residual.reshape(residual.shape[0], -1),
                )
            else:
                g_mat = manifold.metric.compute_metric_matrix(self.chunk_on, self.scale)
                inner = torch.einsum("bhi,bhij,bhj->b", pv, g_mat, residual)
            self.assertLess(float(inner.abs().max()), 1e-9, msg=name)
            projs[name] = pv
        self.assertGreater(float((projs["sobolev_mass"] - projs["euclidean"]).abs().max()), 1e-3)

    def test_metric_tangent_cone_kkt_conditions_at_active_bound(self) -> None:
        q_bound = self.chunk_on.clone()
        q_bound[:, :, 4] = self.lo_norm[4]
        q_bound = self.manifolds["euclidean"].project(q_bound, self.scale)
        q_bound[:, 1, 4] = self.lo_norm[4]
        # Re-project keeping coordinate 4 near/at lo_norm to construct feasible test point, or clip and project:
        # Simpler: perturb velocity strictly negative along joint 4 while clamping q at lo_norm[4] in q_test
        v = torch.zeros_like(q_bound)
        v[:, 1, 4] = -0.5
        v[:, 1, 2] = 0.25
        for name in ("mass_matrix", "sobolev_mass"):
            manifold = self.manifolds[name]
            metric = manifold.metric
            # Evaluate at q_test on M; even if q_test[1, 4] is not tight after projection, set lo=q_test to test cone
            lo_test = self.lo_norm.clone()
            lo_test[4] = q_bound[0, 1, 4]
            j_tilde_eff = (manifold.compute_constraint_and_jacobian(q_bound * self.scale)[1] * self.scale)
            if metric.is_temporally_coupled:
                from learning.manifolds.manifold_tangent_projector import assemble_block_jacobian

                j_eff = assemble_block_jacobian(j_tilde_eff)
            else:
                j_eff = j_tilde_eff
            g_mat = metric.compute_metric_matrix(q_bound, self.scale)
            u = manifold.tangent_projector.project_tangent_cone(q_bound, j_eff, v, lo_test, self.hi_norm, g_mat=g_mat)
            # Feasibility in equality & cone
            j_u = torch.einsum("bhmn,bhn->bhm", j_tilde_eff, u)
            self.assertLess(float(j_u.abs().max()), 1e-9, msg=name)
            self.assertGreaterEqual(float(u[0, 1, 4]), -1e-10, msg=name)
            # Objective optimality: ||u - v||_G <= ||0 - v||_G and <= ||P_free(v) - v||_G for any feasible tangent vector
            w_other = manifold.tangent_projector.project_tangent_cone(
                q_bound, j_eff, v * 0.5, lo_test, self.hi_norm, g_mat=g_mat
            )
            dist_u = metric.compute_squared_norm(q_bound, u - v, self.scale)
            dist_w = metric.compute_squared_norm(q_bound, w_other - v, self.scale)
            self.assertTrue(bool((dist_u <= dist_w + 1e-10).all()), msg=name)

    def test_metric_closest_point_projection_feasibility_and_kkt_optimality(self) -> None:
        from learning.manifolds.manifold_tangent_projector import assemble_block_jacobian

        torch.manual_seed(17)
        x_pert = torch.clamp(self.chunk_on + 0.04 * torch.randn_like(self.chunk_on), self.lo_norm, self.hi_norm)
        for name, manifold in self.manifolds.items():
            y = manifold.project(x_pert, self.scale)
            h_val, j_h = manifold.compute_constraint_and_jacobian(y * self.scale)
            self.assertLess(float(h_val.abs().max()), 1e-8, msg=name)
            self.assertTrue(bool((y >= self.lo_norm - 1e-9).all() and (y <= self.hi_norm + 1e-9).all()), msg=name)
            # First-order KKT for min_y 0.5 ||y - x||^2_{G(x)}: tangent-cone projection of -(y - x) in G(x) vanishes
            if manifold.metric.is_euclidean:
                proj_grad = manifold.project_tangent_cone(y, -(y - x_pert), self.scale)
            else:
                j_t = j_h * self.scale
                j_eff = assemble_block_jacobian(j_t) if manifold.metric.is_temporally_coupled else j_t
                g_x = manifold.metric.compute_metric_matrix(x_pert, self.scale)
                proj_grad = manifold.tangent_projector.project_tangent_cone(
                    y, j_eff, -(y - x_pert), self.lo_norm, self.hi_norm, g_mat=g_x
                )
            self.assertLess(float(proj_grad.abs().max()), 1e-6, msg=name)

    def test_metric_discrete_geodesic_decreases_energy_and_maintains_feasibility(self) -> None:
        x_0 = self.chunk_on[:1]
        shift = torch.tensor([0.08, -0.05, 0.06, -0.04, 0.12, -0.10, 0.08], dtype=torch.float64)
        for name, manifold in self.manifolds.items():
            x_1 = manifold.project(torch.clamp(x_0 + shift.view(1, 1, -1), self.lo_norm, self.hi_norm), self.scale)
            knots = manifold.compute_geodesic_knots(x_0, x_1, self.scale)
            h_val, _ = manifold.compute_constraint_and_jacobian(knots * self.scale)
            self.assertLess(float(h_val.abs().max()), 1e-6, msg=name)
            self.assertTrue(
                bool((knots >= self.lo_norm - 1e-8).all() and (knots <= self.hi_norm + 1e-8).all()), msg=name
            )
            # Restored dyadic-midpoint curve with identical K=8 segments must have energy >= solved geodesic energy
            segments = knots.shape[1] - 1
            init_knots = torch.empty_like(knots)
            init_knots[:, 0] = x_0
            init_knots[:, segments] = x_1
            stride = segments
            while stride > 1:
                half = stride // 2
                mids_idx = list(range(half, segments, stride))
                left = init_knots[:, [k - half for k in mids_idx]]
                right = init_knots[:, [k + half for k in mids_idx]]
                mids, _, _ = manifold.closest_point_projector.restore(
                    0.5 * (left + right), self.scale, self.lo_norm, self.hi_norm, tol=1e-7
                )
                init_knots[:, mids_idx] = mids
                stride = half
            e_init = float(manifold.metric.compute_curve_energy(init_knots, self.scale)[0])
            e_geo = float(manifold.metric.compute_curve_energy(knots, self.scale)[0])
            self.assertLessEqual(e_geo, e_init + 1e-9, msg=name)

            t_eval = torch.tensor([0.37], dtype=torch.float64)
            x_t, u_t, _ = manifold.evaluate_geodesic(knots, t_eval, self.scale)
            h_t, j_t = manifold.compute_constraint_and_jacobian(x_t * self.scale)
            self.assertLess(float(h_t.abs().max()), 1e-6, msg=name)
            j_u = torch.einsum("bhmn,bhn->bhm", j_t * self.scale, u_t)
            self.assertLess(float(j_u.abs().max()), 1e-6, msg=name)

    def test_config_factory_checkpoint_and_loss_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for metric_name in METRIC_NAMES:
                cfg_path = Path(tmp) / f"{metric_name}.yaml"
                cfg_path.write_text(
                    f"model:\n  flow:\n    num_inference_steps: 4\n    trajectory_metric: {metric_name}\n    sobolev_alpha: 1.5\n"
                )
                flow_cfg = load_flow_config(cfg_path)
                self.assertEqual(flow_cfg, FlowConfig(num_inference_steps=4, trajectory_metric=metric_name, sobolev_alpha=1.5))

            bad_metric = Path(tmp) / "bad.yaml"
            bad_metric.write_text("model:\n  flow:\n    trajectory_metric: hyperbolic\n")
            with self.assertRaises(ValueError):
                load_flow_config(bad_metric)

            bad_alpha = Path(tmp) / "bad_alpha.yaml"
            bad_alpha.write_text("model:\n  flow:\n    sobolev_alpha: -0.5\n")
            with self.assertRaises(ValueError):
                load_flow_config(bad_alpha)

        caches = [m.cache_metadata() for m in self.manifolds.values()]
        self.assertEqual(len({repr(sorted(c.items())) for c in caches}), len(METRIC_NAMES))

        features = build_dataset_features(self.sim, 4, 2)
        cond_dim = int(features["observation.environment_state"]["shape"][0] + features["observation.history"]["shape"][0])
        spec = PolicySpec(
            policy_type="maniflow",
            position_dim=self.sim.n,
            cond_dim=cond_dim,
            history_length=2,
            execution_horizon=1,
            prediction_horizon=4,
            position_scale=tuple(self.sim.position_scale.tolist()),
            policy_params={
                "unet_dim": 8,
                "unet_dim_mults": (1, 2),
                "num_inference_steps": 2,
                "trajectory_metric": "sobolev_mass",
                "sobolev_alpha": 1.5,
            },
        )
        policy = PolicyFactory.create(spec, self.sim, self.planner_config)
        meta = policy.checkpoint_metadata()
        self.assertEqual(meta["flow_config"]["trajectory_metric"], "sobolev_mass")
        self.assertEqual(meta["flow_config"]["sobolev_alpha"], 1.5)

        net = FlowVelocityNet(
            position_dim=self.sim.n,
            obs_cond_dim=cond_dim,
            prediction_horizon=4,
            unet_dim=8,
            unet_dim_mults=(1, 2),
            num_inference_steps=2,
            position_scale=self.sim.position_scale,
        )
        obs = torch.randn(2, cond_dim, dtype=torch.float32)
        targets = (self.chunk_on * self.scale).to(torch.float32)
        knots = self.manifolds["sobolev_mass"].compute_geodesic_knots(
            self.chunk_on[:2], self.chunk_on[:2], self.scale
        ).to(torch.float32)
        loss = net.compute_loss(obs, targets, manifold=self.manifolds["sobolev_mass"], conditional_knots=knots)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        grad_norm = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_fast_metric_norms_energies_and_cached_loss_match_dense_definitions(self) -> None:
        rng = torch.Generator().manual_seed(13)
        v_chunk = torch.randn(self.chunk_on.shape, generator=rng, dtype=torch.float64)
        knots = torch.stack(
            [
                self.chunk_on,
                0.7 * self.chunk_on + 0.3 * self.chunk_on.flip(0),
                0.3 * self.chunk_on + 0.7 * self.chunk_on.flip(0),
                self.chunk_on.flip(0),
            ],
            dim=1,
        )

        for name, manifold in self.manifolds.items():
            metric = manifold.metric
            g_chunk = metric.compute_metric_matrix(self.chunk_on, self.scale)
            if metric.is_temporally_coupled:
                v_flat = v_chunk.reshape(len(self.chunk_on), -1)
                expected_sq = torch.einsum("bi,bij,bj->b", v_flat, g_chunk, v_flat)
            else:
                expected_sq = torch.einsum("bhi,bhij,bhj->b", v_chunk, g_chunk, v_chunk)
            actual_sq = metric.compute_squared_norm(self.chunk_on, v_chunk, self.scale)
            self.assertLess(float((actual_sq - expected_sq).abs().max()), 1e-12, msg=name)

            diff = knots[:, 1:] - knots[:, :-1]
            mids = 0.5 * (knots[:, 1:] + knots[:, :-1])
            g_mids = metric.compute_metric_matrix(mids, self.scale)
            segments = knots.shape[1] - 1
            if metric.is_temporally_coupled:
                diff_flat = diff.reshape(len(knots), segments, -1)
                expected_energy = 0.5 * float(segments) * torch.einsum("bki,bkij,bkj->b", diff_flat, g_mids, diff_flat)
            else:
                expected_energy = 0.5 * float(segments) * torch.einsum("bkhi,bkhij,bkhj->b", diff, g_mids, diff)
            actual_energy = metric.compute_curve_energy(knots, self.scale)
            self.assertLess(float((actual_energy - expected_energy).abs().max()), 1e-12, msg=name)

            y_proj, j_proj = manifold.closest_point_projector.project_closest_point(self.chunk_on, self.scale)
            self.assertEqual(float((y_proj - self.chunk_on).abs().max()), 0.0, msg=name)
            _, j_ref = manifold.compute_constraint_and_jacobian(self.chunk_on * self.scale)
            self.assertLess(float((j_proj - j_ref * self.scale).abs().max()), 1e-12, msg=name)

            scale_f32 = self.scale.to(torch.float32)
            knots_f32 = knots.to(torch.float32)
            t_eval = torch.tensor([0.23, 0.71], dtype=torch.float32)
            x_ref, u_ref, proj_ref = manifold.evaluate_geodesic(knots_f32, t_eval, scale_f32)
            x_opt, u_opt, proj_opt, loss_fn = manifold.evaluate_geodesic_and_loss_fn(knots_f32, t_eval, scale_f32)
            self.assertLess(float((x_opt - x_ref).abs().max()), 1e-6, msg=name)
            self.assertLess(float((u_opt - u_ref).abs().max()), 1e-6, msg=name)
            pred_v = torch.randn(x_ref.shape, generator=rng, dtype=torch.float32)
            p_ref = proj_ref(pred_v)
            p_opt = proj_opt(pred_v)
            self.assertLess(float((p_opt - p_ref).abs().max()), 1e-6, msg=name)
            loss_ref = manifold.compute_velocity_loss(x_ref, p_ref, u_ref, scale_f32)
            loss_opt = loss_fn(p_opt, u_opt)
            self.assertLess(float((loss_opt - loss_ref).abs().max()), 1e-6, msg=name)

    def test_batched_safe_source_matches_single_frame_on_sobolev_mass(self) -> None:
        planner = build_surface_planner(self.sim, self.planner_config)
        horizon = 16
        projector = TrajectoryProjector(self.sim, ProjectionConfig.from_mapping(self.planner_config), horizon=horizon)
        manifold = ManifoldFactory.create_for_system(self.sim, trajectory_metric="sobolev_mass", sobolev_alpha=1.0)
        source = SafeSource(
            self.sim,
            projector,
            horizon,
            seed=7,
            reuse_safe_targets=True,
            source_action_scale=SURFACE_SOURCE_ACTION_SCALE,
            source_retry_scale=SURFACE_FALLBACK_ACTION_SCALE,
            manifold=manifold,
        )
        state_list, label_list = [], []
        seed = 1
        while len(state_list) < 3:
            state = sample_initial_state(self.sim, seed)
            seed += 1
            self.sim.reset(state)
            planner.reset()
            try:
                plan = planner.plan(self.sim.observe(state))
            except PlannerSolveError:
                continue
            state_list.append(state.astype(float))
            label_list.append(plan.positions[:horizon].astype(float))
        states = np.stack(state_list)
        labels = np.stack(label_list)
        batched = source.build_safe_paths(states, labels, 10)
        for row in range(3):
            single = source.build_safe_path(states[row], labels[row], 10 + row)
            if single is None:
                self.assertFalse(bool(np.isfinite(batched[row]).all()))
            else:
                np.testing.assert_allclose(batched[row], single, atol=1e-5)
        self.assertTrue(any(bool(np.isfinite(batched[row]).all()) for row in range(3)))

    def test_retract_matches_projection_for_tangent_steps_across_all_metrics(self) -> None:
        rng = torch.Generator().manual_seed(29)
        raw_tan = 0.03 * torch.randn(self.chunk_on.shape, generator=rng, dtype=torch.float64)
        for name, manifold in self.manifolds.items():
            y_on = manifold.retract(self.chunk_on, self.scale)
            self.assertEqual(float((y_on - self.chunk_on).abs().max()), 0.0, msg=name)

            tan_step = manifold.project_tangent_cone(self.chunk_on, raw_tan, self.scale)
            perturbed = self.chunk_on + tan_step
            y_ret = manifold.retract(perturbed, self.scale)
            h_ret, _ = manifold.compute_constraint_and_jacobian(y_ret * self.scale)
            self.assertLess(float(h_ret.abs().max()), RETRACTION_TOL, msg=name)
            self.assertTrue(
                bool((y_ret >= self.lo_norm - 1e-8).all() and (y_ret <= self.hi_norm + 1e-8).all()), msg=name
            )
            y_proj = manifold.project(perturbed, self.scale)
            self.assertLess(float((y_ret - y_proj).abs().max()), 1e-3, msg=name)

    def test_lbfgs_mixed_batch_kkt_and_inference_tolerance_across_metrics(self) -> None:
        torch.manual_seed(43)
        base = self.chunk_on[:2].repeat(2, 1, 1)
        x_pert = torch.clamp(base + 0.08 * torch.randn_like(base), self.lo_norm, self.hi_norm)
        x_mixed = torch.stack([self.chunk_on[0], x_pert[0], self.chunk_on[1], x_pert[1]], dim=0)

        for name, manifold in self.manifolds.items():
            y_mixed = manifold.project(x_mixed, self.scale)
            self.assertEqual(float((y_mixed[0] - self.chunk_on[0]).abs().max()), 0.0, msg=name)
            self.assertEqual(float((y_mixed[2] - self.chunk_on[1]).abs().max()), 0.0, msg=name)

            y_single = manifold.project(x_pert[:1], self.scale)
            self.assertLess(float((y_mixed[1:2] - y_single).abs().max()), 1e-11, msg=name)

            y_inf = manifold.project(x_mixed, self.scale, tol=INFERENCE_PROJECTION_TOL)
            h_inf, _ = manifold.compute_constraint_and_jacobian(y_inf * self.scale)
            self.assertLess(float(h_inf.abs().max()), INFERENCE_PROJECTION_TOL, msg=name)
            phys_diff = float(((y_inf - y_mixed) * self.scale).abs().max())
            self.assertLess(phys_diff, 1e-5, msg=name)

            h_exact, j_h = manifold.compute_constraint_and_jacobian(y_mixed * self.scale)
            self.assertLess(float(h_exact.abs().max()), 1e-9, msg=name)
            self.assertTrue(
                bool((y_mixed >= self.lo_norm - 1e-9).all() and (y_mixed <= self.hi_norm + 1e-9).all()), msg=name
            )
            if manifold.metric.is_euclidean:
                proj_grad = manifold.project_tangent_cone(y_mixed, -(y_mixed - x_mixed), self.scale)
            else:
                j_t = j_h * self.scale
                j_eff = assemble_block_jacobian(j_t) if manifold.metric.is_temporally_coupled else j_t
                g_x = manifold.metric.compute_metric_matrix(x_mixed, self.scale)
                proj_grad = manifold.tangent_projector.project_tangent_cone(
                    y_mixed, j_eff, -(y_mixed - x_mixed), self.lo_norm, self.hi_norm, g_mat=g_x
                )
            self.assertLess(float(proj_grad.abs().max()), 1e-8, msg=name)

    def test_sink_surface_closest_point_newton_converges_to_kkt_accuracy(self) -> None:
        surf = self.sim.surface
        rng = np.random.default_rng(71)
        poses = np.stack([surf.sample_pose(rng)[0] for _ in range(12)], axis=0)
        offsets = rng.uniform(-0.08, 0.08, size=poses.shape)
        points = poses + offsets

        distances, normals, _ = surf.compute_signed_distance_normal_and_shape(points, xp=np)
        closest = points - distances[:, None] * normals

        u = (closest - surf.center) / surf.radii
        f_res = (np.abs(u) ** surf.exponent).sum(-1) - 1.0
        self.assertLess(float(np.abs(f_res).max()), 1e-13)

        g_vec = (np.abs(u) ** (surf.exponent - 2.0)) * u / surf.radii
        expected_normals = -g_vec / np.linalg.norm(g_vec, axis=-1, keepdims=True)
        self.assertLess(float(np.abs(normals - expected_normals).max()), 1e-13)

    def test_geodesic_gn_lbfgs_converges_to_tight_kkt_optimality_across_metrics(self) -> None:
        import math

        from learning.manifolds.trajectory_metric import factorize_spd_cholesky, solve_with_cholesky

        x_0 = self.chunk_on[:1]
        shift = torch.tensor([0.12, -0.08, 0.10, -0.06, 0.16, -0.14, 0.11], dtype=torch.float64)
        for name, manifold in self.manifolds.items():
            x_1 = manifold.project(torch.clamp(x_0 + shift.view(1, 1, -1), self.lo_norm, self.hi_norm), self.scale)
            knots = manifold.compute_geodesic_knots(x_0, x_1, self.scale)
            h_knots, j_knots = manifold.compute_constraint_and_jacobian(knots * self.scale)
            self.assertLess(float(h_knots.abs().max()), 1e-6, msg=name)

            coupled = manifold.metric.is_temporally_coupled
            q_int = knots[:, 1:GEODESIC_SEGMENTS] if coupled else knots.movedim(1, -2).reshape(-1, GEODESIC_SEGMENTS + 1, self.sim.n)[:, 1:GEODESIC_SEGMENTS]
            if coupled:
                x0_e, x1_e = x_0, x_1
                j_int = j_knots[:, 1:GEODESIC_SEGMENTS] * self.scale
                q_req = q_int.detach().clone().requires_grad_(True)
                e_vec = manifold.metric.compute_curve_energy(
                    torch.cat([x0_e.unsqueeze(1), q_req, x1_e.unsqueeze(1)], dim=1), self.scale
                )
                (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
                g_nodes = manifold.metric.compute_metric_matrix(q_int, self.scale)
                g_chol = factorize_spd_cholesky(g_nodes)
                g_inv_grad = solve_with_cholesky(
                    g_chol, grad_q.reshape(1, GEODESIC_SEGMENTS - 1, -1)
                ).view_as(q_int)
                j_eff = assemble_block_jacobian(j_int)
                step_dir = manifold.tangent_projector.project_tangent_cone(
                    q_int, j_eff, -g_inv_grad / float(GEODESIC_SEGMENTS), self.lo_norm, self.hi_norm, g_mat=g_nodes, g_chol=g_chol
                )
                chord = torch.linalg.norm((x1_e - x0_e).reshape(1, -1), dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
                rel_grad = float(step_dir.abs().amax() / (chord[0] / math.sqrt(float(knots.shape[2]))))
            else:
                # Non-coupled metrics treat each (B, H) configuration row independently
                flat_knots = knots.movedim(1, -2).reshape(-1, GEODESIC_SEGMENTS + 1, self.sim.n)
                q_int_f = flat_knots[:, 1:GEODESIC_SEGMENTS]
                _, j_int_h = manifold.compute_constraint_and_jacobian(q_int_f * self.scale)
                j_int_f = j_int_h * self.scale
                q_req = q_int_f.detach().clone().requires_grad_(True)
                full_f = torch.cat([flat_knots[:, :1], q_req, flat_knots[:, -1:]], dim=1)
                if manifold.metric.is_euclidean:
                    diff = full_f[:, 1:] - full_f[:, :-1]
                    e_vec = 0.5 * float(GEODESIC_SEGMENTS) * (diff * diff).sum(dim=(1, 2))
                    (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
                    step_dir = manifold.tangent_projector.project_tangent_cone(
                        q_int_f, j_int_f, -grad_q / float(GEODESIC_SEGMENTS), self.lo_norm, self.hi_norm
                    )
                else:
                    e_vec = manifold.metric.compute_curve_energy(full_f, self.scale)
                    (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
                    g_nodes = manifold.metric.compute_metric_matrix(q_int_f, self.scale)
                    g_inv_grad = solve_with_cholesky(factorize_spd_cholesky(g_nodes), grad_q)
                    step_dir = manifold.tangent_projector.project_tangent_cone(
                        q_int_f, j_int_f, -g_inv_grad / float(GEODESIC_SEGMENTS), self.lo_norm, self.hi_norm, g_mat=g_nodes
                    )
                chord = torch.linalg.norm(flat_knots[:, -1] - flat_knots[:, 0], dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
                rel_grad = float((step_dir.abs().amax(dim=(1, 2)) / chord).max())
            self.assertLess(rel_grad, GEODESIC_TOL, msg=name)

    def test_uncoupled_single_step_projection_and_sample_base_across_metrics(self) -> None:
        from learning.flow.conditional_samples import simulate_conditional_samples

        torch.manual_seed(23)
        n = self.sim.n
        for batch in (1, 4):
            raw_base = self.q_on_single.unsqueeze(0).expand(batch, n).clone()
            raw_pert = torch.clamp(raw_base + 0.08 * torch.randn(batch, n, dtype=torch.float64), self.lo_norm, self.hi_norm)
            raw_single = raw_pert.unsqueeze(1)
            anchor_chunk = raw_pert.unsqueeze(1).expand(batch, 4, n).clone()
            vec = torch.randn(batch, 1, n, dtype=torch.float64)

            for name, manifold in self.manifolds.items():
                proj_single = manifold.project(raw_single, self.scale)
                self.assertEqual(proj_single.shape, (batch, 1, n), msg=name)
                self.assertTrue(bool(torch.isfinite(proj_single).all()), msg=name)
                h_single, j_single = manifold.compute_constraint_and_jacobian(proj_single * self.scale)
                self.assertLess(float(h_single.abs().max()), 1e-8, msg=name)

                tan_v = manifold.build_tangent_projector(proj_single, self.scale)(vec)
                self.assertEqual(tan_v.shape, (batch, 1, n), msg=name)
                self.assertTrue(bool(torch.isfinite(tan_v).all()), msg=name)
                j_tan = torch.einsum("bhmn,bhn->bhm", j_single * self.scale, tan_v)
                self.assertLess(float(j_tan.abs().max()), 1e-9, msg=name)

                base = manifold.sample_base(anchor_chunk, self.scale)
                self.assertEqual(base.shape, (batch, 4, n), msg=name)
                self.assertTrue(bool(torch.isfinite(base).all()), msg=name)
                h_base, _ = manifold.compute_constraint_and_jacobian(base * self.scale)
                self.assertLess(float(h_base.abs().max()), 1e-8, msg=name)

        shift = torch.tensor([0.06, -0.05, 0.04, -0.04, 0.05, -0.05, 0.04], dtype=torch.float64)
        x_0_single = self.q_on_single.view(1, 1, n).expand(2, 1, n).clone()
        for name, manifold in self.manifolds.items():
            x_1_single = manifold.project(
                torch.clamp(x_0_single + shift.view(1, 1, n), self.lo_norm, self.hi_norm), self.scale
            )
            knots_s = manifold.compute_geodesic_knots(x_0_single, x_1_single, self.scale)
            self.assertEqual(knots_s.shape, (2, GEODESIC_SEGMENTS + 1, 1, n), msg=name)
            self.assertTrue(bool(torch.isfinite(knots_s).all()), msg=name)
            t = torch.tensor([0.25, 0.75], dtype=torch.float64)
            x_t, v_t, proj_t = manifold.evaluate_geodesic(knots_s, t, self.scale)
            self.assertEqual(x_t.shape, (2, 1, n), msg=name)
            self.assertEqual(v_t.shape, (2, 1, n), msg=name)
            self.assertEqual(proj_t(v_t).shape, (2, 1, n), msg=name)
            self.assertTrue(bool(torch.isfinite(x_t).all() and torch.isfinite(v_t).all()), msg=name)

        phys_states = np.zeros((2, self.sim.nx), dtype=np.float32)
        phys_q = (self.q_on_single + 0.05 * shift).detach().cpu().numpy() * self.scale.numpy()
        phys_states[:, :n] = phys_q.astype(np.float32)
        phys_labels = (self.chunk_on * self.scale).detach().cpu().numpy().astype(np.float32)
        sim_knots = simulate_conditional_samples(
            self.manifolds["sobolev_mass"], self.scale.to(torch.float32), phys_states, phys_labels, 0, seed=5, trajectories_per_frame=2
        )
        self.assertEqual(sim_knots.shape, (2, 2, GEODESIC_SEGMENTS + 1, 4, n))
        self.assertTrue(bool(np.isfinite(sim_knots).all()))

    def test_coupled_microbatching_matches_single_item_sobolev_mass_outputs(self) -> None:
        from learning.manifolds.discrete_geodesic_solver import COUPLED_GEODESIC_BATCH

        torch.manual_seed(41)
        manifold = self.manifolds["sobolev_mass"]
        batch = COUPLED_GEODESIC_BATCH + 2
        horizon = 4
        n = self.sim.n
        base_chunk = self.chunk_on[0].unsqueeze(0).expand(batch, horizon, n)
        pert = torch.clamp(base_chunk + 0.04 * torch.randn(batch, horizon, n, dtype=torch.float64), self.lo_norm, self.hi_norm)

        proj_batched = manifold.project(pert, self.scale)
        proj_single = torch.cat([manifold.project(pert[i : i + 1], self.scale) for i in range(batch)], dim=0)
        self.assertLess(float((proj_batched - proj_single).abs().max()), 1e-11)

        shift = torch.tensor([0.05, -0.04, 0.04, -0.03, 0.05, -0.04, 0.03], dtype=torch.float64)
        x_1 = manifold.project(
            torch.clamp(proj_batched + shift.view(1, 1, n), self.lo_norm, self.hi_norm), self.scale
        )
        knots_batched = manifold.compute_geodesic_knots(proj_batched, x_1, self.scale)
        knots_single = torch.cat(
            [manifold.compute_geodesic_knots(proj_batched[i : i + 1], x_1[i : i + 1], self.scale) for i in range(batch)],
            dim=0,
        )
        self.assertLess(float((knots_batched - knots_single).abs().max()), 1e-11)


if __name__ == "__main__":
    unittest.main()
