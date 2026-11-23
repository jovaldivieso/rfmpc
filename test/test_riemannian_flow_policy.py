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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.dagger_config import DaggerConfig
from learning.dagger.dagger_trainer import DaggerTrainer
from learning.dagger.utils import sample_initial_state
from learning.flow_config import FlowConfig
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.flow_policy import FlowPolicy
from learning.models.policy_factory import PolicyFactory
from learning.models.policy_spec import PolicySpec
from learning.models.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.models.safe_source import SafeSource
from learning.models.surface_constraint_manifold import SurfaceConstraintManifold, build_manifold_for_system
from learning.models.torch_serial_chain_kinematics import TorchSerialChainKinematics
from learning.unet_config import UnetConfig
from planning.config import load_and_validate_system_config
from planning.expert_config import ExpertConfig
from planning.path_tracking_expert import PathTrackingExpert
from planning.projector.projection_config import ProjectionConfig
from planning.surface_path_generator import SurfacePathGenerator
from scripts.evaluate_policy import resolve_checkpoint_observation_dimensions
from systems.franka.franka_system import FrankaSystem
from systems.manifolds.plane_surface import PlaneSurface
from systems.manifolds.sink_surface import SinkSurface
from systems.position_history import PositionHistory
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
    *,
    enforce_surface: bool = True,
) -> PolicySpec:
    cond_dim = simulator.environment_dim + HISTORY * simulator.n
    return PolicySpec(
        policy_type=policy_type,
        action_dim=simulator.n,
        cond_dim=cond_dim,
        history_length=HISTORY,
        execution_horizon=EXECUTION,
        prediction_horizon=HORIZON,
        unet_dim=8,
        unet_dim_mults=(1, 2),
        num_inference_steps=num_inference_steps,
        action_scale=tuple(simulator.position_scale.tolist()),
        enforce_surface=enforce_surface,
    )


def _policy_batch(simulator: FrankaSystem, planner: PathTrackingExpert, seeds: tuple[int, ...]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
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
        cls.planner = PathTrackingExpert(
            cls.simulator, ExpertConfig.from_mapping(cls.config), ProjectionConfig.from_mapping(cls.config), SurfacePathGenerator(cls.simulator)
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
        h_np, jh_np = self.surface.equality_constraint_and_jacobian(p_ca, r_ca, jp_ca, jz_ca)
        h_pt, jh_pt = self.manifold.constraint_and_jacobian(torch.tensor(q_np, dtype=torch.float64))
        np.testing.assert_allclose(h_pt.numpy(), h_np, atol=1e-12)
        np.testing.assert_allclose(jh_pt.numpy(), jh_np, atol=1e-12)

        eps = 1e-6
        fd = np.zeros((3, self.simulator.n))
        for joint in range(self.simulator.n):
            dq = np.zeros((1, self.simulator.n))
            dq[0, joint] = eps
            h_plus, _ = self.manifold.constraint_and_jacobian(torch.tensor(q_np + dq, dtype=torch.float64))
            h_minus, _ = self.manifold.constraint_and_jacobian(torch.tensor(q_np - dq, dtype=torch.float64))
            fd[:, joint] = (h_plus[0].numpy() - h_minus[0].numpy()) / (2.0 * eps)
        np.testing.assert_allclose(jh_pt[0].numpy(), fd, atol=1e-7)

    def test_tangent_projector_is_orthogonal_idempotent_and_symmetric(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float64)
        q_phys = torch.tensor(sample_initial_state(self.simulator, 1)[: self.simulator.n], dtype=torch.float64)
        q_norm = (q_phys / scale).unsqueeze(0).unsqueeze(0).expand(2, 4, self.simulator.n)
        rng = torch.Generator().manual_seed(0)
        u = torch.randn(2, 4, self.simulator.n, generator=rng, dtype=torch.float64)
        w = torch.randn(2, 4, self.simulator.n, generator=rng, dtype=torch.float64)

        proj = self.manifold.tangent_projector_at(q_norm, scale)
        pu = proj(u)
        ppu = proj(pu)
        pw = proj(w)

        torch.testing.assert_close(ppu, pu, atol=1e-5, rtol=1e-5)
        lhs = (pu * w).sum(dim=-1)
        rhs = (u * pw).sum(dim=-1)
        torch.testing.assert_close(lhs, rhs, atol=1e-5, rtol=1e-5)

        _, j_h = self.manifold.constraint_and_jacobian(q_norm * scale)
        residual = torch.einsum("...mn,...n->...m", j_h * scale, pu)
        self.assertLess(float(residual.abs().max()), 1e-5)

    def test_retract_restores_perturbed_configurations_onto_manifold_within_limits(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        q_phys = torch.tensor(sample_initial_state(self.simulator, 2)[: self.simulator.n], dtype=torch.float32)
        q_norm = (q_phys / scale).unsqueeze(0).unsqueeze(0).expand(3, 5, self.simulator.n)
        rng = torch.Generator().manual_seed(3)
        perturbed = q_norm + 0.08 * torch.randn(3, 5, self.simulator.n, generator=rng)

        retracted = self.manifold.retract(perturbed, scale)
        q_ret = retracted * scale
        h, _ = self.manifold.constraint_and_jacobian(q_ret)
        self.assertLess(float(h.abs().max()), 1e-5)
        self.assertTrue(bool((q_ret >= self.manifold.lower - 1e-6).all()))
        self.assertTrue(bool((q_ret <= self.manifold.upper + 1e-6).all()))

    def test_conditional_velocity_integrates_to_target_on_manifold(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        _, targets = _policy_batch(self.simulator, self.planner, (0, 1))
        state0 = sample_initial_state(self.simulator, 0)[: self.simulator.n]
        anchor = torch.tensor(state0, dtype=torch.float32).unsqueeze(0).expand(1, HORIZON, self.simulator.n) / scale
        x_1 = self.manifold.retract(targets[:1] / scale, scale, iters=4)
        torch.manual_seed(0)
        x = x_0 = self.manifold.sample_base(anchor, scale)

        steps = 10
        dt = 1.0 / steps
        for step in range(steps):
            t_val = torch.tensor([step * dt], dtype=torch.float32)
            proj = self.manifold.tangent_projector_at(x, scale)
            u_t = self.manifold.conditional_velocity(x_0, x, x_1, t_val, scale, proj)
            self.assertTrue(torch.isfinite(u_t).all())
            x = self.manifold.retract(x + dt * u_t, scale, iters=4)

        endpoint_err = float(torch.linalg.norm((x - x_1) * scale, dim=-1).max())
        h_end, _ = self.manifold.constraint_and_jacobian(x * scale)
        self.assertLess(endpoint_err, 0.05)
        self.assertLess(float(h_end.abs().max()), 1e-5)

        # Near t -> 1 remains bounded and tangent
        proj_near = self.manifold.tangent_projector_at(x, scale)
        u_near = self.manifold.conditional_velocity(x_0, x, x_1, torch.tensor([0.999]), scale, proj_near)
        self.assertTrue(torch.isfinite(u_near).all())
        _, j_h = self.manifold.constraint_and_jacobian(x * scale)
        tangency = float(torch.einsum("...mn,...n->...m", j_h * scale, u_near).abs().max())
        self.assertLess(tangency, 1e-5)


class RiemannianFlowMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _wipe_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.planner = PathTrackingExpert(
            cls.simulator, ExpertConfig.from_mapping(cls.config), ProjectionConfig.from_mapping(cls.config), SurfacePathGenerator(cls.simulator)
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 1, 2, 3))

    def test_factory_builds_maniflow_and_safemaniflow_with_interchangeable_state_dicts(self) -> None:
        flow = PolicyFactory.create(_policy_spec(self.simulator, "flow"), self.simulator, self.config)
        safeflow = PolicyFactory.create(_policy_spec(self.simulator, "safeflow"), self.simulator, self.config)
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        safemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "safemaniflow"), self.simulator, self.config)

        self.assertIsInstance(maniflow, FlowPolicy)
        self.assertIsInstance(safemaniflow, SafeFlowMPCPolicy)
        self.assertIsInstance(flow.manifold, EuclideanManifold)
        self.assertIsInstance(maniflow.manifold, SurfaceConstraintManifold)
        self.assertIsInstance(safemaniflow.inner_policy.manifold, SurfaceConstraintManifold)
        self.assertFalse(flow.requires_safe_paths)
        self.assertFalse(maniflow.requires_safe_paths)
        self.assertTrue(safeflow.requires_safe_paths)
        self.assertTrue(safemaniflow.requires_safe_paths)
        for policy_type, expected in (("flow", False), ("maniflow", False), ("safeflow", True), ("safemaniflow", True)):
            self.assertEqual(PolicyFactory.requires_safe_paths(policy_type), expected)
        self.assertEqual(set(maniflow.state_dict()), set(flow.state_dict()))
        self.assertEqual(set(safemaniflow.network.state_dict()), set(safeflow.network.state_dict()))

        maniflow.load_network_state_dict(safeflow.state_dict())
        flow.load_network_state_dict(maniflow.state_dict())
        safemaniflow.load_network_state_dict(flow.state_dict())

        no_surface_sim = FrankaSystem({k: v for k, v in self.config.items() if k not in ("surface", "expert")})
        self.assertIsInstance(build_manifold_for_system(no_surface_sim), EuclideanManifold)

    def test_maniflow_compute_loss_backprops_and_overfits_surface_batch(self) -> None:
        torch.manual_seed(0)
        policy = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config)
        policy.train()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-3)

        initial_loss = None
        final_loss = None
        for step in range(30):
            optimizer.zero_grad()
            loss = policy.compute_loss(self.obs_batch, self.pos_batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if step == 0:
                initial_loss = float(loss.item())
                grad_norms = [float(p.grad.abs().max()) for p in policy.parameters() if p.grad is not None]
                self.assertGreater(max(grad_norms), 0.0)
            optimizer.step()
            final_loss = float(loss.item())

        assert initial_loss is not None and final_loss is not None
        self.assertLess(final_loss, 0.5 * initial_loss)

    def test_maniflow_and_safemaniflow_select_action_stay_on_manifold(self) -> None:
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config).eval()
        safemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "safemaniflow"), self.simulator, self.config).eval()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)

        assert isinstance(maniflow, FlowPolicy)
        retracted_proposals: list[np.ndarray] = []
        orig_integrate = maniflow.integrate

        def spy_integrate(observation_dict, correct, *args, **kwargs):
            def wrapped(prop):
                out = correct(prop)
                retracted_proposals.append(out.copy())
                return out

            return orig_integrate(observation_dict, wrapped, *args, **kwargs)

        with mock.patch.object(maniflow, "integrate", side_effect=spy_integrate):
            maniflow_actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(maniflow_actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(maniflow_actions).all())
        self.assertEqual(len(retracted_proposals), maniflow.velocity_net.num_inference_steps)
        assert isinstance(maniflow.manifold, SurfaceConstraintManifold)
        for prop in retracted_proposals:
            h_prop, _ = maniflow.manifold.constraint_and_jacobian(torch.tensor(prop, dtype=torch.float32))
            self.assertLess(float(h_prop.abs().max()), 1e-4)

        safe_actions = safemaniflow.select_action(single_obs)
        self.assertEqual(tuple(safe_actions.shape), (1, HORIZON, self.simulator.nu))
        positions = self.simulator.rollout_positions(state0, safe_actions[0].numpy().astype(float))[1:]
        self.assertFalse(self.simulator.surface_violated(positions, extra_pos_tol=2e-3, extra_tilt_tol=0.02))

    def test_safemaniflow_loss_uses_safe_source_paths(self) -> None:
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        label0 = self.pos_batch[0].numpy().astype(float)
        source = SafeSource(self.simulator, ProjectionConfig.from_mapping(self.config), HORIZON, seed=0)
        path = source.path(state0, label0, index=1)
        self.assertIsNotNone(path)
        assert path is not None

        safemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "safemaniflow"), self.simulator, self.config).train()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        paths_t = torch.as_tensor(path[None], dtype=torch.float32)
        loss = safemaniflow.compute_loss(single_obs, self.pos_batch[:1], paths=paths_t)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_dagger_trainer_safe_pairs_and_checkpoint_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for policy_type, expects_pairs in (("maniflow", False), ("safemaniflow", True)):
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
                    flow_config=FlowConfig(num_inference_steps=2, history_length=HISTORY),
                    unet=UnetConfig(dim=8, dim_mults=(1, 2)),
                    prediction_horizon=HORIZON,
                    execution_horizon=EXECUTION,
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
                fake_pairs.paths = np.zeros((1, 11, HORIZON, 7), dtype=np.float32)
                with (
                    mock.patch("learning.dagger.dagger_trainer.SafePairs", return_value=fake_pairs) as pairs_cls,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    fake_dataset = mock.MagicMock()
                    fake_dataset.__len__.return_value = 1
                    result = trainer._safe_pairs(fake_dataset)
                if expects_pairs:
                    self.assertIsNotNone(result)
                    pairs_cls.assert_called_once()
                else:
                    self.assertIsNone(result)
                    pairs_cls.assert_not_called()

        ckpt = {
            "history_length": HISTORY,
            "prediction_horizon": HORIZON,
            "policy_type": "maniflow",
        }
        for target_type in ("flow", "maniflow", "safeflow", "safemaniflow"):
            with self.subTest(target_type=target_type):
                cond_dim, action_dim, history_len = resolve_checkpoint_observation_dimensions(
                    ckpt, self.simulator, target_type
                )
                self.assertEqual((cond_dim, action_dim, history_len), (self.simulator.environment_dim + HISTORY * 7, 7, HISTORY))


class SphereManifoldAndEnforceSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _sphere_config()
        cls.simulator = FrankaSystem(cls.config)
        assert isinstance(cls.simulator.surface, SphereSurface)
        cls.surface = cls.simulator.surface
        cls.manifold = build_manifold_for_system(cls.simulator)
        assert isinstance(cls.manifold, SurfaceConstraintManifold)
        cls.planner = PathTrackingExpert(
            cls.simulator, ExpertConfig.from_mapping(cls.config), ProjectionConfig.from_mapping(cls.config), SurfacePathGenerator(cls.simulator)
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 1))

    def test_sphere_torch_constraint_jacobian_retraction_and_maniflow_action(self) -> None:
        q_np = sample_initial_state(self.simulator, 0)[: self.simulator.n].copy()
        q_np[0] += 0.04
        q_batch = q_np[None]
        p_ca, r_ca, jp_ca, jz_ca = self.simulator.tcp_kinematics_along(q_batch)
        h_np, jh_np = self.surface.equality_constraint_and_jacobian(p_ca, r_ca, jp_ca, jz_ca)
        h_pt, jh_pt = self.manifold.constraint_and_jacobian(torch.tensor(q_batch, dtype=torch.float64))
        np.testing.assert_allclose(h_pt.numpy(), h_np, atol=1e-12)
        np.testing.assert_allclose(jh_pt.numpy(), jh_np, atol=1e-12)

        eps = 1e-6
        fd = np.zeros((3, self.simulator.n))
        for joint in range(self.simulator.n):
            dq = np.zeros((1, self.simulator.n))
            dq[0, joint] = eps
            h_p, _ = self.manifold.constraint_and_jacobian(torch.tensor(q_batch + dq, dtype=torch.float64))
            h_m, _ = self.manifold.constraint_and_jacobian(torch.tensor(q_batch - dq, dtype=torch.float64))
            fd[:, joint] = (h_p[0].numpy() - h_m[0].numpy()) / (2.0 * eps)
        np.testing.assert_allclose(jh_pt[0].numpy(), fd, atol=1e-6)

        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        rng = torch.Generator().manual_seed(3)
        perturbed = self.pos_batch[:1] / scale + 0.06 * torch.randn(1, HORIZON, self.simulator.n, generator=rng)
        retracted = self.manifold.retract(perturbed, scale)
        h_ret, _ = self.manifold.constraint_and_jacobian(retracted * scale)
        self.assertLess(float(h_ret.abs().max()), 1e-4)

        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config).eval()
        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        loss = maniflow.compute_loss(single_obs, self.pos_batch[:1])
        self.assertTrue(torch.isfinite(loss))
        actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(actions).all())

    def test_safemaniflow_respects_enforce_surface_flag(self) -> None:
        num_spheres = len(self.simulator.collision_spheres(np.zeros(self.simulator.n))[2])
        safe_surface = PolicyFactory.create(
            _policy_spec(self.simulator, "safemaniflow", enforce_surface=True), self.simulator, self.config
        ).eval()
        safe_only = PolicyFactory.create(
            _policy_spec(self.simulator, "safemaniflow", enforce_surface=False), self.simulator, self.config
        ).eval()
        assert isinstance(safe_surface, SafeFlowMPCPolicy)
        assert isinstance(safe_only, SafeFlowMPCPolicy)

        self.assertTrue(safe_surface.projector.enforce_surface)
        self.assertFalse(safe_only.projector.enforce_surface)
        self.assertGreater(safe_surface.projector._graph.num_halfspaces, num_spheres)
        self.assertEqual(safe_only.projector._graph.num_halfspaces, num_spheres)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        actions = safe_only.select_action(single_obs)
        positions = self.simulator.rollout_positions(state0, actions[0].numpy().astype(float))[1:]
        self.assertFalse(self.simulator.surface_body_penetrates(positions))

    def test_retract_uses_normalized_metric_orthogonal_to_tangent_space(self) -> None:
        q_phys = sample_initial_state(self.simulator, 0)[: self.simulator.n].copy()
        q_t = torch.tensor(q_phys, dtype=torch.float64).unsqueeze(0)
        scale = torch.tensor([2.0, 0.5, 1.5, 0.4, 1.2, 0.7, 1.1], dtype=torch.float64)
        q_tilde = self.manifold.retract(q_t / scale, scale, iters=16)

        _, j_h = self.manifold.constraint_and_jacobian(q_tilde * scale)
        j_tilde = j_h * scale
        dn = torch.einsum("...mn,...m->...n", j_tilde, torch.full((1, 3), 2e-3, dtype=torch.float64))
        q_ret = self.manifold.retract(q_tilde + dn, scale, iters=16)
        proj = self.manifold.tangent_projector_at(q_tilde, scale)
        tangent_drift = float(torch.linalg.norm(proj(q_ret - q_tilde)))
        self.assertLess(tangent_drift, 1e-4)

    def test_float64_bounds_preserved_without_truncation(self) -> None:
        lo_f64, hi_f64 = self.manifold._bounds(torch.float64, torch.device("cpu"))
        self.assertEqual(lo_f64.dtype, torch.float64)
        np.testing.assert_allclose(lo_f64.numpy(), self.simulator.state_lower_bounds[: self.simulator.n], atol=1e-15)
        np.testing.assert_allclose(hi_f64.numpy(), self.simulator.state_upper_bounds[: self.simulator.n], atol=1e-15)

    def test_safemaniflow_enforce_surface_false_retracts_guided_proposals_onto_manifold(self) -> None:
        safe_only = PolicyFactory.create(
            _policy_spec(self.simulator, "safemaniflow", num_inference_steps=3, enforce_surface=False),
            self.simulator,
            self.config,
        ).eval()
        assert isinstance(safe_only, SafeFlowMPCPolicy)

        recorded_refs: list[np.ndarray] = []
        real_project = safe_only.projector.project

        def recording_project(state: np.ndarray, ref: np.ndarray):
            recorded_refs.append(ref.copy())
            return real_project(state, ref)

        retract_calls = 0
        real_retract = safe_only.inner_policy.manifold.retract

        def spying_retract(*args, **kwargs):
            nonlocal retract_calls
            retract_calls += 1
            return real_retract(*args, **kwargs)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        with (
            mock.patch.object(safe_only.projector, "project", side_effect=recording_project),
            mock.patch.object(safe_only.inner_policy.manifold, "retract", side_effect=spying_retract),
        ):
            safe_only.select_action(single_obs)

        # 1 initial chunk retraction + 3 ODE step retractions (each step calls once inside integrate and once in project)
        self.assertGreaterEqual(retract_calls, 7)
        for ref in recorded_refs:
            pos_errs, tilt_errs = self.simulator.surface_errors_along(ref)
            self.assertLess(float(pos_errs.max()), 5e-3)
            self.assertLess(float(tilt_errs.max()), 0.05)

    def test_maniflow_and_safemaniflow_reject_systems_without_surface(self) -> None:
        no_surface_sim = FrankaSystem({k: v for k, v in self.config.items() if k not in ("surface", "expert")})
        for policy_type in ("maniflow", "safemaniflow"):
            with self.subTest(policy_type=policy_type), self.assertRaises(ValueError):
                PolicyFactory.create(_policy_spec(no_surface_sim, policy_type), no_surface_sim, self.config)

    def test_checkpoint_persists_enforce_surface_when_loaded_without_policy_config(self) -> None:
        from scripts.evaluate_policy import load_policy

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = DaggerConfig(
                experiment_config=self.config,
                dataset_root=root / "ds",
                checkpoint_dir=root / "ckpt",
                repo_id="local/test_enforce_surface",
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
                policy_type="safemaniflow",
                enforce_surface=False,
                flow_config=FlowConfig(num_inference_steps=2, history_length=HISTORY),
                unet=UnetConfig(dim=8, dim_mults=(1, 2)),
                prediction_horizon=HORIZON,
                execution_horizon=EXECUTION,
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
                trainer.save_checkpoints(training_round=0)

            ckpt_path = trainer.cfg.checkpoint_dir / "flow_dagger_checkpoint.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertFalse(ckpt["enforce_surface"])

            loaded = load_policy("safemaniflow", str(ckpt_path), self.simulator, self.config, torch.device("cpu"))
            assert isinstance(loaded, SafeFlowMPCPolicy)
            self.assertFalse(loaded.projector.enforce_surface)


class SinkManifoldPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _sink_config()
        cls.simulator = FrankaSystem(cls.config)
        assert isinstance(cls.simulator.surface, SinkSurface)
        cls.surface = cls.simulator.surface
        cls.manifold = build_manifold_for_system(cls.simulator)
        assert isinstance(cls.manifold, SurfaceConstraintManifold)
        cls.planner = PathTrackingExpert(
            cls.simulator, ExpertConfig.from_mapping(cls.config), ProjectionConfig.from_mapping(cls.config), SurfacePathGenerator(cls.simulator)
        )
        cls.obs_batch, cls.pos_batch = _policy_batch(cls.simulator, cls.planner, (0, 3))

    def test_sink_retraction_maniflow_and_safemaniflow_actions(self) -> None:
        scale = torch.tensor(self.simulator.position_scale, dtype=torch.float32)
        rng = torch.Generator().manual_seed(5)
        perturbed = self.pos_batch[:1] / scale + 0.05 * torch.randn(1, HORIZON, self.simulator.n, generator=rng)
        retracted = self.manifold.retract(perturbed, scale)
        h_ret, _ = self.manifold.constraint_and_jacobian(retracted * scale)
        self.assertLess(float(h_ret.abs().max()), 1e-4)

        single_obs = {k: v[:1] for k, v in self.obs_batch.items()}
        maniflow = PolicyFactory.create(_policy_spec(self.simulator, "maniflow"), self.simulator, self.config).eval()
        loss = maniflow.compute_loss(single_obs, self.pos_batch[:1])
        self.assertTrue(torch.isfinite(loss))
        actions = maniflow.select_action(single_obs)
        self.assertEqual(tuple(actions.shape), (1, HORIZON, self.simulator.nu))
        self.assertTrue(torch.isfinite(actions).all())

        safemaniflow = PolicyFactory.create(_policy_spec(self.simulator, "safemaniflow"), self.simulator, self.config).eval()
        state0 = self.obs_batch["observation.state"][0].numpy().astype(float)
        safe_actions = safemaniflow.select_action(single_obs)
        positions = self.simulator.rollout_positions(state0, safe_actions[0].numpy().astype(float))[1:]
        self.assertFalse(self.simulator.surface_violated(positions, extra_pos_tol=2e-3, extra_tilt_tol=0.02))
        for q_row in positions:
            self.assertTrue(self.simulator.collision.is_collision_free(q_row))


if __name__ == "__main__":
    unittest.main()
