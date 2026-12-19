"""Tests for split geodesic target evaluation, ``GeodesicSlopeCache``, and multi-worker ``GeodesicTargetLoader``."""

from __future__ import annotations

import gc
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from learning.flow.flow_policy import FlowPolicy
from learning.flow.flow_velocity_net import FlowVelocityNet
from learning.flow.geodesic_slope_cache import GeodesicSlopeCache
from learning.flow.geodesic_target_loader import (
    GeodesicTargetIndexDataset,
    GeodesicTargetLoader,
    GeodesicTargetWorkerSpec,
)
from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from planning.config import load_and_validate_system_config
from systems.rollout.position_history import PositionHistory
from systems.system_factory import SystemFactory

UPRIGHT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")
HORIZON = 16


class GeodesicTargetLoaderTests(unittest.TestCase):
    """Property and worker-reproduction tests for split geodesic targets and incremental slope caching."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_and_validate_system_config(UPRIGHT_CONFIG_PATH)
        cls.sim = SystemFactory.create(cls.config["system"], cls.config)
        cls.scale = torch.tensor(cls.sim.position_scale, dtype=torch.float32)

    def _sample_knots_and_obs(self, batch_size: int = 3) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        obs_env, obs_state, obs_hist, knots_list = [], [], [], []
        surface = self.sim.surface
        assert surface is not None
        man = ManifoldFactory.create_for_system(self.sim, trajectory_metric="sobolev_mass", include_obstacles=True)
        for sample_idx in range(batch_size):
            state = sample_initial_state(self.sim, sample_idx)
            q = state[: self.sim.n]
            history = PositionHistory(self.sim.n, 2)
            history.reset(state)
            po = self.sim.policy_observation(self.sim.observe(state), history.flat)
            obs_env.append(torch.from_numpy(po["observation.environment_state"]).float())
            obs_state.append(torch.from_numpy(po["observation.state"]).float())
            obs_hist.append(torch.from_numpy(po["observation.history"]).float())

            x_anchor = torch.from_numpy(q / self.sim.position_scale).float().view(1, 1, self.sim.n).expand(1, HORIZON, self.sim.n)
            torch.manual_seed(17 + len(knots_list))
            x_0 = man.sample_base(x_anchor, self.scale)
            x_1 = man.sample_base(x_anchor, self.scale)
            knots_list.append(man.compute_geodesic_knots(x_0, x_1, self.scale)[0])
        obs_dict = {
            "observation.environment_state": torch.stack(obs_env),
            "observation.state": torch.stack(obs_state),
            "observation.history": torch.stack(obs_hist),
        }
        return torch.stack(knots_list), obs_dict

    def test_split_target_loss_matches_reference_across_manifolds_and_metrics(self) -> None:
        knots, obs_dict = self._sample_knots_and_obs(3)
        cond_dim = obs_dict["observation.environment_state"].shape[1] + obs_dict["observation.history"].shape[1]
        t_fixed = torch.tensor([0.15, 0.52, 0.88], dtype=torch.float32)

        for include_obstacles in (False, True):
            for metric_name in ("euclidean", "sobolev", "mass_matrix", "sobolev_mass"):
                with self.subTest(include_obstacles=include_obstacles, metric=metric_name):
                    manifold = ManifoldFactory.create_for_system(
                        self.sim,
                        trajectory_metric=metric_name,
                        sobolev_alpha=1.0,
                        include_obstacles=include_obstacles,
                        geodesic_interpolation="pchip_cone",
                    )
                    slopes = manifold.precompute_geodesic_slopes(knots, self.scale)
                    target = manifold.evaluate_geodesic_target(knots, t_fixed, self.scale, knot_slopes=slopes)
                    x_ref, u_ref = target.x_t, target.target_velocity

                    self.assertLess(float((target.x_t - x_ref).abs().max()), 1e-6)
                    self.assertLess(float((target.target_velocity - u_ref).abs().max()), 1e-6)
                    if metric_name == "euclidean":
                        self.assertIsNone(target.metric_matrix)
                    elif metric_name == "sobolev":
                        assert target.metric_matrix is not None
                        self.assertEqual(target.metric_matrix.shape, (1, HORIZON * self.sim.n, HORIZON * self.sim.n))
                    elif metric_name == "mass_matrix":
                        assert target.metric_matrix is not None
                        self.assertEqual(target.metric_matrix.shape, (len(knots), HORIZON, self.sim.n, self.sim.n))
                    elif metric_name == "sobolev_mass":
                        assert target.metric_matrix is not None
                        self.assertEqual(target.metric_matrix.shape, (len(knots), 2 * HORIZON - 1, self.sim.n, self.sim.n))

                    net = FlowVelocityNet(
                        position_dim=self.sim.n,
                        obs_cond_dim=cond_dim,
                        prediction_horizon=HORIZON,
                        unet_dim=16,
                        unet_dim_mults=(1, 2),
                        num_inference_steps=3,
                        position_scale=self.sim.position_scale,
                    )
                    net.eval()
                    torch.manual_seed(0)
                    obs_cond = torch.cat(
                        [obs_dict["observation.environment_state"], obs_dict["observation.history"]], dim=-1
                    )
                    with torch.no_grad():
                        pred_raw = net.predict_velocity(x_ref.flatten(1), obs_cond, t_fixed).view_as(x_ref)
                        assert target.proj_jacobian is not None and target.proj_left_op is not None
                        p_split = ManifoldTangentProjector.apply_projector_factors(
                            pred_raw, target.proj_jacobian, target.proj_left_op
                        )
                        metric = manifold.base_manifold.metric if hasattr(manifold, "base_manifold") else manifold.metric
                        per_elem_dim = float(p_split[0].numel())
                        loss_ref = metric.compute_squared_norm(x_ref, p_split - u_ref, self.scale).mean() / per_elem_dim
                        loss_split = net.compute_loss_from_target(obs_cond, t_fixed, target, manifold=manifold)
                    self.assertLess(float((loss_split - loss_ref).abs()), 1e-5)

    def test_spawned_worker_loader_reproduces_main_process_targets_and_loss(self) -> None:
        knots, obs_dict = self._sample_knots_and_obs(3)
        manifold = ManifoldFactory.create_for_system(
            self.sim,
            trajectory_metric="sobolev_mass",
            sobolev_alpha=1.0,
            include_obstacles=True,
            geodesic_interpolation="pchip_cone",
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        valid = np.ones(len(knots), dtype=bool)
        cache = GeodesicSlopeCache(root, "safe_pairs", metadata={"seed": 99, **manifold.cache_metadata()})
        slopes_path = cache.update(
            knots.numpy(),
            valid,
            self.scale,
            already_normalized=True,
            compute_slopes=manifold.precompute_geodesic_slopes,
        )
        self.assertIsNotNone(slopes_path)

        spec = GeodesicTargetWorkerSpec(
            planner_config=dict(self.config),
            metric_config=dict(manifold.metric_config()),
            include_obstacles=True,
            position_scale=tuple(float(v) for v in self.sim.position_scale.tolist()),
            knots_path=cache.knots_path,
            slopes_path=slopes_path,
            is_conditional_samples=False,
        )
        actions = knots[:, -1] * self.scale.view(1, 1, self.sim.n)
        loader = GeodesicTargetLoader(
            obs_dict,
            actions,
            np.arange(len(knots), dtype=np.int64),
            spec,
            batch_size=3,
            seed=42,
            num_workers=2,
            prefetch_factor=1,
        )
        try:
            obs_w, act_w, extras_w = next(iter(loader))
        finally:
            loader.close()

        self.assertIn("precomputed_t", extras_w)
        # Reorder main-process inputs to match worker batch shuffle via exact state matching.
        perm = torch.tensor(
            [
                next(j for j in range(len(knots)) if torch.allclose(obs_dict["observation.state"][j], row))
                for row in obs_w["observation.state"]
            ],
            dtype=torch.long,
        )
        t_w = extras_w["precomputed_t"]
        knots_perm = knots[perm]
        assert cache.slopes is not None
        slopes_perm = torch.from_numpy(np.ascontiguousarray(cache.slopes[perm.numpy()])).float()
        ref_target = manifold.evaluate_geodesic_target(knots_perm, t_w, self.scale, knot_slopes=slopes_perm)

        self.assertLess(float((extras_w["x_t"] - ref_target.x_t).abs().max()), 1e-6)
        self.assertLess(float((extras_w["target_velocity"] - ref_target.target_velocity).abs().max()), 1e-6)

        cond_dim = obs_dict["observation.environment_state"].shape[1] + obs_dict["observation.history"].shape[1]
        net = FlowVelocityNet(
            position_dim=self.sim.n,
            obs_cond_dim=cond_dim,
            prediction_horizon=HORIZON,
            unet_dim=16,
            unet_dim_mults=(1, 2),
            num_inference_steps=3,
            position_scale=self.sim.position_scale,
        )
        policy = FlowPolicy(net, manifold, tracker=None, history_length=2, execution_horizon=1)
        with mock.patch.object(net, "sample_training_time", return_value=t_w):
            loss_worker = policy.compute_loss(obs_w, act_w, extras_w)
            loss_ref = policy.compute_loss(obs_w, act_w, {"paths": knots_perm * self.scale.view(1, 1, self.sim.n), "path_slopes": slopes_perm})
        self.assertLess(float((loss_worker - loss_ref).detach().abs().item()), 1e-5)

        # In-process fallback dataset also initializes cleanly when called without a worker pool.
        ds = GeodesicTargetIndexDataset(np.arange(len(knots), dtype=np.int64), spec, seed=5)
        pos_t, ex_single = ds[[0, 2]]
        self.assertEqual(pos_t.tolist(), [0, 2])
        self.assertEqual(ex_single["x_t"].shape, (2, HORIZON, self.sim.n))

    def test_geodesic_slope_cache_updates_incrementally_and_invalidates_on_metadata_change(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        calls: list[int] = []

        def fake_slopes(knots_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            del scale
            calls.append(len(knots_t))
            return knots_t * 2.0

        raw = np.arange(5 * 9 * HORIZON * self.sim.n, dtype=np.float32).reshape(5, 9, HORIZON, self.sim.n)
        valid = np.array([True, False, True, True, False], dtype=bool)
        cache = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "v1"})
        slopes_p = cache.update(raw, valid, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertIsNotNone(slopes_p)
        self.assertEqual(calls, [3])

        # Reload with same size -> 0 recompute calls.
        cache_same = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "v1"})
        cache_same.update(raw, valid, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(calls, [3])

        # Append 2 more valid frames -> computes only the 2 new frames.
        raw_more = np.concatenate([raw, raw[:2] + 10.0], axis=0)
        valid_more = np.concatenate([valid, np.array([True, True])], axis=0)
        cache_ext = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "v1"})
        cache_ext.update(raw_more, valid_more, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(calls, [3, 2])
        assert cache_ext.slopes is not None
        np.testing.assert_allclose(cache_ext.slopes[0], raw[0] * 2.0, atol=1e-6)
        np.testing.assert_allclose(cache_ext.slopes[5], (raw[0] + 10.0) * 2.0, atol=1e-6)

        # Metadata change triggers full invalidation and recompute of all 5 valid rows.
        cache_new = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "v2"})
        cache_new.update(raw_more, valid_more, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(calls, [3, 2, 5])

    def test_geodesic_slope_cache_empty_initial_update_then_append_keeps_new_slopes(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        calls: list[int] = []

        def fake_slopes(knots_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            del scale
            calls.append(len(knots_t))
            return knots_t * 3.0

        raw0 = np.zeros((2, 9, HORIZON, self.sim.n), dtype=np.float32)
        valid0 = np.array([False, False], dtype=bool)
        cache0 = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "empty-first"})
        slopes_p0 = cache0.update(raw0, valid0, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertIsNone(slopes_p0)
        self.assertFalse(cache0.has_slopes)
        self.assertEqual(calls, [])

        raw1 = np.concatenate(
            [raw0, np.arange(2 * 9 * HORIZON * self.sim.n, dtype=np.float32).reshape(2, 9, HORIZON, self.sim.n)],
            axis=0,
        )
        valid1 = np.array([False, False, True, True], dtype=bool)
        cache1 = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "empty-first"})
        slopes_p1 = cache1.update(raw1, valid1, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertIsNotNone(slopes_p1)
        self.assertTrue(cache1.has_slopes)
        self.assertEqual(calls, [2])
        assert cache1.slopes is not None
        np.testing.assert_allclose(cache1.slopes[:2], 0.0, atol=1e-6)
        np.testing.assert_allclose(cache1.slopes[2:], raw1[2:] * 3.0, atol=1e-6)

        cache2 = GeodesicSlopeCache(root, "safe_pairs", metadata={"tag": "empty-first"})
        slopes_p2 = cache2.update(raw1, valid1, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(slopes_p2, slopes_p1)
        self.assertEqual(calls, [2])

    def test_spawned_worker_loader_reproduces_conditional_samples_and_loss(self) -> None:
        knots_a, obs_dict = self._sample_knots_and_obs(3)
        knots_b = knots_a.roll(1, dims=0)
        cond_knots = torch.stack([knots_a, knots_b], dim=1)  # (3, 2, 9, HORIZON, n)
        manifold = ManifoldFactory.create_for_system(
            self.sim,
            trajectory_metric="sobolev_mass",
            sobolev_alpha=1.0,
            include_obstacles=False,
            geodesic_interpolation="pchip_cone",
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        valid = np.ones(len(cond_knots), dtype=bool)
        cache = GeodesicSlopeCache(root, "conditional_samples", metadata={"seed": 11, **manifold.cache_metadata()})
        slopes_path = cache.update(
            cond_knots.numpy(),
            valid,
            self.scale,
            already_normalized=True,
            compute_slopes=manifold.precompute_geodesic_slopes,
        )
        self.assertIsNotNone(slopes_path)
        assert cache.slopes is not None

        spec = GeodesicTargetWorkerSpec(
            planner_config=dict(self.config),
            metric_config=dict(manifold.metric_config()),
            include_obstacles=False,
            position_scale=tuple(float(v) for v in self.sim.position_scale.tolist()),
            knots_path=cache.knots_path,
            slopes_path=slopes_path,
            is_conditional_samples=True,
        )
        actions = cond_knots[:, 0, -1] * self.scale.view(1, 1, self.sim.n)
        loader = GeodesicTargetLoader(
            obs_dict,
            actions,
            np.arange(len(cond_knots), dtype=np.int64),
            spec,
            batch_size=3,
            seed=19,
            num_workers=2,
            prefetch_factor=1,
        )
        try:
            obs_w, act_w, extras_w = next(iter(loader))
        finally:
            loader.close()

        perm = torch.tensor(
            [
                next(j for j in range(len(cond_knots)) if torch.allclose(obs_dict["observation.state"][j], row))
                for row in obs_w["observation.state"]
            ],
            dtype=torch.long,
        )
        t_w = extras_w["precomputed_t"]
        chosen_knots_list, chosen_slopes_list = [], []
        for row_i, frame_idx in enumerate(perm.tolist()):
            cands = cond_knots[frame_idx]
            cand_slopes = torch.from_numpy(np.array(cache.slopes[frame_idx], dtype=np.float32, copy=True))
            cand_target = manifold.evaluate_geodesic_target(
                cands, t_w[row_i : row_i + 1].expand(2), self.scale, knot_slopes=cand_slopes
            )
            err_x = (cand_target.x_t - extras_w["x_t"][row_i : row_i + 1]).abs().amax(dim=(1, 2))
            err_u = (cand_target.target_velocity - extras_w["target_velocity"][row_i : row_i + 1]).abs().amax(dim=(1, 2))
            pick = int(torch.argmin(err_x + err_u).item())
            self.assertLess(float(err_x[pick]), 1e-6)
            self.assertLess(float(err_u[pick]), 1e-6)
            chosen_knots_list.append(cands[pick])
            chosen_slopes_list.append(cand_slopes[pick])

        cond_dim = obs_dict["observation.environment_state"].shape[1] + obs_dict["observation.history"].shape[1]
        net = FlowVelocityNet(
            position_dim=self.sim.n,
            obs_cond_dim=cond_dim,
            prediction_horizon=HORIZON,
            unet_dim=16,
            unet_dim_mults=(1, 2),
            num_inference_steps=3,
            position_scale=self.sim.position_scale,
        )
        policy = FlowPolicy(net, manifold, tracker=None, history_length=2, execution_horizon=1)
        with mock.patch.object(net, "sample_training_time", return_value=t_w):
            loss_worker = policy.compute_loss(obs_w, act_w, extras_w)
            loss_ref = policy.compute_loss(
                obs_w,
                act_w,
                {
                    "conditional_knots": torch.stack(chosen_knots_list),
                    "conditional_slopes": torch.stack(chosen_slopes_list),
                },
            )
        self.assertLess(float((loss_worker - loss_ref).detach().abs().item()), 1e-5)

    def test_geodesic_slope_cache_rebuilds_cleanly_after_mid_write_crash(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        def fake_slopes(knots_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            del scale
            return knots_t * 2.0

        raw2 = np.arange(2 * 9 * HORIZON * self.sim.n, dtype=np.float32).reshape(2, 9, HORIZON, self.sim.n)
        raw4 = np.arange(4 * 9 * HORIZON * self.sim.n, dtype=np.float32).reshape(4, 9, HORIZON, self.sim.n)
        valid2 = np.ones(2, dtype=bool)
        valid4 = np.ones(4, dtype=bool)

        # Case 1: knots.npy updated to 4 rows before meta.json (still recording num_frames=2).
        cache = GeodesicSlopeCache(root, "crash_knots", metadata={"tag": "c1"})
        cache.update(raw2, valid2, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        np.save(cache.knots_path, raw4)
        resumed = GeodesicSlopeCache(root, "crash_knots", metadata={"tag": "c1"})
        resumed.update(raw4, valid4, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(np.load(resumed.knots_path).shape, raw4.shape)
        assert resumed.slopes is not None
        self.assertEqual(resumed.slopes.shape, raw4.shape)
        np.testing.assert_allclose(np.load(resumed.knots_path), raw4, atol=1e-6)
        np.testing.assert_allclose(resumed.slopes, raw4 * 2.0, atol=1e-6)

        # Case 2: slopes.npy updated to 4 rows before meta.json (still recording num_frames=2).
        cache2 = GeodesicSlopeCache(root, "crash_slopes", metadata={"tag": "c2"})
        cache2.update(raw2, valid2, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        np.save(cache2.slopes_path, raw4 * 2.0)
        resumed2 = GeodesicSlopeCache(root, "crash_slopes", metadata={"tag": "c2"})
        resumed2.update(raw4, valid4, self.scale, already_normalized=True, compute_slopes=fake_slopes)
        self.assertEqual(np.load(resumed2.knots_path).shape, raw4.shape)
        assert resumed2.slopes is not None
        self.assertEqual(resumed2.slopes.shape, raw4.shape)
        np.testing.assert_allclose(resumed2.slopes, raw4 * 2.0, atol=1e-6)

    def test_geodesic_target_loader_releases_worker_iterator_on_mid_epoch_exception(self) -> None:
        knots, obs_dict = self._sample_knots_and_obs(3)
        manifold = ManifoldFactory.create_for_system(
            self.sim,
            trajectory_metric="sobolev_mass",
            sobolev_alpha=1.0,
            include_obstacles=True,
            geodesic_interpolation="pchip_cone",
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cache = GeodesicSlopeCache(root, "safe_pairs", metadata={"seed": 99, **manifold.cache_metadata()})
        slopes_path = cache.update(
            knots.numpy(),
            np.ones(len(knots), dtype=bool),
            self.scale,
            already_normalized=True,
            compute_slopes=manifold.precompute_geodesic_slopes,
        )
        spec = GeodesicTargetWorkerSpec(
            planner_config=dict(self.config),
            metric_config=dict(manifold.metric_config()),
            include_obstacles=True,
            position_scale=tuple(float(v) for v in self.sim.position_scale.tolist()),
            knots_path=cache.knots_path,
            slopes_path=slopes_path,
            is_conditional_samples=False,
        )
        actions = knots[:, -1] * self.scale.view(1, 1, self.sim.n)
        loader = GeodesicTargetLoader(
            obs_dict,
            actions,
            np.arange(len(knots), dtype=np.int64),
            spec,
            batch_size=1,
            seed=7,
            num_workers=2,
            prefetch_factor=1,
        )
        worker_iter_ref: weakref.ReferenceType[object] | None = None
        caught: RuntimeError | None = None
        try:
            it = iter(loader)
            next(it)
            assert it._worker_iter is not None
            worker_iter_ref = weakref.ref(it._worker_iter)
            raise RuntimeError("mid-epoch boom")
        except RuntimeError as exc:
            caught = exc
        finally:
            loader.close()
        self.assertIsNotNone(caught)
        assert worker_iter_ref is not None
        gc.collect()
        self.assertIsNone(worker_iter_ref())


if __name__ == "__main__":
    unittest.main()
