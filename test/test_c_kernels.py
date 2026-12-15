"""Equivalence and contract tests for C99 evaluation kernels and fused ``project_for_step``."""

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
from learning.manifolds.serial_chain_kernel import (
    eval_serial_chain_mass_matrix,
    eval_serial_chain_spheres,
    eval_serial_chain_tcp_kinematics,
)
from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from planning.config import load_and_validate_system_config
from systems.manifolds.sink_surface import SINK_WALL_THICKNESS, SinkSurface
from systems.manifolds.sink_surface_kernel import is_sink_kernel_available
from systems.manifolds.surface_model import SurfaceModel
from systems.system_factory import SystemFactory


class CKernelEquivalenceTests(unittest.TestCase):
    """Verify compiled C99 kernels match pure NumPy / PyTorch references to machine precision."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts/config/franka_sink_wipe_config.yaml"))
        cls.sim = SystemFactory.create(cfg["system"], cfg)
        cls.scale = torch.as_tensor(cls.sim.position_scale, dtype=torch.float64)
        cls.base_manifold = ManifoldFactory.create_for_system(
            cls.sim, trajectory_metric="sobolev_mass", include_obstacles=False
        )
        cls.obs_manifold = ManifoldFactory.create_for_system(
            cls.sim, trajectory_metric="sobolev_mass", include_obstacles=True
        )
        cls.rng = np.random.default_rng(123)

    def test_sink_surface_equality_and_jacobian_matches_numpy_reference(self) -> None:
        if not is_sink_kernel_available():
            self.skipTest("C compiler unavailable for C99 kernel.")
        kin = TorchSerialChainKinematics(self.sim.model, self.sim.tcp_id)
        for p_exp in (2.0, 3.5, 4.0):
            sink = SinkSurface(
                center=np.array([0.45, 0.0, 0.35]),
                radii=np.array([0.22, 0.28, 0.16]),
                exponent=p_exp,
                rim_margin=0.04,
                standoff_distance=0.05,
                surface_tolerance=0.005,
                max_tilt_angle=0.15,
                sphere_margin=0.005,
            )
            q = np.array([sample_initial_state(self.sim, i)[: self.sim.n] for i in range(10)])
            q = np.concatenate([q, q + self.rng.normal(scale=0.15, size=q.shape)], axis=0)
            q_t = torch.from_numpy(q)
            with torch.enable_grad():
                q_g = q_t.clone().requires_grad_(False)
                pos, rot, j_pos, j_z = kin.tcp_kinematics(q_g)
            h_c, j_c = sink.compute_equality_constraint_and_jacobian(
                pos.numpy(), rot.numpy(), j_pos.numpy(), j_z.numpy(), xp=np
            )
            h_ref, j_ref = SurfaceModel.compute_equality_constraint_and_jacobian(
                sink, pos.numpy(), rot.numpy(), j_pos.numpy(), j_z.numpy(), xp=np
            )
            np.testing.assert_allclose(h_c, h_ref, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(j_c, j_ref, atol=1e-12, rtol=1e-12)

    def test_sink_surface_body_clearance_and_normal_matches_numpy_reference(self) -> None:
        if not is_sink_kernel_available():
            self.skipTest("C compiler unavailable for C99 kernel.")
        sink = self.sim.surface
        assert isinstance(sink, SinkSurface)
        pts = sink.center[None, :] + self.rng.uniform(
            low=[-0.35, -0.4, -0.25], high=[0.35, 0.4, 0.25], size=(240, 3)
        )
        pts = pts.reshape(15, 16, 3)
        cutoff = self.rng.uniform(0.02, 0.15, size=(1, 16))
        c_c, n_c = sink.compute_body_clearance_and_normal(pts, cutoff_distance=cutoff)

        # Evaluate pure NumPy fallback directly via class method helper logic.
        pts_flat = pts.reshape(-1, 3)
        # Recompute pure NumPy without cutoff and compare exact interior/exterior points.
        c_full_c, n_full_c = sink.compute_body_clearance_and_normal(pts_flat)
        above = pts_flat[:, 2] > sink.center[2]
        below = ~above
        c_ref = np.empty(len(pts_flat), dtype=float)
        n_ref = np.empty_like(pts_flat)
        d_in, n_in = sink.compute_signed_distance_and_normal(pts_flat[below])
        d_out = -d_in
        outer = d_out > 0.5 * SINK_WALL_THICKNESS
        c_ref[below] = np.where(outer, d_out - SINK_WALL_THICKNESS, d_in)
        n_ref[below] = np.where(outer[..., None], -n_in, n_in)

        ab_pts = pts_flat[above]
        y_rim_xy, e_out_xy = sink._closest_rim_point(ab_pts[:, :2])
        s_xy = np.sum((ab_pts[:, :2] - y_rim_xy) * e_out_xy, axis=-1)
        y_rim = np.empty_like(ab_pts)
        y_rim[:, :2] = y_rim_xy + np.clip(s_xy, 0.0, SINK_WALL_THICKNESS)[:, None] * e_out_xy
        y_rim[:, 2] = sink.center[2]
        nearest = y_rim.copy()
        over_op = s_xy < 0.0
        y_floor = sink._nearest_floor_point(ab_pts[over_op])
        nearer = np.linalg.norm(ab_pts[over_op] - y_floor, axis=-1) < np.linalg.norm(
            ab_pts[over_op] - y_rim[over_op], axis=-1
        )
        nearest[over_op] = np.where(nearer[:, None], y_floor, y_rim[over_op])
        diff = ab_pts - nearest
        dist = np.linalg.norm(diff, axis=-1)
        c_ref[above] = dist
        n_ref[above] = diff / np.maximum(dist, 1e-12)[:, None]

        np.testing.assert_allclose(c_full_c, c_ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(n_full_c, n_ref, atol=1e-12, rtol=1e-12)
        self.assertEqual(c_c.shape, (15, 16))
        self.assertEqual(n_c.shape, (15, 16, 3))

    def test_serial_chain_c_kernels_match_torch_reference(self) -> None:
        kin = TorchSerialChainKinematics(self.sim.model, self.sim.tcp_id)
        inertia = TorchSerialChainInertia(self.sim.model)
        q_np = np.stack([sample_initial_state(self.sim, i)[: self.sim.n] for i in range(6)]).reshape(2, 3, self.sim.n)
        q_t = torch.from_numpy(q_np)

        with torch.enable_grad():
            pos_ref, rot_ref, jp_ref, jz_ref = kin.tcp_kinematics(q_t)
            m_ref = inertia.compute_mass_matrix(q_t)

        c_kin = eval_serial_chain_tcp_kinematics(
            q_np, kin._jt_r_f64, kin._jt_t_f64, kin._tcp_r_f64, kin._tcp_t_f64, kin._axes_i32, kin._idx_q_i32
        )
        c_mass = eval_serial_chain_mass_matrix(
            q_np, inertia._jt_r_f64, inertia._jt_t_f64, inertia._axes_i32, inertia._idx_q_i32,
            inertia._masses_c, inertia._levers_c, inertia._inertias_c, inertia._armature_c,
        )
        if c_kin is None or c_mass is None:
            self.skipTest("C compiler unavailable for C99 kernel.")
        np.testing.assert_allclose(c_kin[0], pos_ref.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(c_kin[1], rot_ref.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(c_kin[2], jp_ref.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(c_kin[3], jz_ref.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(c_mass, m_ref.numpy(), atol=1e-12, rtol=1e-12)

        clr = self.obs_manifold.clearance_model
        q_2d = q_np.reshape(-1, self.sim.n)
        with torch.no_grad():
            jt_r, jt_t, axes_i32, idx_q_i32 = kin.c_kernel_arrays()
            c_sph = eval_serial_chain_spheres(
                q_2d, jt_r, jt_t, axes_i32, idx_q_i32,
                clr._sphere_parent_i32, clr._sphere_local_f64, with_jacobian=True,
            )
            assert c_sph is not None and c_sph[1] is not None
            origins, rots, axes = kin.joint_frames_and_axes(torch.from_numpy(q_2d))
            o_s = origins[:, clr._sphere_parent_idx, :]
            r_s = rots[:, clr._sphere_parent_idx, :, :]
            c_ref = o_s + torch.einsum("bsij,sj->bsi", r_s, clr._sphere_local_centers)
            rel = c_ref.unsqueeze(-2) - origins.unsqueeze(-3)
            j_ref = (torch.linalg.cross(axes.unsqueeze(-3).expand_as(rel), rel, dim=-1) * clr._sphere_ancestor_mask).transpose(-1, -2)
        np.testing.assert_allclose(c_sph[0], c_ref.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(c_sph[1], j_ref.numpy(), atol=1e-12, rtol=1e-12)

    def test_project_for_step_matches_separate_project_and_cone(self) -> None:
        q_seed = torch.as_tensor(sample_initial_state(self.sim, 10000)[: self.sim.n], dtype=torch.float64)
        q_chunk = (q_seed / self.scale).unsqueeze(0).unsqueeze(0).expand(1, 16, self.sim.n).clone()
        q_pert = q_chunk + 0.04 * torch.randn(q_chunk.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
        v_raw = torch.randn(q_chunk.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(9))

        for manifold in (self.base_manifold, self.obs_manifold):
            for dtype in (torch.float64, torch.float32):
                q_in = q_pert.to(dtype=dtype)
                v_in = v_raw.to(dtype=dtype)
                x_sep = manifold.project(q_in, self.scale, tol=1e-6)
                v_sep = manifold.project_tangent_cone(x_sep, v_in, self.scale)
                x_fused, proj_cone = manifold.project_for_step(q_in, self.scale, tol=1e-6)
                v_fused = proj_cone(v_in)
                atol = 1e-11 if dtype == torch.float64 else 1e-5
                torch.testing.assert_close(x_fused, x_sep, atol=atol, rtol=atol)
                torch.testing.assert_close(v_fused, v_sep, atol=atol, rtol=atol)


if __name__ == "__main__":
    unittest.main()
