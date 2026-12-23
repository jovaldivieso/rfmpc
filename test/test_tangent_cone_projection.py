"""Mathematical property tests for tangent-cone projection and batched nonnegative QP solving."""

from __future__ import annotations

import itertools
import math
import os
import sys
import unittest

import numpy as np
import scipy.optimize
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.manifolds.manifold_factory import ManifoldFactory
from learning.manifolds.manifold_tangent_projector import (
    PROJECTION_BOUND_EPS,
    ManifoldTangentProjector,
    assemble_block_jacobian,
)
from learning.manifolds.nonnegative_quadratic_program import (
    NNLS_BLOCKED_RESIDUAL_TOL_FLOAT32,
    NNLS_BLOCKED_RESIDUAL_TOL_FLOAT64,
    solve_nonnegative_quadratic_program,
)
from learning.manifolds.trajectory_metric import METRIC_NAMES, CholeskyMetricFactor
from planning.config import load_and_validate_system_config
from systems.franka.franka_model import Q_READY
from systems.system_factory import SystemFactory


class TangentConeProjectionTests(unittest.TestCase):
    """Verify KKT optimality, exhaustive-subset optimality, broadcast handling, and finite termination."""

    @classmethod
    def setUpClass(cls) -> None:
        raw_cfg = load_and_validate_system_config("scripts/config/franka_sink_wipe_config.yaml")
        cls.sim = SystemFactory.create(raw_cfg["system"], raw_cfg)
        cls.scale = torch.as_tensor(cls.sim.position_scale, dtype=torch.float64)
        cls.lo_norm = torch.as_tensor(cls.sim.state_lower_bounds[: cls.sim.n], dtype=torch.float64) / cls.scale
        cls.hi_norm = torch.as_tensor(cls.sim.state_upper_bounds[: cls.sim.n], dtype=torch.float64) / cls.scale
        cls.manifolds = {
            name: ManifoldFactory.create_for_system(cls.sim, trajectory_metric=name, sobolev_alpha=1.5)
            for name in METRIC_NAMES
        }
        q_seed = torch.as_tensor(cls.sim.goal_configuration(cls.sim.goal, Q_READY), dtype=torch.float64)
        cls.q_on_single = cls.manifolds["euclidean"].project((q_seed / cls.scale).unsqueeze(0), cls.scale)[0]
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

    def test_tangent_cone_kkt_optimality_across_metrics_and_layouts(self) -> None:
        rng = torch.Generator().manual_seed(101)
        n = self.sim.n

        def assert_kkt(
            w: torch.Tensor,
            v: torch.Tensor,
            j_mat: torch.Tensor,
            at_lo: torch.Tensor,
            at_hi: torch.Tensor,
            factor,
            msg: str,
        ) -> None:
            eq_res = float((j_mat @ w).abs().max().item())
            self.assertLess(eq_res, 1e-9, msg=msg)
            cand = at_lo | at_hi
            sign = torch.where(at_lo, 1.0, -1.0).to(torch.float64)
            if bool(cand.any()):
                self.assertGreaterEqual(float((sign[cand] * w[cand]).min().item()), -1e-10, msg=msg)
            g_diff = factor.apply((w - v).unsqueeze(0))[0]
            non_binding = ~cand | (w.abs() > 1e-11)
            self.assertTrue(bool(non_binding.any()), msg=msg)
            lam = torch.linalg.lstsq(j_mat[:, non_binding].T, -g_diff[non_binding]).solution
            r = g_diff + j_mat.T @ lam
            self.assertLess(float(r[non_binding].abs().max().item()), 1e-8, msg=msg)
            if bool(cand.any()):
                mu = sign[cand] * r[cand]
                self.assertGreaterEqual(float(mu.min().item()), -1e-8, msg=msg)
                self.assertLess(float((mu * (sign[cand] * w[cand])).abs().max().item()), 1e-9, msg=msg)

        q_step = self.q_on_single.unsqueeze(0).expand(6, n).clone()
        lo_t = self.lo_norm.clone()
        hi_t = self.hi_norm.clone()
        lo_t[0] = q_step[0, 0]
        hi_t[2] = q_step[0, 2]
        lo_t[4] = q_step[0, 4]
        _, j_h = self.manifolds["euclidean"].compute_constraint_and_jacobian(q_step * self.scale)
        j_t = j_h * self.scale
        v_step = torch.randn(6, n, generator=rng, dtype=torch.float64)
        at_lo_s = q_step[0] <= lo_t + PROJECTION_BOUND_EPS
        at_hi_s = (q_step[0] >= hi_t - PROJECTION_BOUND_EPS) & (~at_lo_s)
        for name in METRIC_NAMES:
            manifold = self.manifolds[name]
            factor = manifold.metric.evaluate_work_factor(q_step, self.scale, coupled=False)
            w = manifold.tangent_projector.project_tangent_cone(q_step, j_t, v_step, lo_t, hi_t, metric_factor=factor)
            for i in range(6):
                fi = factor if factor.is_shared else factor.select(torch.tensor([i]))
                assert_kkt(w[i], v_step[i], j_t[i], at_lo_s, at_hi_s, fi, f"{name}[{i}]")

        q_c = self.chunk_on[:1].clone()
        q_c[0, 0, 1] = self.lo_norm[1]
        q_c[0, 1, 4] = self.hi_norm[4]
        q_c[0, 2, 6] = self.lo_norm[6]
        q_c[0, 3, 2] = self.hi_norm[2]
        _, j_ch = self.manifolds["sobolev_mass"].compute_constraint_and_jacobian(q_c * self.scale)
        j_ct = assemble_block_jacobian(j_ch * self.scale)
        v_c = torch.randn_like(q_c)
        at_lo_c = (q_c <= self.lo_norm.view(1, 1, n) + PROJECTION_BOUND_EPS).reshape(-1)
        at_hi_c = ((q_c >= self.hi_norm.view(1, 1, n) - PROJECTION_BOUND_EPS).reshape(-1)) & (~at_lo_c)
        for name in ("sobolev", "sobolev_mass"):
            manifold = self.manifolds[name]
            factor_c = manifold.metric.evaluate_work_factor(q_c, self.scale, coupled=True)
            w_c = manifold.tangent_projector.project_tangent_cone(
                q_c, j_ct, v_c, self.lo_norm, self.hi_norm, metric_factor=factor_c
            )
            assert_kkt(w_c.reshape(-1), v_c.reshape(-1), j_ct[0], at_lo_c, at_hi_c, factor_c, f"coupled_{name}")

        a_rand = torch.randn(4, 7, 7, generator=rng, dtype=torch.float64)
        g_rand = a_rand @ a_rand.transpose(-1, -2) / 7.0 + 0.1 * torch.eye(7, dtype=torch.float64)
        factor_r = CholeskyMetricFactor.from_matrix(0.5 * (g_rand + g_rand.transpose(-1, -2)))
        j_r = torch.randn(4, 2, 7, generator=rng, dtype=torch.float64)
        v_r = torch.randn(4, 7, generator=rng, dtype=torch.float64)
        lo_r, hi_r = -torch.ones(7, dtype=torch.float64), torch.ones(7, dtype=torch.float64)
        q_r = torch.tensor([[-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64).expand(4, 7).clone()
        proj_r = ManifoldTangentProjector(2)
        w_r = proj_r.project_tangent_cone(q_r, j_r, v_r, lo_r, hi_r, metric_factor=factor_r)
        at_lo_r = q_r[0] <= lo_r + PROJECTION_BOUND_EPS
        at_hi_r = (q_r[0] >= hi_r - PROJECTION_BOUND_EPS) & (~at_lo_r)
        for i in range(4):
            assert_kkt(w_r[i], v_r[i], j_r[i], at_lo_r, at_hi_r, factor_r.select(torch.tensor([i])), f"rand_spd[{i}]")

    def test_tangent_cone_matches_exhaustive_subset_enumeration(self) -> None:
        rng = torch.Generator().manual_seed(202)
        cases = []
        q_base = self.q_on_single.unsqueeze(0).clone()
        lo_t = self.lo_norm.clone()
        hi_t = self.hi_norm.clone()
        lo_t[0] = q_base[0, 0]
        hi_t[2] = q_base[0, 2]
        lo_t[4] = q_base[0, 4]
        hi_t[5] = q_base[0, 5]
        _, j_h = self.manifolds["euclidean"].compute_constraint_and_jacobian(q_base * self.scale)
        j_t = j_h * self.scale
        for name in ("euclidean", "sobolev", "mass_matrix"):
            mf = self.manifolds[name].metric.evaluate_work_factor(q_base, self.scale, coupled=False)
            cases.append((name, q_base, j_t, lo_t, hi_t, mf, 3, False))

        q_c = self.chunk_on[:1].clone()
        q_c[0, 0, 1] = self.lo_norm[1]
        q_c[0, 1, 4] = self.hi_norm[4]
        q_c[0, 2, 6] = self.lo_norm[6]
        q_c[0, 3, 2] = self.hi_norm[2]
        _, j_ch = self.manifolds["sobolev_mass"].compute_constraint_and_jacobian(q_c * self.scale)
        j_ct = assemble_block_jacobian(j_ch * self.scale)
        mf_c = self.manifolds["sobolev_mass"].metric.evaluate_work_factor(q_c, self.scale, coupled=True)
        cases.append(("coupled_sobolev_mass", q_c, j_ct, self.lo_norm, self.hi_norm, mf_c, 12, True))

        a_r = torch.randn(1, 7, 7, generator=rng, dtype=torch.float64)
        g_r = a_r @ a_r.transpose(-1, -2) / 7.0 + 0.05 * torch.eye(7, dtype=torch.float64)
        mf_r = CholeskyMetricFactor.from_matrix(0.5 * (g_r + g_r.transpose(-1, -2)))
        q_r = torch.tensor([[-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        j_r = torch.randn(1, 2, 7, generator=rng, dtype=torch.float64)
        cases.append(("rand_spd", q_r, j_r, -torch.ones(7, dtype=torch.float64), torch.ones(7, dtype=torch.float64), mf_r, 2, False))

        for name, q_in, j_in, lo_in, hi_in, factor, m_eff, is_coupled in cases:
            proj = ManifoldTangentProjector(m_eff)
            d_dim = j_in.shape[-1]
            q_flat = q_in.reshape(1, d_dim)
            lo_flat = lo_in.view(1, 1, -1).expand(1, q_in.shape[1], -1).reshape(1, d_dim) if is_coupled else lo_in.view(1, d_dim)
            hi_flat = hi_in.view(1, 1, -1).expand(1, q_in.shape[1], -1).reshape(1, d_dim) if is_coupled else hi_in.view(1, d_dim)
            at_lo = q_flat[0] <= lo_flat[0] + PROJECTION_BOUND_EPS
            at_hi = (q_flat[0] >= hi_flat[0] - PROJECTION_BOUND_EPS) & (~at_lo)
            cand_indices = (at_lo | at_hi).nonzero(as_tuple=False).squeeze(-1).tolist()
            eye_m = torch.eye(m_eff, dtype=torch.float64)

            for trial in range(5):
                v_in = torch.randn(q_in.shape, generator=rng, dtype=torch.float64)
                v_flat = v_in.reshape(1, d_dim)
                w_actual = proj.project_tangent_cone(q_in, j_in, v_in, lo_in, hi_in, metric_factor=factor).reshape(d_dim)

                best_dist = float("inf")
                best_w = None
                for bits in itertools.product((False, True), repeat=len(cand_indices)):
                    held = torch.zeros(1, d_dim, dtype=torch.bool)
                    for idx_c, is_held in zip(cand_indices, bits):
                        if is_held:
                            held[0, idx_c] = True
                    w_cand, _ = proj.project_free_tangent(j_in, held, v_flat, eye_m, metric_factor=factor)
                    w_c = w_cand[0]
                    ok_lo = (w_c[at_lo] >= -1e-10).all() if bool(at_lo.any()) else True
                    ok_hi = (w_c[at_hi] <= 1e-10).all() if bool(at_hi.any()) else True
                    if ok_lo and ok_hi:
                        diff = (w_c - v_flat[0]).unsqueeze(0)
                        dist = float((diff[0] @ factor.apply(diff)[0]).item())
                        if dist < best_dist:
                            best_dist = dist
                            best_w = w_c
                assert best_w is not None
                self.assertLess(float((w_actual - best_w).abs().max().item()), 1e-9, msg=f"{name}[{trial}]")

    def test_tangent_cone_no_bounds_matches_tangent_projection(self) -> None:
        torch.manual_seed(303)
        v = torch.randn_like(self.chunk_on)
        for name, manifold in self.manifolds.items():
            w_tan = manifold.project_tangent(self.chunk_on, v, self.scale)
            w_cone = manifold.project_tangent_cone(self.chunk_on, v, self.scale)
            self.assertLess(float((w_cone - w_tan).abs().max().item()), 1e-12, msg=name)

    def test_tangent_cone_projection_identities_and_moreau_decomposition(self) -> None:
        rng = torch.Generator().manual_seed(404)
        q_c = self.chunk_on[:1].clone()
        q_c[0, 0, 1] = self.lo_norm[1]
        q_c[0, 1, 4] = self.hi_norm[4]
        q_c[0, 2, 6] = self.lo_norm[6]
        _, j_ch = self.manifolds["euclidean"].compute_constraint_and_jacobian(q_c * self.scale)
        j_blocks = j_ch * self.scale

        for name in METRIC_NAMES:
            manifold = self.manifolds[name]
            coupled = manifold.metric.is_temporally_coupled
            j_eff = assemble_block_jacobian(j_blocks) if coupled else j_blocks
            factor = manifold.metric.evaluate_work_factor(q_c, self.scale, coupled=coupled)
            v = torch.randn(q_c.shape, generator=rng, dtype=torch.float64)
            pv = manifold.tangent_projector.project_tangent_cone(
                q_c, j_eff, v, self.lo_norm, self.hi_norm, metric_factor=factor
            )
            ppv = manifold.tangent_projector.project_tangent_cone(
                q_c, j_eff, pv, self.lo_norm, self.hi_norm, metric_factor=factor
            )
            self.assertLess(float((ppv - pv).abs().max().item()), 1e-10, msg=name)

            res = v - pv
            if coupled:
                g_res = factor.apply(res.reshape(1, -1))
                ortho = float((pv.reshape(1, -1) * g_res).sum().item())
            else:
                g_res = factor.apply(res)
                ortho = float((pv * g_res).sum().item())
            self.assertLess(abs(ortho), 1e-9, msg=name)

            for _ in range(5):
                w_raw = torch.randn(q_c.shape, generator=rng, dtype=torch.float64)
                w_cone = manifold.tangent_projector.project_tangent_cone(
                    q_c, j_eff, w_raw, self.lo_norm, self.hi_norm, metric_factor=factor
                )
                if coupled:
                    vi_val = float((w_cone.reshape(1, -1) * g_res).sum().item())
                else:
                    vi_val = float((w_cone * g_res).sum().item())
                self.assertLessEqual(vi_val, 1e-9, msg=name)

    def test_tangent_cone_mixed_k_batch_matches_single_and_unbatched(self) -> None:
        rng = torch.Generator().manual_seed(505)
        n = self.sim.n
        q_batch = self.q_on_single.unsqueeze(0).expand(6, n).clone()
        q_batch[1, 0] = self.lo_norm[0]
        q_batch[2, 0] = self.lo_norm[0]
        q_batch[3, 0] = self.lo_norm[0]
        q_batch[3, 2] = self.hi_norm[2]
        q_batch[4, 0] = self.lo_norm[0]
        q_batch[4, 2] = self.hi_norm[2]
        q_batch[4, 4] = self.lo_norm[4]
        q_batch[5, 0] = self.lo_norm[0]
        q_batch[5, 2] = self.hi_norm[2]
        q_batch[5, 4] = self.lo_norm[4]
        q_batch[5, 5] = self.hi_norm[5]
        _, j_h = self.manifolds["mass_matrix"].compute_constraint_and_jacobian(q_batch * self.scale)
        j_t = j_h * self.scale
        v_batch = torch.randn(6, n, generator=rng, dtype=torch.float64)
        proj = ManifoldTangentProjector(3)
        factor = self.manifolds["mass_matrix"].metric.evaluate_work_factor(q_batch, self.scale, coupled=False)
        u0_1 = self.manifolds["mass_matrix"].project_tangent(q_batch[1:2], v_batch[1:2], self.scale)[0]
        if float(u0_1[0].item()) < 0.0:
            v_batch[1] = -v_batch[1]

        w_batched = proj.project_tangent_cone(q_batch, j_t, v_batch, self.lo_norm, self.hi_norm, metric_factor=factor)
        for i in range(6):
            fi = factor.select(torch.tensor([i]))
            w_single = proj.project_tangent_cone(
                q_batch[i : i + 1], j_t[i : i + 1], v_batch[i : i + 1], self.lo_norm, self.hi_norm, metric_factor=fi
            )[0]
            self.assertLess(float((w_batched[i] - w_single).abs().max().item()), 1e-11, msg=f"batch[{i}]")
            fi_unb = type(fi)(fi.raw_matrix()[0], fi.cholesky[0], shared=False)
            w_unb = proj.project_tangent_cone(
                q_batch[i], j_t[i], v_batch[i], self.lo_norm, self.hi_norm, metric_factor=fi_unb
            )
            self.assertEqual(w_unb.shape, (n,))
            self.assertLess(float((w_batched[i] - w_unb).abs().max().item()), 1e-11, msg=f"unbatched[{i}]")

    def test_tangent_cone_broadcast_metric_factor_and_incompatible_shape_error(self) -> None:
        rng = torch.Generator().manual_seed(707)
        batch, knots, d_dim = 3, 4, self.sim.n
        q_bk = self.q_on_single.view(1, 1, d_dim).expand(batch, knots, d_dim).clone()
        q_bk[0, 1, 0] = self.lo_norm[0]
        q_bk[0, 3, 2] = self.hi_norm[2]
        q_bk[2, 0, 4] = self.lo_norm[4]
        q_bk[2, 2, 1] = self.hi_norm[1]
        _, j_h = self.manifolds["euclidean"].compute_constraint_and_jacobian(q_bk * self.scale)
        j_bk = j_h * self.scale
        v_bk = torch.randn(batch, knots, d_dim, generator=rng, dtype=torch.float64)

        a_b = torch.randn(batch, 1, d_dim, d_dim, generator=rng, dtype=torch.float64)
        g_b = a_b @ a_b.transpose(-1, -2) / d_dim + 0.1 * torch.eye(d_dim, dtype=torch.float64)
        factor_b = CholeskyMetricFactor.from_matrix(0.5 * (g_b + g_b.transpose(-1, -2)))

        proj = ManifoldTangentProjector(3)
        w_batched = proj.project_tangent_cone(q_bk, j_bk, v_bk, self.lo_norm, self.hi_norm, metric_factor=factor_b)
        for b in range(batch):
            f_single = CholeskyMetricFactor(factor_b.matrix[b, 0], factor_b.cholesky[b, 0], shared=False)
            for k in range(knots):
                w_single = proj.project_tangent_cone(
                    q_bk[b, k], j_bk[b, k], v_bk[b, k], self.lo_norm, self.hi_norm, metric_factor=f_single
                )
                self.assertLess(
                    float((w_batched[b, k] - w_single).abs().max().item()), 1e-11, msg=f"({b},{k})"
                )

        a_bad = torch.randn(batch, 2, d_dim, d_dim, generator=rng, dtype=torch.float64)
        g_bad = a_bad @ a_bad.transpose(-1, -2) / d_dim + 0.1 * torch.eye(d_dim, dtype=torch.float64)
        factor_bad = CholeskyMetricFactor.from_matrix(0.5 * (g_bad + g_bad.transpose(-1, -2)))
        with self.assertRaises(ValueError):
            proj.project_tangent_cone(q_bk, j_bk, v_bk, self.lo_norm, self.hi_norm, metric_factor=factor_bad)

    def test_solve_nonnegative_quadratic_program_kkt_and_scipy_nnls_agreement(self) -> None:
        rng = torch.Generator().manual_seed(606)
        batch, k_dim = 20, 6
        a_r = torch.randn(batch, k_dim, k_dim, generator=rng, dtype=torch.float64)
        s_mat = a_r @ a_r.transpose(-1, -2) / k_dim + 0.05 * torch.eye(k_dim, dtype=torch.float64)
        s_mat = 0.5 * (s_mat + s_mat.transpose(-1, -2))
        a_vec = torch.randn(batch, k_dim, generator=rng, dtype=torch.float64)
        valid = torch.ones(batch, k_dim, dtype=torch.bool)
        for i in range(batch):
            active_k = i % (k_dim + 1)
            valid[i, active_k:] = False

        mu = solve_nonnegative_quadratic_program(s_mat, a_vec, valid_mask=valid)
        self.assertEqual(mu.shape, (batch, k_dim))
        self.assertTrue(bool((mu[~valid] == 0.0).all()))
        self.assertTrue(bool((mu >= 0.0).all()))
        for i in range(batch):
            idx = valid[i].nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            s_i = s_mat[i][idx][:, idx]
            a_i = a_vec[i][idx]
            mu_i = mu[i][idx]
            grad_i = s_i @ mu_i + a_i
            self.assertGreaterEqual(float(grad_i.min().item()), -1e-10, msg=f"dual[{i}]")
            self.assertLess(float((mu_i * grad_i).abs().max().item()), 1e-10, msg=f"comp[{i}]")

            r_chol = np.linalg.cholesky(s_i.numpy()).T
            rhs_nnls = -np.linalg.solve(r_chol.T, a_i.numpy())
            mu_ref, _ = scipy.optimize.nnls(r_chol, rhs_nnls)
            np.testing.assert_allclose(mu_i.numpy(), mu_ref, atol=1e-9, rtol=1e-9)

        mu_32 = solve_nonnegative_quadratic_program(s_mat.to(torch.float32), a_vec.to(torch.float32), valid_mask=valid)
        self.assertEqual(mu_32.dtype, torch.float32)
        self.assertTrue(bool((mu_32[~valid] == 0.0).all()))
        self.assertTrue(bool((mu_32 >= 0.0).all()))
        for i in range(batch):
            idx = valid[i].nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            grad_32 = s_mat[i][idx][:, idx].to(torch.float32) @ mu_32[i][idx] + a_vec[i][idx].to(torch.float32)
            self.assertGreaterEqual(float(grad_32.min().item()), -1e-4, msg=f"f32_dual[{i}]")
            self.assertLess(float((mu_32[i][idx] * grad_32).abs().max().item()), 1e-4, msg=f"f32_comp[{i}]")

        empty = solve_nonnegative_quadratic_program(
            torch.zeros((3, 0, 0), dtype=torch.float64), torch.zeros((3, 0), dtype=torch.float64)
        )
        self.assertEqual(empty.shape, (3, 0))

    def test_tangent_cone_and_nnls_nearly_degenerate_licq_terminates(self) -> None:
        # Direct nearly degenerate S where adding index 1 gives z_1 <= 0 (previously cycled to cap)
        s_deg = torch.tensor([[[1.0, 0.5], [0.5, 0.25 - 1e-13]]], dtype=torch.float64)
        a_deg = torch.tensor([[-2.0, -1.0 - 1e-8]], dtype=torch.float64)
        mu_deg = solve_nonnegative_quadratic_program(s_deg, a_deg)
        self.assertTrue(bool(torch.isfinite(mu_deg).all()))
        self.assertTrue(bool((mu_deg >= 0.0).all()))
        grad_deg = s_deg[0] @ mu_deg[0] + a_deg[0]
        deg_tol = NNLS_BLOCKED_RESIDUAL_TOL_FLOAT64 * float(a_deg.abs().max().clamp(min=1.0).item())
        self.assertLessEqual(float((-grad_deg).max().item()), deg_tol)
        self.assertLess(float((mu_deg[0] * grad_deg).abs().max().item()), 1e-10)
        self.assertAlmostEqual(float(mu_deg[0, 0].item()), 2.0, places=9)
        self.assertEqual(float(mu_deg[0, 1].item()), 0.0)

        # Near-LICQ float32 case with active bounds nearly dependent on row of J (previously hit outer cap)
        th = 0.37
        j_cap = torch.tensor([[[math.cos(th), -math.sin(th), 1e-6, 0.0]]], dtype=torch.float32)
        q_cap = torch.tensor([[-1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        lo_4 = -torch.ones(4, dtype=torch.float32)
        hi_4 = torch.ones(4, dtype=torch.float32)
        v_cap = torch.tensor([[-2.0, 1.0, 100.0, 0.0]], dtype=torch.float32)
        w_cap = ManifoldTangentProjector(1).project_tangent_cone(q_cap, j_cap, v_cap, lo_4, hi_4)
        self.assertTrue(bool(torch.isfinite(w_cap).all()))
        # float32 near-LICQ residual scales with ||v_cap|| (100.0) * j_eps (1e-6) ≈ 1.1e-4
        cap_tol = 2e-6 * float(v_cap.abs().max().item())
        self.assertLess(float((j_cap[0] @ w_cap[0]).abs().max().item()), cap_tol)
        self.assertGreaterEqual(float(w_cap[0, 0].item()), -cap_tol)
        self.assertLessEqual(float(w_cap[0, 1].item()), cap_tol)

        # Near-LICQ float32 case that previously raised LinAlgError on a singular passive subsystem
        j_sing = torch.tensor([[[1.0, 1e-4, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]], dtype=torch.float32)
        q_sing = torch.tensor([[-1.0, 0.0, -1.0, 0.0]], dtype=torch.float32)
        v_sing = torch.tensor([[-1.0, 0.5, -1.0, 0.5]], dtype=torch.float32)
        w_sing = ManifoldTangentProjector(2).project_tangent_cone(q_sing, j_sing, v_sing, lo_4, hi_4)
        self.assertTrue(bool(torch.isfinite(w_sing).all()))
        self.assertLess(float((j_sing[0] @ w_sing[0]).abs().max().item()), 1e-4)
        self.assertGreaterEqual(float(w_sing[0, 0].item()), -1e-4)
        self.assertGreaterEqual(float(w_sing[0, 2].item()), -1e-4)

    def test_nnls_raises_on_licq_failure_with_large_skipped_residual(self) -> None:
        for dtype in (torch.float64, torch.float32):
            s_psd = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=dtype)
            a_vec = torch.tensor([[0.0, -1.0]], dtype=dtype)
            with self.assertRaises(RuntimeError) as ctx:
                solve_nonnegative_quadratic_program(s_psd, a_vec)
            msg = str(ctx.exception)
            self.assertIn("batch item 0", msg)
            self.assertIn("index 1", msg)
            self.assertIn("k=2", msg)
            self.assertIn("LICQ", msg)

    def test_nnls_accepts_skipped_index_with_numerically_zero_residual(self) -> None:
        cases = (
            (torch.float64, -1e-9, NNLS_BLOCKED_RESIDUAL_TOL_FLOAT64, 1e-10),
            (torch.float32, -1e-4, NNLS_BLOCKED_RESIDUAL_TOL_FLOAT32, 1e-5),
        )
        for dtype, a1, blocked_tol, comp_tol in cases:
            s_psd = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=dtype)
            a_vec = torch.tensor([[-1.0, a1]], dtype=dtype)
            mu = solve_nonnegative_quadratic_program(s_psd, a_vec)
            self.assertTrue(bool(torch.isfinite(mu).all()))
            self.assertTrue(bool((mu >= 0.0).all()))
            self.assertAlmostEqual(float(mu[0, 0].item()), 1.0, places=5)
            self.assertEqual(float(mu[0, 1].item()), 0.0)
            grad = s_psd[0] @ mu[0] + a_vec[0]
            tol_scaled = blocked_tol * float(a_vec.abs().max().clamp(min=1.0).item())
            self.assertLessEqual(float((-grad).max().item()), tol_scaled)
            self.assertLess(float((mu[0] * grad).abs().max().item()), comp_tol)

    def test_nnls_scale_invariance_across_cost_magnitudes(self) -> None:
        rng = torch.Generator().manual_seed(808)
        batch, k_dim = 16, 6
        a_r = torch.randn(batch, k_dim, k_dim, generator=rng, dtype=torch.float64)
        s_mat = a_r @ a_r.transpose(-1, -2) / k_dim + 0.05 * torch.eye(k_dim, dtype=torch.float64)
        s_mat = 0.5 * (s_mat + s_mat.transpose(-1, -2))
        a_vec = torch.randn(batch, k_dim, generator=rng, dtype=torch.float64)

        mu_ref = solve_nonnegative_quadratic_program(s_mat, a_vec)
        binding_ref = mu_ref > 0.0
        for c in (1e-3, 1.0, 1e3):
            scale = c * c
            mu_scaled = solve_nonnegative_quadratic_program(scale * s_mat, scale * a_vec)
            self.assertLess(float((mu_scaled - mu_ref).abs().max().item()), 1e-8, msg=f"c={c}")
            self.assertTrue(bool(torch.equal(mu_scaled > 0.0, binding_ref)), msg=f"binding c={c}")


if __name__ == "__main__":
    unittest.main()
