"""Cautious vector-transported Riemannian L-BFGS preconditioned by block-tridiagonal Gauss--Newton PCG."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from learning.manifolds.trajectory_metric import MetricFactor

GEODESIC_GN_CG_ITERS = 8  # PCG iterations on the coupled block-tridiagonal tangent-space Gauss-Newton system
GEODESIC_LBFGS_HISTORY = 6  # cautious vector-transported Riemannian L-BFGS history length across the curve
GEODESIC_CURVATURE_EPS = 1e-10  # cautious L-BFGS curvature threshold s^T u > eps ||s|| ||u||
GEODESIC_NORM_FLOOR = 1e-30  # guards zero-norm inner products in PCG and L-BFGS

SubsetTangentProjectFn = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


@dataclass
class GeodesicLbfgsBuffer:
    """Mutable batched L-BFGS memory across discrete interior knots ``(B, K-1, d)``."""

    s_hist: torch.Tensor
    u_cov_hist: torch.Tensor
    rho_hist: torch.Tensor
    hist_len: torch.Tensor
    prev_q: torch.Tensor
    prev_g_cov: torch.Tensor
    prev_face_sig: torch.Tensor
    has_prev: torch.Tensor

    @classmethod
    def create(cls, batch_size: int, interior_k: int, d_dim: int, sig_dim: int) -> GeodesicLbfgsBuffer:
        return cls(
            s_hist=torch.zeros((batch_size, GEODESIC_LBFGS_HISTORY, interior_k, d_dim), dtype=torch.float64),
            u_cov_hist=torch.zeros((batch_size, GEODESIC_LBFGS_HISTORY, interior_k, d_dim), dtype=torch.float64),
            rho_hist=torch.zeros((batch_size, GEODESIC_LBFGS_HISTORY), dtype=torch.float64),
            hist_len=torch.zeros(batch_size, dtype=torch.long),
            prev_q=torch.zeros((batch_size, interior_k, d_dim), dtype=torch.float64),
            prev_g_cov=torch.zeros((batch_size, interior_k, d_dim), dtype=torch.float64),
            prev_face_sig=torch.zeros((batch_size, interior_k, sig_dim), dtype=torch.bool),
            has_prev=torch.zeros(batch_size, dtype=torch.bool),
        )


class GeodesicLbfgsDirection:
    """Computes preconditioned Riemannian L-BFGS search directions over coupled discrete geodesic curves."""

    @staticmethod
    def reset_indices(buf: GeodesicLbfgsBuffer, indices: torch.Tensor) -> None:
        buf.hist_len[indices] = 0
        buf.has_prev[indices] = False

    @staticmethod
    def _solve_gn_pcg(
        rhs_cov: torch.Tensor,
        proj_tan: SubsetTangentProjectFn,
        node_factor: MetricFactor,
        mid_factor: MetricFactor,
        *,
        segments: int,
    ) -> torch.Tensor:
        na, _, d_dim = rhs_cov.shape

        def apply_precond(r_cov: torch.Tensor) -> torch.Tensor:
            return proj_tan(node_factor.solve(r_cov), None) / (2.0 * float(segments))

        def apply_hessian(v_tan: torch.Tensor) -> torch.Tensor:
            v_pad = torch.zeros((na, segments + 1, d_dim), dtype=torch.float64)
            v_pad[:, 1:segments] = v_tan
            dv = v_pad[:, 1:] - v_pad[:, :-1]
            gdv = mid_factor.apply(dv)
            return float(segments) * (gdv[:, :-1] - gdv[:, 1:])

        z = apply_precond(rhs_cov)
        r = rhs_cov.clone()
        p = z.clone()
        rz = (r * z).sum(dim=(1, 2))
        x_sol = torch.zeros_like(z)
        for _ in range(GEODESIC_GN_CG_ITERS):
            hp_vec = apply_hessian(p)
            alpha_cg = rz / (p * hp_vec).sum(dim=(1, 2)).clamp(min=GEODESIC_NORM_FLOOR)
            x_sol = x_sol + alpha_cg.view(-1, 1, 1) * p
            r = r - alpha_cg.view(-1, 1, 1) * hp_vec
            z = apply_precond(r)
            rz_next = (r * z).sum(dim=(1, 2))
            if float(rz_next.max()) < 1e-18:
                break
            p = z + (rz_next / rz.clamp(min=GEODESIC_NORM_FLOOR)).view(-1, 1, 1) * p
            rz = rz_next
        return x_sol

    @classmethod
    def update_and_step(
        cls,
        buf: GeodesicLbfgsBuffer,
        idx: torch.Tensor,
        q_d: torch.Tensor,
        g_tan: torch.Tensor,
        grad_cov: torch.Tensor,
        face_sig: torch.Tensor,
        proj_tan: SubsetTangentProjectFn,
        node_factor: MetricFactor,
        mid_factor: MetricFactor,
        *,
        segments: int,
        out_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Update cautious L-BFGS history and return search direction reshaped to ``out_shape``."""
        face_changed = (face_sig != buf.prev_face_sig[idx]).any(dim=(1, 2))
        if bool(face_changed.any()):
            cls.reset_indices(buf, idx[face_changed])
            buf.prev_face_sig[idx[face_changed]] = face_sig[face_changed]

        g_tan_cov = node_factor.apply(g_tan)

        hp = buf.has_prev[idx]
        if bool(hp.any()):
            hp_idx = idx[hp]
            node_hp = node_factor.select(hp)
            s_k = proj_tan(q_d[hp] - buf.prev_q[hp_idx], hp)
            prev_t = proj_tan(node_hp.solve(buf.prev_g_cov[hp_idx]), hp)
            u_k_cov = g_tan_cov[hp] - node_hp.apply(prev_t)
            s_cov_k = node_hp.apply(s_k)
            u_k = node_hp.solve(u_k_cov)
            su = (s_k * u_k_cov).sum(dim=(1, 2))
            ss = (s_k * s_cov_k).sum(dim=(1, 2))
            uu = (u_k * u_k_cov).sum(dim=(1, 2))
            good = su > GEODESIC_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=GEODESIC_NORM_FLOOR))
            if bool(good.any()):
                g_idx = hp_idx[good]
                full_h = buf.hist_len[g_idx] >= GEODESIC_LBFGS_HISTORY
                if bool(full_h.any()):
                    full_idx = g_idx[full_h]
                    buf.s_hist[full_idx, :-1] = buf.s_hist[full_idx, 1:].clone()
                    buf.u_cov_hist[full_idx, :-1] = buf.u_cov_hist[full_idx, 1:].clone()
                    buf.rho_hist[full_idx, :-1] = buf.rho_hist[full_idx, 1:].clone()
                    buf.hist_len[full_idx] = GEODESIC_LBFGS_HISTORY - 1
                pos = buf.hist_len[g_idx]
                buf.s_hist[g_idx, pos] = s_k[good]
                buf.u_cov_hist[g_idx, pos] = u_k_cov[good]
                buf.rho_hist[g_idx, pos] = 1.0 / su[good]
                buf.hist_len[g_idx] = pos + 1

        buf.prev_q[idx] = q_d
        buf.prev_g_cov[idx] = g_tan_cov
        buf.has_prev[idx] = True

        hl = buf.hist_len[idx]
        max_h = int(hl.max().item())
        q_vec = g_tan_cov.clone()
        alphas: list[torch.Tensor] = [torch.empty(0, dtype=torch.float64)] * max_h
        for k in range(max_h - 1, -1, -1):
            active_k = (hl > k).to(dtype=torch.float64)
            a_k = buf.rho_hist[idx, k] * (buf.s_hist[idx, k] * q_vec).sum(dim=(1, 2)) * active_k
            q_vec = q_vec - a_k.view(-1, 1, 1) * buf.u_cov_hist[idx, k]
            alphas[k] = a_k
        r_vec = cls._solve_gn_pcg(q_vec, proj_tan, node_factor, mid_factor, segments=segments)
        for k in range(max_h):
            active_k = (hl > k).to(dtype=torch.float64)
            b_k = buf.rho_hist[idx, k] * (buf.u_cov_hist[idx, k] * r_vec).sum(dim=(1, 2)) * active_k
            r_vec = r_vec + (alphas[k] - b_k).view(-1, 1, 1) * buf.s_hist[idx, k]
        step_dir = proj_tan(-r_vec, None).reshape(out_shape)

        dir_deriv = (grad_cov * step_dir.reshape(len(idx), -1, q_d.shape[-1])).sum(dim=(1, 2))
        bad_descent = dir_deriv >= -1e-16 * (g_tan * g_tan_cov).sum(dim=(1, 2))
        if bool(bad_descent.any()):
            step_dir[bad_descent] = (-g_tan[bad_descent] / float(segments)).reshape(step_dir[bad_descent].shape)
            cls.reset_indices(buf, idx[bad_descent])
        return step_dir
