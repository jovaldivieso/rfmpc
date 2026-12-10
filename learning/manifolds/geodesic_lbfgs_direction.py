"""Cautious vector-transported Riemannian L-BFGS preconditioned by block-tridiagonal Gauss--Newton PCG."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from learning.manifolds.trajectory_metric import TrajectoryMetric, factorize_spd_cholesky, solve_with_cholesky

GEODESIC_GN_CG_ITERS = 8  # PCG iterations on the coupled block-tridiagonal tangent-space Gauss-Newton system
GEODESIC_LBFGS_HISTORY = 6  # cautious vector-transported Riemannian L-BFGS history length across the curve
GEODESIC_CURVATURE_EPS = 1e-10  # cautious L-BFGS curvature threshold s^T u > eps ||s|| ||u||
GEODESIC_NORM_FLOOR = 1e-30  # guards zero-norm inner products in PCG and L-BFGS

SubsetTangentProjectFn = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


def compute_curve_energy(
    full: torch.Tensor, metric: TrajectoryMetric, scale_64: torch.Tensor, segments: int
) -> torch.Tensor:
    if metric.is_euclidean:
        diff = full[:, 1:] - full[:, :-1]
        return 0.5 * float(segments) * (diff * diff).sum(dim=tuple(range(1, diff.ndim)))
    return metric.compute_curve_energy(full, scale_64)


def compute_work_metric(
    q_work: torch.Tensor, metric: TrajectoryMetric, scale_64: torch.Tensor, coupled: bool
) -> torch.Tensor:
    if not coupled and metric.is_temporally_coupled:
        return metric.compute_metric_matrix(q_work.unsqueeze(-2), scale_64)
    return metric.compute_metric_matrix(q_work, scale_64)


def compute_curve_metric_and_grad(
    full: torch.Tensor,
    x0_a: torch.Tensor,
    q_a: torch.Tensor,
    x1_a: torch.Tensor,
    metric: TrajectoryMetric,
    scale_64: torch.Tensor,
    g_const: torch.Tensor | None,
    chol_const: torch.Tensor | None,
    *,
    coupled: bool,
    segments: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    na, interior_k = q_a.shape[0], segments - 1
    d_dim = q_a[0, 0].numel()
    if metric.is_euclidean:
        g_inv_grad = float(segments) * (2.0 * q_a - full[:, :-2] - full[:, 2:]).reshape(na, interior_k, d_dim)
        return g_inv_grad, g_inv_grad, None, None, None
    if metric.is_constant:
        assert g_const is not None and chol_const is not None
        g_inv_grad = float(segments) * (2.0 * q_a - full[:, :-2] - full[:, 2:]).reshape(na, interior_k, d_dim)
        grad_cov = torch.matmul(g_const, g_inv_grad.unsqueeze(-1)).squeeze(-1)
        return (
            grad_cov,
            g_inv_grad,
            g_const.unsqueeze(1).expand(na, segments, d_dim, d_dim),
            g_const.unsqueeze(1).expand(na, interior_k, d_dim, d_dim),
            chol_const.unsqueeze(1).expand(na, interior_k, d_dim, d_dim),
        )
    with torch.enable_grad():
        q_req = q_a.detach().requires_grad_(True)
        e_vec = metric.compute_curve_energy(
            torch.cat([x0_a.unsqueeze(1), q_req, x1_a.unsqueeze(1)], dim=1), scale_64
        )
        (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
    grad_cov = grad_q.detach().reshape(na, interior_k, d_dim)
    g_mid = compute_work_metric(0.5 * (full[:, :-1] + full[:, 1:]), metric, scale_64, coupled)
    g_nodes = 0.5 * (g_mid[:, :-1] + g_mid[:, 1:])
    g_chol = factorize_spd_cholesky(g_nodes)
    return grad_cov, solve_with_cholesky(g_chol, grad_cov), g_mid, g_nodes, g_chol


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
        g_chol: torch.Tensor | None,
        g_mid: torch.Tensor | None,
        g_const: torch.Tensor | None,
        *,
        is_euc: bool,
        is_const: bool,
        segments: int,
    ) -> torch.Tensor:
        na, _, d_dim = rhs_cov.shape

        def apply_precond(r_cov: torch.Tensor) -> torch.Tensor:
            if is_euc:
                return proj_tan(r_cov, None) / (2.0 * float(segments))
            assert g_chol is not None
            return proj_tan(solve_with_cholesky(g_chol, r_cov), None) / (2.0 * float(segments))

        def apply_hessian(v_tan: torch.Tensor) -> torch.Tensor:
            v_pad = torch.zeros((na, segments + 1, d_dim), dtype=torch.float64)
            v_pad[:, 1:segments] = v_tan
            dv = v_pad[:, 1:] - v_pad[:, :-1]
            if is_euc:
                gdv = dv
            elif is_const:
                assert g_const is not None
                gdv = torch.matmul(g_const, dv.unsqueeze(-1)).squeeze(-1)
            else:
                assert g_mid is not None
                gdv = torch.matmul(g_mid, dv.unsqueeze(-1)).squeeze(-1)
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
        g_nodes: torch.Tensor | None,
        g_chol: torch.Tensor | None,
        g_mid: torch.Tensor | None,
        g_const: torch.Tensor | None,
        *,
        is_euc: bool,
        is_const: bool,
        segments: int,
        out_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Update cautious L-BFGS history and return search direction reshaped to ``out_shape``."""
        face_changed = (face_sig != buf.prev_face_sig[idx]).any(dim=(1, 2))
        if bool(face_changed.any()):
            cls.reset_indices(buf, idx[face_changed])
            buf.prev_face_sig[idx[face_changed]] = face_sig[face_changed]

        if is_euc:
            g_tan_cov = g_tan
        else:
            assert g_nodes is not None
            g_tan_cov = torch.matmul(g_nodes, g_tan.unsqueeze(-1)).squeeze(-1)

        hp = buf.has_prev[idx]
        if bool(hp.any()):
            hp_idx = idx[hp]
            s_k = proj_tan(q_d[hp] - buf.prev_q[hp_idx], hp)
            if is_euc:
                prev_t = proj_tan(buf.prev_g_cov[hp_idx], hp)
                u_k_cov = g_tan_cov[hp] - prev_t
                s_cov_k = s_k
                u_k = u_k_cov
            else:
                assert g_nodes is not None and g_chol is not None
                prev_t = proj_tan(solve_with_cholesky(g_chol[hp], buf.prev_g_cov[hp_idx]), hp)
                u_k_cov = g_tan_cov[hp] - torch.matmul(g_nodes[hp], prev_t.unsqueeze(-1)).squeeze(-1)
                s_cov_k = torch.matmul(g_nodes[hp], s_k.unsqueeze(-1)).squeeze(-1)
                u_k = solve_with_cholesky(g_chol[hp], u_k_cov)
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
        r_vec = cls._solve_gn_pcg(
            q_vec, proj_tan, g_chol, g_mid, g_const, is_euc=is_euc, is_const=is_const, segments=segments
        )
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
