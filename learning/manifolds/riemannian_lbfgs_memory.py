"""Batched cautious two-loop Riemannian L-BFGS curvature memory and search-direction recursion."""

from __future__ import annotations

from collections.abc import Callable

import torch

from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.trajectory_metric import solve_with_cholesky

BFGS_CURVATURE_EPS = 1e-10  # cautious BFGS curvature threshold s^T u > eps ||s|| ||u||
BFGS_NORM_FLOOR = 1e-36  # guards zero-norm curvature products in BFGS scaling
BFGS_INIT_SCALE_MIN = 1e-3  # lower clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_INIT_SCALE_MAX = 1e3  # upper clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_HISTORY = 16  # two-loop Riemannian L-BFGS curvature memory (exact equivalence to dense BFGS for <= 16 iters)


class RiemannianLbfgsMemory:
    """Cautious limited-memory Riemannian BFGS state over batched projection rows in metric ``G``."""

    def __init__(self, batch_rows: int, dim: int, dtype: torch.dtype, device: torch.device) -> None:
        self.s_hist = torch.zeros((batch_rows, BFGS_HISTORY, dim), dtype=dtype, device=device)
        self.u_cov_hist = torch.zeros((batch_rows, BFGS_HISTORY, dim), dtype=dtype, device=device)
        self.rho_hist = torch.zeros((batch_rows, BFGS_HISTORY), dtype=dtype, device=device)
        self.hist_len = torch.zeros(batch_rows, dtype=torch.long, device=device)
        self.init_gamma = torch.ones(batch_rows, dtype=dtype, device=device)
        self.has_prev = torch.zeros(batch_rows, dtype=torch.bool, device=device)
        self.scaled_init = torch.zeros(batch_rows, dtype=torch.bool, device=device)
        self.prev_y = torch.zeros((batch_rows, dim), dtype=dtype, device=device)
        self.prev_g = torch.zeros((batch_rows, dim), dtype=dtype, device=device)

    def reset_indices(self, indices: torch.Tensor) -> None:
        """Clear curvature memory and previous-iterate tracking for active-set changes on ``indices``."""
        self.hist_len[indices] = 0
        self.init_gamma[indices] = 1.0
        self.has_prev[indices] = False
        self.scaled_init[indices] = False

    def update_curvature(
        self,
        idx: torch.Tensor,
        y_a: torch.Tensor,
        g_a: torch.Tensor,
        j_a: torch.Tensor,
        held_a: torch.Tensor,
        g_x: torch.Tensor,
        g_x_chol: torch.Tensor,
        eye_m: torch.Tensor,
        tangent_projector: ManifoldTangentProjector,
        project_unheld: Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> None:
        """Push cautious secant pair ``(s_k, u_k)`` transported into ``T_{y_a} M`` and record ``(y_a, g_a)``."""
        hp = self.has_prev[idx]
        if bool(hp.any()):
            hp_idx = idx[hp]
            g_xh = g_x[hp_idx]
            if project_unheld is not None:
                s_k, _ = project_unheld(y_a[hp] - self.prev_y[hp_idx], hp)
                pg_proj, _ = project_unheld(self.prev_g[hp_idx], hp)
            else:
                s_k, _ = tangent_projector.project_free_tangent(
                    j_a[hp], held_a[hp], y_a[hp] - self.prev_y[hp_idx], eye_m, g_mat=g_xh, g_chol=g_x_chol[hp_idx]
                )
                pg_proj, _ = tangent_projector.project_free_tangent(
                    j_a[hp], held_a[hp], self.prev_g[hp_idx], eye_m, g_mat=g_xh, g_chol=g_x_chol[hp_idx]
                )
            u_k = g_a[hp] - pg_proj
            s_cov = torch.matmul(g_xh, s_k.unsqueeze(-1)).squeeze(-1)
            u_cov = torch.matmul(g_xh, u_k.unsqueeze(-1)).squeeze(-1)
            su = (s_k * u_cov).sum(dim=-1)
            uu = (u_k * u_cov).sum(dim=-1)
            ss = (s_k * s_cov).sum(dim=-1)
            good = su > BFGS_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=BFGS_NORM_FLOOR))
            if bool(good.any()):
                g_idx = hp_idx[good]
                s_g, u_cov_g, su_g, uu_g = s_k[good], u_cov[good], su[good], uu[good]
                first = ~self.scaled_init[g_idx]
                if bool(first.any()):
                    gamma = (su_g[first] / uu_g[first].clamp(min=BFGS_NORM_FLOOR)).clamp(
                        BFGS_INIT_SCALE_MIN, BFGS_INIT_SCALE_MAX
                    )
                    self.init_gamma[g_idx[first]] = gamma
                    self.scaled_init[g_idx[first]] = True
                full = self.hist_len[g_idx] >= BFGS_HISTORY
                if bool(full.any()):
                    full_idx = g_idx[full]
                    self.s_hist[full_idx, :-1] = self.s_hist[full_idx, 1:].clone()
                    self.u_cov_hist[full_idx, :-1] = self.u_cov_hist[full_idx, 1:].clone()
                    self.rho_hist[full_idx, :-1] = self.rho_hist[full_idx, 1:].clone()
                    self.hist_len[full_idx] = BFGS_HISTORY - 1
                pos = self.hist_len[g_idx]
                self.s_hist[g_idx, pos] = s_g
                self.u_cov_hist[g_idx, pos] = u_cov_g
                self.rho_hist[g_idx, pos] = 1.0 / su_g
                self.hist_len[g_idx] = pos + 1

        self.prev_y[idx] = y_a
        self.prev_g[idx] = g_a
        self.has_prev[idx] = True

    def compute_raw_step(
        self, idx: torch.Tensor, g_a: torch.Tensor, g_xa: torch.Tensor, g_x_chol_a: torch.Tensor
    ) -> torch.Tensor:
        """Compute unprojected two-loop L-BFGS descent direction ``-H_k g_a`` (Nocedal 1980)."""
        hl = self.hist_len[idx]
        max_h = int(hl.max().item())
        if max_h == 0:
            return -g_a
        q_vec = torch.matmul(g_xa, g_a.unsqueeze(-1)).squeeze(-1)
        alphas: list[torch.Tensor] = [torch.empty(0, dtype=g_a.dtype, device=g_a.device)] * max_h
        for k in range(max_h - 1, -1, -1):
            s_k_h = self.s_hist[idx, k]
            u_k_h = self.u_cov_hist[idx, k]
            rho_k_h = self.rho_hist[idx, k]
            active_k = (hl > k).to(dtype=g_a.dtype)
            a_k = rho_k_h * (s_k_h * q_vec).sum(dim=-1) * active_k
            q_vec = q_vec - a_k.unsqueeze(-1) * u_k_h
            alphas[k] = a_k
        r_vec = self.init_gamma[idx].unsqueeze(-1) * solve_with_cholesky(g_x_chol_a, q_vec)
        for k in range(max_h):
            s_k_h = self.s_hist[idx, k]
            u_k_h = self.u_cov_hist[idx, k]
            rho_k_h = self.rho_hist[idx, k]
            active_k = (hl > k).to(dtype=g_a.dtype)
            b_k = rho_k_h * (u_k_h * r_vec).sum(dim=-1) * active_k
            r_vec = r_vec + (alphas[k] - b_k).unsqueeze(-1) * s_k_h
        return -r_vec

    @staticmethod
    def update_dense_inverse_hessian(
        idx: torch.Tensor,
        y_a: torch.Tensor,
        g_a: torch.Tensor,
        j_a: torch.Tensor,
        held_a: torch.Tensor,
        prev_y: torch.Tensor,
        prev_g: torch.Tensor,
        has_prev: torch.Tensor,
        scaled_init: torch.Tensor,
        inv_hess: torch.Tensor,
        eye_n: torch.Tensor,
        eye_m: torch.Tensor,
        tangent_projector: ManifoldTangentProjector,
    ) -> None:
        """Apply cautious dense BFGS inverse-Hessian update in the Euclidean manifold metric."""
        hp = has_prev[idx]
        if bool(hp.any()):
            hp_idx = idx[hp]
            s_k, _ = tangent_projector.project_free_tangent(j_a[hp], held_a[hp], y_a[hp] - prev_y[hp_idx], eye_m)
            pg_proj, _ = tangent_projector.project_free_tangent(j_a[hp], held_a[hp], prev_g[hp_idx], eye_m)
            u_k = g_a[hp] - pg_proj
            su = (s_k * u_k).sum(dim=-1)
            uu = (u_k * u_k).sum(dim=-1)
            ss = (s_k * s_k).sum(dim=-1)
            good = su > BFGS_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=BFGS_NORM_FLOOR))
            if bool(good.any()):
                g_idx = hp_idx[good]
                s_g, u_g, su_g, uu_g = s_k[good], u_k[good], su[good], uu[good]
                h_g = inv_hess[g_idx]
                first = ~scaled_init[g_idx]
                if bool(first.any()):
                    gamma = (su_g[first] / uu_g[first].clamp(min=BFGS_NORM_FLOOR)).clamp(
                        BFGS_INIT_SCALE_MIN, BFGS_INIT_SCALE_MAX
                    )
                    h_g[first] = gamma.view(-1, 1, 1) * eye_n
                    scaled_init[g_idx[first]] = True
                rho = 1.0 / su_g
                hu = torch.einsum("...ij,...j->...i", h_g, u_g)
                uhu = (u_g * hu).sum(dim=-1)
                inv_hess[g_idx] = (
                    h_g
                    - rho.view(-1, 1, 1) * (s_g.unsqueeze(-1) * hu.unsqueeze(-2) + hu.unsqueeze(-1) * s_g.unsqueeze(-2))
                    + (rho * (1.0 + rho * uhu)).view(-1, 1, 1) * (s_g.unsqueeze(-1) * s_g.unsqueeze(-2))
                )
        prev_y[idx], prev_g[idx], has_prev[idx] = y_a, g_a, True

