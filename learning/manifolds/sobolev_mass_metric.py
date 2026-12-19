"""Temporally coupled kinetic-energy Sobolev Riemannian metric on trajectory chunks."""

from __future__ import annotations

import math
from typing import Any

import torch

from learning.manifolds.mass_matrix_metric import MassMatrixMetric
from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.trajectory_metric import (
    DEFAULT_SOBOLEV_ALPHA,
    TrajectoryMetric,
    assemble_block_diag,
    scale_cache_key,
    temporal_difference_matrix,
)


class SobolevMassMetric(TrajectoryMetric):
    """Coupled kinetic-energy Sobolev metric on normalized trajectory chunks ``Q = (q_tilde_1, ..., q_tilde_H)``.

    Formula:
        G_SM(Q) = c_SM ( M_bar(Q) + alpha D_1^T M_bar_mid(Q) D_1 ),
    with ``M_bar(Q) = blockdiag(M_bar(q_tilde_h))_{h=1}^H``, midpoint kinetic metric
    ``M_bar_mid(Q) = blockdiag(M_bar(0.5 (q_tilde_h + q_tilde_{h+1})))_{h=1}^{H-1}``, ``D_1 = (D_scalar kron I_n)``,
    and ``c_SM = (H n) / tr(G_SM,raw(0))`` ensuring strict SPD symmetry and consistent trace scale across metrics
    (own derivation coupling CHOMP temporal smoothness with manipulator kinetic energy).
    """

    def __init__(self, inertia: TorchSerialChainInertia, sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA) -> None:
        alpha = float(sobolev_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"'sobolev_alpha' must be positive and finite, got {sobolev_alpha}.")
        self.inertia = inertia
        self.sobolev_alpha = alpha
        self._node_metric = MassMatrixMetric(inertia)
        self._rest_norm_cache: dict[tuple[int, tuple[float, ...]], float] = {}
        self._idx_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _step_indices(self, horizon: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (horizon, device)
        cached = self._idx_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            entry = (torch.arange(horizon, device=device), torch.arange(horizon - 1, device=device))
        self._idx_cache[key] = entry
        return entry

    @property
    def name(self) -> str:
        return "sobolev_mass"

    @property
    def is_temporally_coupled(self) -> bool:
        return True

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": self.sobolev_alpha}

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "trajectory_metric": self.name,
            "sobolev_alpha": self.sobolev_alpha,
            "armature": [round(float(val), 8) for val in self.inertia.armature.tolist()],
        }

    def _chunk_trace_factor(self, horizon: int, position_scale: torch.Tensor) -> float:
        key = (horizon, scale_cache_key(position_scale))
        cached = self._rest_norm_cache.get(key)
        if cached is not None:
            return cached
        n = self.inertia.n
        scale_64 = position_scale.detach().cpu().to(torch.float64)
        m_rest = self._node_metric.compute_metric_matrix(torch.zeros(n, dtype=torch.float64), scale_64)
        g_diag0 = assemble_block_diag(m_rest.expand(horizon, n, n))
        if horizon > 1:
            d1 = temporal_difference_matrix(horizon, n, torch.device("cpu"), torch.float64)
            g_mid0 = assemble_block_diag(m_rest.expand(horizon - 1, n, n))
            g0 = g_diag0 + self.sobolev_alpha * torch.matmul(d1.T, torch.matmul(g_mid0, d1))
        else:
            g0 = g_diag0
        factor = float(horizon * n) / float(torch.trace(g0))
        self._rest_norm_cache[key] = factor
        return factor

    def _compute_node_and_mid_blocks(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute node ``(..., H, n, n)`` and midpoint ``(..., H - 1, n, n)`` inertia blocks in one CRBA call."""
        horizon = q_norm.shape[-2]
        q_mid = 0.5 * (q_norm[..., :-1, :] + q_norm[..., 1:, :])
        q_all = torch.cat([q_norm, q_mid], dim=-2)
        m_all = self._node_metric.compute_metric_matrix(q_all, position_scale)
        return m_all[..., :horizon, :, :], m_all[..., horizon:, :, :]

    def pack_metric_for_loss(self, g_mat: torch.Tensor, horizon: int, position_dim: int) -> torch.Tensor:
        """Pack symmetric block-tridiagonal ``(B, H*n, H*n)`` into ``(B, 2*H - 1, n, n)`` diagonal+off blocks."""
        if horizon <= 1 or g_mat.shape[-1] != horizon * position_dim:
            return g_mat
        g_blk = g_mat.view(*g_mat.shape[:-2], horizon, position_dim, horizon, position_dim).transpose(-3, -2)
        idx_h, idx_m = self._step_indices(horizon, g_mat.device)
        diag = g_blk[..., idx_h, idx_h, :, :]
        off = g_blk[..., idx_m, idx_m + 1, :, :]
        return torch.cat([diag, off], dim=-3).contiguous()

    def compute_squared_norm_with_matrix(self, g_mat: torch.Tensor, v_norm: torch.Tensor) -> torch.Tensor:
        if v_norm.ndim >= 2 and g_mat.ndim == v_norm.ndim + 1 and g_mat.shape[-3] == 2 * v_norm.shape[-2] - 1:
            horizon = v_norm.shape[-2]
            g_work = g_mat.to(device=v_norm.device, dtype=v_norm.dtype)
            diag = g_work[..., :horizon, :, :]
            off = g_work[..., horizon:, :, :]
            e_diag = torch.einsum("...hi,...hij,...hj->...", v_norm, diag, v_norm)
            e_off = torch.einsum("...hi,...hij,...hj->...", v_norm[..., :-1, :], off, v_norm[..., 1:, :])
            return e_diag + 2.0 * e_off
        return super().compute_squared_norm_with_matrix(g_mat, v_norm)

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        if q_norm.ndim < 2:
            return self._node_metric.compute_metric_matrix(q_norm, position_scale)
        horizon, n = q_norm.shape[-2], q_norm.shape[-1]
        if horizon <= 1:
            return assemble_block_diag(self._node_metric.compute_metric_matrix(q_norm, position_scale))
        m_nodes, m_mid = self._compute_node_and_mid_blocks(q_norm, position_scale)
        alpha = self.sobolev_alpha
        out = torch.zeros((*q_norm.shape[:-2], horizon, horizon, n, n), dtype=q_norm.dtype, device=q_norm.device)
        idx_h, idx_m = self._step_indices(horizon, q_norm.device)
        diag_blocks = m_nodes.clone()
        diag_blocks[..., :-1, :, :] += alpha * m_mid
        diag_blocks[..., 1:, :, :] += alpha * m_mid
        out[..., idx_h, idx_h, :, :] = diag_blocks
        off = -alpha * m_mid
        out[..., idx_m, idx_m + 1, :, :] = off
        out[..., idx_m + 1, idx_m, :, :] = off
        c_sm = self._chunk_trace_factor(horizon, position_scale)
        return (c_sm * out.transpose(-3, -2)).reshape(*q_norm.shape[:-2], horizon * n, horizon * n)

    def compute_squared_norm(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        if q_norm.ndim < 2 or q_norm.shape[-2] <= 1:
            return self._node_metric.compute_squared_norm(q_norm, v_norm, position_scale)
        horizon = q_norm.shape[-2]
        m_nodes, m_mid = self._compute_node_and_mid_blocks(q_norm.detach(), position_scale)
        m_nodes = m_nodes.to(v_norm.dtype)
        m_mid = m_mid.to(v_norm.dtype)
        dv = v_norm[..., 1:, :] - v_norm[..., :-1, :]
        e_node = torch.einsum("...hi,...hij,...hj->...", v_norm, m_nodes, v_norm)
        e_diff = torch.einsum("...hi,...hij,...hj->...", dv, m_mid, dv)
        return self._chunk_trace_factor(horizon, position_scale) * (e_node + self.sobolev_alpha * e_diff)

    def compute_curve_energy(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        if knots.ndim < 4 or knots.shape[-2] <= 1:
            return super().compute_curve_energy(knots, position_scale)
        segments = knots.shape[1] - 1
        horizon = knots.shape[-2]
        diff = knots[:, 1:] - knots[:, :-1]
        mids = 0.5 * (knots[:, 1:] + knots[:, :-1])
        m_nodes, m_mid = self._compute_node_and_mid_blocks(mids, position_scale)
        d_diff = diff[..., 1:, :] - diff[..., :-1, :]
        e_node = torch.einsum("bkhi,bkhij,bkhj->b", diff, m_nodes, diff)
        e_diff = torch.einsum("bkhi,bkhij,bkhj->b", d_diff, m_mid, d_diff)
        c_sm = self._chunk_trace_factor(horizon, position_scale)
        return 0.5 * float(segments) * c_sm * (e_node + self.sobolev_alpha * e_diff)
