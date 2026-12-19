"""Temporally coupled Sobolev H^1 (CHOMP smoothness) metric on trajectory chunks."""

from __future__ import annotations

import math
from typing import Any

import torch

from learning.manifolds.trajectory_metric import (
    DEFAULT_SOBOLEV_ALPHA,
    CholeskyMetricFactor,
    MetricFactor,
    TrajectoryMetric,
    factorize_spd_cholesky,
    temporal_difference_matrix,
)


class SobolevMetric(TrajectoryMetric):
    """Constant temporally coupled Sobolev smoothness metric on normalized chunks ``Q in R^{H x n}``.

    Formula:
        G_Sob = c_A (I_H + alpha D_1^T D_1) kron I_n,    c_A = H / tr(I_H + alpha D_1^T D_1),
    where ``D_1 (H - 1, H)`` is the first-order finite-difference matrix along the horizon (CHOMP smoothness inner
    product, Ratliff et al., 2009; adapted to discrete trajectory chunks with unit mean eigenvalue, own derivation).
    """

    def __init__(self, sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA) -> None:
        alpha = float(sobolev_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"'sobolev_alpha' must be positive and finite, got {sobolev_alpha}.")
        self.sobolev_alpha = alpha
        self._cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
        self._factor_cache: dict[tuple[int, int, torch.device, torch.dtype], CholeskyMetricFactor] = {}

    @property
    def name(self) -> str:
        return "sobolev"

    @property
    def is_temporally_coupled(self) -> bool:
        return True

    def _chunk_trace_factor(self, horizon: int) -> float:
        if horizon <= 1:
            return 1.0
        return float(horizon) / (float(horizon) + 2.0 * self.sobolev_alpha * float(horizon - 1))

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": self.sobolev_alpha}

    def cache_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": self.sobolev_alpha}

    def _base_matrix(self, horizon: int, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (horizon, n, device, dtype)
        g_base = self._cache.get(key)
        if g_base is None:
            hn = horizon * n
            eye_hn = torch.eye(hn, dtype=dtype, device=device)
            if horizon > 1:
                d1 = temporal_difference_matrix(horizon, n, device, dtype)
                g_base = self._chunk_trace_factor(horizon) * (eye_hn + self.sobolev_alpha * torch.matmul(d1.T, d1))
            else:
                g_base = eye_hn
            self._cache[key] = g_base
        return g_base

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        if q_norm.ndim < 2:
            n = q_norm.shape[-1]
            return torch.eye(n, dtype=q_norm.dtype, device=q_norm.device)
        horizon, n = q_norm.shape[-2], q_norm.shape[-1]
        g_base = self._base_matrix(horizon, n, q_norm.device, q_norm.dtype)
        return g_base.expand(*q_norm.shape[:-2], horizon * n, horizon * n)

    def evaluate_factor(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> MetricFactor:
        del position_scale
        horizon = 1 if q_norm.ndim < 2 else q_norm.shape[-2]
        n = q_norm.shape[-1]
        key = (horizon, n, q_norm.device, q_norm.dtype)
        factor = self._factor_cache.get(key)
        if factor is None:
            with torch.inference_mode(False):
                g_base = self._base_matrix(horizon, n, q_norm.device, q_norm.dtype).unsqueeze(0)
                chol = factorize_spd_cholesky(g_base)
            factor = CholeskyMetricFactor(g_base, cholesky=chol, shared=True)
            self._factor_cache[key] = factor
        return factor

    def evaluate_curve_metric_and_grad(
        self,
        full: torch.Tensor,
        x0_a: torch.Tensor,
        q_a: torch.Tensor,
        x1_a: torch.Tensor,
        scale_64: torch.Tensor,
        *,
        coupled: bool,
        segments: int,
    ) -> tuple[torch.Tensor, torch.Tensor, MetricFactor, MetricFactor]:
        del x0_a, x1_a
        na, interior_k = q_a.shape[0], segments - 1
        d_dim = q_a[0, 0].numel()
        const_factor = self.evaluate_work_factor(q_a[:1, :1], scale_64, coupled=coupled)
        g_inv_grad = float(segments) * (2.0 * q_a - full[:, :-2] - full[:, 2:]).reshape(na, interior_k, d_dim)
        grad_cov = const_factor.apply(g_inv_grad)
        return grad_cov, g_inv_grad, const_factor, const_factor

    def pack_metric_for_loss(self, g_mat: torch.Tensor, horizon: int, position_dim: int) -> torch.Tensor:
        del horizon, position_dim
        return g_mat[:1]

    def compute_metric_blocks_for_loss(
        self, metric_factor: MetricFactor, horizon: int, position_dim: int
    ) -> torch.Tensor | None:
        del horizon, position_dim
        g_mat = metric_factor.raw_matrix()
        return None if g_mat is None else g_mat[:1]

    def compute_squared_norm(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        del q_norm, position_scale
        if v_norm.ndim < 2:
            return (v_norm * v_norm).sum(dim=-1)
        horizon = v_norm.shape[-2]
        if horizon <= 1:
            return (v_norm * v_norm).sum(dim=(-2, -1))
        dv = v_norm[..., 1:, :] - v_norm[..., :-1, :]
        return self._chunk_trace_factor(horizon) * (
            (v_norm * v_norm).sum(dim=(-2, -1)) + self.sobolev_alpha * (dv * dv).sum(dim=(-2, -1))
        )

    def compute_curve_energy(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        segments = knots.shape[1] - 1
        diff = knots[:, 1:] - knots[:, :-1]
        if knots.ndim < 4 or knots.shape[-2] <= 1:
            return 0.5 * float(segments) * (diff * diff).reshape(knots.shape[0], -1).sum(dim=-1)
        horizon = knots.shape[-2]
        d_diff = diff[..., 1:, :] - diff[..., :-1, :]
        return (
            0.5
            * float(segments)
            * self._chunk_trace_factor(horizon)
            * ((diff * diff).sum(dim=(1, 2, 3)) + self.sobolev_alpha * (d_diff * d_diff).sum(dim=(1, 2, 3)))
        )
