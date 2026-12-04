"""Temporally coupled Sobolev H^1 (CHOMP smoothness) metric on trajectory chunks."""

from __future__ import annotations

import math
from typing import Any

import torch

from learning.manifolds.trajectory_metric import (
    DEFAULT_SOBOLEV_ALPHA,
    TrajectoryMetric,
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

    @property
    def name(self) -> str:
        return "sobolev"

    @property
    def is_temporally_coupled(self) -> bool:
        return True

    @property
    def is_constant(self) -> bool:
        return True

    def _chunk_trace_factor(self, horizon: int) -> float:
        if horizon <= 1:
            return 1.0
        return float(horizon) / (float(horizon) + 2.0 * self.sobolev_alpha * float(horizon - 1))

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": self.sobolev_alpha}

    def cache_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": self.sobolev_alpha}

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        if q_norm.ndim < 2:
            n = q_norm.shape[-1]
            return torch.eye(n, dtype=q_norm.dtype, device=q_norm.device)
        horizon, n = q_norm.shape[-2], q_norm.shape[-1]
        key = (horizon, n, q_norm.device, q_norm.dtype)
        g_base = self._cache.get(key)
        if g_base is None:
            hn = horizon * n
            eye_hn = torch.eye(hn, dtype=q_norm.dtype, device=q_norm.device)
            if horizon > 1:
                d1 = temporal_difference_matrix(horizon, n, q_norm.device, q_norm.dtype)
                g_base = self._chunk_trace_factor(horizon) * (eye_hn + self.sobolev_alpha * torch.matmul(d1.T, d1))
            else:
                g_base = eye_hn
            self._cache[key] = g_base
        return g_base.expand(*q_norm.shape[:-2], horizon * n, horizon * n)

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
