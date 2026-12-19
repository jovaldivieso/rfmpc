"""Isotropic Euclidean metric in normalized configuration coordinates."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from learning.manifolds.trajectory_metric import (
    DEFAULT_SOBOLEV_ALPHA,
    IDENTITY_METRIC_FACTOR,
    MetricFactor,
    TrajectoryMetric,
)


class EuclideanMetric(TrajectoryMetric):
    """Standard normalized Euclidean metric ``G = I`` (physical metric ``S^{-2}``)."""

    @property
    def name(self) -> str:
        return "euclidean"

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": DEFAULT_SOBOLEV_ALPHA}

    def cache_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name}

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        n = q_norm.shape[-1]
        eye = torch.eye(n, dtype=q_norm.dtype, device=q_norm.device)
        return eye.expand(*q_norm.shape[:-1], n, n)

    def evaluate_factor(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> MetricFactor:
        del q_norm, position_scale
        return IDENTITY_METRIC_FACTOR

    def evaluate_work_factor(
        self, q_work: torch.Tensor, position_scale: torch.Tensor, *, coupled: bool
    ) -> MetricFactor:
        del q_work, position_scale, coupled
        return IDENTITY_METRIC_FACTOR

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
        del x0_a, x1_a, scale_64, coupled
        na, interior_k = q_a.shape[0], segments - 1
        d_dim = q_a[0, 0].numel()
        g_inv_grad = float(segments) * (2.0 * q_a - full[:, :-2] - full[:, 2:]).reshape(na, interior_k, d_dim)
        return g_inv_grad, g_inv_grad, IDENTITY_METRIC_FACTOR, IDENTITY_METRIC_FACTOR

    def compute_metric_blocks_for_loss(
        self, metric_factor: MetricFactor, horizon: int, position_dim: int
    ) -> torch.Tensor | None:
        del metric_factor, horizon, position_dim
        return None

    def compute_item_metrics_numpy(
        self, q_items: torch.Tensor, scale_64: torch.Tensor, *, coupled: bool
    ) -> list[np.ndarray | None]:
        del scale_64, coupled
        return [None] * len(q_items)

    def compute_loss_from_squared_diff(
        self, metric_matrix: torch.Tensor | None, diff: torch.Tensor
    ) -> torch.Tensor:
        del metric_matrix
        return (diff * diff).mean()

    def compute_squared_norm(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        del q_norm, position_scale
        return (v_norm * v_norm).sum(dim=-1 if v_norm.ndim < 2 else (-2, -1))

    def compute_curve_energy(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        segments = knots.shape[1] - 1
        diff = knots[:, 1:] - knots[:, :-1]
        return 0.5 * float(segments) * (diff * diff).sum(dim=tuple(range(1, diff.ndim)))
