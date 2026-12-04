"""Isotropic Euclidean metric in normalized configuration coordinates."""

from __future__ import annotations

from typing import Any

import torch

from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA, TrajectoryMetric


class EuclideanMetric(TrajectoryMetric):
    """Standard normalized Euclidean metric ``G = I`` (physical metric ``S^{-2}``)."""

    @property
    def name(self) -> str:
        return "euclidean"

    @property
    def is_euclidean(self) -> bool:
        return True

    @property
    def is_constant(self) -> bool:
        return True

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": DEFAULT_SOBOLEV_ALPHA}

    def cache_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name}

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        n = q_norm.shape[-1]
        eye = torch.eye(n, dtype=q_norm.dtype, device=q_norm.device)
        return eye.expand(*q_norm.shape[:-1], n, n)

    def compute_squared_norm(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        del q_norm, position_scale
        return (v_norm * v_norm).sum(dim=-1 if v_norm.ndim < 2 else (-2, -1))

    def compute_curve_energy(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        segments = knots.shape[1] - 1
        diff = knots[:, 1:] - knots[:, :-1]
        return 0.5 * float(segments) * (diff * diff).reshape(knots.shape[0], -1).sum(dim=-1)
