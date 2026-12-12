"""Unconstrained ambient Euclidean manifold for standard conditional flow matching."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from learning.manifolds.embedded_manifold import RFM_BASE_NOISE_STD, EmbeddedManifold


class EuclideanManifold(EmbeddedManifold):
    """Ambient Euclidean space: Gaussian source, identity projections, and the straight conditional flow
    ``x_t = t x_1 + (1 - t) x_0`` with velocity ``x_1 - x_0`` (Chen & Lipman, 2023, Sec. 3.2, Euclidean geometry)."""

    @property
    def simulation_free(self) -> bool:
        return True

    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        del q_norm, position_scale
        return lambda v_norm: v_norm

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        del q_norm, position_scale
        return v_norm

    def project(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> torch.Tensor:
        del position_scale, tol
        return q_norm

    def retract(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        del position_scale
        return q_norm

    def project_positions(
        self, positions: np.ndarray, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> np.ndarray:
        del position_scale, tol
        return positions

    def retract_positions(self, positions: np.ndarray, position_scale: torch.Tensor) -> np.ndarray:
        del position_scale
        return positions

    def sample_base(
        self, anchor_norm: torch.Tensor, position_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        del position_scale, noise_std
        return torch.randn_like(anchor_norm)

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        del position_scale
        return torch.stack([x_0, x_1], dim=1)

    def evaluate_geodesic(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        del position_scale, knot_slopes
        knots = knots.to(device=t.device)
        segments = knots.shape[1] - 1
        pos = t.to(device=knots.device, dtype=knots.dtype) * float(segments)
        seg = pos.floor().clamp(0, segments - 1).long()
        s = (pos - seg.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
        rows = torch.arange(len(t), device=knots.device)
        q_start = knots[rows, seg]
        q_end = knots[rows, seg + 1]
        x_t = (1.0 - s) * q_start + s * q_end
        conditional_velocity = float(segments) * (q_end - q_start)
        return x_t, conditional_velocity, lambda v_norm: v_norm
