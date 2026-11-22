"""Unconstrained ambient Euclidean manifold for standard conditional flow matching."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from learning.models.embedded_manifold import RETRACT_DEFAULT_ITERS, RFM_BASE_NOISE_STD, EmbeddedManifold


class EuclideanManifold(EmbeddedManifold):
    """Ambient Euclidean space: Gaussian source, identity projection and retraction, and the straight rectified-flow
    target ``x_1 - x_0``."""

    @property
    def flow_time_eps(self) -> float:
        return 0.0

    def tangent_projector_at(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        del q_norm, action_scale
        return lambda v_norm: v_norm

    def project_tangent(self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        del q_norm, action_scale
        return v_norm

    def retract(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor, iters: int = RETRACT_DEFAULT_ITERS
    ) -> torch.Tensor:
        del action_scale, iters
        return q_norm

    def retract_positions(self, positions: np.ndarray, action_scale: torch.Tensor) -> np.ndarray:
        del action_scale
        return positions

    def sample_base(
        self, anchor_norm: torch.Tensor, action_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        del action_scale, noise_std
        return torch.randn_like(anchor_norm)

    def conditional_velocity(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        x_1: torch.Tensor,
        t: torch.Tensor,
        action_scale: torch.Tensor,
        projector: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        del x_t, t, action_scale, projector
        return x_1 - x_0
