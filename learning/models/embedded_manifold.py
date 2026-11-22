"""Abstract embedded Riemannian manifold interface for normalized configuration flow matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

MANIFOLD_DAMPING = 1e-6
RETRACT_MAX_STEP = 0.3
RETRACT_DEFAULT_ITERS = 12
RETRACT_TOL = 1e-5
PREMETRIC_MAX_RATIO = 2.0
PREMETRIC_TIME_EPS = 1e-3
RFM_BASE_NOISE_STD = 0.20


class EmbeddedManifold(nn.Module, ABC):
    """Embedded manifold of normalized configuration chunks (each joint divided by ``action_scale``) that conditional
    flow matching trains and integrates on: base samples, tangent projection, retraction and the conditional target
    field (Chen & Lipman, 2023, Sec. 3.2)."""

    @property
    @abstractmethod
    def flow_time_eps(self) -> float:
        """Margin below ``t = 1`` that training flow times are clamped to (the target field may diverge there)."""

    @abstractmethod
    def tangent_projector_at(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a linear callable ``P_{T_q M}(v)`` evaluated at normalized configuration(s) ``q_norm``."""

    @abstractmethod
    def project_tangent(self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        """Orthogonally project ambient velocity ``v_norm`` onto ``T_{q_norm} M``."""

    @abstractmethod
    def retract(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor, iters: int = RETRACT_DEFAULT_ITERS
    ) -> torch.Tensor:
        """Retract ambient normalized configurations ``q_norm`` onto ``M``."""

    @abstractmethod
    def sample_base(
        self, anchor_norm: torch.Tensor, action_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Sample a base chunk on ``M`` (the flow's source) around ``anchor_norm``."""

    @abstractmethod
    def conditional_velocity(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        x_1: torch.Tensor,
        t: torch.Tensor,
        action_scale: torch.Tensor,
        projector: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Conditional target velocity in ``T_{x_t} M`` at time ``t`` of the path from ``x_0`` to ``x_1``."""

    def retract_positions(self, positions: np.ndarray, action_scale: torch.Tensor) -> np.ndarray:
        """``retract`` for one chunk of physical positions (H, n)."""
        scale_np = action_scale.detach().cpu().numpy()
        q_norm = torch.as_tensor(positions / scale_np, device=action_scale.device, dtype=action_scale.dtype).unsqueeze(0)
        return (self.retract(q_norm, action_scale)[0].detach().cpu().numpy() * scale_np).astype(float)
