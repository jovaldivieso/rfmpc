"""Abstract embedded Riemannian manifold interface for normalized configuration flow matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

RFM_BASE_NOISE_STD = 0.05  # normalized tangent-space noise std around current configuration (~0.11 rad/joint)


class EmbeddedManifold(ABC):
    """Embedded manifold of normalized configuration chunks (each joint divided by ``position_scale``) that Riemannian
    flow matching trains and integrates on, with the metric of the normalized coordinates (Chen & Lipman, ICLR 2024):
    base samples, tangent projections, the projection ``pi`` onto ``M`` (Eq. 27), and discrete Riemannian geodesics
    minimizing curve energy (Sec. 3.1, Eq. 10 & App. G.2)."""

    @property
    @abstractmethod
    def simulation_free(self) -> bool:
        """Whether geodesics evaluate in closed form (Euclidean space), else discrete geodesics are solved on ``M``."""

    @abstractmethod
    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a linear callable ``P_{T_q M}(v)`` evaluated at normalized configuration(s) ``q_norm``."""

    @abstractmethod
    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        """Orthogonally project ambient velocity ``v_norm`` onto ``T_{q_norm} M``."""

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        """Orthogonally project ambient velocity ``v_norm`` onto the boundary tangent cone ``T_{q_norm}^{cone} M``."""
        return self.project_tangent(q_norm, v_norm, position_scale)

    @abstractmethod
    def project(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Closest point ``pi(q) = argmin_{y in M} ||q - y||`` of ambient normalized configurations (Eq. 27)."""

    @abstractmethod
    def sample_base(
        self, anchor_norm: torch.Tensor, position_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Sample a base chunk on ``M`` (the flow's source) around ``anchor_norm``."""

    @abstractmethod
    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        """Discrete geodesic knots ``(B, K + 1, ...)`` on ``M`` connecting ``x_0`` to ``x_1``."""

    @abstractmethod
    def compute_geodesic_knots_along_path(
        self, waypoints_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        """Discrete geodesic knots ``(B, K + 1, ...)`` on ``M`` connecting projected ``waypoints_norm (B, S + 1, ...)``."""

    @abstractmethod
    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate ``knots (B, K + 1, ...)`` at continuous flow times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector)`` where ``x_t in M`` and
        ``conditional_velocity in T_{x_t}^{cone} M``."""

    def cache_metadata(self) -> dict[str, Any]:
        """Solver-parameter metadata keyed by precomputed geodesic caches (empty for simulation-free manifolds)."""
        return {}

    def project_positions(self, positions: np.ndarray, position_scale: torch.Tensor) -> np.ndarray:
        """``project`` for one chunk of physical positions ``(H, n)``."""
        scale_np = position_scale.detach().cpu().numpy()
        q_norm = torch.as_tensor(positions / scale_np, device=position_scale.device, dtype=position_scale.dtype).unsqueeze(0)
        return (self.project(q_norm, position_scale)[0].detach().cpu().numpy() * scale_np).astype(float)
