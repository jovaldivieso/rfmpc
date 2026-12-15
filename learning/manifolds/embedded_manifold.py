"""Abstract embedded Riemannian manifold interface for normalized configuration flow matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA

RFM_BASE_NOISE_STD = 0.05  # normalized tangent-space noise std around current configuration (~0.11 rad/joint)
RETRACTION_TOL = 1e-5  # Gauss-Newton inference retraction tolerance (~0.01 mm standoff) on M
INFERENCE_PROJECTION_TOL = 1e-6  # exact Eq. 27 R-BFGS KKT tolerance at ODE inference (< 2e-6 rad, matching float32 net)
MANIFOLD_FEASIBILITY_TOL = 1e-3  # max |h| and physical box bound tolerance [rad / m] for an on-manifold configuration
MANIFOLD_CLEARANCE_TOL = 1e-3  # [m] max obstacle/body penetration tolerance matching acados safety slack threshold


class EmbeddedManifold(ABC):
    """Embedded manifold of normalized configuration chunks (each joint divided by ``position_scale``) that Riemannian
    flow matching trains and integrates on, with the metric of the normalized coordinates (Chen & Lipman, ICLR 2024):
    base samples, tangent projections, the projection ``pi`` onto ``M`` (Eq. 27), and discrete Riemannian geodesics
    minimizing curve energy (Sec. 3.1, Eq. 10 & App. G.2)."""

    @property
    @abstractmethod
    def simulation_free(self) -> bool:
        """Whether geodesics evaluate in closed form (Euclidean space), else discrete geodesics are solved on ``M``."""

    @property
    def includes_obstacles(self) -> bool:
        """Whether this manifold also embeds static obstacle and arm-body clearance constraints."""
        return False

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
    def project(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> torch.Tensor:
        """Closest point ``pi(q) = argmin_{y in M} ||q - y||`` of ambient normalized configurations (Eq. 27)."""

    def project_for_step(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Project ``q_norm`` onto ``M`` and return ``(x_on, project_cone)`` reusing step geometric data."""
        x_on = self.project(q_norm, position_scale, tol=tol)
        return x_on, lambda v_norm: self.project_tangent_cone(x_on, v_norm, position_scale)

    def retract(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """First-order Riemannian retraction ``R_q(v)`` onto ``M`` (``R_q(0) = q``, ``D R_q(0) = I_{T_q M}``,
        Absil et al., 2008, Def. 4.1.1; Chen & Lipman, 2024, Sec. 3.1), defaulting to ``project``."""
        return self.project(q_norm, position_scale)

    def are_clearances_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Per-item boolean mask indicating finite configurations satisfying any embedded obstacle/body clearances."""
        del position_scale
        finite = torch.isfinite(q_norm).reshape(q_norm.shape[0], -1).all(dim=1)
        return finite

    def is_feasible(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Per-item boolean mask indicating whether each leading batch item lies feasibly on this manifold."""
        return self.are_clearances_feasible(q_norm, position_scale)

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

    def precompute_geodesic_slopes(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor | None:
        """Optionally precompute tangent-cone knot slopes for cached discrete geodesics (``None`` if unused)."""
        del knots, position_scale
        return None

    @abstractmethod
    def evaluate_geodesic(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate ``knots (B, K + 1, ...)`` at continuous flow times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector)`` where ``x_t in M`` and
        ``conditional_velocity in T_{x_t}^{cone} M``."""

    def cache_metadata(self) -> dict[str, Any]:
        """Solver-parameter metadata keyed by precomputed geodesic caches (empty for simulation-free manifolds)."""
        return {}

    def metric_config(self) -> dict[str, Any]:
        """Minimal configuration reconstructing the manifold's metric at inference and inside workers."""
        return {"trajectory_metric": "euclidean", "sobolev_alpha": DEFAULT_SOBOLEV_ALPHA}

    def compute_velocity_loss(
        self,
        x_t: torch.Tensor,
        pred_velocity: torch.Tensor,
        target_velocity: torch.Tensor,
        position_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Mean squared tangent velocity residual loss ``(1 / D) E[||u_theta - u_t||_G^2]``."""
        del x_t, position_scale
        return F.mse_loss(pred_velocity, target_velocity)

    def evaluate_geodesic_and_loss_fn(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        """Evaluate geodesic and return ``(x_t, target_velocity, tangent_projector, loss_fn)`` reusing metric work."""
        x_t, target_velocity, projector = self.evaluate_geodesic(knots, t, position_scale, knot_slopes=knot_slopes)

        def loss_fn(pred_velocity: torch.Tensor, tgt_velocity: torch.Tensor) -> torch.Tensor:
            return self.compute_velocity_loss(x_t, pred_velocity, tgt_velocity, position_scale)

        return x_t, target_velocity, projector, loss_fn

    def project_positions(
        self, positions: np.ndarray, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> np.ndarray:
        """``project`` for one chunk of physical positions ``(H, n)``."""
        scale_np = position_scale.detach().cpu().numpy()
        q_norm = torch.as_tensor(positions / scale_np, device=position_scale.device, dtype=position_scale.dtype).unsqueeze(0)
        return (self.project(q_norm, position_scale, tol=tol)[0].detach().cpu().numpy() * scale_np).astype(float)

    def retract_positions(self, positions: np.ndarray, position_scale: torch.Tensor) -> np.ndarray:
        """``retract`` for one chunk of physical positions ``(H, n)``."""
        scale_np = position_scale.detach().cpu().numpy()
        q_norm = torch.as_tensor(positions / scale_np, device=position_scale.device, dtype=position_scale.dtype).unsqueeze(0)
        return (self.retract(q_norm, position_scale)[0].detach().cpu().numpy() * scale_np).astype(float)
