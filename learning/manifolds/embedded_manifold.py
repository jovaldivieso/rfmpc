"""Abstract embedded Riemannian manifold interface for normalized configuration flow matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from learning.manifolds.manifold_tangent_projector import ManifoldTangentProjector
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA

RFM_BASE_NOISE_STD = 0.05  # normalized tangent-space noise std around current configuration (~0.11 rad/joint)
RETRACTION_TOL = 1e-5  # Gauss-Newton inference retraction tolerance (~0.01 mm standoff) on M
INFERENCE_PROJECTION_TOL = 1e-6  # exact Eq. 27 R-BFGS KKT tolerance at ODE inference (< 2e-6 rad, matching float32 net)
MANIFOLD_FEASIBILITY_TOL = 1e-3  # max |h| and physical box bound tolerance [rad / m] for an on-manifold configuration
MANIFOLD_CLEARANCE_TOL = 1e-3  # [m] max obstacle/body penetration tolerance matching acados safety slack threshold


@dataclass(frozen=True)
class GeodesicTargetBatch:
    """Pure-tensor training targets and tangent/metric operators returned by worker-safe geodesic evaluation."""

    x_t: torch.Tensor
    target_velocity: torch.Tensor
    proj_jacobian: torch.Tensor | None = None
    proj_left_op: torch.Tensor | None = None
    metric_matrix: torch.Tensor | None = None

    def to(self, device: torch.device, dtype: torch.dtype) -> GeodesicTargetBatch:
        """Move all populated tensors onto ``(device, dtype)``."""
        return GeodesicTargetBatch(
            x_t=self.x_t.to(device=device, dtype=dtype),
            target_velocity=self.target_velocity.to(device=device, dtype=dtype),
            proj_jacobian=None if self.proj_jacobian is None else self.proj_jacobian.to(device=device, dtype=dtype),
            proj_left_op=None if self.proj_left_op is None else self.proj_left_op.to(device=device, dtype=dtype),
            metric_matrix=None if self.metric_matrix is None else self.metric_matrix.to(device=device, dtype=dtype),
        )


class EmbeddedManifold(ABC):
    """Embedded manifold of normalized configuration chunks (each joint divided by ``position_scale``) that Riemannian
    flow matching trains and integrates on, with the metric of the normalized coordinates (Chen & Lipman, ICLR 2024):
    base samples, tangent projections, the projection ``pi`` onto ``M`` (Eq. 27), and discrete Riemannian geodesics
    minimizing curve energy (Sec. 3.1, Eq. 10 & App. G.2)."""

    @property
    def includes_obstacles(self) -> bool:
        """Whether this manifold also embeds static obstacle and arm-body clearance constraints."""
        return False

    def prepare_path_knots_and_slopes(
        self,
        paths: torch.Tensor,
        path_slopes: torch.Tensor | None,
        scale: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Normalize cached safe-path knots and optional slopes onto the target-evaluation device."""
        knots = paths.to(device=device, dtype=dtype) / scale
        slopes = None if path_slopes is None else path_slopes.to(device=device, dtype=dtype)
        return knots, slopes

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
    def evaluate_geodesic_target(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        position_scale: torch.Tensor,
        *,
        knot_slopes: torch.Tensor | None = None,
    ) -> GeodesicTargetBatch:
        """Evaluate ``knots (B, K + 1, ...)`` at ``t (B,)`` in ``[0, 1]``, returning ``GeodesicTargetBatch``."""

    def cache_metadata(self) -> dict[str, Any]:
        """Solver-parameter metadata keyed by precomputed geodesic caches (empty for simulation-free manifolds)."""
        return {}

    def metric_config(self) -> dict[str, Any]:
        """Minimal configuration reconstructing the manifold's metric at inference and inside workers."""
        return {"trajectory_metric": "euclidean", "sobolev_alpha": DEFAULT_SOBOLEV_ALPHA}

    def compute_loss_from_target(
        self,
        pred_velocity: torch.Tensor,
        target: GeodesicTargetBatch,
    ) -> torch.Tensor:
        """Project ``pred_velocity`` using factors in ``target`` and compute metric-weighted velocity MSE."""
        pred_tan = (
            ManifoldTangentProjector.apply_projector_factors(pred_velocity, target.proj_jacobian, target.proj_left_op)
            if target.proj_jacobian is not None and target.proj_left_op is not None
            else pred_velocity
        )
        return F.mse_loss(pred_tan, target.target_velocity)
