"""Abstract embedded Riemannian manifold interface for normalized configuration flow matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

MANIFOLD_DAMPING = 1e-6
PROJECTION_MAX_STEP = 0.3  # [rad] longest physical step of one projection iterate
PROJECTION_ITERS = 100
PROJECTION_ARMIJO = 1e-4  # sufficient decrease of the projection's line search
PROJECTION_HALVINGS = 20
PROJECTION_TOL = 1e-9  # exact closest-point projection tolerance in float64
PROJECTION_RESTORE_TOL_RATIO = 1e-4  # feasibility tolerance relative to outer step tolerance so Armijo is noise-free
PROJECTION_RESTORE_TOL_FLOOR = 1e-13  # float64 floor for inner feasibility restoration
PROJECTION_BOUND_EPS = 1e-12  # normalized margin for detecting a joint sitting on an active bound
RESTORE_BOUND_EPS = 1e-6  # [rad] physical margin for holding a joint blocked by a bound during restoration
PROJECTION_STEP_FLOOR = 1e-12  # guards division by zero when clipping restoration step length
PROJECTION_DESCENT_EPS = 1e-16  # float64 relative floor on directional derivative to stop at rounding precision
BFGS_CURVATURE_EPS = 1e-10  # cautious BFGS curvature threshold s^T u > eps ||s|| ||u||
BFGS_NORM_FLOOR = 1e-36  # guards zero-norm curvature products in BFGS scaling
BFGS_INIT_SCALE_MIN = 1e-3  # lower clamp on Oren-Luenberger initial inverse-Hessian scale
BFGS_INIT_SCALE_MAX = 1e3  # upper clamp on Oren-Luenberger initial inverse-Hessian scale
PATH_PROJECTION_TOL = 1e-7  # per-step projection tolerance inside discrete geodesic refinement
GEODESIC_SEGMENTS = 8  # discrete geodesic segments (power of 2 for dyadic midpoint initialization)
SAFE_GEODESIC_SUBSEGMENTS = 2  # geodesic sub-segments per safe path segment (power of 2)
GEODESIC_MAX_ITERS = 24  # maximum Riemannian tangent-cone gradient iterations per discrete geodesic
GEODESIC_TOL = 2e-3  # relative tangent-cone gradient stopping tolerance for discrete geodesics
GEODESIC_CHORD_FLOOR = 1e-4  # minimum chord norm for relative geodesic gradient stopping
GEODESIC_INIT_STEP = 0.5  # initial adaptive step size (exact Jacobi step in flat space)
GEODESIC_STEP_GROWTH = 1.25  # step-size growth factor on accepted monotone geodesic steps
GEODESIC_MAX_STEP = 0.85  # upper cap on adaptive geodesic step size
GEODESIC_MIN_STEP = 1e-3  # lower floor on adaptive geodesic step size before stopping backtracking
GEODESIC_ENERGY_EPS = 1e-12  # float64 tolerance for monotone energy acceptance
GEODESIC_FEASIBILITY_FACTOR = 10.0  # allowed multiplier over PATH_PROJECTION_TOL during trial restoration
EVAL_RESTORE_ITERS = 8  # Gauss-Newton restoration iterations when evaluating a geodesic segment at continuous t
EVAL_RESTORE_TOL_F32 = 1e-4  # float32 restoration tolerance during evaluate_geodesic on training devices
FLOAT32_BOUND_EPS = 1e-5  # normalized margin for detecting active bounds in float32 tangent-cone projection
RFM_BASE_NOISE_STD = 0.05  # normalized tangent-space noise std around current configuration (~0.11 rad/joint)


class EmbeddedManifold(nn.Module, ABC):
    """Embedded manifold of normalized configuration chunks (each joint divided by ``action_scale``) that Riemannian
    flow matching trains and integrates on, with the metric of the normalized coordinates (Chen & Lipman, ICLR 2024):
    base samples, tangent/tangent-cone projections, the projection ``pi`` onto ``M`` (Eq. 27), and discrete
    Riemannian geodesics minimizing curve energy (Sec. 3.1, Eq. 10 & App. G.2)."""

    @property
    @abstractmethod
    def simulation_free(self) -> bool:
        """Whether geodesics evaluate in closed form (Euclidean space), else discrete geodesics are solved on ``M``."""

    @abstractmethod
    def tangent_projector_at(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a linear callable ``P_{T_q M}(v)`` evaluated at normalized configuration(s) ``q_norm``."""

    @abstractmethod
    def project_tangent(self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        """Orthogonally project ambient velocity ``v_norm`` onto ``T_{q_norm} M``."""

    @abstractmethod
    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        """Orthogonally project ``v_norm`` onto the tangent cone ``T_{q_norm}^{cone} M`` (no outward boundary flux)."""

    @abstractmethod
    def project(self, q_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        """Closest point ``pi(q) = argmin_{y in M} ||q - y||`` of ambient normalized configurations (Eq. 27)."""

    @abstractmethod
    def sample_base(
        self, anchor_norm: torch.Tensor, action_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Sample a base chunk on ``M`` (the flow's source) around ``anchor_norm``."""

    @abstractmethod
    def geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        """Discrete geodesic knots ``(B, K + 1, ...)`` on ``M`` connecting ``x_0`` to ``x_1``."""

    @abstractmethod
    def geodesic_knots_along_path(
        self, waypoints_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        """Discrete geodesic knots ``(B, K + 1, ...)`` on ``M`` connecting projected ``waypoints_norm (B, S + 1, ...)``."""

    @abstractmethod
    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, action_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate ``knots (B, K + 1, ...)`` at continuous flow times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, target_velocity, tangent_projector)`` where ``x_t in M`` and ``target_velocity in T_{x_t}^{cone} M``."""

    def project_positions(self, positions: np.ndarray, action_scale: torch.Tensor) -> np.ndarray:
        """``project`` for one chunk of physical positions (H, n)."""
        scale_np = action_scale.detach().cpu().numpy()
        q_norm = torch.as_tensor(positions / scale_np, device=action_scale.device, dtype=action_scale.dtype).unsqueeze(0)
        return (self.project(q_norm, action_scale)[0].detach().cpu().numpy() * scale_np).astype(float)
