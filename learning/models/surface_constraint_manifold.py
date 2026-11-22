"""Embedded joint-space surface constraint manifold and factory helper for Riemannian Flow Matching."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pinocchio as pin
import torch

from learning.models.embedded_manifold import (
    MANIFOLD_DAMPING,
    PREMETRIC_MAX_RATIO,
    PREMETRIC_TIME_EPS,
    RETRACT_DEFAULT_ITERS,
    RETRACT_MAX_STEP,
    RETRACT_TOL,
    RFM_BASE_NOISE_STD,
    EmbeddedManifold,
)
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.manifolds.surface_model import SurfaceModel
from systems.triple_integrator_base import TripleIntegratorBase


def _solve_3x3_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(3, 3)`` SPD matrices via closed-form Cholesky (CPU/MPS/CUDA safe)."""
    l00 = torch.sqrt(torch.clamp(G[..., 0, 0], min=1e-12))
    l10 = G[..., 1, 0] / l00
    l20 = G[..., 2, 0] / l00
    l11 = torch.sqrt(torch.clamp(G[..., 1, 1] - l10 * l10, min=1e-12))
    l21 = (G[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt(torch.clamp(G[..., 2, 2] - l20 * l20 - l21 * l21, min=1e-12))

    y0 = b[..., 0] / l00
    y1 = (b[..., 1] - l10 * y0) / l11
    y2 = (b[..., 2] - l20 * y0 - l21 * y1) / l22

    x2 = y2 / l22
    x1 = (y1 - l21 * x2) / l11
    x0 = (y0 - l10 * x1 - l20 * x2) / l00
    return torch.stack([x0, x1, x2], dim=-1)


def _solve_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(m, m)`` SPD matrices, using the closed-form 3x3 fast path when ``m == 3``."""
    if G.shape[-1] == 3:
        return _solve_3x3_spd(G, b)
    chol = torch.linalg.cholesky(G)
    return torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)


class SurfaceConstraintManifold(EmbeddedManifold):
    """Embedded joint-space surface manifold ``{q : h(q) = 0, lower <= q <= upper}``."""

    def __init__(
        self,
        model: pin.Model,
        frame_id: int,
        surface: SurfaceModel,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        super().__init__()
        self.kinematics = TorchSerialChainKinematics(model, frame_id)
        self.surface = surface
        self._lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        self._upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        self.register_buffer("lower", torch.tensor(self._lower_f64.astype(np.float32), dtype=torch.float32), persistent=False)
        self.register_buffer("upper", torch.tensor(self._upper_f64.astype(np.float32), dtype=torch.float32), persistent=False)

    def _bounds(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if dtype == torch.float64:
            return (
                torch.as_tensor(self._lower_f64, dtype=torch.float64, device=device),
                torch.as_tensor(self._upper_f64, dtype=torch.float64, device=device),
            )
        return self.lower.to(device=device, dtype=dtype), self.upper.to(device=device, dtype=dtype)

    @property
    def flow_time_eps(self) -> float:
        return PREMETRIC_TIME_EPS

    @property
    def constraint_dim(self) -> int:
        """Equality constraints per configuration: standoff and two tilt residuals."""
        return 3

    def constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute surface constraint residual ``h (..., 3)`` and physical joint Jacobian ``J_h (..., 3, n)``."""
        positions, rotations, pos_jac, z_jac = self.kinematics.tcp_kinematics(q_phys)
        return self.surface.equality_constraint_and_jacobian(positions, rotations, pos_jac, z_jac, xp=torch)

    def tangent_projector_at(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        with torch.no_grad():
            scale = action_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.constraint_and_jacobian(q_norm * scale)
            j_tilde = j_h * scale
            eye = torch.eye(self.constraint_dim, dtype=q_norm.dtype, device=q_norm.device)
            gram = j_tilde @ j_tilde.transpose(-1, -2) + MANIFOLD_DAMPING * eye

        def project(v_norm: torch.Tensor) -> torch.Tensor:
            jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
            g = gram.to(device=v_norm.device, dtype=v_norm.dtype)
            rhs = torch.einsum("...mn,...n->...m", jt, v_norm)
            lam = _solve_spd(g, rhs)
            return v_norm - torch.einsum("...mn,...m->...n", jt, lam)

        return project

    def project_tangent(self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        return self.tangent_projector_at(q_norm, action_scale)(v_norm)

    def retract(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor, iters: int = RETRACT_DEFAULT_ITERS
    ) -> torch.Tensor:
        with torch.no_grad():
            dtype, device = q_norm.dtype, q_norm.device
            scale = action_scale.to(device=device, dtype=dtype)
            lo, hi = self._bounds(dtype, device)
            lo_tilde, hi_tilde = lo / scale, hi / scale
            bound_eps = 1e-6 / scale
            eye = torch.eye(self.constraint_dim, dtype=dtype, device=device)
            q_tilde = torch.clamp(q_norm, lo_tilde, hi_tilde)
            for _ in range(iters):
                h, j_h = self.constraint_and_jacobian(q_tilde * scale)
                if float(h.abs().max()) < RETRACT_TOL:
                    break
                j_tilde = j_h * scale
                gram = j_tilde @ j_tilde.transpose(-1, -2) + MANIFOLD_DAMPING * eye
                dq_tilde = -torch.einsum("...mn,...m->...n", j_tilde, _solve_spd(gram, h))
                blocked = ((q_tilde <= lo_tilde + bound_eps) & (dq_tilde < 0)) | (
                    (q_tilde >= hi_tilde - bound_eps) & (dq_tilde > 0)
                )
                if blocked.any():
                    # Zero out joints already pushing against an active bound so remaining DOF absorb h.
                    j_free = j_tilde * (~blocked).to(dtype=dtype).unsqueeze(-2)
                    gram_free = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye
                    dq_free = -torch.einsum("...mn,...m->...n", j_free, _solve_spd(gram_free, h))
                    dq_tilde = torch.where(blocked.any(dim=-1, keepdim=True), dq_free, dq_tilde)
                dq_phys_norm = torch.linalg.norm(dq_tilde * scale, dim=-1, keepdim=True).clamp(min=1e-8)
                dq_tilde = dq_tilde * torch.clamp(RETRACT_MAX_STEP / dq_phys_norm, max=1.0)
                q_tilde = torch.clamp(q_tilde + dq_tilde, lo_tilde, hi_tilde)
            return q_tilde

    def sample_base(
        self, anchor_norm: torch.Tensor, action_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        with torch.no_grad():
            if anchor_norm.ndim == 3 and anchor_norm.shape[1] > 1:
                anchor_head = anchor_norm[:, :1, :]
                if torch.allclose(anchor_norm, anchor_head.expand_as(anchor_norm)):
                    retracted_head = self.retract(anchor_head, action_scale, iters=4)
                    proj = self.tangent_projector_at(retracted_head, action_scale)
                    eps = torch.randn_like(anchor_norm) * noise_std
                    return self.retract(retracted_head + proj(eps), action_scale, iters=RETRACT_DEFAULT_ITERS)
            retracted = self.retract(anchor_norm, action_scale, iters=4)
            proj = self.tangent_projector_at(retracted, action_scale)
            eps = torch.randn_like(retracted) * noise_std
            return self.retract(retracted + proj(eps), action_scale, iters=RETRACT_DEFAULT_ITERS)

    def conditional_velocity(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        x_1: torch.Tensor,
        t: torch.Tensor,
        action_scale: torch.Tensor,
        projector: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Chen & Lipman (2023) Eq. (13) premetric field toward ``x_1``; it depends on ``x_t`` only, not on ``x_0``."""
        del x_0, action_scale
        with torch.no_grad():
            e = x_1 - x_t
            p_e = projector(e)
            e_sq = (e * e).sum(dim=-1, keepdim=True)
            pe_sq = (p_e * p_e).sum(dim=-1, keepdim=True).clamp(min=1e-10)
            ratio = torch.clamp(e_sq / pe_sq, max=PREMETRIC_MAX_RATIO)
            t_view = t.view(t.shape[0], *([1] * (x_t.ndim - 1)))
            denom = torch.clamp(1.0 - t_view, min=PREMETRIC_TIME_EPS)
            return (ratio / denom) * p_e


def build_manifold_for_system(simulator: TripleIntegratorBase) -> EmbeddedManifold:
    """Build the embedded constraint manifold for ``simulator`` (surface manifold if attached, else Euclidean)."""
    if simulator.surface is None:
        return EuclideanManifold()
    return SurfaceConstraintManifold(
        simulator.model,
        simulator.tcp_id,
        simulator.surface,
        simulator.state_lower_bounds[: simulator.n],
        simulator.state_upper_bounds[: simulator.n],
    )
