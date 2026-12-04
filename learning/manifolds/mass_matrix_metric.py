"""Configuration-dependent manipulator kinetic-energy inertia metric M(q)."""

from __future__ import annotations

from typing import Any

import torch

from learning.manifolds.torch_serial_chain_inertia import TorchSerialChainInertia
from learning.manifolds.trajectory_metric import TrajectoryMetric, scale_cache_key


class MassMatrixMetric(TrajectoryMetric):
    """Kinetic-energy Riemannian metric pulled back to normalized joint coordinates ``q_tilde = S^{-1} q``.

    Formula:
        M_bar(q_tilde) = c_M S M(S q_tilde) S,    c_M = n / tr(S M(0) S),
    where ``M(q)`` is the composite rigid-body plus official reflected-rotor inertia matrix in physical units [kg*m^2]
    and ``c_M`` normalizes the rest-configuration mean eigenvalue to 1 while preserving the exact proximal-vs-distal
    kinetic-energy geometry (Jaquier et al., 2023; Bullo & Lewis, 2005; normalized pullback form, own derivation).
    """

    def __init__(self, inertia: TorchSerialChainInertia) -> None:
        self.inertia = inertia
        self._rest_norm_cache: dict[tuple[float, ...], float] = {}

    @property
    def name(self) -> str:
        return "mass_matrix"

    def config_metadata(self) -> dict[str, Any]:
        return {"trajectory_metric": self.name, "sobolev_alpha": 1.0}

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "trajectory_metric": self.name,
            "armature": [round(float(val), 8) for val in self.inertia.armature.tolist()],
        }

    def rest_trace_factor(self, position_scale: torch.Tensor) -> float:
        """Scalar factor ``c_M = n / tr(S M(0) S)`` computed deterministically in float64."""
        key = scale_cache_key(position_scale)
        cached = self._rest_norm_cache.get(key)
        if cached is not None:
            return cached
        scale_64 = position_scale.detach().cpu().to(torch.float64).reshape(self.inertia.n)
        m0 = self.inertia.compute_mass_matrix(torch.zeros(self.inertia.n, dtype=torch.float64))
        m0_norm = scale_64[:, None] * m0 * scale_64[None, :]
        factor = float(self.inertia.n) / float(torch.trace(m0_norm))
        self._rest_norm_cache[key] = factor
        return factor

    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        scale = position_scale.to(device=q_norm.device, dtype=q_norm.dtype)
        m_phys = self.inertia.compute_mass_matrix(q_norm * scale)
        c_m = self.rest_trace_factor(position_scale)
        return c_m * (scale.unsqueeze(-1) * m_phys * scale.unsqueeze(-2))
