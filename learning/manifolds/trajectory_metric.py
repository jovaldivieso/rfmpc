"""Abstract Riemannian trajectory-space metric interface and shared SPD linear algebra utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

DEFAULT_SOBOLEV_ALPHA = 1.0  # default temporal H^1 coupling weight across horizon knots
METRIC_NAMES = ("euclidean", "sobolev", "mass_matrix", "sobolev_mass")
METRIC_CHOLESKY_JITTER = 1e-12  # minimal diagonal floor for numerical Cholesky stability
HELD_DIAG_PENALTY = 1e12  # large diagonal isolating box-held coordinates in metric solves


def factorize_spd_cholesky(matrix: torch.Tensor) -> torch.Tensor:
    """Lower Cholesky factor ``L`` satisfying ``matrix = L @ L^T`` (CPU-backed when on MPS)."""
    mat_w = matrix if matrix.device.type != "mps" else matrix.detach().cpu()
    chol = torch.linalg.cholesky(mat_w)
    return chol if matrix.device.type != "mps" else chol.to(device=matrix.device)


def solve_with_cholesky(chol: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``(L @ L^T) @ x = rhs`` given lower Cholesky factor ``L (..., d, d)`` and ``rhs (..., d)`` or ``(..., d, k)``."""
    out_device, out_dtype = rhs.device, rhs.dtype
    chol_w = chol if out_device.type != "mps" else chol.detach().cpu()
    rhs_w = rhs if out_device.type != "mps" else rhs.detach().cpu()
    if chol_w.dtype != rhs_w.dtype:
        chol_w = chol_w.to(dtype=rhs_w.dtype)
    if rhs_w.ndim == chol_w.ndim - 1:
        sol = torch.cholesky_solve(rhs_w.unsqueeze(-1), chol_w).squeeze(-1)
    else:
        sol = torch.cholesky_solve(rhs_w, chol_w)
    return sol.to(device=out_device, dtype=out_dtype)


def solve_spd_system(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``matrix @ x = rhs`` for batched SPD ``matrix (..., d, d)`` and ``rhs (..., d)`` or ``(..., d, k)``."""
    out_device, out_dtype = rhs.device, rhs.dtype
    mat_w = matrix if out_device.type != "mps" else matrix.detach().cpu()
    rhs_w = rhs if out_device.type != "mps" else rhs.detach().cpu()
    if mat_w.dtype != rhs_w.dtype:
        mat_w = mat_w.to(dtype=rhs_w.dtype)
    chol = torch.linalg.cholesky(mat_w)
    if rhs_w.ndim == mat_w.ndim - 1:
        sol = torch.cholesky_solve(rhs_w.unsqueeze(-1), chol).squeeze(-1)
    else:
        sol = torch.cholesky_solve(rhs_w, chol)
    return sol.to(device=out_device, dtype=out_dtype)


def temporal_difference_matrix(
    horizon: int, position_dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Normalized-coordinate temporal first-difference operator ``(D_1 kron I_n)`` of shape ``((H - 1) n, H n)``."""
    if horizon <= 1:
        return torch.zeros((0, horizon * position_dim), device=device, dtype=dtype)
    d_scalar = torch.zeros((horizon - 1, horizon), device=device, dtype=dtype)
    idx = torch.arange(horizon - 1, device=device)
    d_scalar[idx, idx] = -1.0
    d_scalar[idx, idx + 1] = 1.0
    return torch.kron(d_scalar, torch.eye(position_dim, device=device, dtype=dtype))


def assemble_block_diag(blocks: torch.Tensor) -> torch.Tensor:
    """Assemble batched block tensors ``(..., K, r, c)`` into dense block-diagonal matrices ``(..., K r, K c)``."""
    *batch_shape, num_blocks, rows, cols = blocks.shape
    out = torch.zeros(
        (*batch_shape, num_blocks, num_blocks, rows, cols), dtype=blocks.dtype, device=blocks.device
    )
    idx = torch.arange(num_blocks, device=blocks.device)
    out[..., idx, idx, :, :] = blocks
    return out.movedim(-2, -3).reshape(*batch_shape, num_blocks * rows, num_blocks * cols)


def scale_cache_key(position_scale: torch.Tensor) -> tuple[float, ...]:
    """Hashable CPU float64 tuple representing joint position scales for trace-normalization caching."""
    return tuple(float(x) for x in position_scale.detach().cpu().to(torch.float64).reshape(-1).tolist())


class TrajectoryMetric(ABC):
    """Riemannian metric tensor ``G(Q)`` on normalized configuration chunks ``Q in R^{H x n}`` (or ``R^n``).

    Every metric is normalized so ``(1 / dim) tr(G(0)) = 1``, keeping loss scale and gradient conditioning
    comparable across Euclidean, temporal Sobolev, inertia mass-matrix, and coupled kinetic-Sobolev metrics.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical metric identifier in ``METRIC_NAMES``."""

    @property
    def is_euclidean(self) -> bool:
        """Whether ``G(Q) = I`` everywhere so isotropic fast paths apply."""
        return False

    @property
    def is_temporally_coupled(self) -> bool:
        """Whether ``G(Q)`` couples knots across the prediction horizon ``H``."""
        return False

    @property
    def is_constant(self) -> bool:
        """Whether ``G`` is independent of configuration ``q_norm`` so factorizations can be cached."""
        return False

    @abstractmethod
    def config_metadata(self) -> dict[str, Any]:
        """Minimal policy-config dictionary reconstructing this metric at inference and inside workers."""

    @abstractmethod
    def cache_metadata(self) -> dict[str, Any]:
        """Cache compatibility dictionary invalidating precomputed geodesics/safe pairs when geometry changes."""

    @abstractmethod
    def compute_metric_matrix(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Normalized SPD tensor ``G(q_norm)`` of shape ``(..., d, d)``.

        When ``is_temporally_coupled`` is False, returns ``(..., n, n)`` for ``q_norm (..., n)``.
        When ``is_temporally_coupled`` is True, expects chunks ``q_norm (..., H, n)`` and returns ``(..., H n, H n)``
        (or ``(..., n, n)`` when given single configurations ``q_norm.ndim == 1``).
        """

    def compute_squared_norm_with_matrix(self, g_mat: torch.Tensor, v_norm: torch.Tensor) -> torch.Tensor:
        """Evaluate ``v^T G v`` using an already-computed metric tensor ``g_mat``."""
        g_work = g_mat.to(device=v_norm.device, dtype=v_norm.dtype)
        if self.is_temporally_coupled and v_norm.ndim >= 2:
            v_flat = v_norm.reshape(*v_norm.shape[:-2], -1)
            return torch.einsum("...i,...ij,...j->...", v_flat, g_work, v_flat)
        per_node = torch.einsum("...i,...ij,...j->...", v_norm, g_work, v_norm)
        return per_node.sum(dim=-1) if v_norm.ndim >= 2 else per_node

    def compute_squared_norm(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        """Riemannian squared norm ``v^T G(stopgrad(q)) v`` per item of shape ``v_norm.shape[:-2]`` (chunks) or
        ``v_norm.shape[:-1]`` (single configs)."""
        g_mat = self.compute_metric_matrix(q_norm.detach(), position_scale)
        return self.compute_squared_norm_with_matrix(g_mat, v_norm)

    def compute_curve_energy(self, knots: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Discrete variational curve energy using midpoint quadrature:
        ``E_G(gamma) = (K / 2) sum_{k=0}^{K-1} (gamma_{k+1} - gamma_k)^T G((gamma_k + gamma_{k+1})/2) (gamma_{k+1} - gamma_k)``
        (discrete variational Riemannian geodesic, own derivation extending Rumpf & Wirth, 2015), evaluated in
        normalized coordinates for ``knots (B, K + 1, ...)``, returning shape ``(B,)``."""
        segments = knots.shape[1] - 1
        diff = knots[:, 1:] - knots[:, :-1]
        mids = 0.5 * (knots[:, 1:] + knots[:, :-1])
        mids_for_metric = mids.unsqueeze(-2) if (self.is_temporally_coupled and knots.ndim < 4) else mids
        g_mids = self.compute_metric_matrix(mids_for_metric, position_scale)
        if self.is_temporally_coupled and knots.ndim >= 4:
            diff_flat = diff.reshape(knots.shape[0], segments, -1)
            return 0.5 * float(segments) * torch.einsum("bki,bkij,bkj->b", diff_flat, g_mids, diff_flat)
        return 0.5 * float(segments) * torch.einsum("...i,...ij,...j->...", diff, g_mids, diff).reshape(
            knots.shape[0], -1
        ).sum(dim=-1)
