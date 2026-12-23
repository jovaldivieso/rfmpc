"""Abstract Riemannian trajectory-space metric interface and shared SPD linear algebra utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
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


def solve_with_cholesky(
    chol: torch.Tensor, rhs: torch.Tensor, *, is_matrix_rhs: bool | None = None
) -> torch.Tensor:
    """Solve ``(L @ L^T) @ x = rhs`` given lower Cholesky factor ``L (..., d, d)`` and ``rhs (..., d)`` or ``(..., d, k)``."""
    out_device, out_dtype = rhs.device, rhs.dtype
    chol_w = chol if out_device.type != "mps" else chol.detach().cpu()
    rhs_w = rhs if out_device.type != "mps" else rhs.detach().cpu()
    if chol_w.dtype != rhs_w.dtype:
        chol_w = chol_w.to(dtype=rhs_w.dtype)
    matrix_rhs = (rhs_w.ndim == chol_w.ndim) if is_matrix_rhs is None else is_matrix_rhs
    d_dim = chol_w.shape[-1]
    if matrix_rhs:
        target_batch = rhs_w.shape[:-2]
        if chol_w.shape[:-2] != target_batch:
            chol_w = chol_w.expand(*target_batch, d_dim, d_dim)
        sol = torch.cholesky_solve(rhs_w, chol_w)
    else:
        target_batch = rhs_w.shape[:-1]
        if chol_w.shape[:-2] != target_batch:
            chol_w = chol_w.expand(*target_batch, d_dim, d_dim)
        sol = torch.cholesky_solve(rhs_w.unsqueeze(-1), chol_w).squeeze(-1)
    return sol.to(device=out_device, dtype=out_dtype)


def solve_spd_system(
    matrix: torch.Tensor, rhs: torch.Tensor, *, is_matrix_rhs: bool | None = None
) -> torch.Tensor:
    """Solve ``matrix @ x = rhs`` for batched SPD ``matrix (..., d, d)`` and ``rhs (..., d)`` or ``(..., d, k)``."""
    out_device, out_dtype = rhs.device, rhs.dtype
    mat_w = matrix if out_device.type != "mps" else matrix.detach().cpu()
    rhs_w = rhs if out_device.type != "mps" else rhs.detach().cpu()
    if mat_w.dtype != rhs_w.dtype:
        mat_w = mat_w.to(dtype=rhs_w.dtype)
    chol = torch.linalg.cholesky(mat_w)
    matrix_rhs = (rhs_w.ndim == mat_w.ndim) if is_matrix_rhs is None else is_matrix_rhs
    if matrix_rhs:
        sol = torch.cholesky_solve(rhs_w, chol)
    else:
        sol = torch.cholesky_solve(rhs_w.unsqueeze(-1), chol).squeeze(-1)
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


class MetricFactor(ABC):
    """Pre-factorized SPD metric operator ``G`` on flattened vectors ``(..., d)``.

    Abstracts Euclidean identity (O(d), zero allocation) and Cholesky-backed SPD operators uniformly so callers
    avoid branching on metric type or constancy.
    """

    @property
    def is_shared(self) -> bool:
        """Whether one matrix factor is broadcast across all leading batch items."""
        return False

    @abstractmethod
    def apply(self, vec: torch.Tensor) -> torch.Tensor:
        """Compute ``G @ vec`` for ``vec (..., d)``."""

    @abstractmethod
    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve ``G @ x = rhs`` for vector ``rhs (..., d)``."""

    @abstractmethod
    def solve_matrix(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve ``G @ X = rhs`` for matrix ``rhs (..., d, k)``."""

    @abstractmethod
    def solve_free(self, free: torch.Tensor, rhs: torch.Tensor, *, has_held: bool) -> torch.Tensor:
        """Solve ``G_eff @ x = rhs`` restricted to unmasked coordinates ``free`` (holding ``1 - free``)."""

    @abstractmethod
    def expand_batch(self, batch_shape: tuple[int, ...]) -> MetricFactor:
        """Return a factor whose leading batch shape equals ``batch_shape`` (or shared), raising ``ValueError`` if incompatible."""

    @abstractmethod
    def select(self, indices: torch.Tensor) -> MetricFactor:
        """Select leading batch items by ``indices`` (no-op for shared factors)."""

    @abstractmethod
    def flatten_knots(self) -> MetricFactor:
        """Collapse leading ``(B, K, ...)`` dimensions into ``(B*K, ...)`` for flat restoration batches."""

    @abstractmethod
    def raw_matrix(self) -> torch.Tensor | None:
        """Underlying ``(..., d, d)`` SPD tensor, or ``None`` for the identity operator."""

    @abstractmethod
    def as_matrix_numpy(self) -> np.ndarray | None:
        """Float64 NumPy matrix representation, or ``None`` for the identity operator."""

    @abstractmethod
    def as_item_matrices_numpy(self, count: int) -> list[np.ndarray | None]:
        """Per-item list of ``count`` float64 NumPy matrices (or ``None`` entries for Euclidean)."""

    @abstractmethod
    def slice_matrix_numpy(self, item_indices: np.ndarray, total_items: int) -> list[np.ndarray | None]:
        """Extract float64 NumPy matrices for flattened item positions ``item_indices``."""

    @abstractmethod
    def slice_cholesky_numpy(
        self, item_indices: np.ndarray, total_items: int
    ) -> list[tuple[np.ndarray, bool] | None]:
        """Extract SciPy ``(L, True)`` Cholesky factor tuples for flattened item positions ``item_indices``."""


class IdentityMetricFactor(MetricFactor):
    """Zero-allocation O(d) identity metric operator ``G = I``."""

    @property
    def is_shared(self) -> bool:
        return True

    def apply(self, vec: torch.Tensor) -> torch.Tensor:
        return vec

    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        return rhs

    def solve_matrix(self, rhs: torch.Tensor) -> torch.Tensor:
        return rhs

    def solve_free(self, free: torch.Tensor, rhs: torch.Tensor, *, has_held: bool) -> torch.Tensor:
        if not has_held:
            return rhs
        mask = free.unsqueeze(-1) if rhs.ndim == free.ndim + 1 else free
        return rhs * mask

    def expand_batch(self, batch_shape: tuple[int, ...]) -> MetricFactor:
        del batch_shape
        return self

    def select(self, indices: torch.Tensor) -> MetricFactor:
        del indices
        return self

    def flatten_knots(self) -> MetricFactor:
        return self

    def raw_matrix(self) -> torch.Tensor | None:
        return None

    def as_matrix_numpy(self) -> np.ndarray | None:
        return None

    def as_item_matrices_numpy(self, count: int) -> list[np.ndarray | None]:
        return [None] * count

    def slice_matrix_numpy(self, item_indices: np.ndarray, total_items: int) -> list[np.ndarray | None]:
        del total_items
        return [None] * len(item_indices)

    def slice_cholesky_numpy(
        self, item_indices: np.ndarray, total_items: int
    ) -> list[tuple[np.ndarray, bool] | None]:
        del total_items
        return [None] * len(item_indices)


IDENTITY_METRIC_FACTOR = IdentityMetricFactor()


class CholeskyMetricFactor(MetricFactor):
    """SPD metric operator backed by a dense matrix and its lower Cholesky factor."""

    def __init__(
        self,
        matrix: torch.Tensor,
        cholesky: torch.Tensor | None = None,
        *,
        shared: bool = False,
        numpy_matrix: np.ndarray | None = None,
    ) -> None:
        self.matrix = matrix
        self.cholesky = factorize_spd_cholesky(matrix) if cholesky is None else cholesky
        self._shared = bool(shared)
        self._numpy_matrix = numpy_matrix

    @classmethod
    def from_matrix(cls, matrix: torch.Tensor, *, shared: bool = False) -> CholeskyMetricFactor:
        return cls(matrix, cholesky=factorize_spd_cholesky(matrix), shared=shared)

    @property
    def is_shared(self) -> bool:
        return self._shared

    def apply(self, vec: torch.Tensor) -> torch.Tensor:
        mat = self.matrix
        if mat.dtype != vec.dtype or mat.device != vec.device:
            mat = mat.to(device=vec.device, dtype=vec.dtype)
        return torch.matmul(mat, vec.unsqueeze(-1)).squeeze(-1)

    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        return solve_with_cholesky(self.cholesky, rhs, is_matrix_rhs=False)

    def solve_matrix(self, rhs: torch.Tensor) -> torch.Tensor:
        return solve_with_cholesky(self.cholesky, rhs, is_matrix_rhs=True)

    def solve_free(self, free: torch.Tensor, rhs: torch.Tensor, *, has_held: bool) -> torch.Tensor:
        rhs_is_matrix = rhs.ndim == free.ndim + 1
        if not has_held:
            return solve_with_cholesky(self.cholesky, rhs, is_matrix_rhs=rhs_is_matrix)
        d_dim = self.matrix.shape[-1]
        mat = self.matrix
        if mat.dtype != free.dtype or mat.device != free.device:
            mat = mat.to(device=free.device, dtype=free.dtype)
        target_batch = free.shape[:-1]
        if mat.shape[:-2] != target_batch:
            mat = mat.expand(*target_batch, d_dim, d_dim)
        g_eff = mat * (free.unsqueeze(-1) * free.unsqueeze(-2)) + torch.diag_embed(1.0 - free) * HELD_DIAG_PENALTY
        return solve_spd_system(g_eff, rhs, is_matrix_rhs=rhs_is_matrix)

    def expand_batch(self, batch_shape: tuple[int, ...]) -> MetricFactor:
        if self._shared or self.matrix.shape[:-2] == batch_shape:
            return self
        d_dim = self.matrix.shape[-1]
        target = (*batch_shape, d_dim, d_dim)
        try:
            mat_exp = self.matrix.expand(target)
            chol_exp = self.cholesky.expand(target)
        except RuntimeError as exc:
            raise ValueError(
                f"Cannot expand metric factor with batch shape {tuple(self.matrix.shape[:-2])} to {batch_shape}"
            ) from exc
        return CholeskyMetricFactor(mat_exp, chol_exp, shared=False)

    def select(self, indices: torch.Tensor) -> MetricFactor:
        if self._shared:
            return self
        return CholeskyMetricFactor(self.matrix[indices], self.cholesky[indices], shared=False)

    def flatten_knots(self) -> MetricFactor:
        if self._shared:
            return self
        d_dim = self.matrix.shape[-1]
        return CholeskyMetricFactor(
            self.matrix.reshape(-1, d_dim, d_dim), self.cholesky.reshape(-1, d_dim, d_dim), shared=False
        )

    def raw_matrix(self) -> torch.Tensor | None:
        return self.matrix

    def as_matrix_numpy(self) -> np.ndarray | None:
        if self._numpy_matrix is not None:
            return self._numpy_matrix
        mat = self.matrix.detach().cpu().numpy().astype(np.float64)
        if self._shared:
            while mat.ndim > 2:
                mat = mat[0]
            self._numpy_matrix = mat
        return mat

    def as_item_matrices_numpy(self, count: int) -> list[np.ndarray | None]:
        mat_np = self.as_matrix_numpy()
        assert mat_np is not None
        if self._shared:
            return [mat_np] * count
        d_dim = mat_np.shape[-1]
        flat = mat_np.reshape(-1, d_dim, d_dim)
        return [flat[i] for i in range(count)]

    def slice_matrix_numpy(self, item_indices: np.ndarray, total_items: int) -> list[np.ndarray | None]:
        if self._shared:
            mat_np = self.as_matrix_numpy()
            return [mat_np] * len(item_indices)
        d_dim = self.matrix.shape[-1]
        mat_np = self.matrix.detach().cpu().to(torch.float64).reshape(total_items, d_dim, d_dim)[item_indices].numpy()
        return [mat_np[i] for i in range(len(item_indices))]

    def slice_cholesky_numpy(
        self, item_indices: np.ndarray, total_items: int
    ) -> list[tuple[np.ndarray, bool] | None]:
        if self.cholesky.dtype != torch.float64:
            return [None] * len(item_indices)
        d_dim = self.cholesky.shape[-1]
        if self._shared:
            chol_np = self.cholesky.detach().cpu().numpy()
            while chol_np.ndim > 2:
                chol_np = chol_np[0]
            return [(chol_np, True)] * len(item_indices)
        chol_np = (
            self.cholesky.detach().cpu().reshape(total_items, d_dim, d_dim)[item_indices].numpy()
        )
        return [(chol_np[i], True) for i in range(len(item_indices))]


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
    def is_temporally_coupled(self) -> bool:
        """Whether ``G(Q)`` couples knots across the prediction horizon ``H``."""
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

    def evaluate_factor(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> MetricFactor:
        """Return a pre-factorized ``MetricFactor`` at ``q_norm``."""
        return CholeskyMetricFactor.from_matrix(self.compute_metric_matrix(q_norm, position_scale))

    def evaluate_work_factor(
        self, q_work: torch.Tensor, position_scale: torch.Tensor, *, coupled: bool
    ) -> MetricFactor:
        """Return a ``MetricFactor`` for flattened node or coupled chunk batches ``q_work``."""
        metric_in = q_work.unsqueeze(-2) if (not coupled and self.is_temporally_coupled) else q_work
        return self.evaluate_factor(metric_in, position_scale)

    def evaluate_curve_metric_and_grad(
        self,
        full: torch.Tensor,
        x0_a: torch.Tensor,
        q_a: torch.Tensor,
        x1_a: torch.Tensor,
        scale_64: torch.Tensor,
        *,
        coupled: bool,
        segments: int,
    ) -> tuple[torch.Tensor, torch.Tensor, MetricFactor, MetricFactor]:
        """Evaluate discrete-geodesic energy gradient and midpoint/node ``MetricFactor`` operators.

        Returns ``(grad_cov, g_inv_grad, mid_factor, node_factor)`` where gradients have shape ``(B, K-1, d)``.
        """
        na, interior_k = q_a.shape[0], segments - 1
        d_dim = q_a[0, 0].numel()
        with torch.enable_grad():
            q_req = q_a.detach().requires_grad_(True)
            e_vec = self.compute_curve_energy(
                torch.cat([x0_a.unsqueeze(1), q_req, x1_a.unsqueeze(1)], dim=1), scale_64
            )
            (grad_q,) = torch.autograd.grad(e_vec.sum(), q_req)
        grad_cov = grad_q.detach().reshape(na, interior_k, d_dim)
        mid_factor = self.evaluate_work_factor(0.5 * (full[:, :-1] + full[:, 1:]), scale_64, coupled=coupled)
        g_mid = mid_factor.raw_matrix()
        assert g_mid is not None
        g_nodes = 0.5 * (g_mid[:, :-1] + g_mid[:, 1:])
        node_factor = CholeskyMetricFactor.from_matrix(g_nodes)
        return grad_cov, node_factor.solve(grad_cov), mid_factor, node_factor

    def pack_metric_for_loss(self, g_mat: torch.Tensor, horizon: int, position_dim: int) -> torch.Tensor:
        """Return a compact tensor representation of ``g_mat`` accepted by ``compute_squared_norm_with_matrix``."""
        del horizon, position_dim
        return g_mat

    def compute_metric_blocks_for_loss(
        self, metric_factor: MetricFactor, horizon: int, position_dim: int
    ) -> torch.Tensor | None:
        """Pack ``metric_factor`` for ``GeodesicTargetBatch`` (``None`` for Euclidean)."""
        g_mat = metric_factor.raw_matrix()
        if g_mat is None:
            return None
        return self.pack_metric_for_loss(g_mat, horizon, position_dim)

    def compute_item_metrics_numpy(
        self, q_items: torch.Tensor, scale_64: torch.Tensor, *, coupled: bool
    ) -> list[np.ndarray | None]:
        """Compute per-item float64 NumPy metric matrices (``None`` entries for Euclidean)."""
        factor = self.evaluate_work_factor(q_items, scale_64, coupled=coupled)
        return factor.as_item_matrices_numpy(len(q_items))

    def compute_loss_from_squared_diff(
        self, metric_matrix: torch.Tensor | None, diff: torch.Tensor
    ) -> torch.Tensor:
        """Compute normalized metric-weighted squared residual loss ``mean(diff^T G diff) / dim(diff[0])``."""
        if metric_matrix is None:
            return (diff * diff).mean()
        per_elem_dim = float(diff[0].numel())
        return self.compute_squared_norm_with_matrix(metric_matrix, diff).mean() / per_elem_dim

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
