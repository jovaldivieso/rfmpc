"""Static obstacle and arm-body signed-clearance evaluator and SQP inequality assembler."""

from __future__ import annotations

import numpy as np
import torch

from learning.manifolds.serial_chain_kernel import eval_serial_chain_spheres
from learning.manifolds.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SPHERE_EVAL_BUCKETS: tuple[int, ...] = (1, 4, 16, 64)  # bucketed batch sizes bounding CasADi sphere-map compilations
SPHERE_EVAL_MAX_CHUNK = SPHERE_EVAL_BUCKETS[-1]  # maximum chunk size per CasADi batched evaluation
CLEARANCE_DIST_FLOOR = 1e-9  # [m] avoids division by zero at exact center overlap
CLEARANCE_SCREEN_MARGIN = 0.025  # [m] AABB early culling margin exceeding SQP/tangent active margins (0.02 m)
BOX_SLACK_PENALTY = 1e10  # quadratic slack penalty on box bounds inside SQP subproblems
CLEARANCE_SLACK_PENALTY = 1e10  # quadratic slack penalty on obstacle/body clearances inside SQP subproblems
CONE_SLACK_PENALTY = 1e10  # quadratic slack penalty ensuring tangent-cone QP feasibility when rows conflict


class ObstacleClearanceModel:
    """Evaluates signed sphere-obstacle and arm-body clearances, physical Jacobians, and SQP linearizations."""

    def __init__(self, simulator: TripleIntegratorBase, clearance_buffer: float = COLLISION_BUFFER) -> None:
        self.sim = simulator
        self._clearance_buffer = float(clearance_buffer)
        if self.sim.collision.obstacles:
            self._obs_pos = np.array([pos for pos, _ in self.sim.collision.obstacles], dtype=float)
            self._obs_rad = np.array([rad for _, rad in self.sim.collision.obstacles], dtype=float)
        else:
            self._obs_pos = np.zeros((0, 3), dtype=float)
            self._obs_rad = np.zeros(0, dtype=float)
        self._chain_kin: TorchSerialChainKinematics | None = None
        self._sphere_parent_idx: torch.Tensor | None = None
        self._sphere_local_centers: torch.Tensor | None = None
        self._sphere_ancestor_mask: torch.Tensor | None = None
        self._sphere_parent_i32 = np.zeros(0, dtype=np.int32)
        self._sphere_local_f64 = np.zeros((0, 3), dtype=np.float64)
        self._sphere_radii = np.zeros(0, dtype=float)
        self._init_vectorized_sphere_kinematics()

    def _init_vectorized_sphere_kinematics(self) -> None:
        kinematics = getattr(self.sim, "kinematics", None)
        sphere_specs = None if kinematics is None else getattr(kinematics, "sphere_specs", None)
        if not sphere_specs or not hasattr(self.sim, "model") or not hasattr(self.sim, "tcp_id"):
            return
        chain_kin = TorchSerialChainKinematics(self.sim.model, self.sim.tcp_id)
        if not chain_kin.is_identity_idx_q:
            return
        parent_indices = [int(joint) - 1 for joint, _, _ in sphere_specs]
        if any(idx < 0 or idx >= chain_kin.n for idx in parent_indices):
            return
        with torch.inference_mode(False):
            p_idx = torch.tensor(parent_indices, dtype=torch.long)
            local_c = torch.tensor(
                np.stack([np.asarray(center, dtype=np.float64) for _, center, _ in sphere_specs]),
                dtype=torch.float64,
            )
            j_cols = torch.arange(chain_kin.n, dtype=torch.long).unsqueeze(0)
            ancestor = (j_cols <= p_idx.unsqueeze(1)).to(dtype=torch.float64).unsqueeze(-1)
        self._chain_kin = chain_kin
        self._sphere_parent_idx = p_idx
        self._sphere_local_centers = local_c
        self._sphere_ancestor_mask = ancestor
        self._sphere_parent_i32 = np.ascontiguousarray(parent_indices, dtype=np.int32)
        self._sphere_local_f64 = np.ascontiguousarray(
            np.stack([np.asarray(center, dtype=np.float64) for _, center, _ in sphere_specs]), dtype=np.float64
        )
        self._sphere_radii = np.array([float(radius) for _, _, radius in sphere_specs], dtype=float)

    @property
    def clearance_buffer(self) -> float:
        return self._clearance_buffer

    @property
    def has_clearances(self) -> bool:
        return len(self._obs_rad) > 0 or (self.sim.surface is not None and self.sim.surface.has_body_clearance)

    @staticmethod
    def _select_sphere_bucket(actual: int) -> int:
        for bucket in SPHERE_EVAL_BUCKETS:
            if actual <= bucket:
                return bucket
        return SPHERE_EVAL_MAX_CHUNK

    def _eval_sphere_centers_chunked(self, q_phys_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._chain_kin is not None:
            jt_r, jt_t, axes_i32, idx_q_i32 = self._chain_kin.c_kernel_arrays()
            c_res = eval_serial_chain_spheres(
                q_phys_2d, jt_r, jt_t, axes_i32, idx_q_i32,
                self._sphere_parent_i32, self._sphere_local_f64, with_jacobian=False,
            )
            if c_res is not None:
                return c_res[0], self._sphere_radii
            assert self._sphere_parent_idx is not None and self._sphere_local_centers is not None
            with torch.no_grad():
                q_t = torch.as_tensor(q_phys_2d, dtype=torch.float64)
                origins, rots, _ = self._chain_kin.joint_frames_and_axes(q_t)
                o_s = origins[:, self._sphere_parent_idx, :]
                r_s = rots[:, self._sphere_parent_idx, :, :]
                centers_t = o_s + torch.einsum("bsij,sj->bsi", r_s, self._sphere_local_centers)
            return centers_t.numpy(), self._sphere_radii
        total = len(q_phys_2d)
        centers_parts: list[np.ndarray] = []
        radii = np.zeros(0, dtype=float)
        for start in range(0, total, SPHERE_EVAL_MAX_CHUNK):
            chunk = q_phys_2d[start : start + SPHERE_EVAL_MAX_CHUNK]
            actual = len(chunk)
            bucket = self._select_sphere_bucket(actual)
            if actual < bucket:
                pad = np.repeat(chunk[-1:], bucket - actual, axis=0)
                chunk = np.vstack([chunk, pad])
            centers, radii = self.sim.collision_centers_along(chunk)
            centers_parts.append(centers[:actual])
        return np.concatenate(centers_parts, axis=0), radii

    def _eval_spheres_chunked(self, q_phys_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._chain_kin is not None:
            jt_r, jt_t, axes_i32, idx_q_i32 = self._chain_kin.c_kernel_arrays()
            c_res = eval_serial_chain_spheres(
                q_phys_2d, jt_r, jt_t, axes_i32, idx_q_i32,
                self._sphere_parent_i32, self._sphere_local_f64, with_jacobian=True,
            )
            if c_res is not None and c_res[1] is not None:
                return c_res[0], c_res[1], self._sphere_radii
            assert (
                self._sphere_parent_idx is not None
                and self._sphere_local_centers is not None
                and self._sphere_ancestor_mask is not None
            )
            with torch.no_grad():
                q_t = torch.as_tensor(q_phys_2d, dtype=torch.float64)
                origins, rots, axes = self._chain_kin.joint_frames_and_axes(q_t)
                o_s = origins[:, self._sphere_parent_idx, :]
                r_s = rots[:, self._sphere_parent_idx, :, :]
                centers_t = o_s + torch.einsum("bsij,sj->bsi", r_s, self._sphere_local_centers)
                rel = centers_t.unsqueeze(-2) - origins.unsqueeze(-3)
                cross = torch.linalg.cross(axes.unsqueeze(-3).expand_as(rel), rel, dim=-1)
                jac_t = (cross * self._sphere_ancestor_mask).transpose(-1, -2)
            return centers_t.numpy(), jac_t.numpy(), self._sphere_radii
        total = len(q_phys_2d)
        centers_parts: list[np.ndarray] = []
        jac_parts: list[np.ndarray] = []
        radii = np.zeros(0, dtype=float)
        for start in range(0, total, SPHERE_EVAL_MAX_CHUNK):
            chunk = q_phys_2d[start : start + SPHERE_EVAL_MAX_CHUNK]
            actual = len(chunk)
            bucket = self._select_sphere_bucket(actual)
            if actual < bucket:
                pad = np.repeat(chunk[-1:], bucket - actual, axis=0)
                chunk = np.vstack([chunk, pad])
            centers, jacobians, radii = self.sim.collision_spheres_along(chunk)
            centers_parts.append(centers[:actual])
            jac_parts.append(jacobians[:actual])
        return np.concatenate(centers_parts, axis=0), np.concatenate(jac_parts, axis=0), radii

    def _clearances_from_centers(
        self, centers: np.ndarray, radii: np.ndarray, *, screen_margin: float | None = None
    ) -> np.ndarray:
        blocks: list[np.ndarray] = []
        if len(self._obs_rad) > 0:
            diff = centers[:, :, None, :] - self._obs_pos[None, None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            g_obs = dist - (radii[None, :, None] + self._obs_rad[None, None, :] + self._clearance_buffer)
            blocks.append(g_obs.reshape(len(centers), -1))
        if self.sim.surface is not None and self.sim.surface.has_body_clearance:
            radii_arr = np.asarray(radii, dtype=float)[None, :]
            cutoff = None if screen_margin is None else (radii_arr + self.sim.surface.sphere_margin + float(screen_margin))
            d_body, _ = self.sim.surface.compute_body_clearance_and_normal(centers, cutoff_distance=cutoff)
            g_body = d_body - (radii_arr + self.sim.surface.sphere_margin)
            blocks.append(g_body)
        return np.concatenate(blocks, axis=1)

    def compute_clearances(self, q_phys_2d: np.ndarray, *, screen_margin: float | None = None) -> np.ndarray:
        """Compute signed clearances ``g (N, P)`` [m] without sphere Jacobians for fast screening and line search."""
        if len(q_phys_2d) == 0 or not self.has_clearances:
            return np.zeros((len(q_phys_2d), 0), dtype=float)
        centers, radii = self._eval_sphere_centers_chunked(q_phys_2d)
        return self._clearances_from_centers(centers, radii, screen_margin=screen_margin)

    def compute_clearance_and_jacobian(
        self, q_phys: np.ndarray, *, screen_margin: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute signed clearances ``g (..., P)`` [m] and physical Jacobians ``A (..., P, n)`` for all obstacles
        and arm-body surface checks along ``q_phys (..., n)``. Feasible region satisfies ``g >= 0``."""
        q_arr = np.asarray(q_phys, dtype=float)
        orig_prefix = q_arr.shape[:-1]
        n = q_arr.shape[-1]
        q_2d = q_arr.reshape(-1, n)
        if len(q_2d) == 0 or not self.has_clearances:
            return np.zeros((*orig_prefix, 0), dtype=float), np.zeros((*orig_prefix, 0, n), dtype=float)

        centers, jacobians, radii = self._eval_spheres_chunked(q_2d)
        g_blocks: list[np.ndarray] = []
        a_blocks: list[np.ndarray] = []

        if len(self._obs_rad) > 0:
            diff = centers[:, :, None, :] - self._obs_pos[None, None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            safe_dist = np.maximum(dist, CLEARANCE_DIST_FLOOR)
            normals = diff / safe_dist[..., None]
            g_obs = dist - (radii[None, :, None] + self._obs_rad[None, None, :] + self._clearance_buffer)
            a_obs = np.einsum("bsod,bsdj->bsoj", normals, jacobians)
            g_blocks.append(g_obs.reshape(len(q_2d), -1))
            a_blocks.append(a_obs.reshape(len(q_2d), -1, n))

        if self.sim.surface is not None and self.sim.surface.has_body_clearance:
            radii_arr = np.asarray(radii, dtype=float)
            cutoff = None if screen_margin is None else (radii_arr + self.sim.surface.sphere_margin + float(screen_margin))[None, :]
            d_body, n_body = self.sim.surface.compute_body_clearance_and_normal(centers, cutoff_distance=cutoff)
            g_body = d_body - (radii_arr[None, :] + self.sim.surface.sphere_margin)
            a_body = np.einsum("bsd,bsdj->bsj", n_body, jacobians)
            g_blocks.append(g_body)
            a_blocks.append(a_body)

        g_all = np.concatenate(g_blocks, axis=1)
        a_all = np.concatenate(a_blocks, axis=1)
        return g_all.reshape(*orig_prefix, g_all.shape[1]), a_all.reshape(*orig_prefix, a_all.shape[1], n)

    def build_item_inequalities(
        self,
        q_item_norm: np.ndarray,
        g_item: np.ndarray,
        a_phys_item: np.ndarray,
        scale_np: np.ndarray,
        lo_norm: np.ndarray,
        hi_norm: np.ndarray,
        *,
        box_margin_norm: np.ndarray,
        clearance_margin: float,
        rhs_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble normalized inequality rows ``(C, b, penalties, active_spec)`` for one config or chunk."""
        is_chunk = q_item_norm.ndim == 2
        if is_chunk:
            horizon, n = q_item_norm.shape
            d_dim = horizon * n
            q_flat = q_item_norm.reshape(-1)
            lo_flat = np.tile(lo_norm, horizon)
            hi_flat = np.tile(hi_norm, horizon)
            bmargin_flat = np.tile(box_margin_norm, horizon)
        else:
            horizon, n = 1, q_item_norm.shape[0]
            d_dim = n
            q_flat = q_item_norm
            lo_flat = lo_norm
            hi_flat = hi_norm
            bmargin_flat = box_margin_norm

        c_rows: list[np.ndarray] = []
        b_rows: list[float] = []
        penalties: list[float] = []

        lo_active = np.flatnonzero(q_flat <= lo_flat + bmargin_flat)
        for col in lo_active:
            row = np.zeros(d_dim, dtype=np.float64)
            row[col] = 1.0
            c_rows.append(row)
            b_rows.append(0.0 if rhs_mode == "cone" else float(lo_flat[col] - q_flat[col]))
            penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else BOX_SLACK_PENALTY)

        hi_active = np.flatnonzero(q_flat >= hi_flat - bmargin_flat)
        for col in hi_active:
            row = np.zeros(d_dim, dtype=np.float64)
            row[col] = -1.0
            c_rows.append(row)
            b_rows.append(0.0 if rhs_mode == "cone" else float(q_flat[col] - hi_flat[col]))
            penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else BOX_SLACK_PENALTY)

        clr_active_parts: list[np.ndarray] = []
        if is_chunk:
            num_clr = g_item.shape[1]
            for h_idx in range(horizon):
                active_clr = np.flatnonzero(g_item[h_idx] < clearance_margin)
                if len(active_clr):
                    clr_active_parts.append(h_idx * num_clr + active_clr)
                for p_idx in active_clr:
                    row = np.zeros(d_dim, dtype=np.float64)
                    row[h_idx * n : (h_idx + 1) * n] = a_phys_item[h_idx, p_idx] * scale_np
                    c_rows.append(row)
                    b_rows.append(0.0 if rhs_mode == "cone" else float(-g_item[h_idx, p_idx]))
                    penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else CLEARANCE_SLACK_PENALTY)
        else:
            active_clr = np.flatnonzero(g_item < clearance_margin)
            if len(active_clr):
                clr_active_parts.append(active_clr)
            for p_idx in active_clr:
                c_rows.append(a_phys_item[p_idx] * scale_np)
                b_rows.append(0.0 if rhs_mode == "cone" else float(-g_item[p_idx]))
                penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else CLEARANCE_SLACK_PENALTY)

        clr_active = np.concatenate(clr_active_parts) if clr_active_parts else np.zeros(0, dtype=np.int64)
        active_spec = (lo_active, hi_active, clr_active)
        if not c_rows:
            return (
                np.zeros((0, d_dim), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                active_spec,
            )
        return np.stack(c_rows), np.asarray(b_rows, dtype=np.float64), np.asarray(penalties, dtype=np.float64), active_spec

    @staticmethod
    def build_soc_rhs(
        active_spec: tuple[np.ndarray, np.ndarray, np.ndarray],
        y_trial_flat: np.ndarray,
        g_trial: np.ndarray,
        lo_item: np.ndarray,
        hi_item: np.ndarray,
    ) -> np.ndarray:
        """Assemble second-order-correction inequality targets from nonlinear trial residuals for active rows."""
        lo_active, hi_active, clr_active = active_spec
        g_flat = g_trial.reshape(-1)
        parts: list[np.ndarray] = []
        if len(lo_active):
            parts.append(lo_item[lo_active] - y_trial_flat[lo_active])
        if len(hi_active):
            parts.append(y_trial_flat[hi_active] - hi_item[hi_active])
        if len(clr_active):
            parts.append(-g_flat[clr_active])
        return np.concatenate(parts).astype(np.float64, copy=False) if parts else np.zeros(0, dtype=np.float64)
