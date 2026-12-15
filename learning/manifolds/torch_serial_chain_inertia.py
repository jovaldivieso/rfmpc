"""Differentiable batched composite rigid-body inertia matrix M(q) for serial chains."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch

from learning.manifolds.serial_chain_kernel import eval_serial_chain_mass_matrix
from learning.manifolds.torch_serial_chain_kinematics import (
    advance_revolute_joint_frame,
    parse_serial_revolute_chain,
)


class TorchSerialChainInertia:
    """Differentiable batched joint-space mass matrix ``M(q)`` from a Pinocchio serial revolute chain."""

    def __init__(self, model: pin.Model) -> None:
        if any(model.parents[joint] != joint - 1 for joint in range(1, model.njoints)):
            raise ValueError("TorchSerialChainInertia requires a serial chain.")
        self.n = int(model.nq)
        self._axes, self._idx_q, self._joint_transforms_f64 = parse_serial_revolute_chain(model)
        masses: list[float] = []
        levers: list[np.ndarray] = []
        inertias: list[np.ndarray] = []
        for joint in range(1, model.njoints):
            inert = model.inertias[joint]
            masses.append(float(inert.mass))
            levers.append(np.asarray(inert.lever, dtype=np.float64))
            inertias.append(np.asarray(inert.inertia, dtype=np.float64))
        self._masses_f64 = np.asarray(masses, dtype=np.float64)
        self._levers_f64 = np.stack(levers)
        self._inertias_f64 = np.stack(inertias)
        self._armature_f64 = np.asarray(model.armature, dtype=np.float64).reshape(self.n).copy()
        self._jt_r_f64 = np.ascontiguousarray(self._joint_transforms_f64[:, :3, :3], dtype=np.float64)
        self._jt_t_f64 = np.ascontiguousarray(self._joint_transforms_f64[:, :3, 3], dtype=np.float64)
        self._axes_i32 = np.ascontiguousarray(self._axes, dtype=np.int32)
        self._idx_q_i32 = np.ascontiguousarray(self._idx_q, dtype=np.int32)
        self._masses_c = np.ascontiguousarray(self._masses_f64, dtype=np.float64)
        self._levers_c = np.ascontiguousarray(self._levers_f64, dtype=np.float64)
        self._inertias_c = np.ascontiguousarray(self._inertias_f64, dtype=np.float64)
        self._armature_c = np.ascontiguousarray(self._armature_f64, dtype=np.float64)
        self._cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    @property
    def armature(self) -> np.ndarray:
        """Reflected rotor inertia diagonal ``I_a = N^2 * I_m`` [kg*m^2] from the Pinocchio model."""
        return self._armature_f64.copy()

    def _model_tensors(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        key = (device, dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        # Populate lazy buffers outside inference_mode so autograd geodesic solves can save them for backward.
        with torch.inference_mode(False):
            jt = torch.as_tensor(self._joint_transforms_f64, dtype=dtype, device=device)
            entry = (
                jt[:, :3, :3].contiguous(),
                jt[:, :3, 3].contiguous(),
                torch.as_tensor(self._masses_f64, dtype=dtype, device=device),
                torch.as_tensor(self._levers_f64, dtype=dtype, device=device),
                torch.as_tensor(self._inertias_f64, dtype=dtype, device=device),
                torch.as_tensor(self._armature_f64, dtype=dtype, device=device),
                torch.tril(torch.ones((self.n, self.n), dtype=dtype, device=device)),
            )
        self._cache[key] = entry
        return entry

    def compute_mass_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """Compute batched SPD inertia matrix ``M(q)`` in physical joint coordinates.

        Formula (composite kinetic-energy sum, Featherstone CRBA / Pinocchio ``crba``):
            M(q) = diag(armature) + sum_{j=1}^n (m_j J_{v,j}^T J_{v,j} + J_{w,j}^T R_j I_j^{CoM} R_j^T J_{w,j}),
        with CoM ``c_j = o_j + R_j l_j``, ``J_{v,j}[:, k] = w_k x (c_j - o_k)``, ``J_{w,j}[:, k] = w_k`` for ``k <= j``.

        Shapes & units: ``q (..., n)`` [rad] -> ``M (..., n, n)`` [kg*m^2/rad^2] in world/base-aligned frames.
        """
        if not torch.is_grad_enabled() and q.device.type == "cpu":
            m_np = eval_serial_chain_mass_matrix(
                q.detach().numpy(), self._jt_r_f64, self._jt_t_f64, self._axes_i32, self._idx_q_i32,
                self._masses_c, self._levers_c, self._inertias_c, self._armature_c,
            )
            if m_np is not None:
                return torch.from_numpy(m_np).to(dtype=q.dtype)
        dtype = q.dtype
        jt_r, jt_t, masses, levers, inertias, armature, tril = self._model_tensors(q.device, dtype)
        batch_shape = q.shape[:-1]
        rot = torch.eye(3, dtype=dtype, device=q.device).expand(*batch_shape, 3, 3)
        pos = torch.zeros((*batch_shape, 3), dtype=dtype, device=q.device)
        cos_q, sin_q = torch.cos(q), torch.sin(q)

        origins: list[torch.Tensor] = []
        axes_w: list[torch.Tensor] = []
        body_rots: list[torch.Tensor] = []
        body_coms: list[torch.Tensor] = []
        for idx, axis in enumerate(self._axes):
            j_idx = self._idx_q[idx]
            pos, rot, axis_w = advance_revolute_joint_frame(
                pos, rot, jt_t[idx], jt_r[idx], cos_q[..., j_idx], sin_q[..., j_idx], axis
            )
            origins.append(pos)
            axes_w.append(axis_w)
            body_rots.append(rot)
            body_coms.append(pos + torch.matmul(rot, levers[idx]))

        orig_t = torch.stack(origins, dim=-2)
        axes_t = torch.stack(axes_w, dim=-2)
        coms_t = torch.stack(body_coms, dim=-2)
        rots_t = torch.stack(body_rots, dim=-3)
        tril_mask = tril.unsqueeze(-1)
        r_jk = coms_t.unsqueeze(-2) - orig_t.unsqueeze(-3)
        axes_k = axes_t.unsqueeze(-3).expand_as(r_jk)
        jv = torch.linalg.cross(axes_k, r_jk, dim=-1) * tril_mask
        jw = axes_k * tril_mask
        i_world = torch.matmul(torch.matmul(rots_t, inertias), rots_t.transpose(-1, -2))
        m_lin = torch.einsum("j,...jkc,...jlc->...kl", masses, jv, jv)
        m_ang = torch.einsum("...jkc,...jcd,...jld->...kl", jw, i_world, jw)
        mass_mat = torch.diag(armature) + m_lin + m_ang
        return 0.5 * (mass_mat + mass_mat.transpose(-1, -2))
