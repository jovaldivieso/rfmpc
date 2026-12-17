"""Differentiable batched serial-chain forward kinematics and TCP Jacobians in PyTorch."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch

from learning.manifolds.serial_chain_kernel import eval_serial_chain_tcp_kinematics

_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def parse_serial_revolute_chain(model: pin.Model) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray]:
    """Validate a serial revolute Pinocchio chain and return ``(axes, idx_q, joint_transforms_f64)``."""
    joint_transforms = []
    axes: list[int] = []
    idx_q_list: list[int] = []
    for joint in range(1, model.njoints):
        shortname = model.joints[joint].shortname()
        axis_char = shortname[-1]
        if shortname != f"JointModelR{axis_char}" or axis_char not in _AXIS_INDEX:
            raise ValueError(f"Joint {model.names[joint]} is not a revolute coordinate-axis joint.")
        joint_transforms.append(model.jointPlacements[joint].homogeneous.astype(np.float64))
        axes.append(_AXIS_INDEX[axis_char])
        idx_q_list.append(int(model.joints[joint].idx_q))
    return tuple(axes), tuple(idx_q_list), np.stack(joint_transforms)


def advance_revolute_joint_frame(
    pos: torch.Tensor,
    rot: torch.Tensor,
    jt_t: torch.Tensor,
    jt_r: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance ``(pos, rot)`` across one fixed placement ``(jt_t, jt_r)`` and coordinate-axis rotation ``(cos_q, sin_q)``.

    Returns ``(new_pos, new_rot, axis_world)`` in the base frame.
    """
    pos = pos + torch.matmul(rot, jt_t)
    rot = torch.matmul(rot, jt_r)
    c = cos_q.unsqueeze(-1)
    s = sin_q.unsqueeze(-1)
    if axis == 0:
        c1, c2 = rot[..., :, 1], rot[..., :, 2]
        rot = torch.stack([rot[..., :, 0], c * c1 + s * c2, -s * c1 + c * c2], dim=-1)
    elif axis == 1:
        c0, c2 = rot[..., :, 0], rot[..., :, 2]
        rot = torch.stack([c * c0 - s * c2, rot[..., :, 1], s * c0 + c * c2], dim=-1)
    else:
        c0, c1 = rot[..., :, 0], rot[..., :, 1]
        rot = torch.stack([c * c0 + s * c1, -s * c0 + c * c1, rot[..., :, 2]], dim=-1)
    return pos, rot, rot[..., :, axis]


class TorchSerialChainKinematics:
    """Differentiable batched forward kinematics and geometric TCP Jacobians from a Pinocchio serial chain."""

    def __init__(self, model: pin.Model, frame_id: int) -> None:
        frame = model.frames[frame_id]
        if frame.parentJoint != model.njoints - 1 or any(
            model.parents[joint] != joint - 1 for joint in range(1, model.njoints)
        ):
            raise ValueError("TorchSerialChainKinematics requires a serial chain with TCP on the last joint.")
        self.n = int(model.nq)
        self._axes, self._idx_q, self._joint_transforms_f64 = parse_serial_revolute_chain(model)
        self.is_identity_idx_q = self._idx_q == tuple(range(self.n))
        self._tcp_transform_f64 = frame.placement.homogeneous.astype(np.float64)
        self._jt_r_f64 = np.ascontiguousarray(self._joint_transforms_f64[:, :3, :3], dtype=np.float64)
        self._jt_t_f64 = np.ascontiguousarray(self._joint_transforms_f64[:, :3, 3], dtype=np.float64)
        self._tcp_r_f64 = np.ascontiguousarray(self._tcp_transform_f64[:3, :3], dtype=np.float64)
        self._tcp_t_f64 = np.ascontiguousarray(self._tcp_transform_f64[:3, 3], dtype=np.float64)
        self._axes_i32 = np.ascontiguousarray(self._axes, dtype=np.int32)
        self._idx_q_i32 = np.ascontiguousarray(self._idx_q, dtype=np.int32)
        self._transforms_cache: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def c_kernel_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pre-packed contiguous placement rotations, translations, joint axes, and joint indices for C99 kernels."""
        return self._jt_r_f64, self._jt_t_f64, self._axes_i32, self._idx_q_i32

    def _placement_tensors(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._transforms_cache.get(key)
        if cached is not None:
            return cached
        # Populate lazy buffers outside inference_mode so autograd geodesic solves can save them for backward.
        with torch.inference_mode(False):
            jt = torch.as_tensor(self._joint_transforms_f64, dtype=dtype, device=device)
            tcp = torch.as_tensor(self._tcp_transform_f64, dtype=dtype, device=device)
            entry = (
                jt[:, :3, :3].contiguous(),
                jt[:, :3, 3].contiguous(),
                tcp[:3, :3].contiguous(),
                tcp[:3, 3].contiguous(),
            )
        self._transforms_cache[key] = entry
        return entry

    def joint_frames_and_axes(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute cumulative joint origins ``o_j (..., n, 3)``, rotations ``R_j (..., n, 3, 3)``, and axes ``omega_j (..., n, 3)``."""
        dtype = q.dtype
        jt_r, jt_t, _, _ = self._placement_tensors(q.device, dtype)
        batch_shape = q.shape[:-1]
        rot = torch.eye(3, dtype=dtype, device=q.device).expand(*batch_shape, 3, 3)
        pos = torch.zeros((*batch_shape, 3), dtype=dtype, device=q.device)
        cos_q, sin_q = torch.cos(q), torch.sin(q)

        origins: list[torch.Tensor] = []
        rots: list[torch.Tensor] = []
        axes: list[torch.Tensor] = []
        for idx, axis in enumerate(self._axes):
            j_idx = self._idx_q[idx]
            pos, rot, axis_w = advance_revolute_joint_frame(
                pos, rot, jt_t[idx], jt_r[idx], cos_q[..., j_idx], sin_q[..., j_idx], axis
            )
            origins.append(pos)
            rots.append(rot)
            axes.append(axis_w)
        return torch.stack(origins, dim=-2), torch.stack(rots, dim=-3), torch.stack(axes, dim=-2)

    def tcp_kinematics(
        self, q: torch.Tensor, *, axis_index: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute batched TCP pose and base-frame geometric Jacobians for serial revolute joints.

        Formula (standard serial-chain forward kinematics & geometric Jacobian):
        with cumulative joint frame origins ``o_j`` and unit rotation axes ``omega_j`` in the base frame:
            p_tcp    = o_n + R_n p_{n,tcp},     R_tcp = R_n R_{n,tcp},     e_tcp = R_tcp[:, axis_index]
            J_{p,j}  = omega_j x (p_tcp - o_j),
            J_{e,j}  = omega_j x e_tcp.

        Shapes & frames (world/base frame; physical meters and radians):
            ``q (..., n) -> (positions (..., 3), rotations (..., 3, 3), pos_jacobians (..., 3, n), axis_jacobians (..., 3, n))``.
        """
        ax = int(axis_index)
        if ax == 2 and not torch.is_grad_enabled() and q.device.type == "cpu":
            res = eval_serial_chain_tcp_kinematics(
                q.detach().numpy(), self._jt_r_f64, self._jt_t_f64,
                self._tcp_r_f64, self._tcp_t_f64, self._axes_i32, self._idx_q_i32,
            )
            if res is not None:
                pos, rot, pos_jac, z_jac = res
                dt = q.dtype
                return (
                    torch.from_numpy(pos).to(dtype=dt),
                    torch.from_numpy(rot).to(dtype=dt),
                    torch.from_numpy(pos_jac).to(dtype=dt),
                    torch.from_numpy(z_jac).to(dtype=dt),
                )
        _, _, tcp_r, tcp_t = self._placement_tensors(q.device, q.dtype)
        orig_t, rots_t, axes_t = self.joint_frames_and_axes(q)
        end_pos = orig_t[..., -1, :]
        end_rot = rots_t[..., -1, :, :]
        positions = end_pos + torch.matmul(end_rot, tcp_t)
        rotations = torch.matmul(end_rot, tcp_r)
        axis_vec = rotations[..., :, ax]

        pos_jac = torch.linalg.cross(axes_t, positions.unsqueeze(-2) - orig_t, dim=-1).transpose(-1, -2)
        axis_jac = torch.linalg.cross(axes_t, axis_vec.unsqueeze(-2).expand_as(axes_t), dim=-1).transpose(-1, -2)
        return positions, rotations, pos_jac, axis_jac
