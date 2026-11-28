"""Differentiable batched serial-chain forward kinematics and TCP Jacobians in PyTorch."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch
from torch import nn

_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


class TorchSerialChainKinematics(nn.Module):
    """Differentiable batched forward kinematics and geometric TCP Jacobians from a Pinocchio serial chain."""

    def __init__(self, model: pin.Model, frame_id: int) -> None:
        super().__init__()
        frame = model.frames[frame_id]
        if frame.parentJoint != model.njoints - 1 or any(
            model.parents[joint] != joint - 1 for joint in range(1, model.njoints)
        ):
            raise ValueError("TorchSerialChainKinematics requires a serial chain with TCP on the last joint.")
        self.n = int(model.nq)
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
        self._axes: tuple[int, ...] = tuple(axes)
        self._idx_q: tuple[int, ...] = tuple(idx_q_list)
        self._joint_transforms_f64 = np.stack(joint_transforms)
        self._tcp_transform_f64 = frame.placement.homogeneous.astype(np.float64)
        jt_f64 = torch.as_tensor(self._joint_transforms_f64, dtype=torch.float64)
        tcp_f64 = torch.as_tensor(self._tcp_transform_f64, dtype=torch.float64)
        self._joint_rotations_f64 = jt_f64[:, :3, :3].contiguous()
        self._joint_translations_f64 = jt_f64[:, :3, 3].contiguous()
        self._tcp_rotation_f64 = tcp_f64[:3, :3].contiguous()
        self._tcp_translation_f64 = tcp_f64[:3, 3].contiguous()
        jt_f32 = torch.as_tensor(self._joint_transforms_f64.astype(np.float32), dtype=torch.float32)
        tcp_f32 = torch.as_tensor(self._tcp_transform_f64.astype(np.float32), dtype=torch.float32)
        self._joint_rotations_f32 = jt_f32[:, :3, :3].contiguous()
        self._joint_translations_f32 = jt_f32[:, :3, 3].contiguous()
        self._tcp_rotation_f32 = tcp_f32[:3, :3].contiguous()
        self._tcp_translation_f32 = tcp_f32[:3, 3].contiguous()
        self.register_buffer(
            "joint_transforms",
            torch.tensor(self._joint_transforms_f64.astype(np.float32), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "tcp_transform",
            torch.tensor(self._tcp_transform_f64.astype(np.float32), dtype=torch.float32),
            persistent=False,
        )

    def tcp_kinematics(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(positions (..., 3), rotations (..., 3, 3), pos_jacobians (..., 3, n), z_jacobians (..., 3, n))``."""
        dtype = q.dtype
        if dtype == torch.float64:
            jt_r = self._joint_rotations_f64.to(device=q.device)
            jt_t = self._joint_translations_f64.to(device=q.device)
            tcp_r = self._tcp_rotation_f64.to(device=q.device)
            tcp_t = self._tcp_translation_f64.to(device=q.device)
        elif dtype == torch.float32 and q.device.type == "cpu":
            jt_r = self._joint_rotations_f32
            jt_t = self._joint_translations_f32
            tcp_r = self._tcp_rotation_f32
            tcp_t = self._tcp_translation_f32
        else:
            jt = self.joint_transforms.to(device=q.device, dtype=dtype)
            tcp = self.tcp_transform.to(device=q.device, dtype=dtype)
            jt_r, jt_t, tcp_r, tcp_t = jt[:, :3, :3], jt[:, :3, 3], tcp[:3, :3], tcp[:3, 3]

        batch_shape = q.shape[:-1]
        rot = torch.eye(3, dtype=dtype, device=q.device).expand(*batch_shape, 3, 3)
        pos = torch.zeros((*batch_shape, 3), dtype=dtype, device=q.device)
        cos_q, sin_q = torch.cos(q), torch.sin(q)

        origins: list[torch.Tensor] = []
        axes: list[torch.Tensor] = []
        for idx, axis in enumerate(self._axes):
            pos = pos + torch.matmul(rot, jt_t[idx])
            rot = torch.matmul(rot, jt_r[idx])
            j_idx = self._idx_q[idx]
            c = cos_q[..., j_idx].unsqueeze(-1)
            s = sin_q[..., j_idx].unsqueeze(-1)
            if axis == 0:
                c1, c2 = rot[..., :, 1], rot[..., :, 2]
                rot = torch.stack([rot[..., :, 0], c * c1 + s * c2, -s * c1 + c * c2], dim=-1)
            elif axis == 1:
                c0, c2 = rot[..., :, 0], rot[..., :, 2]
                rot = torch.stack([c * c0 - s * c2, rot[..., :, 1], s * c0 + c * c2], dim=-1)
            else:
                c0, c1 = rot[..., :, 0], rot[..., :, 1]
                rot = torch.stack([c * c0 + s * c1, -s * c0 + c * c1, rot[..., :, 2]], dim=-1)
            origins.append(pos)
            axes.append(rot[..., :, axis])

        positions = pos + torch.matmul(rot, tcp_t)
        rotations = torch.matmul(rot, tcp_r)
        z_axis = rotations[..., :, 2]

        pos_jac = torch.stack([torch.linalg.cross(axes[j], positions - origins[j], dim=-1) for j in range(self.n)], dim=-1)
        z_jac = torch.stack([torch.linalg.cross(axes[j], z_axis, dim=-1) for j in range(self.n)], dim=-1)
        return positions, rotations, pos_jac, z_jac
