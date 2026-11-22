"""Differentiable batched serial-chain forward kinematics and TCP Jacobians in PyTorch."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch
from torch import nn

_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def _axis_rotation_batch(axis: int, theta: torch.Tensor) -> torch.Tensor:
    """Batched homogeneous ``4x4`` rotation matrices about coordinate axis ``0`` (X), ``1`` (Y), or ``2`` (Z)."""
    c, s = torch.cos(theta), torch.sin(theta)
    out = torch.zeros((*theta.shape, 4, 4), dtype=theta.dtype, device=theta.device)
    out[..., 3, 3] = 1.0
    if axis == 0:
        out[..., 0, 0] = 1.0
        out[..., 1, 1], out[..., 1, 2] = c, -s
        out[..., 2, 1], out[..., 2, 2] = s, c
    elif axis == 1:
        out[..., 1, 1] = 1.0
        out[..., 0, 0], out[..., 0, 2] = c, s
        out[..., 2, 0], out[..., 2, 2] = -s, c
    else:
        out[..., 2, 2] = 1.0
        out[..., 0, 0], out[..., 0, 1] = c, -s
        out[..., 1, 0], out[..., 1, 1] = s, c
    return out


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
            joint_transforms = torch.as_tensor(self._joint_transforms_f64, dtype=torch.float64, device=q.device)
            tcp_transform = torch.as_tensor(self._tcp_transform_f64, dtype=torch.float64, device=q.device)
        else:
            joint_transforms = self.joint_transforms.to(device=q.device, dtype=dtype)
            tcp_transform = self.tcp_transform.to(device=q.device, dtype=dtype)
        transform = torch.eye(4, dtype=dtype, device=q.device).expand(*q.shape[:-1], 4, 4)

        origins: list[torch.Tensor] = []
        axes: list[torch.Tensor] = []
        for idx, axis in enumerate(self._axes):
            transform = transform @ joint_transforms[idx]
            transform = transform @ _axis_rotation_batch(axis, q[..., self._idx_q[idx]])
            origins.append(transform[..., :3, 3])
            axes.append(transform[..., :3, axis])

        transform = transform @ tcp_transform
        positions = transform[..., :3, 3]
        rotations = transform[..., :3, :3]
        z_axis = rotations[..., :, 2]

        pos_jac = torch.stack([torch.linalg.cross(axes[j], positions - origins[j], dim=-1) for j in range(self.n)], dim=-1)
        z_jac = torch.stack([torch.linalg.cross(axes[j], z_axis, dim=-1) for j in range(self.n)], dim=-1)
        return positions, rotations, pos_jac, z_jac
