"""How the Franka system draws a start and a goal in the free-space workspace box and hand cone."""

from __future__ import annotations

import numpy as np

from .pose_sampler import PoseSampler

# A box of TCP positions in front of the base and the hand within HAND_TILT [rad] of HAND_AXIS, which spans pointing
# forward to pointing down
WORKSPACE_BOX = {"x": [0.2, 0.8], "y": [-0.6, 0.6], "z": [0.1, 0.8]}
HAND_AXIS = [1.0, 0.0, -1.0]
HAND_TILT = 0.9

_LOW = np.array([WORKSPACE_BOX[axis][0] for axis in "xyz"])
_HIGH = np.array([WORKSPACE_BOX[axis][1] for axis in "xyz"])
_AXIS = np.array(HAND_AXIS) / np.linalg.norm(HAND_AXIS)


def workspace_contains(position: np.ndarray) -> bool:
    """Whether the TCP ``position`` lies in the workspace box, its faces included."""
    return bool(np.all(position >= _LOW) and np.all(position <= _HIGH))


def sample_hand_rotation(rng: np.random.Generator) -> np.ndarray:
    """A rotation whose z-axis lies uniformly in the solid-angle cone of the hand direction, at a random roll."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(_AXIS[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    side = np.cross(_AXIS, helper)
    side /= np.linalg.norm(side)
    tilt = float(np.arccos(rng.uniform(np.cos(HAND_TILT), 1.0)))
    heading = rng.uniform(0.0, 2 * np.pi)
    z = np.cos(tilt) * _AXIS + np.sin(tilt) * (np.cos(heading) * side + np.sin(heading) * np.cross(_AXIS, side))
    z_helper = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = np.cross(z, z_helper)
    a /= np.linalg.norm(a)
    roll = rng.uniform(0.0, 2 * np.pi)
    x = np.cos(roll) * a + np.sin(roll) * np.cross(z, a)
    return np.column_stack([x, np.cross(z, x), z])


class WorkspaceSampler(PoseSampler):
    """Draws the start configuration and the goal pose in the workspace box in front of the arm."""

    def _draw_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return rng.uniform(_LOW, _HIGH), sample_hand_rotation(rng)
