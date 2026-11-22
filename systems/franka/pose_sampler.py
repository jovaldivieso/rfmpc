"""Abstract base IK pose sampler for FR3 start and goal sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

POSE_ATTEMPTS = 100  # poses drawn per start or goal
IK_STARTS = 6  # random configurations inverse kinematics starts from for a pose, which is dropped when none gives a valid one


class PoseSampler(ABC):
    """Shared IK sampling mechanics over a subclass-supplied target pose distribution."""

    def __init__(
        self,
        inverse_kinematics: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
        is_valid: Callable[[np.ndarray], bool],
    ) -> None:
        self._inverse_kinematics = inverse_kinematics
        self._lower, self._upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        self._is_valid = is_valid

    def configuration(self, rng: np.random.Generator) -> np.ndarray:
        """A valid configuration whose TCP pose satisfies the sampler's domain."""
        return self._reach_sampled(rng)[1]

    def goal(self, rng: np.random.Generator) -> np.ndarray:
        """A goal pose ``[position, rotation matrix row-major]`` that a valid configuration reaches."""
        position, _, rotation = self._reach_sampled(rng)
        return np.concatenate([position, rotation.ravel()])

    @abstractmethod
    def _draw_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw a candidate TCP ``(position (3,), rotation (3, 3))`` in the sampler's domain."""

    def _reach_sampled(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for _ in range(POSE_ATTEMPTS):
            position, rotation = self._draw_pose(rng)
            q = self._reach(position, rotation, rng)
            if q is not None:
                return position, q, rotation
        raise RuntimeError(f"Unable to sample a reachable pose in {POSE_ATTEMPTS} attempts.")

    def _reach(self, position: np.ndarray, rotation: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        """The first valid configuration of the pose that inverse kinematics finds from random starts, or None."""
        for _ in range(IK_STARTS):
            try:
                q = self._inverse_kinematics(position, rotation, rng.uniform(self._lower, self._upper))
            except RuntimeError:
                continue
            if self._is_valid(q):
                return q
        return None
