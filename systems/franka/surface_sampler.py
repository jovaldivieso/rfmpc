"""IK sampler drawing start configurations and goal poses on a ``SurfaceModel`` standoff manifold."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .pose_sampler import IK_STARTS, PoseSampler
from .workspace_sampler import workspace_contains

if TYPE_CHECKING:
    from systems.manifolds.surface_model import SurfaceModel


class SurfaceSampler(PoseSampler):
    """Draws the start configuration and the goal pose on a ``SurfaceModel`` standoff manifold."""

    def __init__(
        self,
        surface: SurfaceModel,
        inverse_kinematics: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
        is_valid: Callable[[np.ndarray], bool],
    ) -> None:
        super().__init__(inverse_kinematics, lower, upper, is_valid)
        self._surface = surface

    def _draw_pose(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return self._surface.sample_pose(rng)

    def _reach(self, position: np.ndarray, rotation: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        """Select a valid IK configuration nearest to joint mid-range so surface paths stay on one connected sheet."""
        if not workspace_contains(position):
            return None
        q_mid = 0.5 * (self._lower + self._upper)
        half_range = np.maximum(0.5 * (self._upper - self._lower), 1e-6)
        candidates: list[np.ndarray] = []
        for attempt in range(IK_STARTS):
            sigma = 0.35 if attempt < IK_STARTS // 2 else 0.85
            q_seed = np.clip(q_mid + rng.normal(0.0, sigma, len(q_mid)), self._lower, self._upper)
            try:
                q = self._inverse_kinematics(position, rotation, q_seed)
            except RuntimeError:
                continue
            if self._is_valid(q):
                candidates.append(q)
        if not candidates:
            return None
        return min(candidates, key=lambda q: float(np.sum(((q - q_mid) / half_range) ** 2)))
