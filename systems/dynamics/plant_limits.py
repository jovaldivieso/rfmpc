"""Dimension and kinematic limits specification for triple-integrator dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlantLimits:
    """The dimension and limits of a triple-integrator plant. The position limits may be infinite; ``path_lower`` and
    ``path_upper`` are the finite box path planners search in (default: the position limits)."""

    n: int
    lower_position: np.ndarray
    upper_position: np.ndarray
    max_velocity: np.ndarray
    max_acceleration: np.ndarray
    max_jerk: np.ndarray
    path_lower: np.ndarray | None = None
    path_upper: np.ndarray | None = None
