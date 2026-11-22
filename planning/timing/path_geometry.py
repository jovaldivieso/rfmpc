"""Protocol for C² joint-space path geometries used in 3rd-order time parameterization."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class PathGeometry(Protocol):
    """C² geometric path ``q(s)`` over ``s in [0, length]`` with analytical derivatives up to 3rd order."""

    n: int
    length: float

    def config(self, s: float) -> np.ndarray: ...

    def tangent(self, s: float) -> np.ndarray: ...

    def curvature(self, s: float) -> np.ndarray: ...

    def third_derivative(self, s: float, side: str = "right") -> np.ndarray: ...

    def eval_derivatives(
        self, s_arr: np.ndarray, side: str = "right"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...

    def discretization_grid(self, num_intervals: int) -> np.ndarray: ...
