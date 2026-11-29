"""C² cubic spline path geometry over dense joint-space waypoints."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from planning.timing.blended_path import LINE_MIN
from planning.timing.path_geometry import GRID_WEIGHT_FLOOR, GridSpan, PathDerivatives, allocate_clustered_grid


class SplinePath:
    """C² cubic spline interpolating dense smooth waypoints (e.g. surface geodesic IK waypoints) by chord length."""

    def __init__(self, waypoints: np.ndarray) -> None:
        points = np.asarray(waypoints, dtype=float)
        if points.ndim != 2 or len(points) < 2:
            raise ValueError(f"A path needs at least two waypoints of joint positions, got {points.shape}.")
        keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > LINE_MIN])
        points = points[keep]
        if len(points) < 2:
            raise ValueError("A path needs two different waypoints.")
        self.n = int(points.shape[1])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        self.length = float(s[-1])
        bc = "not-a-knot" if len(points) >= 3 else "natural"
        self._cs = CubicSpline(s, points, axis=0, bc_type=bc)
        self._cs1 = self._cs.derivative(1)
        self._cs2 = self._cs.derivative(2)
        self._cs3 = self._cs.derivative(3)

    def _evaluate_third_derivative(self, s_vec: np.ndarray, side: str = "right") -> np.ndarray:
        if side != "left":
            return np.asarray(self._cs3(s_vec), dtype=float)
        knots = self._cs.x
        idx = np.clip(np.searchsorted(knots, s_vec, side="left") - 1, 0, len(knots) - 2)
        return np.asarray(self._cs3.c[0, idx], dtype=float)

    def evaluate_path_derivatives(self, s_values: np.ndarray, side: str = "right") -> PathDerivatives:
        s_vec = np.clip(np.atleast_1d(np.asarray(s_values, dtype=float)), 0.0, self.length)
        return PathDerivatives(
            q=np.asarray(self._cs(s_vec), dtype=float),
            dq_ds=np.asarray(self._cs1(s_vec), dtype=float),
            d2q_ds2=np.asarray(self._cs2(s_vec), dtype=float),
            d3q_ds3=self._evaluate_third_derivative(s_vec, side=side),
        )

    def build_discretization_grid(self, num_intervals: int) -> np.ndarray:
        """Knot-aligned spatial grid over ``[0, length]`` with cosine clustering at the start and end."""
        knots = self._cs.x
        n_spans = len(knots) - 1
        ds_knots = np.maximum(np.diff(knots), GRID_WEIGHT_FLOOR)
        spans = [
            GridSpan(
                float(knots[idx]),
                float(knots[idx + 1]),
                float(ds_knots[idx]),
                cluster_mode="start" if idx == 0 else ("end" if idx == n_spans - 1 else ""),
                min_intervals=1,
            )
            for idx in range(n_spans)
        ]
        return allocate_clustered_grid(spans, num_intervals, self.length, fallback_cosine=True)
