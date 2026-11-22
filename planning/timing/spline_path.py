"""C² cubic spline path geometry over dense joint-space waypoints."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

from planning.timing.blended_path import LINE_MIN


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

    def config(self, s: float) -> np.ndarray:
        return np.asarray(self._cs(float(np.clip(s, 0.0, self.length))), dtype=float)

    def tangent(self, s: float) -> np.ndarray:
        return np.asarray(self._cs1(float(np.clip(s, 0.0, self.length))), dtype=float)

    def curvature(self, s: float) -> np.ndarray:
        return np.asarray(self._cs2(float(np.clip(s, 0.0, self.length))), dtype=float)

    def _eval_q3(self, s_vec: np.ndarray, side: str = "right") -> np.ndarray:
        if side != "left":
            return np.asarray(self._cs3(s_vec), dtype=float)
        knots = self._cs.x
        idx = np.clip(np.searchsorted(knots, s_vec, side="left") - 1, 0, len(knots) - 2)
        return np.asarray(self._cs3.c[0, idx], dtype=float)

    def third_derivative(self, s: float, side: str = "right") -> np.ndarray:
        s_clamped = np.atleast_1d(float(np.clip(s, 0.0, self.length)))
        return self._eval_q3(s_clamped, side=side)[0]

    def eval_derivatives(
        self, s_arr: np.ndarray, side: str = "right"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_vec = np.clip(np.atleast_1d(np.asarray(s_arr, dtype=float)), 0.0, self.length)
        return (
            np.asarray(self._cs(s_vec), dtype=float),
            np.asarray(self._cs1(s_vec), dtype=float),
            np.asarray(self._cs2(s_vec), dtype=float),
            self._eval_q3(s_vec, side=side),
        )

    def discretization_grid(self, num_intervals: int) -> np.ndarray:
        """Knot-aligned spatial grid over ``[0, length]`` with cosine clustering at the start and end."""
        knots = self._cs.x
        n_spans = len(knots) - 1
        if n_spans <= 1 or n_spans >= num_intervals:
            t = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, num_intervals + 1)))
            grid = self.length * t
            grid[0] = 0.0
            grid[-1] = self.length
            return grid
        ds_knots = np.maximum(np.diff(knots), 1e-12)
        counts = np.ones(n_spans, dtype=int)
        remaining = num_intervals - n_spans
        if remaining > 0:
            raw = remaining * ds_knots / float(ds_knots.sum())
            added = np.floor(raw).astype(int)
            counts += added
            leftover = remaining - int(added.sum())
            if leftover > 0:
                counts[np.argsort(-(raw - added))[:leftover]] += 1
        nodes = [0.0]
        for idx in range(n_spans):
            s0 = float(knots[idx])
            s1 = float(knots[idx + 1])
            c = int(counts[idx])
            if idx == 0 and c >= 3:
                t = 1.0 - np.cos(np.linspace(0.0, 0.5 * math.pi, c + 1))
            elif idx == n_spans - 1 and c >= 3:
                t = np.sin(np.linspace(0.0, 0.5 * math.pi, c + 1))
            else:
                t = np.linspace(0.0, 1.0, c + 1)
            pts = s0 + (s1 - s0) * t
            pts[-1] = s1
            nodes.extend(pts[1:].tolist())
        return np.asarray(nodes, dtype=float)
