"""Blended piecewise line-and-cubic-B-spline joint-space path geometry."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from planning.timing.path_geometry import GridSpan, PathDerivatives, allocate_clustered_grid

FLAT = 1e-6  # [rad] turning angle below which a waypoint is collinear and skipped
LINE_MIN = 1e-9  # [rad] minimum straight-line segment length
RDP_TOLERANCE_FRACTION = 0.1  # fraction of max_deviation budgeted to Ramer-Douglas-Peucker pruning
BLEND_DEVIATION_REMAINING_FRACTION = 0.9  # remaining corner-deviation budget when RDP pruned interior points
HAIRPIN_ANGLE_MARGIN = 1e-3  # [rad] angle margin below pi rejecting reversals without stopping
RDP_ZERO_SEGMENT_EPS = 1e-12  # [rad] chord threshold below which RDP compares distance to start directly
BLEND_GRID_REACH_MULTIPLIER = 3.0  # weighting multiplier for curved blend spans in grid allocation
BLEND_GRID_MIN_LENGTH_FRACTION = 0.05  # minimum fraction of total path length assigned to each blend half-span


class PathSegment(ABC):
    """Abstract arc-length-parameterized piece of a ``BlendedPath``."""

    length: float

    @abstractmethod
    def evaluate_at(self, s: float, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(q(s), dq/ds, d²q/ds², d³q/ds³)`` at local arc coordinate ``s in [0, length]``."""

    @abstractmethod
    def build_grid_spans(
        self, s0: float, s1: float, *, is_first: bool, is_last: bool, total_length: float
    ) -> list[GridSpan]:
        """Return discretization grid spans covering ``[s0, s1]``."""


class CubicBlendSegment(PathSegment):
    """Symmetric 2-span uniform cubic B-spline blend of parameter length ``2 * reach`` around ``corner``.

    Ensures exact C² continuity across line-blend joins (``q''(0) = q''(2*reach) = 0``), finite piecewise-constant
    third derivative ``q'''``, convex-hull containment, and exact corner deviation ``(reach / 3) * sin(angle / 2)``.
    """

    def __init__(self, corner: np.ndarray, y_before: np.ndarray, y_after: np.ndarray, reach: float) -> None:
        self.y_before = y_before
        self.y_after = y_after
        self.reach = float(reach)
        self.length = 2.0 * self.reach
        self._diff = y_after - y_before
        self._a_pt = corner - self.reach * y_before
        self._b_pt = corner + self.reach * y_after

    def evaluate_at(self, s: float, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(q(s), dq/ds, d²q/ds², d³q/ds³)`` on the symmetric 2-span cubic B-spline blend.

        Formula (uniform cubic B-spline corner blend of half-length ``d = reach``, own derivation):
        - First half ``s in [0, d)`` (or ``s == d, side == "left"``), ``u = s / d in [0, 1]``:
            q(s)   = a_pt + d * (u * y_before + (u^3 / 6) * (y_after - y_before))
            q'(s)  = y_before + 0.5 * u^2 * (y_after - y_before)
            q''(s) = (u / d) * (y_after - y_before),   q'''(s) = (y_after - y_before) / d^2
        - Second half ``s in [d, 2d]``, ``v = (2d - s) / d in [0, 1]``:
            q(s)   = b_pt - d * (v * y_after - (v^3 / 6) * (y_after - y_before))
            q'(s)  = y_after - 0.5 * v^2 * (y_after - y_before)
            q''(s) = (v / d) * (y_after - y_before),   q'''(s) = -(y_after - y_before) / d^2.

        Shapes: scalar ``s in [0, 2*reach]`` -> four ``(n,)`` joint-space derivative vectors [rad, -, 1/rad, 1/rad²].
        """
        d = self.reach
        first_half = (s < d) or (s == d and side == "left")
        if first_half:
            u = s / d
            q = self._a_pt + d * (u * self.y_before + (u**3 / 6.0) * self._diff)
            q1 = self.y_before + 0.5 * (u**2) * self._diff
            q2 = (u / d) * self._diff
            q3 = self._diff / (d**2)
            return q, q1, q2, q3
        v = (self.length - s) / d
        q = self._b_pt - d * (v * self.y_after - (v**3 / 6.0) * self._diff)
        q1 = self.y_after - 0.5 * (v**2) * self._diff
        q2 = (v / d) * self._diff
        q3 = -self._diff / (d**2)
        return q, q1, q2, q3

    def build_grid_spans(
        self, s0: float, s1: float, *, is_first: bool, is_last: bool, total_length: float
    ) -> list[GridSpan]:
        del is_first, is_last
        d = self.reach
        weight = max(BLEND_GRID_REACH_MULTIPLIER * d, BLEND_GRID_MIN_LENGTH_FRACTION * total_length)
        return [
            GridSpan(s0, s0 + d, weight, min_intervals=2),
            GridSpan(s0 + d, s1, weight, min_intervals=2),
        ]


class LineSegment(PathSegment):
    """Straight joint-space segment parameterized by Euclidean arc length (unit speed)."""

    def __init__(self, start: np.ndarray, end: np.ndarray) -> None:
        self.length = float(np.linalg.norm(end - start))
        self._start = start
        self._direction = (end - start) / self.length
        self._zero = np.zeros_like(start)

    def evaluate_at(self, s: float, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del side
        return self._start + s * self._direction, self._direction, self._zero, self._zero

    def build_grid_spans(
        self, s0: float, s1: float, *, is_first: bool, is_last: bool, total_length: float
    ) -> list[GridSpan]:
        del total_length
        cluster = ("start" if is_first else "") + ("end" if is_last else "")
        return [GridSpan(s0, s1, s1 - s0, cluster_mode=cluster, min_intervals=1)]


def _rdp_prune(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification keeping start, end, and every corner exceeding ``tolerance``."""
    if len(points) <= 2 or tolerance <= 0.0:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start_idx, end_idx = stack.pop()
        if end_idx <= start_idx + 1:
            continue
        segment = points[end_idx] - points[start_idx]
        seg_len = float(np.linalg.norm(segment))
        interior = points[start_idx + 1 : end_idx]
        if seg_len < RDP_ZERO_SEGMENT_EPS:
            dists = np.linalg.norm(interior - points[start_idx], axis=1)
        else:
            direction = segment / seg_len
            proj = np.clip((interior - points[start_idx]) @ direction, 0.0, seg_len)
            dists = np.linalg.norm(interior - (points[start_idx] + proj[:, None] * direction), axis=1)
        farthest = int(np.argmax(dists))
        if dists[farthest] > tolerance or (start_idx == 0 and end_idx == len(points) - 1 and seg_len < LINE_MIN):
            mid = start_idx + 1 + farthest
            keep[mid] = True
            stack.append((start_idx, mid))
            stack.append((mid, end_idx))
    return points[keep]


def _drop_collinear(points: np.ndarray) -> np.ndarray:
    """Drop interior waypoints whose turning angle is below ``FLAT``."""
    if len(points) <= 2:
        return points
    kept = [points[0]]
    for idx in range(1, len(points) - 1):
        before = points[idx] - kept[-1]
        after = points[idx + 1] - points[idx]
        len_b, len_a = float(np.linalg.norm(before)), float(np.linalg.norm(after))
        if len_b <= LINE_MIN or len_a <= LINE_MIN:
            continue
        angle = math.acos(float(np.clip((before / len_b) @ (after / len_a), -1.0, 1.0)))
        if angle >= FLAT:
            kept.append(points[idx])
    kept.append(points[-1])
    return np.asarray(kept, dtype=float)


class BlendedPath:
    """Waypoints joined by straight lines and C² cubic B-spline blends within ``max_deviation`` [rad] of every corner."""

    def __init__(self, waypoints: np.ndarray, max_deviation: float) -> None:
        points = np.asarray(waypoints, dtype=float)
        if points.ndim != 2 or len(points) < 2:
            raise ValueError(f"A path needs at least two waypoints of joint positions, got {points.shape}.")
        if max_deviation <= 0.0:
            raise ValueError("'max_deviation' must be positive.")
        keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > LINE_MIN])
        points = points[keep]
        if len(points) < 2:
            raise ValueError("A path needs two different waypoints.")
        pruned = _rdp_prune(points, RDP_TOLERANCE_FRACTION * float(max_deviation))
        blend_deviation = (
            BLEND_DEVIATION_REMAINING_FRACTION * float(max_deviation)
            if len(pruned) < len(points)
            else float(max_deviation)
        )
        cleaned = _drop_collinear(pruned)
        self.n = int(cleaned.shape[1])
        self._segments = self._build(cleaned, blend_deviation)
        self._starts = np.concatenate([[0.0], np.cumsum([segment.length for segment in self._segments])])
        self.length = float(self._starts[-1])
        self._start_list = self._starts[:-1].tolist()

    @staticmethod
    def _build(points: np.ndarray, max_deviation: float) -> list[PathSegment]:
        """Partition polyline ``points`` into alternating ``LineSegment`` and ``CubicBlendSegment`` pieces.

        Formula (corner deviation of symmetric 2-span cubic B-spline): at the blend midpoint ``s = d`` (``u = 1``),
        ``q(d) - corner = -(d / 6) (y_before - y_after)``, whose Euclidean norm is ``(d / 3) * sin(angle / 2)``.
        Choosing ``reach = min(len_b / 2, len_a / 2, 3 * max_deviation / sin(angle / 2))`` guarantees non-overlapping
        blends and exact deviation ``<= max_deviation``.
        """
        segments: list[PathSegment] = []
        line_start = points[0]
        for index in range(1, len(points) - 1):
            before, after = points[index] - points[index - 1], points[index + 1] - points[index]
            len_b, len_a = float(np.linalg.norm(before)), float(np.linalg.norm(after))
            y_before, y_after = before / len_b, after / len_a
            angle = math.acos(float(np.clip(y_before @ y_after, -1.0, 1.0)))
            if angle < FLAT:
                continue
            if angle > math.pi - HAIRPIN_ANGLE_MARGIN:
                raise ValueError("The path turns back on itself: it has to stop at that waypoint.")
            reach = min(len_b / 2.0, len_a / 2.0, 3.0 * max_deviation / math.sin(angle / 2.0))
            blend_start = points[index] - reach * y_before
            if float(np.linalg.norm(blend_start - line_start)) > LINE_MIN:
                segments.append(LineSegment(line_start, blend_start))
            segments.append(CubicBlendSegment(points[index], y_before, y_after, reach))
            line_start = points[index] + reach * y_after
        if float(np.linalg.norm(points[-1] - line_start)) > LINE_MIN:
            segments.append(LineSegment(line_start, points[-1]))
        return segments

    def _locate(self, s: float, side: str = "right") -> tuple[PathSegment, float]:
        s_clamped = float(np.clip(s, 0.0, self.length))
        search_side = "left" if (side == "left" and s_clamped > 0.0) else "right"
        index = min(max(int(np.searchsorted(self._starts[:-1], s_clamped, side=search_side)) - 1, 0), len(self._segments) - 1)
        local = float(np.clip(s_clamped - self._start_list[index], 0.0, self._segments[index].length))
        return self._segments[index], local

    def evaluate_path_derivatives(self, s_values: np.ndarray, side: str = "right") -> PathDerivatives:
        s_vec = np.clip(np.atleast_1d(np.asarray(s_values, dtype=float)), 0.0, self.length)
        count = len(s_vec)
        q = np.empty((count, self.n), dtype=float)
        dq_ds = np.empty_like(q)
        d2q_ds2 = np.empty_like(q)
        d3q_ds3 = np.empty_like(q)
        for row, s in enumerate(s_vec):
            segment, local = self._locate(float(s), side=side)
            q[row], dq_ds[row], d2q_ds2[row], d3q_ds3[row] = segment.evaluate_at(local, side=side)
        return PathDerivatives(q=q, dq_ds=dq_ds, d2q_ds2=d2q_ds2, d3q_ds3=d3q_ds3)

    def build_discretization_grid(self, num_intervals: int) -> np.ndarray:
        """Spatial grid placing exact nodes at segment boundaries and blend midpoints with endpoint cosine clustering."""
        spans: list[GridSpan] = []
        last_idx = len(self._segments) - 1
        for idx, segment in enumerate(self._segments):
            spans.extend(
                segment.build_grid_spans(
                    float(self._starts[idx]),
                    float(self._starts[idx + 1]),
                    is_first=(idx == 0),
                    is_last=(idx == last_idx),
                    total_length=self.length,
                )
            )
        return allocate_clustered_grid(spans, num_intervals, self.length)
