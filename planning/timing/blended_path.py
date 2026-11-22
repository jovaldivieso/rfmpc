"""Blended piecewise line-and-cubic-B-spline joint-space path geometry."""

from __future__ import annotations

import math

import numpy as np

FLAT = 1e-6  # [rad] turning angle below which a waypoint is collinear and skipped
LINE_MIN = 1e-9  # [rad] minimum straight-line segment length


class CubicBlendSegment:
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

    def eval_at(self, s: float, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    def config(self, s: float) -> np.ndarray:
        return self.eval_at(s)[0]

    def tangent(self, s: float) -> np.ndarray:
        return self.eval_at(s)[1]

    def curvature(self, s: float) -> np.ndarray:
        return self.eval_at(s)[2]

    def third_derivative(self, s: float, side: str = "right") -> np.ndarray:
        return self.eval_at(s, side=side)[3]


class LineSegment:
    """Straight joint-space segment parameterized by Euclidean arc length (unit speed)."""

    def __init__(self, start: np.ndarray, end: np.ndarray) -> None:
        self.length = float(np.linalg.norm(end - start))
        self._start = start
        self._direction = (end - start) / self.length
        self._zero = np.zeros_like(start)

    def eval_at(self, s: float, side: str = "right") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del side
        return self._start + s * self._direction, self._direction, self._zero, self._zero

    def config(self, s: float) -> np.ndarray:
        return self._start + s * self._direction

    def tangent(self, s: float) -> np.ndarray:
        del s
        return self._direction

    def curvature(self, s: float) -> np.ndarray:
        del s
        return self._zero

    def third_derivative(self, s: float, side: str = "right") -> np.ndarray:
        del s, side
        return self._zero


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
        if seg_len < 1e-12:
            dists = np.linalg.norm(interior - points[start_idx], axis=1)
        else:
            direction = segment / seg_len
            proj = np.clip((interior - points[start_idx]) @ direction, 0.0, seg_len)
            dists = np.linalg.norm(interior - (points[start_idx] + proj[:, None] * direction), axis=1)
        farthest = int(np.argmax(dists))
        if dists[farthest] > tolerance or (start_idx == 0 and end_idx == len(points) - 1 and seg_len < 1e-9):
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
        pruned = _rdp_prune(points, 0.1 * float(max_deviation))
        blend_deviation = 0.9 * float(max_deviation) if len(pruned) < len(points) else float(max_deviation)
        cleaned = _drop_collinear(pruned)
        self.n = int(cleaned.shape[1])
        self._segments = self._build(cleaned, blend_deviation)
        self._starts = np.concatenate([[0.0], np.cumsum([segment.length for segment in self._segments])])
        self.length = float(self._starts[-1])
        self._start_list = self._starts[:-1].tolist()

    @staticmethod
    def _build(points: np.ndarray, max_deviation: float) -> list[LineSegment | CubicBlendSegment]:
        segments: list[LineSegment | CubicBlendSegment] = []
        line_start = points[0]
        for index in range(1, len(points) - 1):
            before, after = points[index] - points[index - 1], points[index + 1] - points[index]
            len_b, len_a = float(np.linalg.norm(before)), float(np.linalg.norm(after))
            y_before, y_after = before / len_b, after / len_a
            angle = math.acos(float(np.clip(y_before @ y_after, -1.0, 1.0)))
            if angle < FLAT:
                continue
            if angle > math.pi - 1e-3:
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

    def _locate(self, s: float, side: str = "right") -> tuple[LineSegment | CubicBlendSegment, float]:
        s_clamped = float(np.clip(s, 0.0, self.length))
        search_side = "left" if (side == "left" and s_clamped > 0.0) else "right"
        index = min(max(int(np.searchsorted(self._starts[:-1], s_clamped, side=search_side)) - 1, 0), len(self._segments) - 1)
        local = float(np.clip(s_clamped - self._start_list[index], 0.0, self._segments[index].length))
        return self._segments[index], local

    def config(self, s: float) -> np.ndarray:
        segment, local = self._locate(s)
        return segment.config(local)

    def tangent(self, s: float) -> np.ndarray:
        segment, local = self._locate(s)
        return segment.tangent(local)

    def curvature(self, s: float) -> np.ndarray:
        segment, local = self._locate(s)
        return segment.curvature(local)

    def third_derivative(self, s: float, side: str = "right") -> np.ndarray:
        segment, local = self._locate(s, side=side)
        return segment.third_derivative(local, side=side)

    def eval_derivatives(
        self, s_arr: np.ndarray, side: str = "right"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_vec = np.clip(np.atleast_1d(np.asarray(s_arr, dtype=float)), 0.0, self.length)
        count = len(s_vec)
        q = np.empty((count, self.n), dtype=float)
        q1 = np.empty_like(q)
        q2 = np.empty_like(q)
        q3 = np.empty_like(q)
        for row, s in enumerate(s_vec):
            segment, local = self._locate(float(s), side=side)
            q[row], q1[row], q2[row], q3[row] = segment.eval_at(local, side=side)
        return q, q1, q2, q3

    def discretization_grid(self, num_intervals: int) -> np.ndarray:
        """Spatial grid placing exact nodes at segment boundaries and blend midpoints with endpoint cosine clustering."""
        spans: list[tuple[float, float, float, str, bool]] = []
        for idx, segment in enumerate(self._segments):
            s0 = float(self._starts[idx])
            if isinstance(segment, LineSegment):
                s1 = float(self._starts[idx + 1])
                cluster = ("start" if idx == 0 else "") + ("end" if idx == len(self._segments) - 1 else "")
                spans.append((s0, s1, s1 - s0, cluster, False))
            else:
                s_end = float(self._starts[idx + 1])
                d = segment.reach
                weight = max(3.0 * d, 0.05 * self.length)
                spans.append((s0, s0 + d, weight, "", True))
                spans.append((s0 + d, s_end, weight, "", True))
        if len(spans) >= num_intervals:
            critical = np.array([span[0] for span in spans] + [self.length], dtype=float)
            picked = np.unique(np.round(np.linspace(0, len(critical) - 1, num_intervals + 1)).astype(int))
            return critical[picked]
        min_counts = np.array([2 if span[4] else 1 for span in spans], dtype=int)
        if int(min_counts.sum()) > num_intervals:
            min_counts = np.ones(len(spans), dtype=int)
        remaining = num_intervals - int(min_counts.sum())
        weights = np.array([span[2] for span in spans], dtype=float)
        counts = min_counts.copy()
        if remaining > 0:
            raw = remaining * weights / max(float(weights.sum()), 1e-12)
            added = np.floor(raw).astype(int)
            counts += added
            leftover = remaining - int(added.sum())
            if leftover > 0:
                counts[np.argsort(-(raw - added))[:leftover]] += 1
        nodes = [0.0]
        for (s0, s1, _, cluster, _), count in zip(spans, counts):
            c = int(count)
            if cluster == "startend" and c >= 4:
                t = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, c + 1)))
            elif cluster == "start" and c >= 3:
                t = 1.0 - np.cos(np.linspace(0.0, 0.5 * math.pi, c + 1))
            elif cluster == "end" and c >= 3:
                t = np.sin(np.linspace(0.0, 0.5 * math.pi, c + 1))
            else:
                t = np.linspace(0.0, 1.0, c + 1)
            pts = s0 + (s1 - s0) * t
            pts[-1] = s1
            nodes.extend(pts[1:].tolist())
        return np.asarray(nodes, dtype=float)
