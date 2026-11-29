"""Protocol and shared types for C² joint-space path geometries used in 3rd-order time parameterization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

GRID_WEIGHT_FLOOR = 1e-12
COSINE_BOTH_ENDS_MIN_INTERVALS = 4
COSINE_SINGLE_END_MIN_INTERVALS = 3


@dataclass(frozen=True)
class PathDerivatives:
    """Evaluated geometric path ``q(s)`` and its derivatives with respect to path parameter ``s`` at ``M`` points.

    All arrays have shape ``(M, n)`` (joint space, physical radians):
    - ``q``: configurations ``q(s)``
    - ``dq_ds``: first path derivative ``dq/ds = q'(s)`` (tangent direction, NOT unit-speed unless ``||q'|| == 1``)
    - ``d2q_ds2``: second path derivative ``d²q/ds² = q''(s)``
    - ``d3q_ds3``: third path derivative ``d³q/ds³ = q'''(s)`` (one-sided per ``side`` at discontinuities)
    """

    q: np.ndarray
    dq_ds: np.ndarray
    d2q_ds2: np.ndarray
    d3q_ds3: np.ndarray


@dataclass(frozen=True)
class GridSpan:
    """One sub-span ``[s_start, s_end]`` passed to ``allocate_clustered_grid``."""

    s_start: float
    s_end: float
    weight: float
    cluster_mode: str = ""
    min_intervals: int = 1


def allocate_clustered_grid(
    spans: Sequence[GridSpan],
    num_intervals: int,
    total_length: float,
    *,
    fallback_cosine: bool = False,
) -> np.ndarray:
    """Build a strictly increasing spatial grid over ``[0, total_length]`` aligned to ``spans`` with endpoint cosine
    clustering.

    Allocates ``num_intervals`` across ``spans`` via largest-remainder apportionment proportional to ``span.weight``,
    respecting ``span.min_intervals`` when feasible, and places cosine-clustered sub-nodes on spans marked
    ``'start'``, ``'end'``, or ``'startend'``. When ``len(spans) >= num_intervals`` (or ``<= 1`` with
    ``fallback_cosine=True``), returns either a full-path cosine grid or a sub-sampled critical-boundary grid.
    """
    n_spans = len(spans)
    if (fallback_cosine and n_spans <= 1) or (fallback_cosine and n_spans >= num_intervals):
        t = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, num_intervals + 1)))
        grid = total_length * t
        grid[0] = 0.0
        grid[-1] = total_length
        return grid
    if n_spans >= num_intervals:
        critical = np.array([span.s_start for span in spans] + [total_length], dtype=float)
        picked = np.unique(np.round(np.linspace(0, len(critical) - 1, num_intervals + 1)).astype(int))
        return critical[picked]

    counts = np.array([span.min_intervals for span in spans], dtype=int)
    if int(counts.sum()) > num_intervals:
        counts = np.ones(n_spans, dtype=int)
    remaining = num_intervals - int(counts.sum())
    if remaining > 0:
        weights = np.array([span.weight for span in spans], dtype=float)
        raw = remaining * weights / max(float(weights.sum()), GRID_WEIGHT_FLOOR)
        added = np.floor(raw).astype(int)
        counts += added
        leftover = remaining - int(added.sum())
        if leftover > 0:
            counts[np.argsort(-(raw - added))[:leftover]] += 1

    nodes = [0.0]
    for span, count in zip(spans, counts):
        c = int(count)
        if span.cluster_mode == "startend" and c >= COSINE_BOTH_ENDS_MIN_INTERVALS:
            t = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, c + 1)))
        elif span.cluster_mode == "start" and c >= COSINE_SINGLE_END_MIN_INTERVALS:
            t = 1.0 - np.cos(np.linspace(0.0, 0.5 * math.pi, c + 1))
        elif span.cluster_mode == "end" and c >= COSINE_SINGLE_END_MIN_INTERVALS:
            t = np.sin(np.linspace(0.0, 0.5 * math.pi, c + 1))
        else:
            t = np.linspace(0.0, 1.0, c + 1)
        pts = span.s_start + (span.s_end - span.s_start) * t
        pts[-1] = span.s_end
        nodes.extend(pts[1:].tolist())
    return np.asarray(nodes, dtype=float)


class PathGeometry(Protocol):
    """C² geometric path ``q(s)`` over general path parameter ``s in [0, length]`` (not necessarily unit-speed arc
    length) with analytical spatial derivatives up to 3rd order.

    Given a timing law ``s(t)`` with scalar derivatives ``(s_dot, s_ddot, s_dddot)``, joint velocity, acceleration, and
    jerk follow from the chain rule:

        q_dot   = (dq/ds) s_dot
        q_ddot  = (dq/ds) s_ddot  + (d²q/ds²) s_dot²
        q_dddot = (dq/ds) s_dddot + 3 (d²q/ds²) s_dot s_ddot + (d³q/ds³) s_dot³.
    """

    n: int
    length: float

    def evaluate_path_derivatives(self, s_values: np.ndarray, side: str = "right") -> PathDerivatives:
        """Evaluate ``(q, dq/ds, d²q/ds², d³q/ds³)`` at path parameters ``s_values`` (``side`` selects left/right limit for ``d³q/ds³``)."""

    def build_discretization_grid(self, num_intervals: int) -> np.ndarray:
        """Build a knot-aligned spatial discretization grid over ``[0, length]`` with ``<= num_intervals`` intervals."""
