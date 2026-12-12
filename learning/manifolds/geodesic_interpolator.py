"""Continuous geodesic curve interpolators between discrete variational knots."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch

GEODESIC_INTERPOLATION_NAMES: tuple[str, ...] = ("linear", "pchip_cone")
DEFAULT_GEODESIC_INTERPOLATION = "pchip_cone"

SlopeProjectFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _uniform_pchip_interior_slopes(m_left: torch.Tensor, m_right: torch.Tensor) -> torch.Tensor:
    """Fritsch--Carlson (1980) weighted harmonic-mean slopes on uniform segments."""
    same_sign = (m_left * m_right) > 0.0
    denom = m_left + m_right
    safe_denom = torch.where(same_sign, denom, torch.ones_like(denom))
    harmonic = torch.where(same_sign, (2.0 * m_left * m_right) / safe_denom, torch.zeros_like(denom))
    return harmonic


def _uniform_pchip_edge_slopes(m_edge: torch.Tensor, m_adj: torch.Tensor) -> torch.Tensor:
    """Non-centered three-point shape-preserving endpoint slope matching SciPy PchipInterpolator."""
    slope = 1.5 * m_edge - 0.5 * m_adj
    same_dir = (slope * m_edge) > 0.0
    slope = torch.where(same_dir, slope, torch.zeros_like(slope))
    opp_adj = (m_edge * m_adj) < 0.0
    cap = 3.0 * m_edge.abs()
    over = opp_adj & (slope.abs() > cap)
    return torch.where(over, 3.0 * m_edge, slope)


class GeodesicInterpolator(ABC):
    """Interpolate discrete knots ``(B, K + 1, ...)`` at continuous flow times ``t (B,)`` in ``[0, 1]``."""

    name: str

    def compute_all_knot_slopes(
        self, knots: torch.Tensor, project_slopes: SlopeProjectFn | None = None
    ) -> torch.Tensor | None:
        """Optionally precompute all ``knots.shape`` tangent slopes once per dataset (``None`` if unused)."""
        del knots, project_slopes
        return None

    @abstractmethod
    def interpolate(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        project_slopes: SlopeProjectFn | None = None,
        precomputed_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_raw, v_raw)`` evaluated at normalized times ``t`` on the same device as ``t``."""


class LinearGeodesicInterpolator(GeodesicInterpolator):
    """Piecewise-linear geodesic interpolation with piecewise-constant chord slopes."""

    name = "linear"

    def interpolate(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        project_slopes: SlopeProjectFn | None = None,
        precomputed_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del project_slopes, precomputed_slopes
        segments = knots.shape[1] - 1
        pos = t.to(dtype=knots.dtype).clamp(0.0, 1.0) * float(segments)
        seg = pos.floor().clamp(0, segments - 1).long()
        s = (pos - seg.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
        seg_k = seg.to(device=knots.device)
        rows = torch.arange(len(t), device=knots.device)
        q_start = knots[rows, seg_k].to(device=t.device)
        q_end = knots[rows, seg_k + 1].to(device=t.device)
        x_raw = (1.0 - s) * q_start + s * q_end
        v_raw = float(segments) * (q_end - q_start)
        return x_raw, v_raw


class TangentHermiteGeodesicInterpolator(GeodesicInterpolator):
    """C^1 cubic Hermite spline using Fritsch--Carlson PCHIP slopes projected onto ``T^{cone} M``.

    Reference: Fritsch & Carlson (1980), *Monotone Piecewise Cubic Interpolation*, SIAM J. Numer. Anal. 17(2);
    projecting knot slopes onto ``T^{cone}_{gamma_k} M`` preserves C^1 continuity across knots without Runge,
    box-limit, or obstacle overshoots (own derivation).
    """

    name = "pchip_cone"

    def _knot_slopes(
        self, knots: torch.Tensor, rows: torch.Tensor, seg_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute segment endpoints ``(q_start, q_end)`` and unprojected PCHIP slopes ``(m_start, m_end)``."""
        segments = knots.shape[1] - 1
        q_start = knots[rows, seg_k]
        q_end = knots[rows, seg_k + 1]
        m_cur = float(segments) * (q_end - q_start)
        if segments == 1:
            return q_start, q_end, m_cur, m_cur

        has_left = seg_k > 0
        has_right = seg_k < (segments - 1)
        prev_idx = (seg_k - 1).clamp(min=0)
        next_idx = (seg_k + 2).clamp(max=segments)
        m_prev = float(segments) * (q_start - knots[rows, prev_idx])
        m_next = float(segments) * (knots[rows, next_idx] - q_end)

        int_start = _uniform_pchip_interior_slopes(m_prev, m_cur)
        int_end = _uniform_pchip_interior_slopes(m_cur, m_next)
        edge_start = _uniform_pchip_edge_slopes(m_cur, m_next)
        edge_end = _uniform_pchip_edge_slopes(m_cur, m_prev)

        hl_view = has_left.view(len(rows), *([1] * (knots.ndim - 2)))
        hr_view = has_right.view(len(rows), *([1] * (knots.ndim - 2)))
        m_start = torch.where(hl_view, int_start, edge_start)
        m_end = torch.where(hr_view, int_end, edge_end)
        return q_start, q_end, m_start, m_end

    def compute_all_knot_slopes(
        self, knots: torch.Tensor, project_slopes: SlopeProjectFn | None = None
    ) -> torch.Tensor:
        """Vectorized Fritsch--Carlson PCHIP slopes across all ``K + 1`` knots, optionally projected via ``project_slopes``."""
        segments = knots.shape[1] - 1
        m_seg = float(segments) * (knots[:, 1:] - knots[:, :-1])
        if segments == 1:
            slopes = torch.cat([m_seg, m_seg], dim=1)
        else:
            interior = _uniform_pchip_interior_slopes(m_seg[:, :-1], m_seg[:, 1:])
            s_start = _uniform_pchip_edge_slopes(m_seg[:, :1], m_seg[:, 1:2])
            s_end = _uniform_pchip_edge_slopes(m_seg[:, -1:], m_seg[:, -2:-1])
            slopes = torch.cat([s_start, interior, s_end], dim=1)
        if project_slopes is not None and len(knots) > 0:
            tail = knots.shape[2:]
            slopes = project_slopes(knots.reshape(-1, *tail), slopes.reshape(-1, *tail)).reshape(knots.shape)
        return slopes

    def interpolate(
        self,
        knots: torch.Tensor,
        t: torch.Tensor,
        project_slopes: SlopeProjectFn | None = None,
        precomputed_slopes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        segments = knots.shape[1] - 1
        out_device = t.device
        t_k = t.to(device=knots.device, dtype=knots.dtype).clamp(0.0, 1.0)
        pos = t_k * float(segments)
        seg_k = pos.floor().clamp(0, segments - 1).long()
        s = (pos - seg_k.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
        rows = torch.arange(len(t), device=knots.device)

        if precomputed_slopes is not None:
            q_start = knots[rows, seg_k].to(device=out_device)
            q_end = knots[rows, seg_k + 1].to(device=out_device)
            m_start = precomputed_slopes[rows, seg_k].to(device=out_device, dtype=knots.dtype)
            m_end = precomputed_slopes[rows, seg_k + 1].to(device=out_device, dtype=knots.dtype)
            s = s.to(device=out_device)
        else:
            q_start, q_end, m_start, m_end = self._knot_slopes(knots, rows, seg_k)
            q_start = q_start.to(device=out_device)
            q_end = q_end.to(device=out_device)
            m_start = m_start.to(device=out_device)
            m_end = m_end.to(device=out_device)
            s = s.to(device=out_device)

            if project_slopes is not None:
                q_both = torch.cat([q_start, q_end], dim=0)
                m_both = torch.cat([m_start, m_end], dim=0)
                proj_both = project_slopes(q_both, m_both)
                b_sz = len(t)
                m_start, m_end = proj_both[:b_sz], proj_both[b_sz:]

        h = 1.0 / float(segments)
        s2 = s * s
        one_m_s = 1.0 - s
        one_m_s2 = one_m_s * one_m_s
        h00 = (1.0 + 2.0 * s) * one_m_s2
        h10 = s * one_m_s2
        h01 = s2 * (3.0 - 2.0 * s)
        h11 = s2 * (s - 1.0)
        x_raw = h00 * q_start + (h10 * h) * m_start + h01 * q_end + (h11 * h) * m_end

        v_raw = (
            (6.0 * float(segments) * (s2 - s)) * (q_start - q_end)
            + (3.0 * s2 - 4.0 * s + 1.0) * m_start
            + (3.0 * s2 - 2.0 * s) * m_end
        )
        return x_raw, v_raw


def create_geodesic_interpolator(name: str) -> GeodesicInterpolator:
    """Build a ``GeodesicInterpolator`` by registry name (``linear`` or ``pchip_cone``)."""
    key = name.strip().lower()
    if key == "linear":
        return LinearGeodesicInterpolator()
    if key == "pchip_cone":
        return TangentHermiteGeodesicInterpolator()
    raise ValueError(f"Unknown geodesic interpolator '{name}'. Available: {GEODESIC_INTERPOLATION_NAMES}.")
