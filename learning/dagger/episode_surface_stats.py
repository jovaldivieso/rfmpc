from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from systems.system_simulator import SystemSimulator


@dataclass(frozen=True)
class SurfaceEvalMetrics:
    """Aggregate surface-manifold adherence across evaluated episodes (populated when ``simulator.surface`` is set)."""

    strict_successes: int
    strict_success_rate: float
    mean_sum_standoff_mm: float
    mean_integrated_standoff_mm_s: float
    mean_standoff_mm: float
    mean_max_standoff_mm: float
    worst_standoff_mm: float
    mean_sum_tilt_deg: float
    mean_tilt_deg: float
    mean_max_tilt_deg: float
    worst_tilt_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "strict_successes": self.strict_successes,
            "strict_success_rate": self.strict_success_rate,
            "mean_sum_standoff_mm": self.mean_sum_standoff_mm,
            "mean_integrated_standoff_mm_s": self.mean_integrated_standoff_mm_s,
            "mean_standoff_mm": self.mean_standoff_mm,
            "mean_max_standoff_mm": self.mean_max_standoff_mm,
            "worst_standoff_mm": self.worst_standoff_mm,
            "mean_sum_tilt_deg": self.mean_sum_tilt_deg,
            "mean_tilt_deg": self.mean_tilt_deg,
            "mean_max_tilt_deg": self.mean_max_tilt_deg,
            "worst_tilt_deg": self.worst_tilt_deg,
        }


class EpisodeSurfaceStats(NamedTuple):
    """Per-episode surface standoff and tool-tilt deviations along a rollout."""

    sum_standoff_mm: float
    integrated_standoff_mm_s: float
    mean_standoff_mm: float
    max_standoff_mm: float
    sum_tilt_deg: float
    mean_tilt_deg: float
    max_tilt_deg: float
    within_tolerance: bool

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "sum_standoff_mm": self.sum_standoff_mm,
            "integrated_standoff_mm_s": self.integrated_standoff_mm_s,
            "mean_standoff_mm": self.mean_standoff_mm,
            "max_standoff_mm": self.max_standoff_mm,
            "sum_tilt_deg": self.sum_tilt_deg,
            "mean_tilt_deg": self.mean_tilt_deg,
            "max_tilt_deg": self.max_tilt_deg,
            "within_tolerance": self.within_tolerance,
        }


def compute_trajectory_surface_stats(simulator: SystemSimulator, q_trajectory: np.ndarray) -> EpisodeSurfaceStats:
    """Compute cumulative, mean, and peak surface standoff [mm] and tilt [deg] errors along ``q_trajectory``."""
    surface = getattr(simulator, "surface", None)
    assert surface is not None
    standoff_errs, tilt_errs = simulator.surface_errors_along(np.asarray(q_trajectory, dtype=float)[:, : simulator.n])
    standoff_mm = 1000.0 * standoff_errs
    tilt_deg = np.rad2deg(tilt_errs)
    sum_mm = float(np.sum(standoff_mm))
    return EpisodeSurfaceStats(
        sum_standoff_mm=sum_mm,
        integrated_standoff_mm_s=float(sum_mm * float(simulator.dt)),
        mean_standoff_mm=float(np.mean(standoff_mm)),
        max_standoff_mm=float(np.max(standoff_mm)),
        sum_tilt_deg=float(np.sum(tilt_deg)),
        mean_tilt_deg=float(np.mean(tilt_deg)),
        max_tilt_deg=float(np.max(tilt_deg)),
        within_tolerance=bool(
            np.all(standoff_errs <= surface.surface_tolerance) and np.all(tilt_errs <= surface.max_tilt_angle)
        ),
    )


def aggregate_surface_eval(episode_stats: list[EpisodeSurfaceStats], strict_ok_flags: list[bool]) -> SurfaceEvalMetrics:
    """Aggregate per-episode surface statistics across evaluated rollouts."""
    strict_successes = sum(int(ok and st.within_tolerance) for ok, st in zip(strict_ok_flags, episode_stats))
    n = len(episode_stats)
    return SurfaceEvalMetrics(
        strict_successes=strict_successes,
        strict_success_rate=float(strict_successes) / float(n) if n > 0 else 0.0,
        mean_sum_standoff_mm=float(np.mean([st.sum_standoff_mm for st in episode_stats])),
        mean_integrated_standoff_mm_s=float(np.mean([st.integrated_standoff_mm_s for st in episode_stats])),
        mean_standoff_mm=float(np.mean([st.mean_standoff_mm for st in episode_stats])),
        mean_max_standoff_mm=float(np.mean([st.max_standoff_mm for st in episode_stats])),
        worst_standoff_mm=float(np.max([st.max_standoff_mm for st in episode_stats])),
        mean_sum_tilt_deg=float(np.mean([st.sum_tilt_deg for st in episode_stats])),
        mean_tilt_deg=float(np.mean([st.mean_tilt_deg for st in episode_stats])),
        mean_max_tilt_deg=float(np.mean([st.max_tilt_deg for st in episode_stats])),
        worst_tilt_deg=float(np.max([st.max_tilt_deg for st in episode_stats])),
    )
