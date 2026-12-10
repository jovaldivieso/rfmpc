"""Typed configuration dataclass for flow-matching inference steps, history length, and trajectory metric."""

from __future__ import annotations

from dataclasses import dataclass

from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA


@dataclass(frozen=True)
class FlowConfig:
    num_inference_steps: int = 10
    # How many configurations (the current one last) of the arm's last positions the policy is conditioned on (SafeFlowMPC: 10)
    history_length: int = 10
    trajectory_metric: str = "euclidean"
    sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA
    geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION
    use_guidance: bool = True
    use_conflict_resolver: bool = True
