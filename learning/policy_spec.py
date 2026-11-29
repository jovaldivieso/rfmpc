"""Picklable policy specification dataclass passed to ``PolicyFactory`` and worker pools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicySpec:
    """Everything of a policy except the system it serves: used by ``PolicyFactory`` and serialized to worker pools."""

    policy_type: str
    position_dim: int  # joint positions per configuration in the chunk
    cond_dim: int  # conditioning vector size (environment + position history)
    history_length: int  # configurations kept in the history
    execution_horizon: int  # control periods executed per policy call
    prediction_horizon: int
    position_scale: tuple[float, ...]  # half joint ranges normalizing configurations to ~unit variance
    policy_params: dict[str, Any] = field(default_factory=dict)
