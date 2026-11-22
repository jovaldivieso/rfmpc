"""Picklable policy specification dataclass passed to ``PolicyFactory`` and worker pools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicySpec:
    """Everything of a policy but the system it serves: what the factory builds it from, and what the rollout pool
    sends its workers."""

    policy_type: str
    action_dim: int  # the joint positions of a configuration of the chunk
    cond_dim: int  # of the conditioning vector: the environment and the history of positions
    history_length: int  # configurations of the history
    execution_horizon: int  # control periods the first jerks of the chunk are executed for before the next policy call
    prediction_horizon: int
    unet_dim: int
    unet_dim_mults: tuple[int, ...]
    num_inference_steps: int
    action_scale: tuple[float, ...]  # the positions are scaled by half the range of their joint, to the order of the unit-scale noise prior
    enforce_surface: bool = True
