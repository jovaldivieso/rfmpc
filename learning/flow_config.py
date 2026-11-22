"""Typed configuration dataclass for flow-matching inference steps and conditioning history length."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlowConfig:
    num_inference_steps: int = 10
    # How many configurations (the current one last) of the arm's last positions the policy is conditioned on (SafeFlowMPC: 10)
    history_length: int = 10
