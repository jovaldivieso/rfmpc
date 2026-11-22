"""Typed configuration dataclass for the temporal U-Net flow network."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnetConfig:
    """The size of the flow network, SafeFlowMPC's temporal U-Net: the base channel count and the channel
    multipliers of its levels (every level but the first halves the horizon)."""

    dim: int = 32
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
