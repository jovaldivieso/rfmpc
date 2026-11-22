"""Stage and terminal tracking cost weights for ``AcadosKinematicGraph``."""

from __future__ import annotations

from typing import NamedTuple


class TrackingCost(NamedTuple):
    """The weights of the tracking cost (the positions weigh 1) and of the rest at the end of the horizon (0: no rest)."""

    velocity_weight: float
    acceleration_weight: float
    jerk_weight: float
    terminal_weight: float
