"""Result tuple returned by ``AcadosKinematicGraph.solve``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class GraphSolution(NamedTuple):
    """The states (nx, N + 1) and actions (nu, N) of a solve, the largest constraint slack [m] it uses, whether a
    bounding sphere still penetrates an obstacle at one of its nodes, and whether any attached surface is violated."""

    states: np.ndarray
    actions: np.ndarray
    max_slack: float = 0.0
    penetrates: bool = False
    violates_surface: bool = False
