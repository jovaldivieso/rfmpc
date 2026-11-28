"""Result tuple returned by ``AcadosKinematicGraph.solve``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class GraphSolution(NamedTuple):
    """The states (nx, N + 1) and actions (nu, N) of a solve, the largest constraint slack [m] it uses, and whether a
    bounding sphere still penetrates an obstacle or surface body at one of its nodes."""

    states: np.ndarray
    actions: np.ndarray
    max_slack: float = 0.0
    penetrates: bool = False
