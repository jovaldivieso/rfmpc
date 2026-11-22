"""Result tuple returned by ``TrajectoryProjector.project``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Projection(NamedTuple):
    """The plan a projection finds: the joint positions of the next ``H`` control periods (row k is the configuration k + 1
    periods ahead) and the jerks (``H``, ``nu``) that take the arm there, the first of which is executed."""

    positions: np.ndarray
    actions: np.ndarray
    is_fallback: bool = False
