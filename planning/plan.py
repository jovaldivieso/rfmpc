"""Immutable plan output container returned by ``Planner.plan``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plan:
    """What an expert plans from a state: where it wants the arm and the actions that track it.

    ``positions`` has one row of joint positions per control period: row k is the configuration k + 1 control periods
    from now, which is what the policy imitates; it holds safe, dynamically feasible projected configurations.
    ``actions`` has the action of every control period of the tracking of ``positions`` (row 0 is executed).
    ``is_fallback`` indicates whether the plan fell back to a revalidated previous safe trajectory instead of a fresh
    converged solve.
    """

    positions: np.ndarray
    actions: np.ndarray
    is_fallback: bool = False
