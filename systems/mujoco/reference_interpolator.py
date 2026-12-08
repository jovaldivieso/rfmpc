"""Continuous 10 Hz -> 1 kHz joint reference interpolators for closed-loop MuJoCo evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from systems.dynamics.triple_integrator_base import TripleIntegratorBase


@dataclass(frozen=True)
class JointReference:
    """Desired joint position, velocity, and acceleration at continuous time ``tau``."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray


class ReferenceInterpolator(ABC):
    """Maps a 10 Hz kinematic state and action chunk onto continuous references ``(q, qd, qdd)(tau)``."""

    @abstractmethod
    def bind(
        self,
        simulator: TripleIntegratorBase,
        initial_state: np.ndarray,
        action_chunk: np.ndarray,
        control_dt: float,
    ) -> None:
        """Prepare interpolation over ``tau in [0, control_dt]`` from ``initial_state`` and ``action_chunk``."""

    @abstractmethod
    def evaluate(self, tau: float) -> JointReference:
        """Evaluate ``(q, qd, qdd)`` at elapsed time ``tau`` in ``[0, control_dt]``."""


class ZohJerkInterpolator(ReferenceInterpolator):
    """Exact C^2 cubic jerk polynomial matching ``TripleIntegratorBase`` under piecewise-constant jerk ``u_0``.

    Formula:
        q(tau)   = q_0 + v_0 * tau + 0.5 * a_0 * tau^2 + (1 / 6) * u_0 * tau^3
        qd(tau)  = v_0 + a_0 * tau + 0.5 * u_0 * tau^2
        qdd(tau) = a_0 + u_0 * tau

    At ``tau = dt`` this matches ``TripleIntegratorBase.discrete_dynamics_matrices`` identically whenever
    position, velocity, acceleration, and jerk bounds remain unsaturated.
    """

    def __init__(self) -> None:
        self._q0 = np.empty(0, dtype=float)
        self._v0 = np.empty(0, dtype=float)
        self._a0 = np.empty(0, dtype=float)
        self._u0 = np.empty(0, dtype=float)
        self._dt = 0.0

    def bind(
        self,
        simulator: TripleIntegratorBase,
        initial_state: np.ndarray,
        action_chunk: np.ndarray,
        control_dt: float,
    ) -> None:
        n = simulator.n
        state = np.asarray(initial_state, dtype=float)
        actions = np.asarray(action_chunk, dtype=float)
        self._q0 = state[:n].copy()
        self._v0 = state[n : 2 * n].copy()
        self._a0 = state[2 * n : 3 * n].copy()
        self._u0 = np.clip(actions[0], -simulator.max_action, simulator.max_action).copy()
        self._dt = float(control_dt)

    def evaluate(self, tau: float) -> JointReference:
        t = float(np.clip(tau, 0.0, self._dt))
        q = self._q0 + t * self._v0 + (0.5 * t * t) * self._a0 + ((t * t * t) / 6.0) * self._u0
        qd = self._v0 + t * self._a0 + (0.5 * t * t) * self._u0
        qdd = self._a0 + t * self._u0
        return JointReference(q=q, qd=qd, qdd=qdd)


class CubicSplineInterpolator(ReferenceInterpolator):
    """Clamped C^2 cubic spline through the rolled-out 10 Hz knot positions over the prediction horizon.

    Rolls out ``states = simulator.rollout_states(initial_state, action_chunk)`` at knot times
    ``t_k = k * dt`` for ``k = 0 .. H`` and fits a clamped cubic spline with endpoint velocities
    ``v(0) = v_0`` and ``v(H * dt) = v_H`` (matching the decoupled kinematic planner + kHz spline tracker stack).
    """

    def __init__(self) -> None:
        self._spline: CubicSpline | None = None
        self._dt = 0.0

    def bind(
        self,
        simulator: TripleIntegratorBase,
        initial_state: np.ndarray,
        action_chunk: np.ndarray,
        control_dt: float,
    ) -> None:
        n = simulator.n
        states = simulator.rollout_states(initial_state, action_chunk)
        times = float(control_dt) * np.arange(len(states), dtype=float)
        v_start = np.asarray(states[0, n : 2 * n], dtype=float)
        v_end = np.asarray(states[-1, n : 2 * n], dtype=float)
        self._spline = CubicSpline(times, states[:, :n], axis=0, bc_type=((1, v_start), (1, v_end)))
        self._dt = float(control_dt)

    def evaluate(self, tau: float) -> JointReference:
        assert self._spline is not None
        t = float(np.clip(tau, 0.0, self._dt))
        return JointReference(
            q=np.asarray(self._spline(t), dtype=float),
            qd=np.asarray(self._spline(t, 1), dtype=float),
            qdd=np.asarray(self._spline(t, 2), dtype=float),
        )


def create_interpolator(name: str) -> ReferenceInterpolator:
    """Instantiate a named continuous trajectory interpolator (``zoh_jerk`` or ``cubic_spline``)."""
    key = name.strip().lower()
    if key == "zoh_jerk":
        return ZohJerkInterpolator()
    if key == "cubic_spline":
        return CubicSplineInterpolator()
    raise ValueError(f"Unknown interpolator '{name}'. Available: ['zoh_jerk', 'cubic_spline'].")
