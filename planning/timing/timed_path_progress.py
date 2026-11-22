"""Shared 3rd-order timed-path tracking and state-aware receding-horizon lookahead for experts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import linprog

from planning.expert_config import ExpertConfig
from planning.planner_solve_error import PlannerSolveError
from planning.timing.blended_path import BlendedPath
from planning.timing.path_geometry import PathGeometry
from planning.timing.timed_path import TimedPath
from planning.timing.trajectory_error import TrajectoryError
from systems.discrete_integrator import condensed_scalar_matrices
from systems.triple_integrator_base import TripleIntegratorBase

SAMPLES_PER_STEP = 4  # samples of the timed path per control period, for the arm's progress along it


def _project_state_to_path(path: PathGeometry, s: float, v: np.ndarray, a: np.ndarray) -> tuple[float, float]:
    """Project joint velocity and acceleration onto path tangent ``q'(s)`` and curvature ``q''(s)``."""
    q1 = path.tangent(s)
    q2 = path.curvature(s)
    denom = max(float(q1 @ q1), 1e-9)
    s_dot = float(np.clip(float(q1 @ v) / denom, 0.0, 10.0))
    s_ddot = float(np.clip(float(q1 @ (a - q2 * (s_dot**2))) / denom, -50.0, 50.0))
    return s_dot, s_ddot


def _scalar_interval_bounds(
    coeffs: np.ndarray, bias: np.ndarray, limit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step scalar lower/upper bounds ``[lo, hi]`` from joint-wise ``|coeffs * x + bias| <= limit``."""
    active = np.abs(coeffs) > 1e-9
    safe = np.where(active, coeffs, 1.0)
    b_neg = (-limit[None, :] - bias) / safe
    b_pos = (limit[None, :] - bias) / safe
    lo = np.max(np.where(active, np.minimum(b_neg, b_pos), -1e4), axis=1)
    hi = np.min(np.where(active, np.maximum(b_neg, b_pos), 1e4), axis=1)
    if np.any(lo > hi + 1e-9):
        raise ValueError("Empty scalar bound interval in lookahead LP.")
    lo = np.minimum(lo, hi)
    return lo, hi


class TimedPathProgress:
    """A 3rd-order timed C² path sampled finely, plus arm progress tracking and state-aware 1-D lookahead.

    On replanning from a moving state, projects ``(v0, a0)`` onto the path tangent for continuous velocity/acceleration.
    At every control tick, ``reference(state, rows, dt)`` solves a fast 2-pass condensed 1-D discrete triple-integrator
    LP from the arm's actual ``(s*, s_dot_act, s_ddot_act)`` tracking the path's backward braking ceiling.
    """

    def __init__(
        self,
        waypoints: np.ndarray,
        simulator: TripleIntegratorBase,
        config: ExpertConfig,
        *,
        initial_state: np.ndarray | None = None,
        geometry: Callable[[np.ndarray], PathGeometry] | None = None,
    ) -> None:
        self._n = int(simulator.n)
        self._v_lim = np.asarray(
            config.path_velocity_scale * simulator.state_upper_bounds[self._n : 2 * self._n], dtype=float
        )
        self._a_lim = np.asarray(config.path_acceleration_scale * simulator.max_acceleration, dtype=float)
        self._j_lim = np.asarray(config.path_jerk_scale * simulator.max_action, dtype=float)
        self._timed: TimedPath | None = None
        self._window = config.progress_window
        self._index = 0
        if np.ptp(waypoints, axis=0).max() < 1e-9:  # the arm is at the goal already
            self._times, self._arcs, self._q = np.zeros(1), np.zeros(1), waypoints[:1].copy()
            return
        try:
            path: PathGeometry = geometry(waypoints) if geometry is not None else BlendedPath(waypoints, config.path_max_deviation)
            s_dot_0, s_ddot_0 = 0.0, 0.0
            if initial_state is not None:
                arr = np.asarray(initial_state, dtype=float)
                if arr.shape == (3 * self._n,):
                    v0 = arr[self._n : 2 * self._n]
                    a0 = arr[2 * self._n : 3 * self._n]
                    if np.linalg.norm(v0) > 1e-4 or np.linalg.norm(a0) > 1e-4:
                        s_dot_0, s_ddot_0 = _project_state_to_path(path, 0.0, v0, a0)
            try:
                self._timed = TimedPath(
                    path,
                    self._v_lim,
                    self._a_lim,
                    self._j_lim,
                    initial_velocity=s_dot_0,
                    initial_acceleration=s_ddot_0,
                )
            except TrajectoryError:
                if s_dot_0 > 0.0 or s_ddot_0 != 0.0:
                    self._timed = TimedPath(path, self._v_lim, self._a_lim, self._j_lim)
                else:
                    raise
        except (TrajectoryError, ValueError) as exc:
            raise PlannerSolveError(f"Path timing failed: {exc}") from exc
        self._times = np.append(np.arange(0.0, self._timed.duration, simulator.dt / SAMPLES_PER_STEP), self._timed.duration)
        self._arcs = self._timed.arc(self._times)
        self._q = self._timed.position(self._times)

    def nearest(self, q: np.ndarray) -> tuple[int, float]:
        """The sample nearest to ``q`` within the window of the progress, and its distance."""
        last = int(np.searchsorted(self._arcs, self._arcs[self._index] + self._window, side="right"))
        distances = np.linalg.norm(self._q[self._index : last] - q, axis=1)
        nearest = int(np.argmin(distances))
        return self._index + nearest, float(distances[nearest])

    def distance(self, q: np.ndarray) -> float:
        return self.nearest(q)[1]

    def _lookahead_1d(self, s0: float, v0: float, a0: float, rows: int, dt: float) -> np.ndarray | None:
        """The path parameters ``s_1 .. s_H`` of the next ``rows`` control periods from ``(s0, v0, a0)``, or None if the
        LP fails or must move backwards.

        Problem (condensed, horizon H = ``rows``)
        -----------------------------------------
        Decision variables       the path jerks u (H) of the 1-D triple integrator, its states s = s_free + A_s u,
                                 v = v_free + A_v u, a = a_free + A_a u (``condensed_scalar_matrices``), 6 slacks xi,
                                 and eta >= |u|.
        Cost                     -sum(s) + 1e7 (xi_rev_v + xi_rev_s) + 1e5 xi_end + 2e4 xi_v + 1e4 xi_a + 5e3 xi_j
                                 + 1e-5 sum(eta): the most progress, then the fewest violations.
        Constraints              v_k >= -xi_rev_v,  s_k - s_{k-1} >= -xi_rev_s      no motion backwards
                                 s_k <= L + xi_end                                  not past the end of the path
                                 v_k <= v_ceil(ŝ_k) + m_k (s_k - ŝ_k) + xi_v        the braking ceiling of the timed
                                                                                    path, linearized at ŝ
                                 v_k <= v_max / |q'(ŝ_k)| + xi_v                    joint velocity
                                 a_lb,k - xi_a <= a_k <= a_ub,k + xi_a              joint acceleration, at v̂
                                 u_lb,k - xi_j <= u_k <= u_ub,k + xi_j              joint jerk, at (v̂, â)
                                 (every row scaled to unit size)

        Solver Choice (SciPy linprog, HiGHS)
        ------------------------------------
        With the path derivatives and the joint bounds frozen at the guess (ŝ, v̂, â), the joint limits are intervals on
        the scalar acceleration and jerk, and the problem is an LP of 2H + 6 variables that HiGHS solves. The slacks keep
        it feasible; a solution whose scaled backward slack exceeds 0.1 is rejected.

        Initial guess strategy
        ----------------------
        Pass 0 freezes the derivatives along the nominal timed path from the progress index; pass 1 refreezes them along
        the solution of pass 0. An empty joint interval at the guess returns None (the caller falls back to the nominal
        timed path).
        """
        assert self._timed is not None
        timed = self._timed
        path = timed.path
        length = path.length
        a_s, a_v, a_a = condensed_scalar_matrices(rows, float(dt))

        # Monotonicity finite-difference operator D_s on predicted path parameter vector s[0..H-1]
        d_s = np.eye(rows, dtype=float)
        d_s *= -1.0
        for k in range(1, rows):
            d_s[k, k - 1] = 1.0
        d_s_as = d_s @ a_s

        step = np.arange(1, rows + 1, dtype=float)
        t = step * float(dt)
        a_free = np.full(rows, a0, dtype=float)
        v_free = v0 + a0 * t
        s_free = s0 + v0 * t + 0.5 * a0 * (t**2)

        # Pass 0 initial guess from nominal timed path starting at progress index
        s_hat, v_hat, a_hat = timed.phase(self._times[self._index] + t)
        s_hat = np.maximum.accumulate(np.clip(s_hat, s0, length))
        v_hat = np.maximum(v_hat, 0.0)

        # Decision vector z = [u (H), xi_rev_v, xi_rev_s, xi_end, xi_v, xi_a, xi_j, eta (H)]
        n_slacks = 6
        n_vars = 2 * rows + n_slacks
        col_rev_v = rows
        col_rev_s = rows + 1
        col_end = rows + 2
        col_v = rows + 3
        col_a = rows + 4
        col_j = rows + 5
        col_eta = rows + 6

        bounds = [(-1e4, 1e4)] * rows + [(0.0, None)] * n_slacks + [(0.0, None)] * rows
        c_obj = np.zeros(n_vars, dtype=float)
        c_obj[:rows] = -a_s.sum(axis=0)
        c_obj[col_rev_v] = 1e7
        c_obj[col_rev_s] = 1e7
        c_obj[col_end] = 1e5
        c_obj[col_v] = 2e4
        c_obj[col_a] = 1e4
        c_obj[col_j] = 5e3
        c_obj[col_eta:] = 1e-5

        eye_h = np.eye(rows, dtype=float)
        zeros_h = np.zeros((rows, rows), dtype=float)
        zeros_slacks = np.zeros((rows, n_slacks), dtype=float)
        slack_blocks = []
        for idx in range(n_slacks):
            block = np.zeros((rows, n_slacks), dtype=float)
            block[:, idx] = -1.0
            slack_blocks.append(block)
        a_nom = max(float(np.min(self._a_lim)), 0.5)
        u_nom = max(float(np.min(self._j_lim)), 1.0)

        rhs_rev_s = np.empty(rows, dtype=float)
        rhs_rev_s[0] = s_free[0] - s0
        if rows > 1:
            rhs_rev_s[1:] = s_free[1:] - s_free[:-1]

        eps_s = min(max(1e-7 * length, 1e-9), 0.25 * length)
        s_sol = s_hat
        for _ in range(2):
            s_eval = np.clip(s_hat, eps_s, max(length - eps_s, eps_s))
            _, q1, q2, q3 = path.eval_derivatives(s_eval)
            v_ceil = timed.velocity_ceiling(s_hat)
            m_ceil = np.minimum(0.0, timed.velocity_ceiling_slope(s_hat))
            with np.errstate(divide="ignore"):
                v_ub = np.where(np.abs(q1) > 1e-9, self._v_lim[None, :] / np.abs(q1), 1e3).min(axis=1)
            v_eff = np.minimum(np.maximum(v_hat, 0.0), v_ceil)
            try:
                a_lb, a_ub = _scalar_interval_bounds(q1, q2 * (v_eff**2)[:, None], self._a_lim)
                u_bias = 3.0 * q2 * (v_eff * a_hat)[:, None] + q3 * (v_eff**3)[:, None]
                u_lb, u_ub = _scalar_interval_bounds(q1, u_bias, self._j_lim)
            except ValueError:
                return None

            v_scale = np.maximum(v_ub, 0.25)
            s_scale = np.maximum(float(dt) * v_scale, 1e-3)
            a_scale = np.maximum(0.5 * (a_ub - a_lb), a_nom)
            u_scale = np.maximum(0.5 * (u_ub - u_lb), u_nom)

            # Build normalized inequality blocks A_ub @ z <= b_ub
            blocks_a: list[np.ndarray] = []
            blocks_b: list[np.ndarray] = []

            # 1) v_k / v_scale >= -xi_rev_v
            blocks_a.append(np.hstack([-a_v / v_scale[:, None], slack_blocks[0], zeros_h]))
            blocks_b.append(v_free / v_scale)
            # 2) (s_k - s_{k-1}) / s_scale >= -xi_rev_s
            blocks_a.append(np.hstack([d_s_as / s_scale[:, None], slack_blocks[1], zeros_h]))
            blocks_b.append(rhs_rev_s / s_scale)
            # 3) s_k <= L + s_scale * xi_end
            blocks_a.append(np.hstack([a_s / s_scale[:, None], slack_blocks[2], zeros_h]))
            blocks_b.append((length - s_free) / s_scale)
            # 4) v_k <= v_ceil + m_ceil * (s_k - s_hat) + v_scale * xi_v
            blocks_a.append(np.hstack([(a_v - m_ceil[:, None] * a_s) / v_scale[:, None], slack_blocks[3], zeros_h]))
            blocks_b.append((v_ceil - m_ceil * s_hat - v_free + m_ceil * s_free) / v_scale)
            # 5) v_k <= v_ub + v_scale * xi_v
            blocks_a.append(np.hstack([a_v / v_scale[:, None], slack_blocks[3], zeros_h]))
            blocks_b.append((v_ub - v_free) / v_scale)
            # 6) a_lb - a_scale * xi_a <= a_k <= a_ub + a_scale * xi_a
            blocks_a.append(np.hstack([a_a / a_scale[:, None], slack_blocks[4], zeros_h]))
            blocks_b.append((a_ub - a_free) / a_scale)
            blocks_a.append(np.hstack([-a_a / a_scale[:, None], slack_blocks[4], zeros_h]))
            blocks_b.append((-a_lb + a_free) / a_scale)
            # 7) u_lb - u_scale * xi_j <= u_k <= u_ub + u_scale * xi_j
            blocks_a.append(np.hstack([eye_h / u_scale[:, None], slack_blocks[5], zeros_h]))
            blocks_b.append(u_ub / u_scale)
            blocks_a.append(np.hstack([-eye_h / u_scale[:, None], slack_blocks[5], zeros_h]))
            blocks_b.append(-u_lb / u_scale)
            # 8) -eta <= u <= eta
            blocks_a.append(np.hstack([eye_h, zeros_slacks, -eye_h]))
            blocks_b.append(np.zeros(rows, dtype=float))
            blocks_a.append(np.hstack([-eye_h, zeros_slacks, -eye_h]))
            blocks_b.append(np.zeros(rows, dtype=float))

            res = linprog(c_obj, A_ub=np.vstack(blocks_a), b_ub=np.concatenate(blocks_b), bounds=bounds, method="highs")
            if not res.success or res.x is None or not np.isfinite(res.x).all():
                return None
            if max(float(res.x[col_rev_v]), float(res.x[col_rev_s])) > 0.1:
                return None
            u_sol = res.x[:rows]
            s_sol = np.maximum.accumulate(np.clip(s_free + a_s @ u_sol, s0, length))
            v_hat = np.maximum(v_free + a_v @ u_sol, 0.0)
            a_hat = a_free + a_a @ u_sol
            s_hat = s_sol

        return s_sol

    def reference(self, state: np.ndarray, rows: int, dt: float) -> np.ndarray:
        """The positions ``(rows, n)`` of the next ``rows`` control periods along the path from current ``state``."""
        arr = np.asarray(state, dtype=float)
        if arr.shape != (3 * self._n,):
            raise ValueError(f"state must have shape {(3 * self._n,)}, got {arr.shape}.")
        q = arr[: self._n]
        self._index = max(self._index, self.nearest(q)[0])
        if self._timed is None:
            return np.repeat(self._q[:1], rows, axis=0)
        s0 = float(self._arcs[self._index])
        if s0 >= self._timed.path.length - 1e-6:
            return np.repeat(self._q[-1:], rows, axis=0)
        v0 = arr[self._n : 2 * self._n]
        a0 = arr[2 * self._n : 3 * self._n]
        s_dot_0, s_ddot_0 = _project_state_to_path(self._timed.path, s0, v0, a0)
        s_seq = self._lookahead_1d(s0, s_dot_0, s_ddot_0, rows, dt)
        if s_seq is not None:
            return self._timed.path.eval_derivatives(s_seq)[0]
        return self._timed.position(self._times[self._index] + dt * np.arange(1, rows + 1))
