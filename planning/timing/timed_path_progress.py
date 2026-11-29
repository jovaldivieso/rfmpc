"""Shared 3rd-order timed-path tracking and state-aware receding-horizon lookahead for experts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import linprog

from planning.planner_solve_error import PlannerSolveError
from planning.planners.expert_config import ExpertConfig
from planning.timing.blended_path import BlendedPath
from planning.timing.path_geometry import PathGeometry
from planning.timing.timed_path import TimedPath
from planning.timing.trajectory_error import TrajectoryError
from systems.dynamics.discrete_integrator import condensed_scalar_matrices
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SAMPLES_PER_STEP = 4  # samples of the timed path per control period, for the arm's progress along it
TANGENT_NORM_SQ_FLOOR = 1e-9  # denominator floor when projecting joint state onto dq/ds
PROJECT_SDOT_MAX = 10.0  # upper clip on projected path velocity s_dot
PROJECT_SDDOT_MAX = 50.0  # symmetric clip on projected path acceleration s_ddot
DERIVATIVE_ACTIVE_EPS = 1e-9  # coefficient threshold below which a scalar interval row is inactive
INTERVAL_BOUND_CAP = 1e4  # inactive-row bound magnitude in scalar interval reduction
INTERVAL_EMPTY_TOL = 1e-9  # feasibility tolerance on scalar lower <= upper interval bounds
INITIAL_MOTION_NORM_EPS = 1e-4  # norm threshold below which initial velocity/accel project as zero
GOAL_STATIONARY_PTP_EPS = 1e-9  # waypoint span threshold treating path as already at goal
END_OF_PATH_EPS = 1e-6  # remaining path parameter below which reference holds at final waypoint
LP_REVERSE_WEIGHT = 1e7
LP_END_WEIGHT = 1e5
LP_VELOCITY_WEIGHT = 2e4
LP_ACCEL_WEIGHT = 1e4
LP_JERK_WEIGHT = 5e3
LP_REGULARIZATION_WEIGHT = 1e-5
LP_REVERSE_SLACK_TOL = 0.1
LP_JERK_BOUND = 1e4
VELOCITY_UB_CAP = 1e3
SCALE_V_FLOOR = 0.25
SCALE_S_FLOOR = 1e-3
NOMINAL_ACCEL_FLOOR = 0.5
NOMINAL_JERK_FLOOR = 1.0
LOOKAHEAD_PASSES = 2
MIN_PATH_EVAL_REL_EPS = 1e-7
MIN_PATH_EVAL_ABS_EPS = 1e-9
MAX_PATH_EVAL_REL_EPS = 0.25


def _project_state_to_path(path: PathGeometry, s: float, v: np.ndarray, a: np.ndarray) -> tuple[float, float]:
    """Project joint velocity ``v`` and acceleration ``a`` onto ``dq/ds`` and ``d²q/ds²`` at path parameter ``s``."""
    derivs = path.evaluate_path_derivatives(np.array([s], dtype=float))
    q1 = derivs.dq_ds[0]
    q2 = derivs.d2q_ds2[0]
    denom = max(float(q1 @ q1), TANGENT_NORM_SQ_FLOOR)
    s_dot = float(np.clip(float(q1 @ v) / denom, 0.0, PROJECT_SDOT_MAX))
    s_ddot = float(np.clip(float(q1 @ (a - q2 * (s_dot**2))) / denom, -PROJECT_SDDOT_MAX, PROJECT_SDDOT_MAX))
    return s_dot, s_ddot


def _scalar_interval_bounds(
    coeffs: np.ndarray, bias: np.ndarray, limit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step scalar lower/upper bounds ``[lo, hi]`` from joint-wise ``|coeffs * x + bias| <= limit``."""
    active = np.abs(coeffs) > DERIVATIVE_ACTIVE_EPS
    safe = np.where(active, coeffs, 1.0)
    b_neg = (-limit[None, :] - bias) / safe
    b_pos = (limit[None, :] - bias) / safe
    lo = np.max(np.where(active, np.minimum(b_neg, b_pos), -INTERVAL_BOUND_CAP), axis=1)
    hi = np.min(np.where(active, np.maximum(b_neg, b_pos), INTERVAL_BOUND_CAP), axis=1)
    if np.any(lo > hi + INTERVAL_EMPTY_TOL):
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
        if np.ptp(waypoints, axis=0).max() < GOAL_STATIONARY_PTP_EPS:  # the arm is at the goal already
            self._times, self._path_parameters, self._q = np.zeros(1), np.zeros(1), waypoints[:1].copy()
            return
        try:
            path: PathGeometry = geometry(waypoints) if geometry is not None else BlendedPath(waypoints, config.path_max_deviation)
            s_dot_0, s_ddot_0 = 0.0, 0.0
            if initial_state is not None:
                arr = np.asarray(initial_state, dtype=float)
                if arr.shape == (3 * self._n,):
                    v0 = arr[self._n : 2 * self._n]
                    a0 = arr[2 * self._n : 3 * self._n]
                    if np.linalg.norm(v0) > INITIAL_MOTION_NORM_EPS or np.linalg.norm(a0) > INITIAL_MOTION_NORM_EPS:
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
        self._path_parameters = self._timed.evaluate_path_parameter(self._times)
        self._q = self._timed.evaluate_positions(self._times)

    def nearest(self, q: np.ndarray) -> tuple[int, float]:
        """The sample nearest to ``q`` within the window of the progress, and its distance."""
        last = int(np.searchsorted(self._path_parameters, self._path_parameters[self._index] + self._window, side="right"))
        distances = np.linalg.norm(self._q[self._index : last] - q, axis=1)
        nearest = int(np.argmin(distances))
        return self._index + nearest, float(distances[nearest])

    def distance(self, q: np.ndarray) -> float:
        return self.nearest(q)[1]

    def _lookahead_1d(self, s_0: float, s_dot_0: float, s_ddot_0: float, rows: int, dt: float) -> np.ndarray | None:
        """The path parameters ``s_1 .. s_H`` of the next ``rows`` control periods from ``(s_0, s_dot_0, s_ddot_0)``,
        or None if the LP fails or must move backwards.

        Problem (condensed, horizon H = ``rows``)
        -----------------------------------------
        Decision variables       path jerks s_dddot (H) of the 1-D triple integrator, states s = s_free + A_s s_dddot,
                                 s_dot = s_dot_free + A_v s_dddot, s_ddot = s_ddot_free + A_a s_dddot
                                 (``condensed_scalar_matrices``), 6 slacks xi, and eta >= |s_dddot|.
        Cost                     -sum(s) + LP_REVERSE_WEIGHT (xi_rev_v + xi_rev_s) + LP_END_WEIGHT xi_end
                                 + LP_VELOCITY_WEIGHT xi_v + LP_ACCEL_WEIGHT xi_a + LP_JERK_WEIGHT xi_j
                                 + LP_REGULARIZATION_WEIGHT sum(eta).
        Constraints              s_dot_k >= -xi_rev_v,  s_k - s_{k-1} >= -xi_rev_s     no motion backwards
                                 s_k <= L + xi_end                                     not past end of path
                                 s_dot_k <= s_dot_ceil(s_hat_k) + m_k (s_k - s_hat_k) + xi_v
                                 s_dot_k <= v_max / |dq/ds(s_hat_k)| + xi_v            joint velocity
                                 s_ddot_lb,k - xi_a <= s_ddot_k <= s_ddot_ub,k + xi_a  joint acceleration at s_dot_hat
                                 s_dddot_lb,k - xi_j <= s_dddot_k <= s_dddot_ub,k + xi_j  joint jerk at (s_dot_hat, s_ddot_hat)

        Solver Choice (SciPy linprog, HiGHS)
        ------------------------------------
        With path derivatives and joint bounds frozen at (s_hat, s_dot_hat, s_ddot_hat), the problem is an LP of 2H + 6
        variables solved by HiGHS. A solution whose scaled backward slack exceeds ``LP_REVERSE_SLACK_TOL`` is rejected.

        Initial guess strategy
        ----------------------
        Pass 0 freezes derivatives along the nominal timed path from the progress index; pass 1 refreezes them along
        the solution of pass 0.
        """
        assert self._timed is not None
        timed = self._timed
        path = timed.path
        length = path.length
        a_s, a_v, a_a = condensed_scalar_matrices(rows, float(dt))

        d_s = np.eye(rows, dtype=float)
        d_s *= -1.0
        for k in range(1, rows):
            d_s[k, k - 1] = 1.0
        d_s_as = d_s @ a_s

        step = np.arange(1, rows + 1, dtype=float)
        t = step * float(dt)
        s_ddot_free = np.full(rows, s_ddot_0, dtype=float)
        s_dot_free = s_dot_0 + s_ddot_0 * t
        s_free = s_0 + s_dot_0 * t + 0.5 * s_ddot_0 * (t**2)

        s_hat, s_dot_hat, s_ddot_hat = timed.evaluate_path_phase(self._times[self._index] + t)
        s_hat = np.maximum.accumulate(np.clip(s_hat, s_0, length))
        s_dot_hat = np.maximum(s_dot_hat, 0.0)

        # Decision vector z = [s_dddot (H), xi_rev_v, xi_rev_s, xi_end, xi_v, xi_a, xi_j, eta (H)]
        n_slacks = 6
        n_vars = 2 * rows + n_slacks
        col_rev_v = rows
        col_rev_s = rows + 1
        col_end = rows + 2
        col_v = rows + 3
        col_a = rows + 4
        col_j = rows + 5
        col_eta = rows + 6

        bounds = [(-LP_JERK_BOUND, LP_JERK_BOUND)] * rows + [(0.0, None)] * n_slacks + [(0.0, None)] * rows
        c_obj = np.zeros(n_vars, dtype=float)
        c_obj[:rows] = -a_s.sum(axis=0)
        c_obj[col_rev_v] = LP_REVERSE_WEIGHT
        c_obj[col_rev_s] = LP_REVERSE_WEIGHT
        c_obj[col_end] = LP_END_WEIGHT
        c_obj[col_v] = LP_VELOCITY_WEIGHT
        c_obj[col_a] = LP_ACCEL_WEIGHT
        c_obj[col_j] = LP_JERK_WEIGHT
        c_obj[col_eta:] = LP_REGULARIZATION_WEIGHT

        eye_h = np.eye(rows, dtype=float)
        zeros_h = np.zeros((rows, rows), dtype=float)
        zeros_slacks = np.zeros((rows, n_slacks), dtype=float)
        slack_blocks = []
        for idx in range(n_slacks):
            block = np.zeros((rows, n_slacks), dtype=float)
            block[:, idx] = -1.0
            slack_blocks.append(block)
        a_nom = max(float(np.min(self._a_lim)), NOMINAL_ACCEL_FLOOR)
        u_nom = max(float(np.min(self._j_lim)), NOMINAL_JERK_FLOOR)

        rhs_rev_s = np.empty(rows, dtype=float)
        rhs_rev_s[0] = s_free[0] - s_0
        if rows > 1:
            rhs_rev_s[1:] = s_free[1:] - s_free[:-1]

        eps_s = min(max(MIN_PATH_EVAL_REL_EPS * length, MIN_PATH_EVAL_ABS_EPS), MAX_PATH_EVAL_REL_EPS * length)
        s_sol = s_hat
        for _ in range(LOOKAHEAD_PASSES):
            s_eval = np.clip(s_hat, eps_s, max(length - eps_s, eps_s))
            derivs = path.evaluate_path_derivatives(s_eval)
            q1, q2, q3 = derivs.dq_ds, derivs.d2q_ds2, derivs.d3q_ds3
            s_dot_ceil = timed.evaluate_velocity_ceiling(s_hat)
            m_ceil = np.minimum(0.0, timed.evaluate_velocity_ceiling_slope(s_hat))
            with np.errstate(divide="ignore"):
                s_dot_ub = np.where(
                    np.abs(q1) > DERIVATIVE_ACTIVE_EPS,
                    self._v_lim[None, :] / np.abs(q1),
                    VELOCITY_UB_CAP,
                ).min(axis=1)
            s_dot_eff = np.minimum(np.maximum(s_dot_hat, 0.0), s_dot_ceil)
            try:
                s_ddot_lb, s_ddot_ub = _scalar_interval_bounds(q1, q2 * (s_dot_eff**2)[:, None], self._a_lim)
                j_bias = 3.0 * q2 * (s_dot_eff * s_ddot_hat)[:, None] + q3 * (s_dot_eff**3)[:, None]
                s_dddot_lb, s_dddot_ub = _scalar_interval_bounds(q1, j_bias, self._j_lim)
            except ValueError:
                return None

            v_scale = np.maximum(s_dot_ub, SCALE_V_FLOOR)
            s_scale = np.maximum(float(dt) * v_scale, SCALE_S_FLOOR)
            a_scale = np.maximum(0.5 * (s_ddot_ub - s_ddot_lb), a_nom)
            u_scale = np.maximum(0.5 * (s_dddot_ub - s_dddot_lb), u_nom)

            blocks_a: list[np.ndarray] = []
            blocks_b: list[np.ndarray] = []

            blocks_a.append(np.hstack([-a_v / v_scale[:, None], slack_blocks[0], zeros_h]))
            blocks_b.append(s_dot_free / v_scale)
            blocks_a.append(np.hstack([d_s_as / s_scale[:, None], slack_blocks[1], zeros_h]))
            blocks_b.append(rhs_rev_s / s_scale)
            blocks_a.append(np.hstack([a_s / s_scale[:, None], slack_blocks[2], zeros_h]))
            blocks_b.append((length - s_free) / s_scale)
            blocks_a.append(np.hstack([(a_v - m_ceil[:, None] * a_s) / v_scale[:, None], slack_blocks[3], zeros_h]))
            blocks_b.append((s_dot_ceil - m_ceil * s_hat - s_dot_free + m_ceil * s_free) / v_scale)
            blocks_a.append(np.hstack([a_v / v_scale[:, None], slack_blocks[3], zeros_h]))
            blocks_b.append((s_dot_ub - s_dot_free) / v_scale)
            blocks_a.append(np.hstack([a_a / a_scale[:, None], slack_blocks[4], zeros_h]))
            blocks_b.append((s_ddot_ub - s_ddot_free) / a_scale)
            blocks_a.append(np.hstack([-a_a / a_scale[:, None], slack_blocks[4], zeros_h]))
            blocks_b.append((-s_ddot_lb + s_ddot_free) / a_scale)
            blocks_a.append(np.hstack([eye_h / u_scale[:, None], slack_blocks[5], zeros_h]))
            blocks_b.append(s_dddot_ub / u_scale)
            blocks_a.append(np.hstack([-eye_h / u_scale[:, None], slack_blocks[5], zeros_h]))
            blocks_b.append(-s_dddot_lb / u_scale)
            blocks_a.append(np.hstack([eye_h, zeros_slacks, -eye_h]))
            blocks_b.append(np.zeros(rows, dtype=float))
            blocks_a.append(np.hstack([-eye_h, zeros_slacks, -eye_h]))
            blocks_b.append(np.zeros(rows, dtype=float))

            res = linprog(c_obj, A_ub=np.vstack(blocks_a), b_ub=np.concatenate(blocks_b), bounds=bounds, method="highs")
            if not res.success or res.x is None or not np.isfinite(res.x).all():
                return None
            if max(float(res.x[col_rev_v]), float(res.x[col_rev_s])) > LP_REVERSE_SLACK_TOL:
                return None
            s_dddot_sol = res.x[:rows]
            s_sol = np.maximum.accumulate(np.clip(s_free + a_s @ s_dddot_sol, s_0, length))
            s_dot_hat = np.maximum(s_dot_free + a_v @ s_dddot_sol, 0.0)
            s_ddot_hat = s_ddot_free + a_a @ s_dddot_sol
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
        s0 = float(self._path_parameters[self._index])
        if s0 >= self._timed.path.length - END_OF_PATH_EPS:
            return np.repeat(self._q[-1:], rows, axis=0)
        v0 = arr[self._n : 2 * self._n]
        a0 = arr[2 * self._n : 3 * self._n]
        s_dot_0, s_ddot_0 = _project_state_to_path(self._timed.path, s0, v0, a0)
        s_seq = self._lookahead_1d(s0, s_dot_0, s_ddot_0, rows, dt)
        if s_seq is not None:
            return self._timed.path.evaluate_path_derivatives(s_seq).q
        return self._timed.evaluate_positions(self._times[self._index] + dt * np.arange(1, rows + 1))
