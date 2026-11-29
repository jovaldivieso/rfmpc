"""Third-order jerk-limited time-optimal path parameterization (CasADi/IPOPT)."""

from __future__ import annotations

import functools
import math

import casadi as ca
import numpy as np

from planning.timing.path_geometry import PathGeometry
from planning.timing.trajectory_error import TrajectoryError

DEFAULT_GRID_SIZE = 50  # spatial intervals for 3rd-order path parameterization
_JERK_NLP_MARGIN = 0.99  # slight interior margin on jerk constraints to prevent sub-interval overshoot
_RETRY_JERK_NLP_MARGIN = 0.92  # tightened margin if a moving-start solve overshoots continuously
_MOVING_RETRY_TOL = 1.05  # continuous violation ratio above which moving-start TOPP retries

JERK_REGULARIZATION_WEIGHT = 1e-6  # small smoothing penalty on d³s/dt³ in the TOPP objective
INIT_ACCEL_PENALTY_SCALE = 0.1  # relative weight on (s_ddot_0 - s_ddot_init)^2 at a moving start
MOVING_START_INIT_WEIGHT = 2000.0  # penalty tracking initial (s_dot, s_ddot) on a moving-start replan
VELOCITY_BOUND_CAP = 1e3  # [1/s or rad/s] fallback upper cap when |dq/ds| == 0
ACCEL_DECISION_BOUND = 1e4  # [unit/s²] box bound on s_ddot decision variables
JERK_DECISION_BOUND = 1e6  # [unit/s³] box bound on s_dddot decision variables
MIN_INTERVAL_DURATION = 1e-5  # [s] lower box bound on interval duration h_k in the NLP
SOL_MIN_INTERVAL_DURATION = 1e-6  # [s] post-solve clamp on h_k preventing zero-division
MIN_UNIT_DT = 1e-5  # lower clamp on normalized quintic time steps dtau
FEASIBLE_DURATION_MARGIN = 1.25  # safety multiplier on initial feasible duration estimate
MIN_FEASIBLE_DURATION = 0.05  # [s] floor on initial feasible duration estimate
MAX_DURATION_FACTOR = 10.0  # multiplier over mean guess interval duration for h_k upper bound
MAX_DURATION_FLOOR = 20.0  # [s] minimum upper bound on interval duration h_k
REST_GUESS_SCALES = (0.5, 1.0, 2.0, 4.0)  # duration multipliers tried for rest-start initial guesses
MOVING_GUESS_SCALES = (0.5, 2.0, 4.0)  # fallback duration multipliers for moving-start initial guesses
MOVING_AVG_SPEED_FLOOR = 0.1  # lower speed floor when computing moving-start h_k guess
MOVING_MIN_H_GUESS = 1e-4  # [s] minimum moving-start initial interval duration guess
CONTINUOUS_CHECK_FRACTIONS = (0.02, 0.25, 0.5, 0.75, 0.98)  # sub-interval evaluation points per segment
BRAKING_ACCEL_FRACTION = 0.75  # conservative fraction of max joint acceleration used in braking envelope
DERIVATIVE_ZERO_EPS = 1e-12  # threshold treating path derivative magnitudes as zero
ACCEL_PROJ_DENOM_FLOOR = 1e-6  # denominator floor when projecting joint acceleration bounds
INTERVAL_EPS_FRACTION = 1e-7  # interior offset fraction avoiding knot boundaries when sampling side-limited q'''
QUINTIC_TABLE_SIZE = 256  # lookup table samples for inverting the unit quintic profile
QUINTIC_NEWTON_ITERS = 5  # Newton polish iterations after table interpolation
QUINTIC_SLOPE_FLOOR = 1e-8  # denominator clamp in quintic Newton inversion
IPOPT_TOL = 1e-5
IPOPT_ACCEPTABLE_TOL = 1e-3
IPOPT_MAX_ITER = 250


def _invert_quintic(fractions: np.ndarray) -> np.ndarray:
    """Invert ``10 tau^3 - 15 tau^4 + 6 tau^5 = f`` for ``tau in [0, 1]``."""
    f = np.clip(fractions, 0.0, 1.0)
    tau_table = np.linspace(0.0, 1.0, QUINTIC_TABLE_SIZE)
    f_table = 10.0 * tau_table**3 - 15.0 * tau_table**4 + 6.0 * tau_table**5
    tau = np.interp(f, f_table, tau_table)
    for _ in range(QUINTIC_NEWTON_ITERS):
        residual = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5 - f
        slope = np.maximum(30.0 * (tau**2) * ((1.0 - tau) ** 2), QUINTIC_SLOPE_FLOOR)
        tau = np.clip(tau - residual / slope, 0.0, 1.0)
    tau[0] = 0.0
    tau[-1] = 1.0
    return tau


@functools.lru_cache(maxsize=16)
def _build_topp3_solver(num_intervals: int, n_joints: int) -> tuple[ca.Function, np.ndarray, np.ndarray]:
    """Build and cache a parametric CasADi/IPOPT NLP for 3rd-order time-optimal path parameterization.

    Uses exact cubic Taylor reconstruction of ``q'(s)`` and ``q''(s)`` at the temporal midpoint ``t_m = h_k / 2``
    under piecewise-constant ``q'''(s)`` over ``[s_k, s_{k+1}]``:
        tau_s = dsm / ds_k,
        q''(s_m) ~ (1 - tau_s) q''_k + tau_s q''_{k+1},
        q'(s_m)  ~ q'_k + ds_k * (tau_s q''_k + 0.5 tau_s^2 (q''_{k+1} - q''_k)).
    """
    n_int, n_j = int(num_intervals), int(n_joints)
    s_dot = ca.SX.sym("s_dot", n_int + 1)
    s_ddot = ca.SX.sym("s_ddot", n_int + 1)
    h = ca.SX.sym("h", n_int)
    s_dddot = ca.SX.sym("s_dddot", n_int)
    x = ca.vertcat(s_dot, s_ddot, h, s_dddot)

    ds = ca.SX.sym("ds", n_int)
    q1_n = ca.SX.sym("q1_n", n_int + 1, n_j)
    q2_n = ca.SX.sym("q2_n", n_int + 1, n_j)
    q3_l = ca.SX.sym("q3_l", n_int, n_j)
    q3_m = ca.SX.sym("q3_m", n_int, n_j)
    q3_r = ca.SX.sym("q3_r", n_int, n_j)
    v_max = ca.SX.sym("v_max", n_j)
    a_max = ca.SX.sym("a_max", n_j)
    j_max = ca.SX.sym("j_max", n_j)
    s_dot_0 = ca.SX.sym("s_dot_0")
    s_ddot_0 = ca.SX.sym("s_ddot_0")
    w_init = ca.SX.sym("w_init")
    j_margin = ca.SX.sym("j_margin")
    p = ca.vertcat(
        ds,
        ca.vec(q1_n),
        ca.vec(q2_n),
        ca.vec(q3_l),
        ca.vec(q3_m),
        ca.vec(q3_r),
        v_max,
        a_max,
        j_max,
        s_dot_0,
        s_ddot_0,
        w_init,
        j_margin,
    )

    g: list[ca.SX] = []
    lbg: list[float] = []
    ubg: list[float] = []

    for k in range(n_int):
        hk, vk, ak, uk = h[k], s_dot[k], s_ddot[k], s_dddot[k]
        g.append(hk * vk + 0.5 * hk**2 * ak + (1.0 / 6.0) * hk**3 * uk - ds[k])
        g.append(vk + hk * ak + 0.5 * hk**2 * uk - s_dot[k + 1])
        g.append(ak + hk * uk - s_ddot[k + 1])
        lbg.extend([0.0, 0.0, 0.0])
        ubg.extend([0.0, 0.0, 0.0])

    for k in range(n_int + 1):
        g.append((q1_n[k, :].T * s_ddot[k] + q2_n[k, :].T * (s_dot[k] ** 2)) / a_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)

    for k in range(n_int):
        hk, vk, ak, uk = h[k], s_dot[k], s_ddot[k], s_dddot[k]
        s_dot_m = vk + 0.5 * hk * ak + 0.125 * hk**2 * uk
        s_ddot_m = ak + 0.5 * hk * uk
        dsm = 0.5 * hk * vk + 0.125 * hk**2 * ak + (1.0 / 48.0) * hk**3 * uk
        tau_s = dsm / ds[k]
        q2_tm = (1.0 - tau_s) * q2_n[k, :].T + tau_s * q2_n[k + 1, :].T
        q1_tm = q1_n[k, :].T + ds[k] * (tau_s * q2_n[k, :].T + 0.5 * (tau_s**2) * (q2_n[k + 1, :].T - q2_n[k, :].T))

        g.append(s_dot_m)
        lbg.append(0.0)
        ubg.append(VELOCITY_BOUND_CAP)
        g.append((q1_tm * s_dot_m) / v_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)
        g.append((q1_tm * s_ddot_m + q2_tm * (s_dot_m**2)) / a_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)
        g.append((q1_n[k, :].T * uk + 3.0 * q2_n[k, :].T * vk * ak + q3_l[k, :].T * (vk**3)) / (j_margin * j_max))
        g.append((q1_tm * uk + 3.0 * q2_tm * s_dot_m * s_ddot_m + q3_m[k, :].T * (s_dot_m**3)) / (j_margin * j_max))
        g.append(
            (
                q1_n[k + 1, :].T * uk
                + 3.0 * q2_n[k + 1, :].T * s_dot[k + 1] * s_ddot[k + 1]
                + q3_r[k, :].T * (s_dot[k + 1] ** 3)
            )
            / (j_margin * j_max)
        )
        lbg.extend([-1.0] * (3 * n_j))
        ubg.extend([1.0] * (3 * n_j))

    obj = (
        ca.sum1(h)
        + JERK_REGULARIZATION_WEIGHT * ca.sum1(s_dddot**2)
        + w_init * ((s_dot[0] - s_dot_0) ** 2 + INIT_ACCEL_PENALTY_SCALE * (s_ddot[0] - s_ddot_0) ** 2)
    )
    opts = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": IPOPT_TOL,
        "ipopt.acceptable_tol": IPOPT_ACCEPTABLE_TOL,
        "ipopt.max_iter": IPOPT_MAX_ITER,
        "ipopt.mu_strategy": "adaptive",
        "ipopt.nlp_scaling_method": "gradient-based",
    }
    solver = ca.nlpsol("topp3_nlp", "ipopt", {"x": x, "p": p, "f": obj, "g": ca.vertcat(*g)}, opts)
    return solver, np.asarray(lbg, dtype=float), np.asarray(ubg, dtype=float)


class TimedPath:
    """3rd-order jerk-limited time-optimal trajectory along ``path`` within joint velocity, acceleration, and jerk limits.

    Supports rest-to-rest timing as well as nonzero ``initial_velocity`` / ``initial_acceleration`` on replans, always
    terminating at rest (``s_dot = ds/dt = 0, s_ddot = d²s/dt² = 0``) at ``path.length``. Raises ``TrajectoryError`` on
    invalid or unsolvable inputs.

    Problem (fixed spatial grid s_0 .. s_K, K = ``grid_size``)
    ---------------------------------------------------------
    Decision variables       s_dot_k = ds/dt, s_ddot_k = d²s/dt² at the nodes, interval durations h_k, and constant
                             path jerks s_dddot_k = d³s/dt³ of every interval.
    Parameters               interval lengths ds_k, dq/ds and d²q/ds² at nodes, d³q/ds³ at both ends and the middle
                             of every interval, the joint limits, initial (s_dot_0, s_ddot_0), and jerk margin.

    Cost                     sum_k h_k + w_j sum_k s_dddot_k^2
                             + w_init ((s_dot_0 - s_dot_init)^2 + 0.1 (s_ddot_0 - s_ddot_init)^2)
                             (w_init = MOVING_START_INIT_WEIGHT on a moving start, else 0 and s_dot_0 = s_ddot_0 = 0)

    Constraints              h s_dot_k + h²/2 s_ddot_k + h³/6 s_dddot_k = ds_k,
                             s_dot_{k+1} = s_dot_k + h s_ddot_k + h²/2 s_dddot_k,  s_ddot_{k+1} = s_ddot_k + h s_dddot_k
                             |q' s_ddot + q'' s_dot²| <= a_max                   joint acceleration (nodes & midpoints)
                             |q' s_dot| <= v_max,  s_dot >= 0                    joint velocity (bounds & midpoints)
                             |q' s_dddot + 3 q'' s_dot s_ddot + q''' s_dot³| <= m j_max  joint jerk (ends & midpoints)
                             s_dot_K = s_ddot_K = 0                              rest at the end

    Solver Choice (CasADi, IPOPT)
    -----------------------------
    The integration and limit rows are polynomial in (s_dot, s_ddot, h, s_dddot), so the problem is a small nonconvex
    NLP (about 200 variables). IPOPT solves it through a parametric ``nlpsol`` built once per (grid size, joints) and
    cached. The limits hold at sampled points only: the solution is checked at 5 points per interval; a rest start
    over the limits is slowed down by exact time scaling (h gamma, s_dot / gamma, s_ddot / gamma², s_dddot / gamma³),
    and a moving start that overshoots by more than ``_MOVING_RETRY_TOL`` is solved once more with
    ``_RETRY_JERK_NLP_MARGIN`` and raises if it still does.

    Initial guess strategy
    ----------------------
    A quintic rest-to-rest profile along the path (``_invert_quintic``), time-scaled to a duration ``t_feasible`` that
    meets every limit at the nodes, and the same profile scaled by ``REST_GUESS_SCALES``. A moving start first tries the
    initial velocity decaying as (1 - tau)² onto the scaled profile, then ``MOVING_GUESS_SCALES``. First solve wins.
    """

    def __init__(
        self,
        path: PathGeometry,
        max_velocity: np.ndarray,
        max_acceleration: np.ndarray,
        max_jerk: np.ndarray,
        *,
        initial_velocity: float = 0.0,
        initial_acceleration: float = 0.0,
        grid_size: int = DEFAULT_GRID_SIZE,
    ) -> None:
        self.path = path
        self._max_velocity = np.asarray(max_velocity, dtype=float)
        self._max_acceleration = np.asarray(max_acceleration, dtype=float)
        self._max_jerk = np.asarray(max_jerk, dtype=float)
        if (
            np.any(self._max_velocity <= 0.0)
            or np.any(self._max_acceleration <= 0.0)
            or np.any(self._max_jerk <= 0.0)
        ):
            raise ValueError("The velocity, acceleration, and jerk limits must be positive.")
        if float(initial_velocity) < 0.0 or not (math.isfinite(initial_velocity) and math.isfinite(initial_acceleration)):
            raise ValueError("'initial_velocity' must be non-negative and finite.")
        if int(grid_size) < 4:
            raise ValueError("'grid_size' must be at least 4.")

        self._initial_velocity = float(initial_velocity)
        self._initial_acceleration = float(initial_acceleration)
        self._s_grid = path.build_discretization_grid(int(grid_size))
        self._s_dot_sol, self._s_ddot_sol, self._h_sol, self._s_dddot_sol, self._s_dot_ub = self._solve_profile()
        self._times = np.concatenate([[0.0], np.cumsum(self._h_sol)])
        self.duration = float(self._times[-1])
        self._s_dot_ceil = self._build_velocity_ceiling()

    def _solve_profile(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve the fixed-grid 3rd-order TOPP NLP; wraps internal solver failures in ``TrajectoryError``."""
        try:
            return self._solve_nlp()
        except Exception as exc:
            if isinstance(exc, TrajectoryError):
                raise
            raise TrajectoryError(f"3rd-order path parameterization failed: {exc}") from exc

    def _solve_nlp(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_grid = self._s_grid
        n_int = len(s_grid) - 1
        ds = np.diff(s_grid)
        s_mid = 0.5 * (s_grid[:-1] + s_grid[1:])
        # Offset slightly inside each interval [s_k, s_{k+1}] so piecewise-constant d³q/ds³ is evaluated strictly
        # inside the interval from the intended side without landing on adjacent knot discontinuities.
        eps_ds = INTERVAL_EPS_FRACTION * ds
        node_derivs = self.path.evaluate_path_derivatives(s_grid)
        q1_n, q2_n = node_derivs.dq_ds, node_derivs.d2q_ds2
        q3_m = self.path.evaluate_path_derivatives(s_mid).d3q_ds3
        q3_l = self.path.evaluate_path_derivatives(s_grid[:-1] + eps_ds, side="right").d3q_ds3
        q3_r = self.path.evaluate_path_derivatives(s_grid[1:] - eps_ds, side="left").d3q_ds3

        n_j = len(self._max_velocity)
        with np.errstate(divide="ignore"):
            s_dot_ub = np.where(
                np.abs(q1_n) > DERIVATIVE_ZERO_EPS,
                self._max_velocity[None, :] / np.abs(q1_n),
                VELOCITY_BOUND_CAP,
            ).min(axis=1)

        tau = _invert_quintic(s_grid / self.path.length)
        dtau = np.maximum(np.diff(tau), MIN_UNIT_DT)
        length = self.path.length
        s_dot_unit = length * 30.0 * (tau**2) * ((1.0 - tau) ** 2)
        s_ddot_unit = length * 60.0 * tau * (1.0 - tau) * (1.0 - 2.0 * tau)
        s_dddot_unit = np.diff(s_ddot_unit) / dtau
        r_v = float(np.max(np.abs(q1_n * s_dot_unit[:, None]) / self._max_velocity))
        r_a = float(
            np.max(np.abs(q1_n * s_ddot_unit[:, None] + q2_n * (s_dot_unit**2)[:, None]) / self._max_acceleration)
        )
        r_j = float(
            max(
                np.max(
                    np.abs(
                        q1_n[:-1] * s_dddot_unit[:, None]
                        + 3.0 * q2_n[:-1] * (s_dot_unit[:-1] * s_ddot_unit[:-1])[:, None]
                        + q3_l * (s_dot_unit[:-1] ** 3)[:, None]
                    )
                    / self._max_jerk
                ),
                np.max(
                    np.abs(
                        q1_n[1:] * s_dddot_unit[:, None]
                        + 3.0 * q2_n[1:] * (s_dot_unit[1:] * s_ddot_unit[1:])[:, None]
                        + q3_r * (s_dot_unit[1:] ** 3)[:, None]
                    )
                    / self._max_jerk
                ),
            )
        )
        t_feasible = FEASIBLE_DURATION_MARGIN * max(
            r_v,
            math.sqrt(max(r_a, DERIVATIVE_ZERO_EPS)),
            max(r_j, DERIVATIVE_ZERO_EPS) ** (1.0 / 3.0),
            MIN_FEASIBLE_DURATION,
        )

        moving = (self._initial_velocity > 0.0) or (self._initial_acceleration != 0.0)
        lbx_v = np.zeros(n_int + 1)
        ubx_v = s_dot_ub.copy()
        lbx_a = np.full(n_int + 1, -ACCEL_DECISION_BOUND)
        ubx_a = np.full(n_int + 1, ACCEL_DECISION_BOUND)
        if not moving:
            ubx_v[0] = 0.0
            lbx_a[0] = 0.0
            ubx_a[0] = 0.0
        ubx_v[-1] = 0.0
        lbx_a[-1] = 0.0
        ubx_a[-1] = 0.0
        h_upper = max(MAX_DURATION_FLOOR, MAX_DURATION_FACTOR * t_feasible / max(n_int, 1))
        lbx = np.concatenate(
            [lbx_v, lbx_a, np.full(n_int, MIN_INTERVAL_DURATION), np.full(n_int, -JERK_DECISION_BOUND)]
        )
        ubx = np.concatenate([ubx_v, ubx_a, np.full(n_int, h_upper), np.full(n_int, JERK_DECISION_BOUND)])

        p_base = np.concatenate(
            [
                ds,
                q1_n.ravel(order="F"),
                q2_n.ravel(order="F"),
                q3_l.ravel(order="F"),
                q3_m.ravel(order="F"),
                q3_r.ravel(order="F"),
                self._max_velocity,
                self._max_acceleration,
                self._max_jerk,
                [self._initial_velocity, self._initial_acceleration, MOVING_START_INIT_WEIGHT if moving else 0.0],
            ]
        )
        p_val = np.append(p_base, _JERK_NLP_MARGIN)

        solver, lbg, ubg = _build_topp3_solver(n_int, n_j)
        solved_x: np.ndarray | None = None
        if moving:
            v0_c = min(self._initial_velocity, float(s_dot_ub[0]))
            a_cap = float(np.min(self._max_acceleration / np.maximum(np.abs(q1_n[0]), ACCEL_PROJ_DENOM_FLOOR)))
            a0_c = float(np.clip(self._initial_acceleration, -a_cap, a_cap))
            v_mov = np.clip(((1.0 - tau) ** 2) * v0_c + s_dot_unit / t_feasible, lbx_v, ubx_v)
            v_mov[-1] = 0.0
            h_mov = np.clip(
                ds / np.maximum(0.5 * (v_mov[:-1] + v_mov[1:]), MOVING_AVG_SPEED_FLOOR),
                MOVING_MIN_H_GUESS,
                h_upper,
            )
            a_mov = np.clip(s_ddot_unit / (t_feasible**2), lbx_a, ubx_a)
            a_mov[0] = a0_c
            a_mov[-1] = 0.0
            guesses = (
                (v_mov, a_mov, h_mov),
                *(
                    (
                        np.clip(s_dot_unit / (t_feasible * s), lbx_v, ubx_v),
                        np.clip(s_ddot_unit / ((t_feasible * s) ** 2), lbx_a, ubx_a),
                        dtau * (t_feasible * s),
                    )
                    for s in MOVING_GUESS_SCALES
                ),
            )
        else:
            guesses = tuple(
                (
                    np.clip(s_dot_unit / (t_feasible * s), lbx_v, ubx_v),
                    np.clip(s_ddot_unit / ((t_feasible * s) ** 2), lbx_a, ubx_a),
                    dtau * (t_feasible * s),
                )
                for s in REST_GUESS_SCALES
            )

        for v_init, a_init, h_init in guesses:
            u_init = np.diff(a_init) / h_init
            x0 = np.concatenate([v_init, a_init, h_init, u_init])
            solution = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, p=p_val)
            stats = solver.stats()
            if stats["success"] or stats["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level"):
                solved_x = np.asarray(solution["x"], dtype=float).ravel()
                break
        if solved_x is None or not np.isfinite(solved_x).all():
            raise TrajectoryError("IPOPT failed to find a feasible 3rd-order path parameterization.")

        s_dot_sol, s_ddot_sol, h_sol, s_dddot_sol = self._unpack_solution(solved_x, n_int)
        gamma = self._continuous_violation_ratio(s_grid, s_dot_sol, s_ddot_sol, h_sol, s_dddot_sol)
        if not moving:
            if gamma > 1.0:
                h_sol = h_sol * gamma
                s_dot_sol = s_dot_sol / gamma
                s_ddot_sol = s_ddot_sol / (gamma**2)
                s_dddot_sol = s_dddot_sol / (gamma**3)
        elif gamma > _MOVING_RETRY_TOL:
            retry = solver(
                x0=solved_x,
                lbx=lbx,
                ubx=ubx,
                lbg=lbg,
                ubg=ubg,
                p=np.append(p_base, _RETRY_JERK_NLP_MARGIN),
            )
            stats = solver.stats()
            if stats["success"] or stats["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level"):
                retry_x = np.asarray(retry["x"], dtype=float).ravel()
                if np.isfinite(retry_x).all():
                    rv, ra, rh, ru = self._unpack_solution(retry_x, n_int)
                    retry_gamma = self._continuous_violation_ratio(s_grid, rv, ra, rh, ru)
                    if retry_gamma < gamma:
                        s_dot_sol, s_ddot_sol, h_sol, s_dddot_sol, gamma = rv, ra, rh, ru, retry_gamma
            if gamma > _MOVING_RETRY_TOL:
                raise TrajectoryError(
                    f"Moving-start path timing violated continuous limits (ratio {gamma:.3f} > {_MOVING_RETRY_TOL})."
                )
        return s_dot_sol, s_ddot_sol, h_sol, s_dddot_sol, s_dot_ub

    @staticmethod
    def _unpack_solution(solved_x: np.ndarray, n_int: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_dot_sol = np.maximum(solved_x[: n_int + 1], 0.0)
        s_ddot_sol = solved_x[n_int + 1 : 2 * (n_int + 1)]
        h_sol = np.maximum(solved_x[2 * (n_int + 1) : 2 * (n_int + 1) + n_int], SOL_MIN_INTERVAL_DURATION)
        s_dddot_sol = solved_x[2 * (n_int + 1) + n_int :]
        return s_dot_sol, s_ddot_sol, h_sol, s_dddot_sol

    def _continuous_violation_ratio(
        self,
        s_grid: np.ndarray,
        s_dot_sol: np.ndarray,
        s_ddot_sol: np.ndarray,
        h_sol: np.ndarray,
        s_dddot_sol: np.ndarray,
    ) -> float:
        """Maximum continuous limit ratio over ``CONTINUOUS_CHECK_FRACTIONS`` sub-interval points per segment."""
        taus = np.array(CONTINUOUS_CHECK_FRACTIONS, dtype=float)
        el = h_sol[:, None] * taus[None, :]
        s_t = np.clip(
            s_grid[:-1, None]
            + s_dot_sol[:-1, None] * el
            + 0.5 * s_ddot_sol[:-1, None] * el**2
            + (1.0 / 6.0) * s_dddot_sol[:, None] * el**3,
            0.0,
            self.path.length,
        ).ravel()
        s_dot_t = np.maximum(s_dot_sol[:-1, None] + s_ddot_sol[:-1, None] * el + 0.5 * s_dddot_sol[:, None] * el**2, 0.0).ravel()
        s_ddot_t = (s_ddot_sol[:-1, None] + s_dddot_sol[:, None] * el).ravel()
        s_dddot_t = np.repeat(s_dddot_sol, len(taus))

        derivs = self.path.evaluate_path_derivatives(s_t)
        q1, q2, q3 = derivs.dq_ds, derivs.d2q_ds2, derivs.d3q_ds3
        r_v = float(np.max(np.abs(q1 * s_dot_t[:, None]) / self._max_velocity))
        r_a = float(np.max(np.abs(q1 * s_ddot_t[:, None] + q2 * (s_dot_t**2)[:, None]) / self._max_acceleration))
        r_j = float(
            np.max(
                np.abs(
                    q1 * s_dddot_t[:, None]
                    + 3.0 * q2 * (s_dot_t * s_ddot_t)[:, None]
                    + q3 * (s_dot_t**3)[:, None]
                )
                / self._max_jerk
            )
        )
        return max(r_v, math.sqrt(max(r_a, 0.0)), max(r_j, 0.0) ** (1.0 / 3.0))

    def _build_velocity_ceiling(self) -> np.ndarray:
        """Backward controllable scalar velocity envelope ``s_dot_ceil(s)`` ending at ``(L, 0)``.

        Formula (own derivation): at each node ``s_k``, compute static curvature/third-derivative caps
        ``s_dot_a = min_j sqrt(a_max,j / |q''_j|)`` and ``s_dot_j = min_j (j_max,j / |q'''_j|)^(1/3)``, take
        ``v_static = min(s_dot_ub, s_dot_a, s_dot_j)``, and integrate backward from ``s_dot_ceil[-1] = 0`` via
            s_dot_bwd,k = sqrt(s_dot_ceil,k+1^2 + 2 a_brake,k ds_k),
            a_brake,k = min_j (BRAKING_ACCEL_FRACTION * a_max,j / max(|q'_{k,j}|, ACCEL_PROJ_DENOM_FLOOR)),
        clamped below by the solved nominal profile ``s_dot_sol[k]``. Shapes: ``(K + 1,)`` in ``[path-param / s]``.
        """
        s_grid = self._s_grid
        ds = np.diff(s_grid)
        eps_ds = INTERVAL_EPS_FRACTION * ds
        node_derivs = self.path.evaluate_path_derivatives(s_grid)
        q1, q2 = node_derivs.dq_ds, node_derivs.d2q_ds2
        q3_start = self.path.evaluate_path_derivatives(s_grid[:-1] + eps_ds, side="right").d3q_ds3
        q3_end = self.path.evaluate_path_derivatives(s_grid[1:] - eps_ds, side="left").d3q_ds3
        q3_mag = np.maximum(
            np.concatenate([np.abs(q3_start), np.abs(q3_end[-1:])], axis=0),
            np.concatenate([np.abs(q3_start[:1]), np.abs(q3_end)], axis=0),
        )
        with np.errstate(divide="ignore"):
            v_a = np.where(
                np.abs(q2) > DERIVATIVE_ZERO_EPS,
                np.sqrt(self._max_acceleration[None, :] / np.abs(q2)),
                VELOCITY_BOUND_CAP,
            ).min(axis=1)
            v_j = np.where(
                q3_mag > DERIVATIVE_ZERO_EPS,
                (self._max_jerk[None, :] / q3_mag) ** (1.0 / 3.0),
                VELOCITY_BOUND_CAP,
            ).min(axis=1)
        v_static = np.minimum(self._s_dot_ub, np.minimum(v_a, v_j))
        v_ceil = np.zeros_like(self._s_dot_sol)
        for k in range(len(ds) - 1, -1, -1):
            a_brake = float(
                np.min(BRAKING_ACCEL_FRACTION * self._max_acceleration / np.maximum(np.abs(q1[k]), ACCEL_PROJ_DENOM_FLOOR))
            )
            v_bwd = math.sqrt(v_ceil[k + 1] ** 2 + 2.0 * a_brake * ds[k])
            v_ceil[k] = max(self._s_dot_sol[k], min(v_static[k], v_bwd))
        v_ceil[-1] = 0.0
        return v_ceil

    def evaluate_velocity_ceiling(self, s: np.ndarray | float) -> np.ndarray:
        """Maximum safe controllable path velocity ``s_dot_ceil`` at path parameter(s) ``s``."""
        s_arr = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.path.length)
        return np.interp(s_arr, self._s_grid, self._s_dot_ceil)

    def evaluate_velocity_ceiling_slope(self, s: np.ndarray | float) -> np.ndarray:
        """Spatial derivative ``d(s_dot_ceil) / ds`` at path parameter(s) ``s``."""
        s_arr = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.path.length)
        idx = np.clip(np.searchsorted(self._s_grid, s_arr, side="right") - 1, 0, len(self._s_grid) - 2)
        ds = np.maximum(self._s_grid[idx + 1] - self._s_grid[idx], DERIVATIVE_ZERO_EPS)
        return (self._s_dot_ceil[idx + 1] - self._s_dot_ceil[idx]) / ds

    def evaluate_path_phase(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Path parameter ``s``, path velocity ``s_dot``, and path acceleration ``s_ddot`` at ``times``."""
        times_arr = np.clip(np.atleast_1d(np.asarray(times, dtype=float)), 0.0, self.duration)
        index = np.clip(np.searchsorted(self._times, times_arr, side="right") - 1, 0, len(self._h_sol) - 1)
        elapsed = times_arr - self._times[index]
        s_dddot = self._s_dddot_sol[index]
        s_values = np.minimum(
            self._s_grid[index]
            + self._s_dot_sol[index] * elapsed
            + 0.5 * self._s_ddot_sol[index] * (elapsed**2)
            + (1.0 / 6.0) * s_dddot * (elapsed**3),
            self.path.length,
        )
        s_dots = np.maximum(self._s_dot_sol[index] + self._s_ddot_sol[index] * elapsed + 0.5 * s_dddot * (elapsed**2), 0.0)
        s_ddots = self._s_ddot_sol[index] + s_dddot * elapsed
        ended = times_arr >= self.duration
        s_values = np.where(ended, self.path.length, s_values)
        s_dots = np.where(ended, 0.0, s_dots)
        s_ddots = np.where(ended, 0.0, s_ddots)
        return s_values, s_dots, s_ddots

    def evaluate_path_parameter(self, times: np.ndarray) -> np.ndarray:
        """Path parameter ``s`` at ``times`` (clamped to ``[0, length]``)."""
        return self.evaluate_path_phase(times)[0]

    def evaluate_positions(self, times: np.ndarray) -> np.ndarray:
        """Configurations ``(len(times), n)`` at ``times``."""
        return self.path.evaluate_path_derivatives(self.evaluate_path_parameter(times)).q
