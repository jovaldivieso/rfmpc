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


def _invert_quintic(fractions: np.ndarray) -> np.ndarray:
    """Invert ``10 tau^3 - 15 tau^4 + 6 tau^5 = f`` for ``tau in [0, 1]``."""
    f = np.clip(fractions, 0.0, 1.0)
    tau_table = np.linspace(0.0, 1.0, 256)
    f_table = 10.0 * tau_table**3 - 15.0 * tau_table**4 + 6.0 * tau_table**5
    tau = np.interp(f, f_table, tau_table)
    for _ in range(5):
        residual = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5 - f
        slope = np.maximum(30.0 * (tau**2) * ((1.0 - tau) ** 2), 1e-8)
        tau = np.clip(tau - residual / slope, 0.0, 1.0)
    tau[0] = 0.0
    tau[-1] = 1.0
    return tau


@functools.lru_cache(maxsize=16)
def _build_topp3_solver(num_intervals: int, n_joints: int) -> tuple[ca.Function, np.ndarray, np.ndarray]:
    """Build and cache a parametric CasADi/IPOPT NLP for 3rd-order time-optimal path parameterization."""
    n_int, n_j = int(num_intervals), int(n_joints)
    v = ca.SX.sym("v", n_int + 1)
    a = ca.SX.sym("a", n_int + 1)
    h = ca.SX.sym("h", n_int)
    u = ca.SX.sym("u", n_int)
    x = ca.vertcat(v, a, h, u)

    ds = ca.SX.sym("ds", n_int)
    q1_n = ca.SX.sym("q1_n", n_int + 1, n_j)
    q2_n = ca.SX.sym("q2_n", n_int + 1, n_j)
    q3_l = ca.SX.sym("q3_l", n_int, n_j)
    q3_m = ca.SX.sym("q3_m", n_int, n_j)
    q3_r = ca.SX.sym("q3_r", n_int, n_j)
    v_max = ca.SX.sym("v_max", n_j)
    a_max = ca.SX.sym("a_max", n_j)
    j_max = ca.SX.sym("j_max", n_j)
    v0 = ca.SX.sym("v0")
    a0 = ca.SX.sym("a0")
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
        v0,
        a0,
        w_init,
        j_margin,
    )

    g: list[ca.SX] = []
    lbg: list[float] = []
    ubg: list[float] = []

    for k in range(n_int):
        hk, vk, ak, uk = h[k], v[k], a[k], u[k]
        g.append(hk * vk + 0.5 * hk**2 * ak + (1.0 / 6.0) * hk**3 * uk - ds[k])
        g.append(vk + hk * ak + 0.5 * hk**2 * uk - v[k + 1])
        g.append(ak + hk * uk - a[k + 1])
        lbg.extend([0.0, 0.0, 0.0])
        ubg.extend([0.0, 0.0, 0.0])

    for k in range(n_int + 1):
        g.append((q1_n[k, :].T * a[k] + q2_n[k, :].T * (v[k] ** 2)) / a_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)

    for k in range(n_int):
        hk, vk, ak, uk = h[k], v[k], a[k], u[k]
        vm = vk + 0.5 * hk * ak + 0.125 * hk**2 * uk
        am = ak + 0.5 * hk * uk
        dsm = 0.5 * hk * vk + 0.125 * hk**2 * ak + (1.0 / 48.0) * hk**3 * uk
        tau_s = dsm / ds[k]
        q2_tm = (1.0 - tau_s) * q2_n[k, :].T + tau_s * q2_n[k + 1, :].T
        q1_tm = q1_n[k, :].T + ds[k] * (tau_s * q2_n[k, :].T + 0.5 * (tau_s**2) * (q2_n[k + 1, :].T - q2_n[k, :].T))

        g.append(vm)
        lbg.append(0.0)
        ubg.append(1e3)
        g.append((q1_tm * vm) / v_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)
        g.append((q1_tm * am + q2_tm * (vm**2)) / a_max)
        lbg.extend([-1.0] * n_j)
        ubg.extend([1.0] * n_j)
        g.append((q1_n[k, :].T * uk + 3.0 * q2_n[k, :].T * vk * ak + q3_l[k, :].T * (vk**3)) / (j_margin * j_max))
        g.append((q1_tm * uk + 3.0 * q2_tm * vm * am + q3_m[k, :].T * (vm**3)) / (j_margin * j_max))
        g.append(
            (q1_n[k + 1, :].T * uk + 3.0 * q2_n[k + 1, :].T * v[k + 1] * a[k + 1] + q3_r[k, :].T * (v[k + 1] ** 3))
            / (j_margin * j_max)
        )
        lbg.extend([-1.0] * (3 * n_j))
        ubg.extend([1.0] * (3 * n_j))

    obj = ca.sum1(h) + 1e-6 * ca.sum1(u**2) + w_init * ((v[0] - v0) ** 2 + 0.1 * (a[0] - a0) ** 2)
    opts = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-5,
        "ipopt.acceptable_tol": 1e-3,
        "ipopt.max_iter": 250,
        "ipopt.mu_strategy": "adaptive",
        "ipopt.nlp_scaling_method": "gradient-based",
    }
    solver = ca.nlpsol("topp3_nlp", "ipopt", {"x": x, "p": p, "f": obj, "g": ca.vertcat(*g)}, opts)
    return solver, np.asarray(lbg, dtype=float), np.asarray(ubg, dtype=float)


class TimedPath:
    """3rd-order jerk-limited time-optimal trajectory along ``path`` within joint velocity, acceleration, and jerk limits.

    Supports rest-to-rest timing as well as nonzero ``initial_velocity`` / ``initial_acceleration`` on replans, always
    terminating at rest (``ds/dt = 0, d²s/dt² = 0``) at ``path.length``. Raises ``TrajectoryError`` on invalid or
    unsolvable inputs.

    Problem (fixed spatial grid s_0 .. s_K, K = ``grid_size``)
    ---------------------------------------------------------
    Decision variables       v_k = ds/dt, a_k = d²s/dt² at the nodes, the duration h_k and the constant path jerk
                             u_k = d³s/dt³ of every interval.
    Parameters               the interval lengths ds_k, q'(s), q''(s) at the nodes, q'''(s) at both ends and the middle
                             of every interval, the joint limits, the initial (v0, a0), and the jerk margin.

    Cost                     sum_k h_k + 1e-6 sum_k u_k^2 + w_init ((v_0 - v0)^2 + 0.1 (a_0 - a0)^2)
                             (w_init = 2000 on a moving start, else 0 and v_0 = a_0 = 0 are bounds)

    Constraints              h v_k + h²/2 a_k + h³/6 u_k = ds_k,  v_{k+1} = v_k + h a_k + h²/2 u_k,  a_{k+1} = a_k + h u_k
                             |q' a + q'' v²| <= a_max                     joint acceleration at the nodes and midpoints
                             |q' v| <= v_max,  v >= 0                     joint velocity (bound at nodes, row at midpoints)
                             |q' u + 3 q'' v a + q''' v³| <= m j_max      joint jerk at both ends and the middle of every
                                                                          interval, m = ``_JERK_NLP_MARGIN``
                             v_K = a_K = 0                                rest at the end

    Solver Choice (CasADi, IPOPT)
    -----------------------------
    The integration and limit rows are polynomial in (v, a, h, u), so the problem is a small nonconvex NLP (about 200
    variables). IPOPT solves it through a parametric ``nlpsol`` built once per (grid size, joints) and cached. The limits
    hold at sampled points only: the solution is checked at 5 points per interval; a rest start over the limits is
    slowed down by the exact time scaling (h γ, v / γ, a / γ², u / γ³), and a moving start that overshoots by more than
    ``_MOVING_RETRY_TOL`` is solved once more with the margin ``_RETRY_JERK_NLP_MARGIN`` and raises if it still does.

    Initial guess strategy
    ----------------------
    A quintic rest-to-rest profile along the path (``_invert_quintic``), time-scaled to a duration ``t_feasible`` that
    meets every limit at the nodes, and the same profile 0.5, 2 and 4 times as long (rest start: also 1x). A moving start
    first tries the initial velocity decaying as (1 - τ)² onto the scaled profile. The first guess IPOPT solves wins.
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
        self._s_grid = path.discretization_grid(int(grid_size))
        self._v_sol, self._a_sol, self._h_sol, self._u_sol, self._v_ub = self._solve_profile()
        self._times = np.concatenate([[0.0], np.cumsum(self._h_sol)])
        self.duration = float(self._times[-1])
        self._v_ceil = self._build_velocity_ceiling()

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
        eps_ds = 1e-7 * ds
        _, q1_n, q2_n, _ = self.path.eval_derivatives(s_grid)
        _, _, _, q3_m = self.path.eval_derivatives(s_mid)
        _, _, _, q3_l = self.path.eval_derivatives(s_grid[:-1] + eps_ds, side="right")
        _, _, _, q3_r = self.path.eval_derivatives(s_grid[1:] - eps_ds, side="left")

        n_j = len(self._max_velocity)
        with np.errstate(divide="ignore"):
            v_ub = np.where(np.abs(q1_n) > 1e-12, self._max_velocity[None, :] / np.abs(q1_n), 1e3).min(axis=1)

        tau = _invert_quintic(s_grid / self.path.length)
        dtau = np.maximum(np.diff(tau), 1e-5)
        length = self.path.length
        v_unit = length * 30.0 * (tau**2) * ((1.0 - tau) ** 2)
        a_unit = length * 60.0 * tau * (1.0 - tau) * (1.0 - 2.0 * tau)
        u_unit = np.diff(a_unit) / dtau
        r_v = float(np.max(np.abs(q1_n * v_unit[:, None]) / self._max_velocity))
        r_a = float(np.max(np.abs(q1_n * a_unit[:, None] + q2_n * (v_unit**2)[:, None]) / self._max_acceleration))
        r_j = float(
            max(
                np.max(
                    np.abs(
                        q1_n[:-1] * u_unit[:, None]
                        + 3.0 * q2_n[:-1] * (v_unit[:-1] * a_unit[:-1])[:, None]
                        + q3_l * (v_unit[:-1] ** 3)[:, None]
                    )
                    / self._max_jerk
                ),
                np.max(
                    np.abs(
                        q1_n[1:] * u_unit[:, None]
                        + 3.0 * q2_n[1:] * (v_unit[1:] * a_unit[1:])[:, None]
                        + q3_r * (v_unit[1:] ** 3)[:, None]
                    )
                    / self._max_jerk
                ),
            )
        )
        t_feasible = 1.25 * max(r_v, math.sqrt(max(r_a, 1e-12)), max(r_j, 1e-12) ** (1.0 / 3.0), 0.05)

        moving = (self._initial_velocity > 0.0) or (self._initial_acceleration != 0.0)
        lbx_v = np.zeros(n_int + 1)
        ubx_v = v_ub.copy()
        lbx_a = np.full(n_int + 1, -1e4)
        ubx_a = np.full(n_int + 1, 1e4)
        if not moving:
            ubx_v[0] = 0.0
            lbx_a[0] = 0.0
            ubx_a[0] = 0.0
        ubx_v[-1] = 0.0
        lbx_a[-1] = 0.0
        ubx_a[-1] = 0.0
        h_upper = max(20.0, 10.0 * t_feasible / max(n_int, 1))
        lbx = np.concatenate([lbx_v, lbx_a, np.full(n_int, 1e-5), np.full(n_int, -1e6)])
        ubx = np.concatenate([ubx_v, ubx_a, np.full(n_int, h_upper), np.full(n_int, 1e6)])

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
                [self._initial_velocity, self._initial_acceleration, 2000.0 if moving else 0.0],
            ]
        )
        p_val = np.append(p_base, _JERK_NLP_MARGIN)

        solver, lbg, ubg = _build_topp3_solver(n_int, n_j)
        solved_x: np.ndarray | None = None
        if moving:
            v0_c = min(self._initial_velocity, float(v_ub[0]))
            a_cap = float(np.min(self._max_acceleration / np.maximum(np.abs(q1_n[0]), 1e-6)))
            a0_c = float(np.clip(self._initial_acceleration, -a_cap, a_cap))
            v_mov = np.clip(((1.0 - tau) ** 2) * v0_c + v_unit / t_feasible, lbx_v, ubx_v)
            v_mov[-1] = 0.0
            h_mov = np.clip(ds / np.maximum(0.5 * (v_mov[:-1] + v_mov[1:]), 0.1), 1e-4, h_upper)
            a_mov = np.clip(a_unit / (t_feasible**2), lbx_a, ubx_a)
            a_mov[0] = a0_c
            a_mov[-1] = 0.0
            guesses = (
                (v_mov, a_mov, h_mov),
                *(
                    (
                        np.clip(v_unit / (t_feasible * s), lbx_v, ubx_v),
                        np.clip(a_unit / ((t_feasible * s) ** 2), lbx_a, ubx_a),
                        dtau * (t_feasible * s),
                    )
                    for s in (0.5, 2.0, 4.0)
                ),
            )
        else:
            guesses = tuple(
                (
                    np.clip(v_unit / (t_feasible * s), lbx_v, ubx_v),
                    np.clip(a_unit / ((t_feasible * s) ** 2), lbx_a, ubx_a),
                    dtau * (t_feasible * s),
                )
                for s in (0.5, 1.0, 2.0, 4.0)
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

        v_sol, a_sol, h_sol, u_sol = self._unpack_solution(solved_x, n_int)
        gamma = self._continuous_violation_ratio(s_grid, v_sol, a_sol, h_sol, u_sol)
        if not moving:
            if gamma > 1.0:
                h_sol = h_sol * gamma
                v_sol = v_sol / gamma
                a_sol = a_sol / (gamma**2)
                u_sol = u_sol / (gamma**3)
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
                        v_sol, a_sol, h_sol, u_sol, gamma = rv, ra, rh, ru, retry_gamma
            if gamma > _MOVING_RETRY_TOL:
                raise TrajectoryError(
                    f"Moving-start path timing violated continuous limits (ratio {gamma:.3f} > {_MOVING_RETRY_TOL})."
                )
        return v_sol, a_sol, h_sol, u_sol, v_ub

    @staticmethod
    def _unpack_solution(solved_x: np.ndarray, n_int: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_sol = np.maximum(solved_x[: n_int + 1], 0.0)
        a_sol = solved_x[n_int + 1 : 2 * (n_int + 1)]
        h_sol = np.maximum(solved_x[2 * (n_int + 1) : 2 * (n_int + 1) + n_int], 1e-6)
        u_sol = solved_x[2 * (n_int + 1) + n_int :]
        return v_sol, a_sol, h_sol, u_sol

    def _continuous_violation_ratio(
        self, s_grid: np.ndarray, v_sol: np.ndarray, a_sol: np.ndarray, h_sol: np.ndarray, u_sol: np.ndarray
    ) -> float:
        """Maximum continuous limit ratio over 5 sub-interval points per segment."""
        taus = np.array([0.02, 0.25, 0.5, 0.75, 0.98])
        el = h_sol[:, None] * taus[None, :]
        s_t = np.clip(
            s_grid[:-1, None] + v_sol[:-1, None] * el + 0.5 * a_sol[:-1, None] * el**2 + (1.0 / 6.0) * u_sol[:, None] * el**3,
            0.0,
            self.path.length,
        ).ravel()
        v_t = np.maximum(v_sol[:-1, None] + a_sol[:-1, None] * el + 0.5 * u_sol[:, None] * el**2, 0.0).ravel()
        a_t = (a_sol[:-1, None] + u_sol[:, None] * el).ravel()
        u_t = np.repeat(u_sol, len(taus))

        _, q1, q2, q3 = self.path.eval_derivatives(s_t)
        r_v = float(np.max(np.abs(q1 * v_t[:, None]) / self._max_velocity))
        r_a = float(np.max(np.abs(q1 * a_t[:, None] + q2 * (v_t**2)[:, None]) / self._max_acceleration))
        r_j = float(
            np.max(
                np.abs(q1 * u_t[:, None] + 3.0 * q2 * (v_t * a_t)[:, None] + q3 * (v_t**3)[:, None]) / self._max_jerk
            )
        )
        return max(r_v, math.sqrt(max(r_a, 0.0)), max(r_j, 0.0) ** (1.0 / 3.0))

    def _build_velocity_ceiling(self) -> np.ndarray:
        """Backward controllable velocity envelope ending at ``(L, 0)``, unclipped by the initial acceleration ramp."""
        s_grid = self._s_grid
        ds = np.diff(s_grid)
        eps_ds = 1e-7 * ds
        _, q1, q2, _ = self.path.eval_derivatives(s_grid)
        _, _, _, q3_start = self.path.eval_derivatives(s_grid[:-1] + eps_ds, side="right")
        _, _, _, q3_end = self.path.eval_derivatives(s_grid[1:] - eps_ds, side="left")
        q3_mag = np.maximum(
            np.concatenate([np.abs(q3_start), np.abs(q3_end[-1:])], axis=0),
            np.concatenate([np.abs(q3_start[:1]), np.abs(q3_end)], axis=0),
        )
        with np.errstate(divide="ignore"):
            v_a = np.where(np.abs(q2) > 1e-12, np.sqrt(self._max_acceleration[None, :] / np.abs(q2)), 1e3).min(axis=1)
            v_j = np.where(q3_mag > 1e-12, (self._max_jerk[None, :] / q3_mag) ** (1.0 / 3.0), 1e3).min(axis=1)
        v_static = np.minimum(self._v_ub, np.minimum(v_a, v_j))
        v_ceil = np.zeros_like(self._v_sol)
        for k in range(len(ds) - 1, -1, -1):
            a_brake = float(np.min(0.75 * self._max_acceleration / np.maximum(np.abs(q1[k]), 1e-6)))
            v_bwd = math.sqrt(v_ceil[k + 1] ** 2 + 2.0 * a_brake * ds[k])
            v_ceil[k] = max(self._v_sol[k], min(v_static[k], v_bwd))
        v_ceil[-1] = 0.0
        return v_ceil

    def velocity_ceiling(self, s: np.ndarray | float) -> np.ndarray:
        """Maximum safe controllable path velocity at path parameter(s) ``s``."""
        s_arr = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.path.length)
        return np.interp(s_arr, self._s_grid, self._v_ceil)

    def velocity_ceiling_slope(self, s: np.ndarray | float) -> np.ndarray:
        """Spatial derivative ``dv_ceil / ds`` at path parameter(s) ``s``."""
        s_arr = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.path.length)
        idx = np.clip(np.searchsorted(self._s_grid, s_arr, side="right") - 1, 0, len(self._s_grid) - 2)
        ds = np.maximum(self._s_grid[idx + 1] - self._s_grid[idx], 1e-12)
        return (self._v_ceil[idx + 1] - self._v_ceil[idx]) / ds

    def phase(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Path parameter ``s``, path velocity, and path acceleration at ``times`` (exact cubic triple-integrator evaluation)."""
        times_arr = np.clip(np.atleast_1d(np.asarray(times, dtype=float)), 0.0, self.duration)
        index = np.clip(np.searchsorted(self._times, times_arr, side="right") - 1, 0, len(self._h_sol) - 1)
        elapsed = times_arr - self._times[index]
        u = self._u_sol[index]
        arcs = np.minimum(
            self._s_grid[index]
            + self._v_sol[index] * elapsed
            + 0.5 * self._a_sol[index] * (elapsed**2)
            + (1.0 / 6.0) * u * (elapsed**3),
            self.path.length,
        )
        velocities = np.maximum(self._v_sol[index] + self._a_sol[index] * elapsed + 0.5 * u * (elapsed**2), 0.0)
        accelerations = self._a_sol[index] + u * elapsed
        ended = times_arr >= self.duration
        arcs = np.where(ended, self.path.length, arcs)
        velocities = np.where(ended, 0.0, velocities)
        accelerations = np.where(ended, 0.0, accelerations)
        return arcs, velocities, accelerations

    def arc(self, times: np.ndarray) -> np.ndarray:
        """Path parameter ``s`` at ``times`` (clamped to ``[0, length]``)."""
        return self.phase(times)[0]

    def position(self, times: np.ndarray) -> np.ndarray:
        """Configurations ``(len(times), n)`` at ``times``."""
        return self.path.eval_derivatives(self.arc(times))[0]
