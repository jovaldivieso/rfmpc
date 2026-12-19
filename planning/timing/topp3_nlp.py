"""Parametric CasADi/IPOPT NLP builder and quintic profile inversion for 3rd-order path timing."""

from __future__ import annotations

import functools

import casadi as ca
import numpy as np

JERK_REGULARIZATION_WEIGHT = 1e-6  # small smoothing penalty on d³s/dt³ in the TOPP objective
INIT_ACCEL_PENALTY_SCALE = 0.1  # relative weight on (s_ddot_0 - s_ddot_init)^2 at a moving start
VELOCITY_BOUND_CAP = 1e3  # [1/s or rad/s] fallback upper cap when |dq/ds| == 0
QUINTIC_TABLE_SIZE = 256  # lookup table samples for inverting the unit quintic profile
QUINTIC_NEWTON_ITERS = 5  # Newton polish iterations after table interpolation
QUINTIC_SLOPE_FLOOR = 1e-8  # denominator clamp in quintic Newton inversion
IPOPT_TOL = 1e-5
IPOPT_ACCEPTABLE_TOL = 1e-3
IPOPT_MAX_ITER = 250


def invert_quintic(fractions: np.ndarray) -> np.ndarray:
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
def build_topp3_solver(num_intervals: int, n_joints: int) -> tuple[ca.Function, np.ndarray, np.ndarray]:
    """Build and cache a parametric CasADi/IPOPT NLP for 3rd-order time-optimal path parameterization.

    Problem
    -------
    Minimize total duration ``sum_k h_k`` plus jerk regularization and optional moving-start tracking of
    ``(s_dot_0, s_ddot_0)`` over decision variables ``(s_dot, s_ddot, h, s_dddot)`` subject to exact cubic
    Taylor integration over each ``ds_k``, joint velocity/acceleration limits at nodes and temporal midpoints
    ``t_m = h_k / 2``, and joint jerk limits at both ends and the midpoint of each interval.

    Solver Choice
    -------------
    The constraints are polynomial in ``(s_dot, s_ddot, h, s_dddot)`` (~200 variables), so a cached parametric
    CasADi ``nlpsol`` with IPOPT (adaptive barrier, gradient-based scaling) solves each grid/joint shape quickly.

    Initial guess strategy
    ----------------------
    Callers warm-start from time-scaled quintic rest-to-rest profiles produced by ``invert_quintic`` (or a decaying
    initial-velocity blend on moving starts).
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
