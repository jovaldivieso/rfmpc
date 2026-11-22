"""Exact discrete-time zero-order-hold (piecewise-constant jerk) linear algebra for triple integrators."""

from __future__ import annotations

import functools

import numpy as np


def step_matrices(n: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Return exact one-step discrete transition matrices ``(A_d, B_d)`` for an ``n``-DOF triple integrator.

    With state ``x = [q, v, a]`` (shape ``(3 * n,)``) and constant jerk ``u`` over step ``dt > 0``,
    ``x_{k+1} = A_d x_k + B_d u_k``.
    """
    n_int = int(n)
    dt_f = float(dt)
    if n_int <= 0:
        raise ValueError(f"'n' must be positive, got {n}.")
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"'dt' must be finite and positive, got {dt}.")

    nx = 3 * n_int
    eye = np.eye(n_int, dtype=float)
    dt2_half = dt_f**2 / 2
    dt3_sixth = dt_f**3 / 6

    a_d = np.eye(nx, dtype=float)
    a_d[:n_int, n_int : 2 * n_int] = dt_f * eye
    a_d[:n_int, 2 * n_int :] = dt2_half * eye
    a_d[n_int : 2 * n_int, 2 * n_int :] = dt_f * eye

    b_d = np.vstack([dt3_sixth * eye, dt2_half * eye, dt_f * eye])
    return a_d, b_d


@functools.lru_cache(maxsize=32)
def condensed_scalar_matrices(horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower-triangular condensed matrices ``(A_q, A_v, A_a)`` of shape ``(horizon, horizon)``.

    Maps scalar piecewise-constant jerks ``u[0..H-1]`` to zero-state ``(q, v, a)`` increments at steps ``1..H``:
    ``x_H = x_free(x_0) + A_x @ u``. Returned arrays are cached and read-only.
    """
    h_int = int(horizon)
    dt_f = float(dt)
    if h_int <= 0:
        raise ValueError(f"'horizon' must be positive, got {horizon}.")
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"'dt' must be finite and positive, got {dt}.")

    idx = np.arange(h_int)
    lag = idx[:, None] - idx[None, :]
    lower = lag >= 0
    lag_l = np.where(lower, lag, 0)
    dt2 = dt_f * dt_f
    dt3 = dt2 * dt_f

    a_mat = np.where(lower, dt_f, 0.0)
    v_mat = np.where(lower, (lag_l + 0.5) * dt2, 0.0)
    q_mat = np.where(lower, (0.5 * (lag_l**2) + 0.5 * lag_l + 1.0 / 6.0) * dt3, 0.0)
    for arr in (q_mat, v_mat, a_mat):
        arr.setflags(write=False)
    return q_mat, v_mat, a_mat


@functools.lru_cache(maxsize=32)
def condensed_state_matrices(n: int, horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Return condensed rollout matrices ``(P, G)`` for ``states = P @ x_0 + G @ u.ravel()`` over ``1..horizon``.

    ``P`` has shape ``(horizon * 3n, 3n)`` and ``G`` has shape ``(horizon * 3n, horizon * n)``.
    Returned arrays are cached and read-only.
    """
    n_int = int(n)
    h_int = int(horizon)
    if h_int <= 0:
        raise ValueError(f"'horizon' must be positive, got {horizon}.")
    a_d, b_d = step_matrices(n_int, dt)
    nx = 3 * n_int

    powers = [np.eye(nx, dtype=float)]
    for _ in range(h_int):
        powers.append(a_d @ powers[-1])

    p_mat = np.vstack(powers[1:])
    g_mat = np.zeros((h_int * nx, h_int * n_int), dtype=float)
    for row in range(h_int):
        for col in range(row + 1):
            g_mat[row * nx : (row + 1) * nx, col * n_int : (col + 1) * n_int] = powers[row - col] @ b_d

    p_mat.setflags(write=False)
    g_mat.setflags(write=False)
    return p_mat, g_mat
