from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from planning.planner_solve_error import PlannerSolveError
from planning.projector.acados_kinematic_graph import SLACK_TOLERANCE
from planning.projector.projection_config import ProjectionConfig
from planning.projector.surface_constraints import TILT_CONSTRAINT_SCALE
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.discrete_integrator import condensed_scalar_matrices
from systems.triple_integrator_base import TripleIntegratorBase

PATH_SEGMENTS = 10  # the projected path from the source to the target is kept at PATH_SEGMENTS + 1 flow times
_STATE_BOUND_TOLERANCE = 1e-4  # absorbs float32 position quantization and solver rounding
_POSITION_MATCH_TOLERANCE = 1e-4


@functools.lru_cache(maxsize=16)
def _feasibility_lp_matrices(n: int, horizon: int, dt: float) -> sp.csc_matrix:
    """Cached block-sparse inequality matrix checking bounded triple-integrator feasibility of ``(H, n)`` positions."""
    a_q, a_v, a_a = condensed_scalar_matrices(horizon, dt)
    blocks = [sp.csc_matrix(mat) for mat in (a_q, a_v, a_a)]
    a_pos = sp.block_diag([blocks[0]] * n, format="csc")
    a_vel = sp.block_diag([blocks[1]] * n, format="csc")
    a_acc = sp.block_diag([blocks[2]] * n, format="csc")
    ones = sp.csc_matrix(np.ones((n * horizon, 1)))
    zeros = sp.csc_matrix((n * horizon, 1))
    return sp.vstack(
        [
            sp.hstack([a_pos, -ones]),
            sp.hstack([-a_pos, -ones]),
            sp.hstack([a_pos, zeros]),
            sp.hstack([-a_pos, zeros]),
            sp.hstack([a_vel, zeros]),
            sp.hstack([-a_vel, zeros]),
            sp.hstack([a_acc, zeros]),
            sp.hstack([-a_acc, zeros]),
        ],
        format="csc",
    )


class SafeSource:
    """The safe path from a safe source to a safe target of a labeled state, for training the flow on the safe set
    (SafeFlowMPC, Oelerich et al., 2026, Sec. II-B and Eq. 7).

    The source is a chunk of jerks drawn uniformly within the plant's jerk limits, whose positions from the state are made
    safe by the filter; the target is the label made safe by the same filter, or the label itself with
    ``reuse_safe_targets`` when it is a safe plan from the state already (the expert labels with projected positions).
    The filter is the safety projection of the limits,
    the linear dynamics, the obstacles and the terminal rest: a plan that is not clear of the obstacles is not safe. The
    flow learns the target flow of Eq. 7, the derivative with respect to the flow time s of the projection of the straight
    line between the two, ``P(source + s (target - source))``, kept at ``PATH_SEGMENTS + 1`` values of s and differentiated
    by finite differences as in the authors' dataset. A point of the line that is safe already is its own projection (the
    limits, the linear dynamics and the terminal rest are convex, so only the obstacles can make it unsafe); the others are
    projected by the filter.

    A source is drawn from the index of its frame alone, so the paths of a dataset do not depend on how they are computed. A
    path whose source, target or a point has no safe plan (no plan within the limits that is clear of the obstacles and comes
    to rest) is left out: the frame is not trained on.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        projection: ProjectionConfig,
        horizon: int,
        seed: int,
        *,
        reuse_safe_targets: bool = False,
        enforce_surface: bool = True,
    ) -> None:
        self._sim = simulator
        self._horizon = int(horizon)
        self._seed = int(seed)
        self._reuse_safe_targets = bool(reuse_safe_targets)
        self._enforce_surface = bool(enforce_surface)
        self._filter = TrajectoryProjector(
            simulator, projection, horizon=self._horizon, enforce_surface=self._enforce_surface
        )

    def _is_trajectory_within_safety_tolerance(self, q_trajectory: np.ndarray) -> bool:
        if not self._sim.collision.trajectory_is_collision_free(q_trajectory):
            return False
        if self._sim.surface is not None:
            if self._enforce_surface:
                if self._sim.surface_violated(
                    q_trajectory,
                    extra_pos_tol=SLACK_TOLERANCE,
                    extra_tilt_tol=SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE,
                ):
                    return False
            elif self._sim.surface_body_penetrates(q_trajectory):
                return False
        return True

    def _is_feasible_safe_target(self, state: np.ndarray, label: np.ndarray) -> bool:
        """True if ``label`` (H, n) is safe and admits bounded triple-integrator jerks/states matching it within tolerance."""
        n, dt = self._sim.n, float(self._sim.dt)
        horizon = self._horizon
        if label.shape != (horizon, n) or not (np.isfinite(label).all() and np.isfinite(state).all()):
            return False
        if not self._is_trajectory_within_safety_tolerance(label):
            return False

        t = np.arange(1, horizon + 1, dtype=float) * dt
        q0 = state[:n]
        v0 = state[n : 2 * n]
        a0 = state[2 * n :]
        q_free = (q0[None, :] + t[:, None] * v0[None, :] + 0.5 * (t**2)[:, None] * a0[None, :]).T.ravel()
        v_free = (v0[None, :] + t[:, None] * a0[None, :]).T.ravel()
        a_free = np.repeat(a0, horizon)
        diff = label.T.ravel() - q_free

        lower = np.asarray(self._sim.state_lower_bounds, dtype=float)
        upper = np.asarray(self._sim.state_upper_bounds, dtype=float)
        q_lo = np.repeat(lower[:n] - _STATE_BOUND_TOLERANCE, horizon)
        q_hi = np.repeat(upper[:n] + _STATE_BOUND_TOLERANCE, horizon)
        v_lo = np.repeat(lower[n : 2 * n] - _STATE_BOUND_TOLERANCE, horizon)
        v_hi = np.repeat(upper[n : 2 * n] + _STATE_BOUND_TOLERANCE, horizon)
        a_lo = np.repeat(lower[2 * n :] - _STATE_BOUND_TOLERANCE, horizon)
        a_hi = np.repeat(upper[2 * n :] + _STATE_BOUND_TOLERANCE, horizon)
        b_ub = np.concatenate(
            [diff, -diff, q_hi - q_free, q_free - q_lo, v_hi - v_free, v_free - v_lo, a_hi - a_free, a_free - a_lo]
        )
        b_ub = np.where(np.isfinite(b_ub), b_ub, 1e9)

        max_action = np.asarray(self._sim.max_action, dtype=float) + _STATE_BOUND_TOLERANCE
        j_lim = np.repeat(max_action, horizon)
        bounds = [(-float(lim), float(lim)) for lim in j_lim] + [(0.0, None)]
        c = np.zeros(n * horizon + 1, dtype=float)
        c[-1] = 1.0
        a_ub = _feasibility_lp_matrices(n, horizon, dt)
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        return bool(res.success and res.fun <= _POSITION_MATCH_TOLERANCE)

    def path(self, state: np.ndarray, label: np.ndarray, index: int) -> np.ndarray | None:
        """The projected path (PATH_SEGMENTS + 1, H, n) of the frame ``index`` at ``state`` with the expert's ``label`` (H, n),
        from its safe source to its safe target, or None when any of its points has no safe plan."""
        state = np.asarray(state, dtype=float)
        label_arr = np.asarray(label, dtype=float)
        limit = np.asarray(self._sim.max_action, dtype=float)
        jerks = np.random.default_rng([self._seed, int(index)]).uniform(-limit, limit, (self._horizon, self._sim.nu))
        source = self._make_safe(state, self._sim.rollout_positions(state, jerks)[1:])
        if source is None and self._sim.surface is not None:
            source = self._make_safe(state, self._sim.rollout_positions(state, 0.25 * jerks)[1:])
        if self._reuse_safe_targets and self._is_feasible_safe_target(state, label_arr):
            target: np.ndarray | None = label_arr.copy()
        else:
            target = self._make_safe(state, label_arr)
        if source is None or target is None:
            return None
        path = [source]
        for segment in range(1, PATH_SEGMENTS):
            point = source + segment / PATH_SEGMENTS * (target - source)
            if not self._is_trajectory_within_safety_tolerance(point):
                point = self._make_safe(state, point)
                if point is None:
                    return None
            path.append(point)
        path.append(target)
        return np.stack(path)

    def paths(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        """The paths (N, PATH_SEGMENTS + 1, H, n) of the consecutive frames from ``first_index``; NaN where a frame has none."""
        paths = np.full((len(states), PATH_SEGMENTS + 1, self._horizon, self._sim.n), np.nan, dtype=np.float32)
        for row, (state, label) in enumerate(zip(states, labels)):
            found = self.path(state, label, first_index + row)
            if found is not None:
                paths[row] = found
        return paths

    def _make_safe(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
        """The plan of the filter that tracks ``reference`` from ``state``, or None if it has none: a fallback to an earlier
        plan, which would be no projection of the reference, counts as failed."""
        self._filter.reset()
        try:
            projection = self._filter.project(state, reference)
        except PlannerSolveError:
            return None
        if projection.is_fallback:
            return None
        return projection.positions
