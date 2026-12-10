from __future__ import annotations

import functools
from typing import Any

from klimits.limit_calculation import PosVelJerkLimitation
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
import torch

from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.euclidean_manifold import EuclideanManifold
from planning.planner_solve_error import PlannerSolveError
from planning.projector.dynamics_trajectory_projector import DynamicsTrajectoryProjector
from planning.projector.surface_trajectory_projector import SurfaceTrajectoryProjector
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.discrete_integrator import condensed_scalar_matrices
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

PATH_SEGMENTS = 10  # Euclidean projected chord steps between source and target
SAFE_SOURCE_GEODESIC_BATCH = 64  # batched frame count per Riemannian projection and geodesic solve
DEFAULT_SOURCE_ACTION_SCALE = 1.0  # full normalized safe-acceleration range for free-space systems
SURFACE_SOURCE_ACTION_SCALE = 0.25  # narrower safe-acceleration range so surface sources stay near the manifold
SURFACE_FALLBACK_ACTION_SCALE = 0.25  # retry multiplier on source_action_scale when initial surface projection fails
_STATE_BOUND_TOLERANCE = 1e-4  # absorbs float32 position quantization and solver rounding
_POSITION_MATCH_TOLERANCE = 1e-4
_INFEASIBLE_BOUND_FILL = 1e9


def resolve_safe_source_scales(simulator: TripleIntegratorBase) -> tuple[float, float | None]:
    """Return ``(source_action_scale, source_retry_scale)`` suited to free-space vs. surface-constrained systems."""
    if simulator.surface is not None:
        return SURFACE_SOURCE_ACTION_SCALE, SURFACE_FALLBACK_ACTION_SCALE
    return DEFAULT_SOURCE_ACTION_SCALE, None


def select_projector_class(
    *, use_surface_projector: bool = False, use_dynamics_only_projector: bool = False
) -> type[TrajectoryProjector]:
    """Select the ``TrajectoryProjector`` implementation for a policy variant's constraint axes."""
    if use_surface_projector and use_dynamics_only_projector:
        raise ValueError("'use_surface_projector' and 'use_dynamics_only_projector' cannot both be True.")
    if use_surface_projector:
        return SurfaceTrajectoryProjector
    if use_dynamics_only_projector:
        return DynamicsTrajectoryProjector
    return TrajectoryProjector


def build_safe_source_metadata(
    seed: int,
    source_action_scale: float,
    source_retry_scale: float | None,
    manifold: EmbeddedManifold | None = None,
    *,
    use_surface_projector: bool = False,
    use_dynamics_only_projector: bool = False,
) -> dict[str, Any]:
    """Metadata key identifying ``SafePairs`` caches produced by ``SafeSource``."""
    if use_surface_projector and use_dynamics_only_projector:
        raise ValueError("'use_surface_projector' and 'use_dynamics_only_projector' cannot both be True.")
    metadata: dict[str, Any] = {
        "seed": int(seed),
        "source_sampler": "klimits",
        "source_action_scale": float(source_action_scale),
        "source_retry_scale": None if source_retry_scale is None else float(source_retry_scale),
    }
    if use_surface_projector:
        metadata["projector"] = "surface"
    elif use_dynamics_only_projector:
        metadata["projector"] = "dynamics_only"
    if manifold is not None and not manifold.simulation_free:
        metadata["path_construction"] = "geodesic_then_safe"
        metadata.update(manifold.cache_metadata())
    return metadata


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
    """Safe path generator from a kinematically feasible source to a safe target for training safe flows
    (SafeFlowMPC, Oelerich et al., ICRA 2026, Eq. 7).

    In Euclidean space (``manifold.simulation_free``), computes ``P_q^{safe}((1 - s) source + s target)`` at
    ``PATH_SEGMENTS + 1`` flow times, skipping the projector where convex box limits and obstacle/surface clearance
    already hold. On a Riemannian manifold ``M``, solves the discrete variational geodesic ``gamma_{M^H, g}(s)`` between
    ``pi_{M^H}(source)`` and ``pi_{M^H}(target)`` first (Chen & Lipman, ICLR 2024, Eq. 10 & 27) and applies
    ``P_q^{safe}(gamma_{M^H, g}(s))`` on top whenever a geodesic knot fails collision, surface-body, or bounded
    triple-integrator feasibility.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        projector: TrajectoryProjector,
        horizon: int,
        seed: int,
        *,
        reuse_safe_targets: bool = False,
        source_action_scale: float = DEFAULT_SOURCE_ACTION_SCALE,
        source_retry_scale: float | None = None,
        manifold: EmbeddedManifold | None = None,
    ) -> None:
        action_scale = float(source_action_scale)
        if not 0.0 < action_scale <= 1.0:
            raise ValueError(f"'source_action_scale' must lie in (0, 1], got {source_action_scale}.")
        retry_scale = None if source_retry_scale is None else float(source_retry_scale)
        if retry_scale is not None and not 0.0 < retry_scale <= 1.0:
            raise ValueError(f"'source_retry_scale' must lie in (0, 1], got {source_retry_scale}.")

        self._sim = simulator
        self._projector = projector
        self._horizon = int(horizon)
        self._seed = int(seed)
        self._reuse_safe_targets = bool(reuse_safe_targets)
        self._source_action_scale = action_scale
        self._source_retry_scale = retry_scale
        self._manifold: EmbeddedManifold = EuclideanManifold() if manifold is None else manifold
        self._position_scale = torch.as_tensor(simulator.position_scale, dtype=torch.float32)

        n = simulator.n
        lo = np.asarray(simulator.state_lower_bounds, dtype=float)
        hi = np.asarray(simulator.state_upper_bounds, dtype=float)
        self._has_pos_limits = bool(np.isfinite(lo[:n]).all() and np.isfinite(hi[:n]).all())
        pos_limits = np.column_stack([lo[:n], hi[:n]]) if self._has_pos_limits else None
        vel_limits = np.column_stack([lo[n : 2 * n], hi[n : 2 * n]])
        acc_limits = np.column_stack([lo[2 * n :], hi[2 * n :]])
        max_jerk = np.asarray(simulator.max_action, dtype=float)
        jerk_limits = np.column_stack([-max_jerk, max_jerk])
        self._acc_lo = acc_limits[:, 0].copy()
        self._acc_hi = acc_limits[:, 1].copy()
        self._limiter = PosVelJerkLimitation(
            time_step=float(simulator.dt),
            pos_limits=pos_limits,
            vel_limits=vel_limits,
            acc_limits=acc_limits,
            jerk_limits=jerk_limits,
            limit_position=self._has_pos_limits,
            num_workers=1,
        )

    def sample_kinematic_source(
        self, state: np.ndarray, unit_samples: np.ndarray, action_scale: float
    ) -> np.ndarray:
        """Roll out a recursively feasible ``(H, n)`` source position trajectory within box limits using ``klimits``.

        At each step ``k = 0, ..., H - 1``, queries ``PosVelJerkLimitation.calculate_valid_acceleration_range``
        (Kiemel & Kröger, ICRA 2021, arXiv:2011.00563v2, Sec. III) for normalized bounds ``[a_lo_norm, a_hi_norm]`` in
        ``[-1, 1]^n``, sets ``a_norm = 0.5 * (a_lo_norm + a_hi_norm) + (action_scale * u_k) * 0.5 * (a_hi_norm - a_lo_norm)``,
        denormalizes ``a_next = a_lo + 0.5 * (a_norm + 1) * (a_hi - a_lo)``, converts to jerk
        ``j_k = clip((a_next - a_k) / dt, -j_max, j_max)``, and advances the triple integrator in physical coordinates.
        """
        n, dt = self._sim.n, float(self._sim.dt)
        max_jerk = np.asarray(self._sim.max_action, dtype=float)
        s = np.asarray(state, dtype=float).copy()
        positions = np.empty((self._horizon, n), dtype=float)
        for step in range(self._horizon):
            q = s[:n] if self._has_pos_limits else None
            norm_range, _ = self._limiter.calculate_valid_acceleration_range(q, s[n : 2 * n], s[2 * n :])
            norm_arr = np.asarray(norm_range, dtype=float)
            mid = 0.5 * (norm_arr[:, 0] + norm_arr[:, 1])
            half = 0.5 * (norm_arr[:, 1] - norm_arr[:, 0])
            a_norm = mid + (float(action_scale) * unit_samples[step]) * half
            a_next = self._acc_lo + 0.5 * (a_norm + 1.0) * (self._acc_hi - self._acc_lo)
            jerk = np.clip((a_next - s[2 * n :]) / dt, -max_jerk, max_jerk)
            s = self._sim.predict_next_state(s, jerk)
            positions[step] = s[:n]
        return positions

    def _is_trajectory_within_safety_tolerance(self, q_trajectory: np.ndarray) -> bool:
        return self._projector.is_trajectory_feasible(q_trajectory)

    def _is_feasible_safe_target(self, state: np.ndarray, label: np.ndarray) -> bool:
        """True if ``label`` (H, n) is collision-free and admits bounded triple-integrator jerks matching it.

        Solves the minimax Chebyshev LP (own derivation):
            min_{j, eps >= 0}  eps
            s.t.  |(q_free + A_q j) - label| <= eps,
                  lower - tol <= (q, v, a) <= upper + tol,
                  -(j_max + tol) <= j <= j_max + tol,
        with condensed free-evolution (q_free, v_free, a_free) from ``state`` (3*n,) in physical coordinates,
        solved via HiGHS; succeeds iff the optimal residual satisfies ``eps <= _POSITION_MATCH_TOLERANCE``.
        """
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
        b_ub = np.where(np.isfinite(b_ub), b_ub, _INFEASIBLE_BOUND_FILL)

        max_action = np.asarray(self._sim.max_action, dtype=float) + _STATE_BOUND_TOLERANCE
        j_lim = np.repeat(max_action, horizon)
        bounds = [(-float(lim), float(lim)) for lim in j_lim] + [(0.0, None)]
        c = np.zeros(n * horizon + 1, dtype=float)
        c[-1] = 1.0
        a_ub = _feasibility_lp_matrices(n, horizon, dt)
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        return bool(res.success and res.fun <= _POSITION_MATCH_TOLERANCE)

    @property
    def num_segments(self) -> int:
        """Number of flow segments per safe path (``PATH_SEGMENTS`` Euclidean, ``GEODESIC_SEGMENTS`` Riemannian)."""
        return PATH_SEGMENTS if self._manifold.simulation_free else GEODESIC_SEGMENTS

    def _is_clearance_feasible(self, trajectory: np.ndarray) -> bool:
        scale_np = np.asarray(self._sim.position_scale, dtype=float)
        traj_t = torch.as_tensor(trajectory / scale_np, dtype=torch.float32).unsqueeze(0)
        return bool(self._manifold.are_clearances_feasible(traj_t, self._position_scale).item())

    def _sample_unit_samples(self, index: int) -> np.ndarray:
        return np.random.default_rng([self._seed, int(index)]).uniform(-1.0, 1.0, (self._horizon, self._sim.nu))

    def _sample_retry_source(self, state: np.ndarray, index: int) -> np.ndarray | None:
        if self._source_retry_scale is None:
            return None
        unit_samples = self._sample_unit_samples(index)
        return self._make_safe(
            state,
            self.sample_kinematic_source(state, unit_samples, self._source_action_scale * self._source_retry_scale),
        )

    def _sample_safe_endpoints(
        self, state: np.ndarray, label: np.ndarray, index: int
    ) -> tuple[np.ndarray, np.ndarray, bool] | None:
        unit_samples = self._sample_unit_samples(index)
        source = self._make_safe(state, self.sample_kinematic_source(state, unit_samples, self._source_action_scale))
        used_retry = False
        if (source is None or not self._is_clearance_feasible(source)) and self._source_retry_scale is not None:
            source = self._sample_retry_source(state, index)
            used_retry = True
        if self._reuse_safe_targets and self._is_feasible_safe_target(state, label):
            target: np.ndarray | None = label.copy()
        else:
            target = self._make_safe(state, label)
        if source is None or target is None:
            return None
        return source, target, used_retry

    def _project_endpoints_with_retry(
        self,
        states_chunk: list[np.ndarray],
        indices_chunk: list[int],
        used_retry_chunk: list[bool],
        sources_b: torch.Tensor,
        targets_b: torch.Tensor,
        scale_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Project endpoints onto ``self._manifold``, retrying ``source_retry_scale`` when ``x_0`` is infeasible."""
        x_0 = self._manifold.project(sources_b, self._position_scale)
        x_1 = self._manifold.project(targets_b, self._position_scale)
        ok_0 = self._manifold.is_feasible(x_0, self._position_scale)
        ok_1 = self._manifold.is_feasible(x_1, self._position_scale)
        if self._source_retry_scale is not None:
            for item_i in range(len(states_chunk)):
                if not used_retry_chunk[item_i] and not ok_0[item_i].item() and ok_1[item_i].item():
                    used_retry_chunk[item_i] = True
                    retry_src = self._sample_retry_source(states_chunk[item_i], indices_chunk[item_i])
                    if retry_src is None:
                        continue
                    cand = self._manifold.project(
                        torch.as_tensor(retry_src / scale_np, dtype=torch.float32).unsqueeze(0),
                        self._position_scale,
                    )
                    if bool(self._manifold.is_feasible(cand, self._position_scale).item()):
                        x_0[item_i] = cand[0]
                        ok_0[item_i] = True
        return x_0, x_1, (ok_0 & ok_1).detach().cpu().numpy()

    def _build_path_with_retry_source(
        self, state: np.ndarray, index: int, x_1_item: torch.Tensor, target: np.ndarray, scale_np: np.ndarray
    ) -> np.ndarray | None:
        retry_src = self._sample_retry_source(state, index)
        if retry_src is None:
            return None
        x_0_r = self._manifold.project(
            torch.as_tensor(retry_src / scale_np, dtype=torch.float32).unsqueeze(0), self._position_scale
        )
        if not bool(self._manifold.is_feasible(x_0_r, self._position_scale).item()):
            return None
        knots_r = self._manifold.compute_geodesic_knots(x_0_r, x_1_item.unsqueeze(0), self._position_scale)
        knots_ok = bool(
            self._manifold.is_feasible(knots_r.reshape(-1, *knots_r.shape[2:]), self._position_scale).all().item()
        )
        if not knots_ok:
            return None
        return self._enforce_safe_geodesic_knots(state, target, knots_r[0].detach().cpu().numpy().astype(float) * scale_np)

    def _enforce_safe_geodesic_knots(
        self, state: np.ndarray, target: np.ndarray, geodesic_knots: np.ndarray
    ) -> np.ndarray | None:
        if not np.isfinite(geodesic_knots).all():
            return None
        path = []
        last_idx = len(geodesic_knots) - 1
        for knot_idx, point in enumerate(geodesic_knots):
            if knot_idx == last_idx and np.allclose(point, target, atol=1e-7):
                path.append(point)
                continue
            if not self._is_feasible_safe_target(state, point):
                point = self._make_safe(state, point)
                if point is None or not self._is_clearance_feasible(point):
                    return None
            path.append(point)
        return np.stack(path)

    def build_safe_path(self, state: np.ndarray, label: np.ndarray, index: int) -> np.ndarray | None:
        """Safe path ``(num_segments + 1, H, n)`` from safe source to safe target, or ``None`` if any knot fails."""
        state = np.asarray(state, dtype=float)
        label_arr = np.asarray(label, dtype=float)
        endpoints = self._sample_safe_endpoints(state, label_arr, index)
        if endpoints is None:
            return None
        source, target, used_retry = endpoints

        if self._manifold.simulation_free:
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

        scale_np = np.asarray(self._sim.position_scale, dtype=float)
        src_b = torch.as_tensor(source / scale_np, dtype=torch.float32).unsqueeze(0)
        tgt_b = torch.as_tensor(target / scale_np, dtype=torch.float32).unsqueeze(0)
        used_chunk = [used_retry]
        x_0, x_1, ok_mask = self._project_endpoints_with_retry([state], [int(index)], used_chunk, src_b, tgt_b, scale_np)
        if not ok_mask[0]:
            return None
        knots_t = self._manifold.compute_geodesic_knots(x_0, x_1, self._position_scale)
        knots_ok = bool(
            self._manifold.is_feasible(knots_t.reshape(-1, *knots_t.shape[2:]), self._position_scale).all().item()
        )
        found = (
            self._enforce_safe_geodesic_knots(state, target, knots_t[0].detach().cpu().numpy().astype(float) * scale_np)
            if knots_ok
            else None
        )
        if found is None and not used_chunk[0] and self._source_retry_scale is not None:
            return self._build_path_with_retry_source(state, int(index), x_1[0], target, scale_np)
        return found

    def build_safe_paths(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        """Safe paths ``(N, num_segments + 1, H, n)`` from ``first_index``; NaN where a frame has none."""
        paths = np.full((len(states), self.num_segments + 1, self._horizon, self._sim.n), np.nan, dtype=np.float32)
        if self._manifold.simulation_free:
            for row, (state, label) in enumerate(zip(states, labels)):
                found = self.build_safe_path(state, label, first_index + row)
                if found is not None:
                    paths[row] = found
            return paths

        pending: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, bool]] = []
        for row, (state, label) in enumerate(zip(states, labels)):
            state_arr = np.asarray(state, dtype=float)
            frame_idx = first_index + row
            endpoints = self._sample_safe_endpoints(state_arr, np.asarray(label, dtype=float), frame_idx)
            if endpoints is not None:
                source, target, used_retry = endpoints
                pending.append((row, state_arr, frame_idx, source, target, used_retry))

        scale_np = np.asarray(self._sim.position_scale, dtype=float)
        for start in range(0, len(pending), SAFE_SOURCE_GEODESIC_BATCH):
            chunk = pending[start : start + SAFE_SOURCE_GEODESIC_BATCH]
            used_chunk = [item[5] for item in chunk]
            sources_b = torch.as_tensor(np.stack([item[3] for item in chunk]) / scale_np, dtype=torch.float32)
            targets_b = torch.as_tensor(np.stack([item[4] for item in chunk]) / scale_np, dtype=torch.float32)
            x_0, x_1, ok_mask = self._project_endpoints_with_retry(
                [item[1] for item in chunk], [item[2] for item in chunk], used_chunk, sources_b, targets_b, scale_np
            )
            valid_idx = np.flatnonzero(ok_mask)
            if len(valid_idx) == 0:
                continue
            knots_t = self._manifold.compute_geodesic_knots(x_0[valid_idx], x_1[valid_idx], self._position_scale)
            knots_ok = (
                self._manifold.is_feasible(knots_t.reshape(-1, *knots_t.shape[2:]), self._position_scale)
                .view(len(valid_idx), -1)
                .all(dim=1)
                .detach()
                .cpu()
                .numpy()
            )
            knots_np = knots_t.detach().cpu().numpy().astype(float) * scale_np
            for ok_knot, local_i, geodesic_knots in zip(knots_ok, valid_idx, knots_np):
                idx_i = int(local_i)
                row, state_arr, frame_idx, _, target, _ = chunk[idx_i]
                found = self._enforce_safe_geodesic_knots(state_arr, target, geodesic_knots) if ok_knot else None
                if found is None and not used_chunk[idx_i] and self._source_retry_scale is not None:
                    found = self._build_path_with_retry_source(state_arr, frame_idx, x_1[idx_i], target, scale_np)
                if found is not None:
                    paths[row] = found
        return paths

    def _make_safe(self, state: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
        """The plan of the projector that tracks ``reference`` from ``state``, or None if it has none: a fallback to an
        earlier plan, which would be no projection of the reference, counts as failed."""
        self._projector.reset()
        try:
            projection = self._projector.project(state, reference)
        except PlannerSolveError:
            return None
        if projection.is_fallback:
            return None
        return projection.positions
