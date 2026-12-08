from __future__ import annotations

from collections import deque

import numpy as np
import torch

from learning.manifolds.embedded_manifold import EmbeddedManifold
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SAFETY_ACTIVATION_MARGIN = 0.015  # [m] sphere margin below which safety-nullspace conflict resolution activates
JOINT_LIMIT_ACTIVATION_MARGIN = 0.05  # [rad] margin inside finite joint limits activating limit-barrier gradients
STALEMATE_WINDOW = 8  # ticks of recent TCP motion tracked for fixed-point stalemate detection
STALEMATE_ENTER_MOVE = 0.015  # [m] maximum TCP displacement over window to enter escape mode
STALEMATE_EXIT_MOVE = 0.030  # [m] displacement threshold to exit escape mode (hysteresis)
STALEMATE_GOAL_MARGIN = 0.050  # [m] minimum goal distance below which stalemate escape stays inactive
STALEMATE_ENTER_COS = -0.5  # cosine similarity threshold to enter stalemate escape
STALEMATE_EXIT_COS = -0.2  # cosine similarity threshold to exit stalemate escape (hysteresis)
STALEMATE_ENTER_CONSTRAINT_WEIGHT = 0.5  # active constraint urgency confirming a constraint-pinned stall
STALEMATE_EXIT_CONSTRAINT_WEIGHT = 0.2  # hysteresis urgency threshold for exiting stalemate escape
NULLSPACE_ESCAPE_STEP = 0.06  # [rad] per-Euler-step tangential exploration step size
NORM_EPS = 1e-8  # [rad] norm floor for Gram-Schmidt orthogonalization
ESCAPE_MIN_NORM = 1e-3  # [rad] minimum projected goal step norm before trying swivel fallbacks
COS_DENOM_EPS = 1e-9  # [rad^2] denominator floor for proposal-projection cosine computation
DEFAULT_ARM_SWIVEL = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -0.5)


class NullspaceConflictResolver:
    """Adaptive on-manifold nullspace conflict resolution and stalemate escape upstream of ``TrajectoryProjector``.

    Adapts Mengers & Brock (*Resolving Conflicts Where and When They Arise*, ``arXiv:2605.27314v2``, 2026) onto
    implicit, box-bounded manifolds ``M`` (own derivation for the manifold lift):

    1. **Where (separate active conflict sources):** At physical on-manifold chunk ``x_on (H, n)``, collect active
       barrier gradients independently per source: (a) arm-body surface clearances ``m_s < SAFETY_ACTIVATION_MARGIN``,
       (b) obstacle clearances ``m_{s,o} < SAFETY_ACTIVATION_MARGIN``, and (c) finite joint-limit margins
       ``m_lim < JOINT_LIMIT_ACTIVATION_MARGIN``, each weighted by ``w = 1 - max(m, 0) / m_act in (0, 1]``.
    2. **When (greedy urgency-ordered rank-1 nullspace projections, Eqs. 6-8):** Project the task step and all active
       barrier gradients onto ``T_{x_on}^{cone} M``, sort active sources per knot in descending weight ``alpha_i``, build
       an incremental orthonormal conflict basis ``{v_hat_i}``, and apply
       ``g <- (1 - alpha_i) g + alpha_i (I - v_hat_i v_hat_i^T) g`` whenever ``<g, v_hat_i> < 0``.
    3. **On-manifold stalemate escape (Sec. III-D-E):** Hysteresis activates tangential exploration inside
       ``T_{x_on}^{cone} M`` when TCP progress stalls outside goal tolerances under either proposal-projection
       opposition (``cos < STALEMATE_ENTER_COS``) or persistent constraint urgency
       (``w_max >= STALEMATE_ENTER_CONSTRAINT_WEIGHT``), stepping orthogonally to active barriers and residual
       projector opposition before retracting onto ``M`` via ``manifold.retract_positions``.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        manifold: EmbeddedManifold,
        position_scale: torch.Tensor | np.ndarray,
    ) -> None:
        self.sim = simulator
        self.manifold = manifold
        self._scale_t = torch.as_tensor(position_scale, device="cpu", dtype=torch.float32).detach().clone()
        self._scale_np = self._scale_t.numpy().astype(float)
        self._recent_tcp: deque[np.ndarray] = deque(maxlen=STALEMATE_WINDOW)
        self._in_escape = False
        self._prev_cos = 0.0
        self._prev_d_proj: np.ndarray | None = None
        self._prev_w_max = 0.0
        self._tick_cos: list[float] = []
        self._tick_last_d_proj: np.ndarray | None = None
        self._tick_w_max: list[float] = []
        n = self.sim.n
        candidates: list[np.ndarray] = []
        if n >= len(DEFAULT_ARM_SWIVEL):
            swivel = np.zeros(n, dtype=float)
            swivel[: len(DEFAULT_ARM_SWIVEL)] = DEFAULT_ARM_SWIVEL
            candidates.append(swivel)
        for row in np.eye(n, dtype=float):
            candidates.append(row)
        self._fallback_candidates = candidates

    @property
    def is_escaping(self) -> bool:
        """Whether stalemate nullspace exploration is currently active."""
        return self._in_escape

    def reset(self) -> None:
        """Clear tick history, escape hysteresis state, and projection feedback at episode start."""
        self._recent_tcp.clear()
        self._in_escape = False
        self._prev_cos = 0.0
        self._prev_d_proj = None
        self._prev_w_max = 0.0
        self._tick_cos.clear()
        self._tick_last_d_proj = None
        self._tick_w_max.clear()

    def notify_external_step(self) -> None:
        """Reset recent stalemate tracking after an external (expert) control step."""
        self.reset()

    def begin_tick(self, state: np.ndarray, goal: np.ndarray) -> None:
        """Update stalemate-escape hysteresis state at the start of a control tick."""
        state_arr = np.asarray(state, dtype=float)
        q_curr = state_arr[: self.sim.n]
        self._recent_tcp.append(self.sim.tcp_position(q_curr).copy())
        if len(self._recent_tcp) >= STALEMATE_WINDOW:
            win_move = max(float(np.linalg.norm(pos - self._recent_tcp[0])) for pos in self._recent_tcp)
        else:
            win_move = np.inf
        pos_err, rot_err = self.sim.compute_goal_errors(state_arr, goal)
        not_at_goal = (pos_err > STALEMATE_GOAL_MARGIN) or (self.sim.rot_tol > 0.0 and rot_err > self.sim.rot_tol)

        if not self._in_escape:
            opp_stall = self._prev_cos < STALEMATE_ENTER_COS and self._prev_d_proj is not None
            pin_stall = self._prev_w_max >= STALEMATE_ENTER_CONSTRAINT_WEIGHT
            if win_move < STALEMATE_ENTER_MOVE and not_at_goal and (opp_stall or pin_stall):
                self._in_escape = True
        elif win_move > STALEMATE_EXIT_MOVE or (
            self._prev_cos > STALEMATE_EXIT_COS and self._prev_w_max < STALEMATE_EXIT_CONSTRAINT_WEIGHT
        ):
            self._in_escape = False

        self._tick_cos.clear()
        self._tick_last_d_proj = None
        self._tick_w_max.clear()

    def _active_conflict_sources(self, q_traj: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
        """Return active ``(gradient (H, n), weight (H,))`` conflict sources and per-knot peak weight ``w_max (H,)``."""
        sim = self.sim
        horizon, n = len(q_traj), sim.n
        sources: list[tuple[np.ndarray, np.ndarray]] = []
        w_max = np.zeros(horizon, dtype=float)

        has_surface = sim.surface is not None
        has_obstacles = bool(sim.collision.obstacles)
        centers = np.empty(0, dtype=float)
        radii = np.empty(0, dtype=float)
        if has_surface or has_obstacles:
            centers, radii = sim.collision_centers_along(q_traj)

        has_body = False
        w_body = np.empty(0, dtype=float)
        n_sph = np.empty(0, dtype=float)
        if has_surface:
            assert sim.surface is not None
            d_sph, n_sph = sim.surface.compute_body_clearance_and_normal(centers)
            m_body = d_sph - radii[None, :] - sim.surface.sphere_margin
            w_body = np.where(
                m_body < SAFETY_ACTIVATION_MARGIN,
                1.0 - np.maximum(m_body, 0.0) / SAFETY_ACTIVATION_MARGIN,
                0.0,
            )
            has_body = bool(np.any(w_body > 0.0))

        has_obs = False
        w_obs = np.empty(0, dtype=float)
        n_obs = np.empty(0, dtype=float)
        if has_obstacles:
            obs_pos = np.array([pos for pos, _ in sim.collision.obstacles], dtype=float)
            obs_rad = np.array([rad for _, rad in sim.collision.obstacles], dtype=float)
            diff = centers[:, :, None, :] - obs_pos[None, None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            m_obs = dist - radii[None, :, None] - obs_rad[None, None, :] - COLLISION_BUFFER
            w_obs = np.where(
                m_obs < SAFETY_ACTIVATION_MARGIN,
                1.0 - np.maximum(m_obs, 0.0) / SAFETY_ACTIVATION_MARGIN,
                0.0,
            )
            has_obs = bool(np.any(w_obs > 0.0))
            if has_obs:
                n_obs = diff / np.maximum(dist[..., None], NORM_EPS)

        if has_body or has_obs:
            _, jacobians, _ = sim.collision_spheres_along(q_traj)
            if has_body:
                j_body = np.einsum("hsd,hsdn->hsn", n_sph, jacobians)
                g_body = np.einsum("hs,hsn->hn", w_body, j_body)
                wb_max = w_body.max(axis=1)
                sources.append((g_body, wb_max))
                w_max = np.maximum(w_max, wb_max)
            if has_obs:
                j_obs = np.einsum("hsod,hsdn->hson", n_obs, jacobians)
                g_obs = np.einsum("hso,hson->hn", w_obs, j_obs)
                wo_max = w_obs.max(axis=(1, 2))
                sources.append((g_obs, wo_max))
                w_max = np.maximum(w_max, wo_max)

        lo = sim.state_lower_bounds[:n]
        hi = sim.state_upper_bounds[:n]
        finite_lo = np.isfinite(lo)
        finite_hi = np.isfinite(hi)
        if bool(np.any(finite_lo) or np.any(finite_hi)):
            lo_safe = np.where(finite_lo, lo, 0.0)
            hi_safe = np.where(finite_hi, hi, 0.0)
            m_lo = np.where(finite_lo[None, :], q_traj - lo_safe[None, :], JOINT_LIMIT_ACTIVATION_MARGIN)
            m_hi = np.where(finite_hi[None, :], hi_safe[None, :] - q_traj, JOINT_LIMIT_ACTIVATION_MARGIN)
            w_lo = np.where(
                m_lo < JOINT_LIMIT_ACTIVATION_MARGIN,
                1.0 - np.maximum(m_lo, 0.0) / JOINT_LIMIT_ACTIVATION_MARGIN,
                0.0,
            )
            w_hi = np.where(
                m_hi < JOINT_LIMIT_ACTIVATION_MARGIN,
                1.0 - np.maximum(m_hi, 0.0) / JOINT_LIMIT_ACTIVATION_MARGIN,
                0.0,
            )
            if bool(np.any(w_lo > 0.0) or np.any(w_hi > 0.0)):
                g_lim = w_lo - w_hi
                w_lim = np.maximum(w_lo.max(axis=1), w_hi.max(axis=1))
                sources.append((g_lim, w_lim))
                w_max = np.maximum(w_max, w_lim)

        return sources, w_max

    @classmethod
    def _apply_prioritized_nullspace(
        cls,
        delta: np.ndarray,
        source_grads: list[np.ndarray],
        source_weights: list[np.ndarray],
    ) -> tuple[np.ndarray, list[list[np.ndarray]]]:
        """Apply greedy urgency-ordered rank-1 nullspace projections (Mengers & Brock, Eqs. 6-8)."""
        out = delta.copy()
        per_knot_bases: list[list[np.ndarray]] = []
        for k in range(len(out)):
            active = [
                (float(source_weights[i][k]), source_grads[i][k])
                for i in range(len(source_grads))
                if source_weights[i][k] > 0.0
            ]
            active.sort(key=lambda item: item[0], reverse=True)
            basis: list[np.ndarray] = []
            for alpha_i, grad_i in active:
                rem = cls._project_orthogonal(grad_i, basis)
                rem_norm = float(np.linalg.norm(rem))
                if rem_norm <= NORM_EPS:
                    continue
                v_hat = rem / rem_norm
                basis.append(v_hat)
                if float(np.dot(out[k], v_hat)) < 0.0:
                    proj_null = out[k] - float(np.dot(out[k], v_hat)) * v_hat
                    out[k] = (1.0 - alpha_i) * out[k] + alpha_i * proj_null
            per_knot_bases.append(basis)
        return out, per_knot_bases

    def _select_escape_direction(
        self,
        goal_dir: np.ndarray,
        basis: list[np.ndarray],
        fallback_dirs: list[np.ndarray],
    ) -> np.ndarray | None:
        """Project ``goal_dir`` orthogonal to ``basis``, falling back to ``fallback_dirs`` when near-collinear."""
        esc = self._project_orthogonal(goal_dir, basis)
        if float(np.linalg.norm(esc)) < ESCAPE_MIN_NORM:
            for fb in fallback_dirs:
                cand_esc = self._project_orthogonal(fb, basis)
                if float(np.linalg.norm(cand_esc)) >= ESCAPE_MIN_NORM:
                    esc = cand_esc
                    break
        esc_norm = float(np.linalg.norm(esc))
        return esc if esc_norm > NORM_EPS else None

    def resolve_proposal(self, x_on: np.ndarray, x_task: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Resolve task-safety conflicts on ``T_{x_on}^{cone} M`` and retract back onto ``M``."""
        sources, w_max = self._active_conflict_sources(x_on)
        self._tick_w_max.append(float(w_max.max()) if len(w_max) else 0.0)
        if not sources and not self._in_escape:
            return x_task

        source_weights = [w for _, w in sources]
        vecs = [(x_task - x_on) / self._scale_np] + [g / self._scale_np for g, _ in sources]
        has_opp = self._in_escape and self._prev_d_proj is not None
        if has_opp:
            assert self._prev_d_proj is not None
            vecs.append(self._prev_d_proj / self._scale_np)
        if self._in_escape:
            errs, jacs, _ = self.sim.compute_goal_task_errors_along(x_on, goal)
            vecs.append(self.sim.compute_goal_step(errs, jacs) / self._scale_np)
            for cand in self._fallback_candidates:
                vecs.append(np.broadcast_to(cand, x_on.shape) / self._scale_np)

        x_on_norm = torch.as_tensor(x_on / self._scale_np, dtype=self._scale_t.dtype).unsqueeze(0)
        vecs_t = torch.as_tensor(np.stack(vecs, axis=0), dtype=self._scale_t.dtype)
        vecs_tan = (
            self.manifold.project_tangent_cone(x_on_norm.expand(len(vecs), -1, -1), vecs_t, self._scale_t)
            .detach()
            .cpu()
            .numpy()
            * self._scale_np
        )

        num_sources = len(sources)
        resolved, bases = self._apply_prioritized_nullspace(
            vecs_tan[0], [vecs_tan[1 + i] for i in range(num_sources)], source_weights
        )

        if self._in_escape:
            idx = 1 + num_sources
            d_opp_m = vecs_tan[idx] if has_opp else None
            idx += int(has_opp)
            g_goal_m = vecs_tan[idx]
            fallbacks_m = vecs_tan[idx + 1 :]
            for k in range(len(resolved)):
                basis = list(bases[k])
                if d_opp_m is not None:
                    rem_opp = self._project_orthogonal(d_opp_m[k], basis)
                    rem_norm = float(np.linalg.norm(rem_opp))
                    if rem_norm > NORM_EPS:
                        basis.append(rem_opp / rem_norm)
                esc = self._select_escape_direction(g_goal_m[k], basis, [fb[k] for fb in fallbacks_m])
                if esc is not None:
                    resolved[k] = resolved[k] + (NULLSPACE_ESCAPE_STEP / float(np.linalg.norm(esc))) * esc

        return self.manifold.retract_positions(x_on + resolved, self._scale_t)

    @staticmethod
    def _project_orthogonal(vec: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
        out = vec.copy()
        for unit in basis:
            out -= float(np.dot(out, unit)) * unit
        return out

    def record_projection(self, x_on: np.ndarray, x_proposal: np.ndarray, x_projected: np.ndarray) -> None:
        """Record alignment between the conflict-resolved proposal and ``TrajectoryProjector``'s output."""
        d_prop = (x_proposal - x_on).ravel()
        d_proj = x_projected - x_proposal
        d_proj_flat = d_proj.ravel()
        denom = float(np.linalg.norm(d_prop) * np.linalg.norm(d_proj_flat))
        self._tick_cos.append(float(np.dot(d_prop, d_proj_flat) / denom) if denom > COS_DENOM_EPS else 0.0)
        self._tick_last_d_proj = d_proj

    def end_tick(self) -> None:
        """Commit this tick's mean cosine, residual offset, and peak constraint urgency for the next tick."""
        self._prev_cos = float(np.mean(self._tick_cos)) if self._tick_cos else 0.0
        self._prev_d_proj = self._tick_last_d_proj
        self._prev_w_max = float(max(self._tick_w_max)) if self._tick_w_max else 0.0
