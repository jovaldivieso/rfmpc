from __future__ import annotations

from collections import deque

import numpy as np
import torch

from learning.manifolds.embedded_manifold import EmbeddedManifold
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SAFETY_ACTIVATION_MARGIN = 0.015  # [m] sphere margin below which safety-nullspace conflict resolution activates
STALEMATE_WINDOW = 8  # ticks of recent TCP motion tracked for fixed-point stalemate detection
STALEMATE_ENTER_MOVE = 0.015  # [m] maximum TCP displacement over window to enter escape mode
STALEMATE_EXIT_MOVE = 0.030  # [m] displacement threshold to exit escape mode (hysteresis)
STALEMATE_GOAL_MARGIN = 0.050  # [m] minimum goal distance below which stalemate escape stays inactive
STALEMATE_ENTER_COS = -0.5  # cosine similarity threshold to enter stalemate escape
STALEMATE_EXIT_COS = -0.2  # cosine similarity threshold to exit stalemate escape (hysteresis)
NULLSPACE_ESCAPE_STEP = 0.06  # [rad] per-Euler-step tangential exploration step size
DEFAULT_ARM_SWIVEL = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -0.5)


class NullspaceConflictResolver:
    """Adaptive nullspace conflict resolution and stalemate escape upstream of ``TrajectoryProjector``.

    Adapts Mengers & Brock (*Resolving Conflicts Where and When They Arise*, ``arXiv:2605.27314v2``, 2026) onto
    implicit, box-bounded manifolds ``M`` (own derivation for the manifold lift):

    1. At physical on-manifold chunk ``x_on (H, n)``, accumulate active safety-boundary gradients across arm-body
       surface clearances ``m_s = d_surf(c_s) - r_s - m_surf`` and obstacle clearances
       ``m_{s,o} = ||c_s - c_o|| - r_s - r_o - COLLISION_BUFFER`` inside ``m < SAFETY_ACTIVATION_MARGIN``:
       ``g_safe(q) = sum_{m < m_act} w * J_s(q)^T n_s``, ``w = 1 - max(m, 0) / m_act``.
    2. Project ``g_task = x_task - x_on`` and ``g_safe`` onto the normalized boundary tangent cone ``T_{x_on}^{cone} M``.
       Where they oppose (``<g_task^M, g_safe^M> < 0``), apply margin-weighted rank-1 nullspace orthogonalization
       (Mengers & Brock, Eq. 3 & 6):
       ``g_k^triangleright = (1 - alpha_k) g_task,k^M + alpha_k (I - v_hat_k v_hat_k^T) g_task,k^M``,
       with ``v_hat_k = g_safe,k^M / ||g_safe,k^M||`` and ``alpha_k = max w``.
    3. Track closed-loop TCP progress over ``STALEMATE_WINDOW`` ticks. When progress stalls
       (``move < 0.015`` m, ``pos_err > 0.050`` m, and ``cos(proposal - x_on, proj - proposal) < -0.5``), add a
       hysteresis-gated exploration step of magnitude ``NULLSPACE_ESCAPE_STEP`` in the orthogonal complement of
       ``span{g_safe^M, d_opp^M}`` inside ``T_{x_on}^{cone} M`` aligned with ``compute_goal_step`` (falling back to a
       deterministic basis candidate if collinear), and retract onto ``M`` via ``manifold.retract_positions``.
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
        self._tick_cos: list[float] = []
        self._tick_last_d_proj: np.ndarray | None = None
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
        self._tick_cos.clear()
        self._tick_last_d_proj = None

    def notify_external_step(self) -> None:
        """Reset recent stalemate tracking after an external (expert) control step."""
        self.reset()

    def begin_tick(self, state: np.ndarray, goal: np.ndarray) -> None:
        """Update stalemate-escape hysteresis state at the start of a control tick."""
        q_curr = np.asarray(state, dtype=float)[: self.sim.n]
        self._recent_tcp.append(self.sim.tcp_position(q_curr).copy())
        if len(self._recent_tcp) >= STALEMATE_WINDOW:
            win_move = max(float(np.linalg.norm(pos - self._recent_tcp[0])) for pos in self._recent_tcp)
        else:
            win_move = np.inf
        pos_err = float(self.sim.compute_goal_task_error(q_curr, goal)[2])

        if not self._in_escape:
            if (
                win_move < STALEMATE_ENTER_MOVE
                and pos_err > STALEMATE_GOAL_MARGIN
                and self._prev_cos < STALEMATE_ENTER_COS
                and self._prev_d_proj is not None
            ):
                self._in_escape = True
        elif win_move > STALEMATE_EXIT_MOVE or self._prev_cos > STALEMATE_EXIT_COS:
            self._in_escape = False

        self._tick_cos.clear()
        self._tick_last_d_proj = None

    def _active_safety_gradients(self, q_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute active safety-boundary gradients ``(g_safe_raw (H, n), w_max (H,))`` at ``q_traj (H, n)``."""
        sim = self.sim
        centers, radii = sim.collision_centers_along(q_traj)
        horizon = len(q_traj)
        g_safe = np.zeros((horizon, sim.n), dtype=float)
        w_max = np.zeros(horizon, dtype=float)

        has_body = False
        w_body = np.empty(0, dtype=float)
        n_sph = np.empty(0, dtype=float)
        if sim.surface is not None:
            d_sph, n_sph = sim.surface.compute_body_clearance_and_normal(centers)
            m_body = d_sph - radii[None, :] - sim.surface.sphere_margin
            w_body = np.where(
                m_body < SAFETY_ACTIVATION_MARGIN,
                1.0 - np.maximum(m_body, 0.0) / SAFETY_ACTIVATION_MARGIN,
                0.0,
            )
            has_body = bool(np.any(w_body > 0.0))
            if has_body:
                w_max = np.maximum(w_max, w_body.max(axis=1))

        has_obs = False
        w_obs = np.empty(0, dtype=float)
        n_obs = np.empty(0, dtype=float)
        if sim.collision.obstacles:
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
                n_obs = diff / np.maximum(dist[..., None], 1e-8)
                w_max = np.maximum(w_max, w_obs.max(axis=(1, 2)))

        if not (has_body or has_obs):
            return g_safe, w_max

        _, jacobians, _ = sim.collision_spheres_along(q_traj)
        if has_body:
            j_body = np.einsum("hsd,hsdn->hsn", n_sph, jacobians)
            g_safe += np.einsum("hs,hsn->hn", w_body, j_body)
        if has_obs:
            j_obs = np.einsum("hsod,hsdn->hson", n_obs, jacobians)
            g_safe += np.einsum("hso,hson->hn", w_obs, j_obs)

        return g_safe, w_max

    def resolve_proposal(self, x_on: np.ndarray, x_task: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Resolve task-safety conflicts on ``T_{x_on}^{cone} M`` and retract back onto ``M``."""
        g_safe_raw, w_max = self._active_safety_gradients(x_on)
        if not np.any(w_max > 0.0) and not self._in_escape:
            return x_task

        vecs = [(x_task - x_on) / self._scale_np, g_safe_raw / self._scale_np]
        has_opp = self._in_escape and self._prev_d_proj is not None
        if has_opp:
            assert self._prev_d_proj is not None
            vecs.append(self._prev_d_proj / self._scale_np)
        if self._in_escape:
            errs, jacs, _ = (
                np.array(vals) for vals in zip(*[self.sim.compute_goal_task_error(q, goal) for q in x_on])
            )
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

        resolved = vecs_tan[0].copy()
        g_safe_m = vecs_tan[1]
        for k in range(len(resolved)):
            gs_norm = float(np.linalg.norm(g_safe_m[k]))
            if gs_norm > 1e-8 and float(np.dot(resolved[k], g_safe_m[k])) < 0.0:
                v_hat = g_safe_m[k] / gs_norm
                alpha = float(w_max[k])
                proj_null = resolved[k] - float(np.dot(resolved[k], v_hat)) * v_hat
                resolved[k] = (1.0 - alpha) * resolved[k] + alpha * proj_null

        if self._in_escape:
            idx = 2
            d_opp_m = vecs_tan[idx] if has_opp else None
            idx += int(has_opp)
            g_goal_m = vecs_tan[idx]
            fallbacks_m = vecs_tan[idx + 1 :]
            for k in range(len(resolved)):
                basis = self._orthonormal_conflict_basis(g_safe_m[k], None if d_opp_m is None else d_opp_m[k])
                esc = self._project_orthogonal(g_goal_m[k], basis)
                if float(np.linalg.norm(esc)) < 1e-3:
                    for fb in fallbacks_m:
                        cand_esc = self._project_orthogonal(fb[k], basis)
                        if float(np.linalg.norm(cand_esc)) >= 1e-3:
                            esc = cand_esc
                            break
                esc_norm = float(np.linalg.norm(esc))
                if esc_norm > 1e-8:
                    resolved[k] = resolved[k] + (NULLSPACE_ESCAPE_STEP / esc_norm) * esc

        return self.manifold.retract_positions(x_on + resolved, self._scale_t)

    @classmethod
    def _orthonormal_conflict_basis(cls, g_safe: np.ndarray, d_opp: np.ndarray | None) -> list[np.ndarray]:
        basis: list[np.ndarray] = []
        for vec in (g_safe, d_opp):
            if vec is None:
                continue
            rem = cls._project_orthogonal(vec, basis)
            norm = float(np.linalg.norm(rem))
            if norm > 1e-8:
                basis.append(rem / norm)
        return basis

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
        self._tick_cos.append(float(np.dot(d_prop, d_proj_flat) / denom) if denom > 1e-9 else 0.0)
        self._tick_last_d_proj = d_proj

    def end_tick(self) -> None:
        """Commit this tick's mean proposal-projection cosine and residual offset for the next tick."""
        self._prev_cos = float(np.mean(self._tick_cos)) if self._tick_cos else 0.0
        self._prev_d_proj = self._tick_last_d_proj
