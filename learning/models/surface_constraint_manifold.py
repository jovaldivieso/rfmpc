"""Embedded joint-space surface constraint manifold and factory helper for Riemannian Flow Matching."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pinocchio as pin
import torch

from learning.models.embedded_manifold import (
    BFGS_CURVATURE_EPS,
    BFGS_INIT_SCALE_MAX,
    BFGS_INIT_SCALE_MIN,
    BFGS_NORM_FLOOR,
    EVAL_RESTORE_ITERS,
    EVAL_RESTORE_TOL_F32,
    FLOAT32_BOUND_EPS,
    GEODESIC_CHORD_FLOOR,
    GEODESIC_ENERGY_EPS,
    GEODESIC_FEASIBILITY_FACTOR,
    GEODESIC_INIT_STEP,
    GEODESIC_MAX_ITERS,
    GEODESIC_MAX_STEP,
    GEODESIC_MIN_STEP,
    GEODESIC_SEGMENTS,
    GEODESIC_STEP_GROWTH,
    GEODESIC_TOL,
    MANIFOLD_DAMPING,
    PATH_PROJECTION_TOL,
    PROJECTION_ARMIJO,
    PROJECTION_BOUND_EPS,
    PROJECTION_DESCENT_EPS,
    PROJECTION_HALVINGS,
    PROJECTION_ITERS,
    PROJECTION_MAX_STEP,
    PROJECTION_RESTORE_TOL_FLOOR,
    PROJECTION_RESTORE_TOL_RATIO,
    PROJECTION_STEP_FLOOR,
    PROJECTION_TOL,
    RESTORE_BOUND_EPS,
    RFM_BASE_NOISE_STD,
    SAFE_GEODESIC_SUBSEGMENTS,
    EmbeddedManifold,
)
from learning.models.euclidean_manifold import EuclideanManifold
from learning.models.torch_serial_chain_kinematics import TorchSerialChainKinematics
from systems.manifolds.surface_model import SurfaceModel
from systems.triple_integrator_base import TripleIntegratorBase


def _solve_3x3_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(3, 3)`` SPD matrices via closed-form Cholesky (CPU/MPS/CUDA safe)."""
    l00 = torch.sqrt(torch.clamp(G[..., 0, 0], min=1e-12))
    l10 = G[..., 1, 0] / l00
    l20 = G[..., 2, 0] / l00
    l11 = torch.sqrt(torch.clamp(G[..., 1, 1] - l10 * l10, min=1e-12))
    l21 = (G[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt(torch.clamp(G[..., 2, 2] - l20 * l20 - l21 * l21, min=1e-12))

    y0 = b[..., 0] / l00
    y1 = (b[..., 1] - l10 * y0) / l11
    y2 = (b[..., 2] - l20 * y0 - l21 * y1) / l22

    x2 = y2 / l22
    x1 = (y1 - l21 * x2) / l11
    x0 = (y0 - l10 * x1 - l20 * x2) / l00
    return torch.stack([x0, x1, x2], dim=-1)


def _solve_spd(G: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``G x = b`` for batched ``(m, m)`` SPD matrices, using the closed-form 3x3 fast path when ``m == 3``."""
    if G.shape[-1] == 3:
        return _solve_3x3_spd(G, b)
    chol = torch.linalg.cholesky(G)
    return torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)


def _exact(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` in float64 on the CPU, where the manifold's projections and conditional paths are computed."""
    return tensor.detach().cpu().to(torch.float64)  # MPS has no float64


def _solve_gram(damped_gram: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``J J^T x = b`` given ``J J^T + MANIFOLD_DAMPING I``: one refinement step cuts the damping's bias on ``x``
    from ``O(damping)`` to ``O(damping^2)``."""
    x = _solve_spd(damped_gram, b)
    return x + _solve_spd(damped_gram, MANIFOLD_DAMPING * x)


class SurfaceConstraintManifold(EmbeddedManifold):
    """Embedded joint-space surface manifold ``{q : h(q) = 0, lower <= q <= upper}``."""

    def __init__(
        self,
        model: pin.Model,
        frame_id: int,
        surface: SurfaceModel,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        super().__init__()
        self.kinematics = TorchSerialChainKinematics(model, frame_id)
        self.surface = surface
        self._lower_f64 = np.asarray(lower, dtype=np.float64).copy()
        self._upper_f64 = np.asarray(upper, dtype=np.float64).copy()
        self._lower_f32_cpu = torch.tensor(self._lower_f64.astype(np.float32), dtype=torch.float32)
        self._upper_f32_cpu = torch.tensor(self._upper_f64.astype(np.float32), dtype=torch.float32)
        self.register_buffer("lower", self._lower_f32_cpu.clone(), persistent=False)
        self.register_buffer("upper", self._upper_f32_cpu.clone(), persistent=False)

    def _bounds(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if dtype == torch.float64:
            return (
                torch.as_tensor(self._lower_f64, dtype=torch.float64, device=device),
                torch.as_tensor(self._upper_f64, dtype=torch.float64, device=device),
            )
        if dtype == torch.float32 and device.type == "cpu":
            return self._lower_f32_cpu, self._upper_f32_cpu
        return self.lower.to(device=device, dtype=dtype), self.upper.to(device=device, dtype=dtype)

    @property
    def simulation_free(self) -> bool:
        return False

    @property
    def constraint_dim(self) -> int:
        """Equality constraints per configuration: standoff and two tilt residuals."""
        return 3

    def constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute surface constraint residual ``h (..., 3)`` and physical joint Jacobian ``J_h (..., 3, n)``."""
        positions, rotations, pos_jac, z_jac = self.kinematics.tcp_kinematics(q_phys)
        return self.surface.equality_constraint_and_jacobian(positions, rotations, pos_jac, z_jac, xp=torch)

    def tangent_projector_at(
        self, q_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        with torch.no_grad():
            scale = action_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.constraint_and_jacobian(q_norm * scale)
        return self._projector_from(j_h * scale)

    def _projector_from(self, j_tilde: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """``P v = v - J^T (J J^T)^{-1} J v`` for the normalized constraint Jacobian ``j_tilde``."""
        eye = torch.eye(self.constraint_dim, dtype=j_tilde.dtype, device=j_tilde.device)
        gram = j_tilde @ j_tilde.transpose(-1, -2) + MANIFOLD_DAMPING * eye

        def project(v_norm: torch.Tensor) -> torch.Tensor:
            jt = j_tilde.to(device=v_norm.device, dtype=v_norm.dtype)
            g = gram.to(device=v_norm.device, dtype=v_norm.dtype)
            lam = _solve_gram(g, torch.einsum("...mn,...n->...m", jt, v_norm))
            return v_norm - torch.einsum("...mn,...m->...n", jt, lam)

        return project

    def project_tangent(self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        return self.tangent_projector_at(q_norm, action_scale)(v_norm)

    def project(self, q_norm: torch.Tensor, action_scale: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x, scale = _exact(q_norm), _exact(action_scale)
            y, _ = self._closest_point(x, scale)
            return y.to(q_norm.dtype).to(q_norm.device)

    def _free_tangent_project(
        self, j_tilde: torch.Tensor, held: torch.Tensor, v: torch.Tensor, eye_m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``v`` onto the free-joint tangent space ``{u : J u = 0, u_i = 0 for i in held}``, returning
        ``(P_free v, lam)`` where ``P_free v = v_free - J_free^T lam``."""
        free = (~held).to(dtype=v.dtype)
        v_free = v * free
        j_free = j_tilde * free.unsqueeze(-2)
        gram = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye_m
        lam = _solve_gram(gram, torch.einsum("...mn,...n->...m", j_free, v_free))
        return v_free - torch.einsum("...mn,...m->...n", j_free, lam), lam

    def _project_tangent_cone_from(
        self,
        q_norm: torch.Tensor,
        j_tilde: torch.Tensor,
        v_norm: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
    ) -> torch.Tensor:
        """Orthogonal projection onto the tangent cone ``T_q^{cone} M``:
        ``P_{T_q^{cone} M}(v) = argmin_u ||u - v||^2  s.t.  J u = 0,  u_i >= 0 if q_i = lo_i,  u_i <= 0 if q_i = hi_i``
        (Chen & Lipman, ICLR 2024, App. G.2 boundary tangency; KKT active-set solver, own derivation), in normalized
        coordinates for configurations ``(..., n)``; stops in at most ``n + 1`` active-set updates once active bounds
        stabilize."""
        eye_m = torch.eye(self.constraint_dim, dtype=q_norm.dtype, device=q_norm.device)
        bound_eps = PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS
        at_lo = q_norm <= lo + bound_eps
        at_hi = q_norm >= hi - bound_eps
        if not bool((at_lo | at_hi).any()):
            u, _ = self._free_tangent_project(j_tilde, at_lo, v_norm, eye_m)
            return u
        held_lo = torch.zeros_like(at_lo)
        held_hi = torch.zeros_like(at_hi)
        u = v_norm
        for _ in range(q_norm.shape[-1] + 1):
            held = held_lo | held_hi
            u, lam = self._free_tangent_project(j_tilde, held, v_norm, eye_m)
            # KKT multiplier for u - v + J^T lam - mu_lo + mu_hi = 0 at held coordinates (u = 0)
            mult = torch.einsum("...mn,...m->...n", j_tilde, lam) - v_norm
            release = (held_lo & (mult < 0)) | (held_hi & (mult > 0))
            new_lo = (held_lo & ~release) | ((~held) & at_lo & (u < 0))
            new_hi = (held_hi & ~release) | ((~held) & at_hi & (u > 0))
            if torch.equal(new_lo, held_lo) and torch.equal(new_hi, held_hi):
                break
            held_lo, held_hi = new_lo, new_hi
        return u

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            scale = action_scale.to(device=q_norm.device, dtype=q_norm.dtype)
            _, j_h = self.constraint_and_jacobian(q_norm * scale)
            lo, hi = self._bounds(q_norm.dtype, q_norm.device)
            return self._project_tangent_cone_from(q_norm, j_h * scale, v_norm, lo / scale, hi / scale)

    def _closest_point(
        self, x: torch.Tensor, scale: torch.Tensor, tol: float = PROJECTION_TOL
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closest point ``pi(x) = argmin ||y - x||  s.t.  h(y) = 0, lower <= y <= upper`` per configuration, in the
        normalized metric (Chen & Lipman, 2023, Eq. 27), and the normalized constraint Jacobian there; float64 inputs
        of shape ``(..., n)``.

        Algorithm: feasible restoration onto ``M`` followed by active-set Riemannian BFGS in the free-joint tangent
        space. Each iterate computes the Riemannian gradient ``g = P_free(y - x)`` (updating the active bound set via
        KKT multipliers ``y - x - J^T lam``), maintains a cautious vector-transported BFGS inverse-Hessian approximation
        ``H`` with Oren-Luenberger initial scaling to capture constraint curvature ``sum_i mu_i grad^2 h_i``, falls back
        to ``_closest_point_on_linearization`` when a free step crosses a joint limit, and backtracks with strict-descent
        Armijo restoration holding active bounds fixed. Stops per row when the KKT step/gradient residual is below
        ``tol``, when the directional derivative falls below float64 precision (``PROJECTION_DESCENT_EPS``), when
        ``PROJECTION_HALVINGS`` is exhausted, or at ``PROJECTION_ITERS``."""
        orig_shape = x.shape
        n = orig_shape[-1]
        restore_tol = max(tol * PROJECTION_RESTORE_TOL_RATIO, PROJECTION_RESTORE_TOL_FLOOR)
        lo, hi = self._bounds(torch.float64, x.device)
        lo, hi = lo / scale, hi / scale
        x_flat = x.reshape(-1, n)
        m_rows = len(x_flat)
        y_flat, h_flat, j_flat = self._restore(torch.clamp(x_flat, lo, hi), scale, lo, hi, tol=restore_tol)
        distance = ((y_flat - x_flat) ** 2).sum(dim=-1)
        at_lower = torch.zeros_like(x_flat, dtype=torch.bool)
        at_upper = torch.zeros_like(x_flat, dtype=torch.bool)
        alive = torch.ones(m_rows, dtype=torch.bool, device=x.device)
        eye_n = torch.eye(n, dtype=x.dtype, device=x.device)
        eye_m = torch.eye(self.constraint_dim, dtype=x.dtype, device=x.device)
        inv_hess = eye_n.unsqueeze(0).expand(m_rows, n, n).clone()
        has_prev = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        scaled_init = torch.zeros(m_rows, dtype=torch.bool, device=x.device)
        prev_y = y_flat.clone()
        prev_g = torch.zeros_like(y_flat)

        for _ in range(PROJECTION_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            x_a, y_a, h_a, j_a = x_flat[idx], y_flat[idx], h_flat[idx], j_flat[idx]
            lo_a, hi_a = at_lower[idx], at_upper[idx]
            held_a = lo_a | hi_a

            g_a, lam_a = self._free_tangent_project(j_a, held_a, y_a - x_a, eye_m)
            if bool(held_a.any()):
                normal_a = torch.einsum("...mn,...m->...n", j_a, lam_a)
                mult = (y_a - x_a) - normal_a
                release = (lo_a & (mult < 0)) | (hi_a & (mult > 0))
                if bool(release.any()):
                    changed = release.any(dim=-1)
                    lo_a, hi_a = lo_a & ~release, hi_a & ~release
                    at_lower[idx], at_upper[idx] = lo_a, hi_a
                    held_a = lo_a | hi_a
                    ch_idx = idx[changed]
                    inv_hess[ch_idx], has_prev[ch_idx], scaled_init[ch_idx] = eye_n, False, False
                    g_a, _ = self._free_tangent_project(j_a, held_a, y_a - x_a, eye_m)

            push_lo = (~held_a) & (y_a <= lo + PROJECTION_BOUND_EPS) & (g_a > 0)
            push_hi = (~held_a) & (y_a >= hi - PROJECTION_BOUND_EPS) & (g_a < 0)
            if bool((push_lo | push_hi).any()):
                changed = (push_lo | push_hi).any(dim=-1)
                lo_a, hi_a = lo_a | push_lo, hi_a | push_hi
                at_lower[idx], at_upper[idx] = lo_a, hi_a
                held_a = lo_a | hi_a
                ch_idx = idx[changed]
                inv_hess[ch_idx], has_prev[ch_idx], scaled_init[ch_idx] = eye_n, False, False
                g_a, _ = self._free_tangent_project(j_a, held_a, y_a - x_a, eye_m)

            hp = has_prev[idx]
            if bool(hp.any()):
                hp_idx = idx[hp]
                s_k, _ = self._free_tangent_project(j_a[hp], held_a[hp], y_a[hp] - prev_y[hp_idx], eye_m)
                pg_proj, _ = self._free_tangent_project(j_a[hp], held_a[hp], prev_g[hp_idx], eye_m)
                u_k = g_a[hp] - pg_proj
                su = (s_k * u_k).sum(dim=-1)
                uu = (u_k * u_k).sum(dim=-1)
                ss = (s_k * s_k).sum(dim=-1)
                good = su > BFGS_CURVATURE_EPS * torch.sqrt((ss * uu).clamp(min=BFGS_NORM_FLOOR))
                if bool(good.any()):
                    g_idx = hp_idx[good]
                    s_g, u_g, su_g, uu_g = s_k[good], u_k[good], su[good], uu[good]
                    h_g = inv_hess[g_idx]
                    first = ~scaled_init[g_idx]
                    if bool(first.any()):
                        gamma = (su_g[first] / uu_g[first].clamp(min=BFGS_NORM_FLOOR)).clamp(
                            BFGS_INIT_SCALE_MIN, BFGS_INIT_SCALE_MAX
                        )
                        h_g[first] = gamma.view(-1, 1, 1) * eye_n
                        scaled_init[g_idx[first]] = True
                    rho = 1.0 / su_g
                    hu = torch.einsum("...ij,...j->...i", h_g, u_g)
                    uhu = (u_g * hu).sum(dim=-1)
                    inv_hess[g_idx] = (
                        h_g
                        - rho.view(-1, 1, 1) * (s_g.unsqueeze(-1) * hu.unsqueeze(-2) + hu.unsqueeze(-1) * s_g.unsqueeze(-2))
                        + (rho * (1.0 + rho * uhu)).view(-1, 1, 1) * (s_g.unsqueeze(-1) * s_g.unsqueeze(-2))
                    )

            prev_y[idx], prev_g[idx], has_prev[idx] = y_a, g_a, True

            step_a, _ = self._free_tangent_project(j_a, held_a, -torch.einsum("...ij,...j->...i", inv_hess[idx], g_a), eye_m)
            opt_err = g_a.abs().amax(dim=-1)

            y_cand = y_a + step_a
            crosses = ((~held_a) & ((y_cand < lo) | (y_cand > hi))).any(dim=-1)
            if bool(crosses.any()):
                cr_local = crosses.nonzero(as_tuple=False).squeeze(-1)
                cr_idx = idx[cr_local]
                target_c = torch.einsum("...mn,...n->...m", j_a[cr_local], y_a[cr_local]) - h_a[cr_local]
                y_lin, lo_c, hi_c = self._closest_point_on_linearization(
                    x_a[cr_local], j_a[cr_local], target_c, lo, hi, at_lower[cr_idx], at_upper[cr_idx]
                )
                at_lower[cr_idx], at_upper[cr_idx] = lo_c, hi_c
                qp_step = y_lin - y_a[cr_local]
                step_a[cr_local] = qp_step
                opt_err[cr_local] = qp_step.abs().amax(dim=-1)
                inv_hess[cr_idx], has_prev[cr_idx], scaled_init[cr_idx] = eye_n, False, False

            dir_deriv = 2.0 * ((y_a - x_a) * step_a).sum(dim=-1)
            needs_step = (opt_err >= tol) & (dir_deriv < -PROJECTION_DESCENT_EPS * distance[idx].clamp(min=1.0))
            alive[idx[~needs_step]] = False
            if not bool(needs_step.any()):
                break

            pend_idx = idx[needs_step]
            step_p = step_a[needs_step]
            decrease_p = -PROJECTION_ARMIJO * dir_deriv[needs_step]
            alpha_p = torch.ones(len(pend_idx), dtype=x.dtype, device=x.device)
            for _ in range(PROJECTION_HALVINGS):
                held_p = at_lower[pend_idx] | at_upper[pend_idx]
                trial, trial_h, trial_j = self._restore(
                    y_flat[pend_idx] + alpha_p.unsqueeze(-1) * step_p, scale, lo, hi, tol=restore_tol, held=held_p
                )
                trial_dist = ((trial - x_flat[pend_idx]) ** 2).sum(dim=-1)
                feasible = trial_h.abs().amax(dim=-1) < tol
                accept = feasible & (trial_dist < distance[pend_idx] - alpha_p * decrease_p)
                if bool(accept.any()):
                    acc_idx = pend_idx[accept]
                    y_flat[acc_idx] = trial[accept]
                    h_flat[acc_idx] = trial_h[accept]
                    j_flat[acc_idx] = trial_j[accept]
                    distance[acc_idx] = trial_dist[accept]
                keep = ~accept
                if not bool(keep.any()):
                    pend_idx = pend_idx[keep]
                    break
                pend_idx = pend_idx[keep]
                step_p = step_p[keep]
                decrease_p = decrease_p[keep]
                alpha_p = 0.5 * alpha_p[keep]
            if len(pend_idx) > 0:
                alive[pend_idx] = False
        return y_flat.view(orig_shape), j_flat.view(*orig_shape[:-1], self.constraint_dim, n)

    def _restore(
        self,
        y: torch.Tensor,
        scale: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        tol: float = PROJECTION_TOL,
        held: torch.Tensor | None = None,
        max_iters: int = PROJECTION_ITERS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A point of ``M`` near ``y`` by minimum-norm Gauss-Newton steps ``-J^+ h``, with ``h`` and the normalized
        Jacobian there; ``held`` joints and joints pushing against an active bound are held fixed so the remaining ones
        absorb ``h``, steps longer than ``PROJECTION_MAX_STEP`` are shortened, and only non-converged rows are evaluated
        each iterate."""
        orig_shape = y.shape
        n = orig_shape[-1]
        eye = torch.eye(self.constraint_dim, dtype=y.dtype, device=y.device)
        bound_eps = RESTORE_BOUND_EPS / scale
        y_flat = y.reshape(-1, n).clone()
        held_flat = None if held is None else held.reshape(-1, n)
        h_flat, j_h = self.constraint_and_jacobian(y_flat * scale)
        j_flat = j_h * scale
        for _ in range(max_iters):
            active = h_flat.abs().amax(dim=-1) >= tol
            if not bool(active.any()):
                break
            y_a, h_a, j_a = y_flat[active], h_flat[active], j_flat[active]
            if held_flat is not None:
                h_mask = held_flat[active]
                j_work = j_a * (~h_mask).to(dtype=y.dtype).unsqueeze(-2)
            else:
                h_mask = None
                j_work = j_a
            gram = j_work @ j_work.transpose(-1, -2) + MANIFOLD_DAMPING * eye
            step = -torch.einsum("...mn,...m->...n", j_work, _solve_gram(gram, h_a))
            blocked = ((y_a <= lo + bound_eps) & (step < 0)) | ((y_a >= hi - bound_eps) & (step > 0))
            if h_mask is not None:
                blocked = blocked | h_mask
            newly_blocked = blocked if h_mask is None else (blocked & ~h_mask)
            if bool(newly_blocked.any()):
                j_free = j_a * (~blocked).to(dtype=y.dtype).unsqueeze(-2)
                gram_free = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye
                step_free = -torch.einsum("...mn,...m->...n", j_free, _solve_gram(gram_free, h_a))
                step = torch.where(newly_blocked.any(dim=-1, keepdim=True), step_free, step)
            length = torch.linalg.norm(step * scale, dim=-1, keepdim=True).clamp(min=PROJECTION_STEP_FLOOR)
            y_new = torch.clamp(y_a + step * torch.clamp(PROJECTION_MAX_STEP / length, max=1.0), lo, hi)
            h_new, j_h_new = self.constraint_and_jacobian(y_new * scale)
            y_flat[active] = y_new
            h_flat[active] = h_new
            j_flat[active] = j_h_new * scale
        return (
            y_flat.view(orig_shape),
            h_flat.view(*orig_shape[:-1], self.constraint_dim),
            j_flat.view(*orig_shape[:-1], self.constraint_dim, n),
        )

    def _closest_point_on_linearization(
        self,
        x: torch.Tensor,
        j_tilde: torch.Tensor,
        target: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        at_lower: torch.Tensor,
        at_upper: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Active-set solution of ``min ||y - x||  s.t.  J y = target, lo <= y <= hi`` from the bounds ``at_lower`` and
        ``at_upper`` active last time.

        Free joints satisfy ``y = x - J^T mu``, held joints sit on their bound, and ``mu`` makes ``J y = target``.
        A held joint is released when its multiplier ``y - x + J^T mu`` pushes it off the bound (negative at a lower,
        positive at an upper bound), a free joint is held when it leaves its bounds."""
        eye = torch.eye(self.constraint_dim, dtype=x.dtype, device=x.device)
        y = x
        for _ in range(x.shape[-1] + 1):
            held = at_lower | at_upper
            bound = torch.where(at_lower, lo, hi)
            base = torch.where(held, bound, x)
            j_free = j_tilde * (~held).to(dtype=x.dtype).unsqueeze(-2)
            gram = j_free @ j_free.transpose(-1, -2) + MANIFOLD_DAMPING * eye
            mu = _solve_gram(gram, torch.einsum("...mn,...n->...m", j_tilde, base) - target)
            normal = torch.einsum("...mn,...m->...n", j_tilde, mu)
            y = torch.where(held, bound, x - normal)
            multiplier = y - x + normal
            release = (at_lower & (multiplier < 0)) | (at_upper & (multiplier > 0))
            new_lower = (at_lower & ~release) | (~held & (y < lo))
            new_upper = (at_upper & ~release) | (~held & (y > hi))
            if torch.equal(new_lower, at_lower) and torch.equal(new_upper, at_upper):
                break
            at_lower, at_upper = new_lower, new_upper
        return torch.clamp(y, lo, hi), at_lower, at_upper

    def sample_base(
        self, anchor_norm: torch.Tensor, action_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Wrapped Gaussian: tangent noise of ``noise_std`` at the projected anchor, projected onto ``M``."""
        with torch.no_grad():
            if anchor_norm.ndim == 3 and anchor_norm.shape[1] > 1:
                anchor_head = anchor_norm[:, :1, :]
                if torch.allclose(anchor_norm, anchor_head.expand_as(anchor_norm)):
                    on_manifold = self.project(anchor_head, action_scale)
                    eps = torch.randn_like(anchor_norm) * noise_std
                    return self.project(on_manifold + self.tangent_projector_at(on_manifold, action_scale)(eps), action_scale)
            on_manifold = self.project(anchor_norm, action_scale)
            eps = torch.randn_like(on_manifold) * noise_std
            return self.project(on_manifold + self.tangent_projector_at(on_manifold, action_scale)(eps), action_scale)

    def _solve_discrete_geodesic(
        self, x_0: torch.Tensor, x_1: torch.Tensor, action_scale: torch.Tensor, segments: int
    ) -> torch.Tensor:
        """Discrete Riemannian geodesic minimizing curve energy on ``M``:
        ``min_{q_1,...,q_{M-1} in M}  E(q) = (M / 2) sum_{k=0}^{M-1} ||q_{k+1} - q_k||^2`` with ``q_0 = x_0, q_M = x_1``
        (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10 & App. G.2; discrete variational geodesic, own derivation), mapping
        normalized configurations ``(..., n)`` to ``(..., segments + 1, n)`` where ``segments`` is a power of 2.

        Algorithm: recursive dyadic midpoint initialization via ``_restore``, followed by adaptive-step Riemannian
        tangent-cone gradient descent on ``M`` with monotone energy acceptance, growth/backtracking on step size, and
        active-curve early stopping once the tangent-cone gradient infinity norm falls below ``GEODESIC_TOL * chord``
        or step size shrinks below ``GEODESIC_MIN_STEP`` (up to ``GEODESIC_MAX_ITERS``)."""
        if segments < 1 or (segments & (segments - 1)) != 0:
            raise ValueError(f"'segments' must be a positive power of 2, got {segments}.")
        orig_shape = x_0.shape
        n = orig_shape[-1]
        if segments == 1:
            return torch.stack([x_0, x_1], dim=-2)

        scale_64 = _exact(action_scale)
        lo_phys, hi_phys = self._bounds(torch.float64, scale_64.device)
        lo, hi = lo_phys / scale_64, hi_phys / scale_64
        x_0_flat = _exact(x_0).reshape(-1, n)
        x_1_flat = _exact(x_1).reshape(-1, n)
        batch_flat = len(x_0_flat)

        knots = torch.empty((batch_flat, segments + 1, n), dtype=torch.float64)
        knots[:, 0] = x_0_flat
        knots[:, segments] = x_1_flat
        stride = segments
        while stride > 1:
            half = stride // 2
            mids_idx = list(range(half, segments, stride))
            left = knots[:, [k - half for k in mids_idx]]
            right = knots[:, [k + half for k in mids_idx]]
            mids, _, _ = self._restore(
                torch.clamp(0.5 * (left + right), lo, hi),
                scale_64,
                lo,
                hi,
                tol=PATH_PROJECTION_TOL,
            )
            knots[:, mids_idx] = mids
            stride = half

        q_int = knots[:, 1:segments].clone()
        _, j_h = self.constraint_and_jacobian(q_int * scale_64)
        j_int = j_h * scale_64

        def curve_energy(x0_a: torch.Tensor, q_a: torch.Tensor, x1_a: torch.Tensor) -> torch.Tensor:
            full = torch.cat([x0_a.unsqueeze(1), q_a, x1_a.unsqueeze(1)], dim=1)
            diff = full[:, 1:] - full[:, :-1]
            return 0.5 * float(segments) * (diff * diff).sum(dim=(1, 2))

        e_cur = curve_energy(x_0_flat, q_int, x_1_flat)
        alive = torch.ones(batch_flat, dtype=torch.bool)
        eta = torch.full((batch_flat,), GEODESIC_INIT_STEP, dtype=torch.float64)
        for _ in range(GEODESIC_MAX_ITERS):
            if not bool(alive.any()):
                break
            idx = alive.nonzero(as_tuple=False).squeeze(-1)
            x0_a, x1_a, q_a, j_a = x_0_flat[idx], x_1_flat[idx], q_int[idx], j_int[idx]
            full_q = torch.cat([x0_a.unsqueeze(1), q_a, x1_a.unsqueeze(1)], dim=1)
            neg_grad = full_q[:, :-2] + full_q[:, 2:] - 2.0 * q_a
            step_dir = self._project_tangent_cone_from(q_a, j_a, neg_grad, lo, hi)
            chord = torch.linalg.norm(x1_a - x0_a, dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
            converged = step_dir.abs().amax(dim=(1, 2)) < GEODESIC_TOL * chord
            if bool(converged.any()):
                alive[idx[converged]] = False
                keep = ~converged
                if not bool(keep.any()):
                    break
                idx = idx[keep]
                x0_a, x1_a, q_a, step_dir = x0_a[keep], x1_a[keep], q_a[keep], step_dir[keep]
            q_cand, h_cand, j_cand = self._restore(
                torch.clamp(q_a + eta[idx].view(-1, 1, 1) * step_dir, lo, hi),
                scale_64,
                lo,
                hi,
                tol=PATH_PROJECTION_TOL,
            )
            e_cand = curve_energy(x0_a, q_cand, x1_a)
            feasible = h_cand.abs().amax(dim=(1, 2)) < PATH_PROJECTION_TOL * GEODESIC_FEASIBILITY_FACTOR
            accept = feasible & (e_cand <= e_cur[idx] + GEODESIC_ENERGY_EPS)
            if bool(accept.any()):
                acc_idx = idx[accept]
                q_int[acc_idx] = q_cand[accept]
                j_int[acc_idx] = j_cand[accept]
                e_cur[acc_idx] = e_cand[accept]
                eta[acc_idx] = torch.clamp(eta[acc_idx] * GEODESIC_STEP_GROWTH, max=GEODESIC_MAX_STEP)
            rej = ~accept
            if bool(rej.any()):
                rej_idx = idx[rej]
                eta[rej_idx] = eta[rej_idx] * 0.5
                alive[rej_idx[eta[rej_idx] < GEODESIC_MIN_STEP]] = False
        knots[:, 1:segments] = q_int
        return knots.view(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

    def geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self._solve_discrete_geodesic(x_0, x_1, action_scale, GEODESIC_SEGMENTS).movedim(-2, 1)

    def geodesic_knots_along_path(
        self, waypoints_norm: torch.Tensor, action_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            projected = self.project(waypoints_norm, action_scale)
            sub = self._solve_discrete_geodesic(
                projected[:, :-1], projected[:, 1:], action_scale, SAFE_GEODESIC_SUBSEGMENTS
            ).movedim(-2, 2)
            prefix = sub[:, :, :-1].reshape(projected.shape[0], -1, *projected.shape[2:])
            return torch.cat([prefix, projected[:, -1:]], dim=1)

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, action_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at continuous times ``t (B,)`` in ``[0, 1]``: restores the
        linearly interpolated segment point onto ``M`` and projects the piecewise-constant segment velocity
        ``K (q_{k+1} - q_k)`` onto ``T_{x_t}^{cone} M`` (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10 & App. G.2).

        When called from MPS training, restoration and active-set tangent-cone projection execute on CPU without
        synchronizing or copying the full knot tensor onto MPS, then return ``(x_t, target_velocity, projector)`` on
        ``t.device``."""
        with torch.no_grad():
            out_device = t.device
            work_device = torch.device("cpu") if out_device.type == "mps" else out_device
            segments = knots.shape[1] - 1
            t_w = t.to(device=work_device, dtype=knots.dtype)
            pos = t_w * float(segments)
            seg = pos.floor().clamp(0, segments - 1).long()
            s = (pos - seg.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
            seg_k = seg.to(device=knots.device)
            rows = torch.arange(len(t), device=knots.device)
            q_start = knots[rows, seg_k].to(device=work_device)
            q_end = knots[rows, seg_k + 1].to(device=work_device)
            scale = action_scale.to(device=work_device, dtype=knots.dtype)
            lo_phys, hi_phys = self._bounds(knots.dtype, work_device)
            lo, hi = lo_phys / scale, hi_phys / scale
            x_lin = torch.clamp((1.0 - s) * q_start + s * q_end, lo, hi)
            tol = PATH_PROJECTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
            x_t, _, j_tilde = self._restore(x_lin, scale, lo, hi, tol=tol, max_iters=EVAL_RESTORE_ITERS)
            v_raw = float(segments) * (q_end - q_start)
            target_velocity = self._project_tangent_cone_from(x_t, j_tilde, v_raw, lo, hi)
            return (
                x_t.to(device=out_device),
                target_velocity.to(device=out_device),
                self._projector_from(j_tilde.to(device=out_device)),
            )


def build_manifold_for_system(simulator: TripleIntegratorBase) -> EmbeddedManifold:
    """Build the embedded constraint manifold for ``simulator`` (surface manifold if attached, else Euclidean)."""
    if simulator.surface is None:
        return EuclideanManifold()
    return SurfaceConstraintManifold(
        simulator.model,
        simulator.tcp_id,
        simulator.surface,
        simulator.state_lower_bounds[: simulator.n],
        simulator.state_upper_bounds[: simulator.n],
    )
