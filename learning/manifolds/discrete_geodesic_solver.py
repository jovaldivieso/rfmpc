"""Discrete variational Riemannian geodesic solver and evaluator on embedded manifolds."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from learning.manifolds.closest_point_projector import BoundsFn, ClosestPointProjector, ConstraintEvalFn
from learning.manifolds.manifold_tangent_projector import (
    ManifoldTangentProjector,
    compute_box_step_limit,
    to_cpu_float64,
)

PATH_PROJECTION_TOL = 1e-7  # per-step projection tolerance inside discrete geodesic refinement
GEODESIC_SEGMENTS = 8  # discrete geodesic segments (power of 2 for dyadic midpoint initialization)
SAFE_GEODESIC_SUBSEGMENTS = 2  # geodesic sub-segments per safe path segment (power of 2)
GEODESIC_MAX_ITERS = 24  # maximum Riemannian tangent-cone gradient iterations per discrete geodesic
GEODESIC_TOL = 2e-3  # relative tangent-cone gradient stopping tolerance for discrete geodesics
GEODESIC_CHORD_FLOOR = 1e-4  # minimum chord norm for relative geodesic gradient stopping
GEODESIC_INIT_STEP = 0.5  # initial adaptive step size (exact Jacobi step in flat space)
GEODESIC_STEP_GROWTH = 1.25  # step-size growth factor on accepted monotone geodesic steps
GEODESIC_MAX_STEP = 0.85  # upper cap on adaptive geodesic step size
GEODESIC_MIN_STEP = 1e-3  # lower floor on adaptive geodesic step size before stopping backtracking
GEODESIC_ENERGY_EPS = 1e-12  # float64 tolerance for monotone energy acceptance
GEODESIC_ARMIJO = 1e-4  # Armijo sufficient-decrease coefficient evaluated on actual displaced step
GEODESIC_FEASIBILITY_FACTOR = 10.0  # allowed multiplier over PATH_PROJECTION_TOL during trial restoration
EVAL_RESTORE_ITERS = 8  # Gauss-Newton restoration iterations when evaluating a geodesic segment at continuous t
EVAL_RESTORE_TOL_F32 = 1e-4  # float32 restoration tolerance during evaluate_geodesic on training devices


class DiscreteGeodesicSolver:
    """Discrete variational geodesic solver minimizing curve energy on ``M`` (Chen & Lipman, ICLR 2024, Sec. 3.1)."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        tangent_projector: ManifoldTangentProjector,
        closest_point_projector: ClosestPointProjector,
        bounds_fn: BoundsFn,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._tangent_projector = tangent_projector
        self._closest_point = closest_point_projector
        self._bounds = bounds_fn

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "geodesic_segments": GEODESIC_SEGMENTS,
            "safe_geodesic_subsegments": SAFE_GEODESIC_SUBSEGMENTS,
            "geodesic_max_iters": GEODESIC_MAX_ITERS,
            "geodesic_tol": GEODESIC_TOL,
            "geodesic_armijo": GEODESIC_ARMIJO,
            "path_projection_tol": PATH_PROJECTION_TOL,
        }

    def solve_geodesic(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor, segments: int
    ) -> torch.Tensor:
        """Discrete Riemannian geodesic minimizing curve energy on ``M``:
        ``min_{q_1,...,q_{M-1} in M}  E(q) = (M / 2) sum_{k=0}^{M-1} ||q_{k+1} - q_k||^2`` with ``q_0 = x_0, q_M = x_1``
        (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10 & App. G.2; discrete variational geodesic, own derivation), mapping
        normalized configurations ``(..., n)`` to ``(..., segments + 1, n)`` where ``segments`` is a power of 2.

        Note: ``-nabla_{q_k} E(q) = M (q_{k-1} + q_{k+1} - 2 q_k)``; the factor ``M`` is absorbed into the normalized
        adaptive step size ``eta`` so ``eta = 0.5`` corresponds to the exact Jacobi midpoint update in flat space.

        Algorithm: recursive dyadic midpoint initialization via ``restore``, followed by adaptive-step Riemannian
        tangent-cone gradient descent on ``M`` using per-knot step-to-boundary blocking (``compute_box_step_limit``),
        bound-held restore, Armijo-like sufficient decrease evaluated on the actual displaced step (Bertsekas, 1982, Eq. 7b), 
        and active-curve early stopping once the tangent-cone discrete Laplacian infinity norm falls below
        ``GEODESIC_TOL * chord`` or step size shrinks below ``GEODESIC_MIN_STEP`` (up to ``GEODESIC_MAX_ITERS``)."""
        if segments < 1 or (segments & (segments - 1)) != 0:
            raise ValueError(f"'segments' must be a positive power of 2, got {segments}.")
        orig_shape = x_0.shape
        n = orig_shape[-1]
        if segments == 1:
            return torch.stack([x_0, x_1], dim=-2)

        scale_64 = to_cpu_float64(position_scale)
        lo_phys, hi_phys = self._bounds(torch.float64, scale_64.device)
        lo, hi = lo_phys / scale_64, hi_phys / scale_64
        x_0_flat = to_cpu_float64(x_0).reshape(-1, n)
        x_1_flat = to_cpu_float64(x_1).reshape(-1, n)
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
            mids, _, _ = self._closest_point.restore(
                torch.clamp(0.5 * (left + right), lo, hi),
                scale_64,
                lo,
                hi,
                tol=PATH_PROJECTION_TOL,
            )
            knots[:, mids_idx] = mids
            stride = half

        q_int = knots[:, 1:segments].clone()
        _, j_h = self._constraint_and_jacobian(q_int * scale_64)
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
            discrete_laplacian = full_q[:, :-2] + full_q[:, 2:] - 2.0 * q_a
            step_dir = self._tangent_projector.project_tangent_cone(q_a, j_a, discrete_laplacian, lo, hi)
            chord = torch.linalg.norm(x1_a - x0_a, dim=-1).clamp(min=GEODESIC_CHORD_FLOOR)
            converged = step_dir.abs().amax(dim=(1, 2)) < GEODESIC_TOL * chord
            if bool(converged.any()):
                alive[idx[converged]] = False
                keep = ~converged
                if not bool(keep.any()):
                    break
                idx = idx[keep]
                x0_a, x1_a, q_a = x0_a[keep], x1_a[keep], q_a[keep]
                discrete_laplacian = discrete_laplacian[keep]
                step_dir = step_dir[keep]
            alpha_k, hit_bound = compute_box_step_limit(
                q_a, step_dir, lo, hi, max_alpha=eta[idx].view(-1, 1, 1)
            )
            q_trial = torch.clamp(q_a + alpha_k * step_dir, lo, hi)
            q_cand, h_cand, j_cand = self._closest_point.restore(
                q_trial,
                scale_64,
                lo,
                hi,
                tol=PATH_PROJECTION_TOL,
                held=hit_bound,
            )
            e_cand = curve_energy(x0_a, q_cand, x1_a)
            feasible = h_cand.abs().amax(dim=(1, 2)) < PATH_PROJECTION_TOL * GEODESIC_FEASIBILITY_FACTOR
            lin_dec = float(segments) * (discrete_laplacian * (q_cand - q_a)).sum(dim=(1, 2)).clamp(min=0.0)
            accept = feasible & (e_cand <= e_cur[idx] - GEODESIC_ARMIJO * lin_dec + GEODESIC_ENERGY_EPS)
            if bool(accept.any()):
                acc_idx = idx[accept]
                q_int[acc_idx] = q_cand[accept]
                j_int[acc_idx] = j_cand[accept]
                e_cur[acc_idx] = e_cand[accept]
                was_blocked = hit_bound[accept].any(dim=(1, 2))
                eta[acc_idx] = torch.where(
                    was_blocked, eta[acc_idx], torch.clamp(eta[acc_idx] * GEODESIC_STEP_GROWTH, max=GEODESIC_MAX_STEP)
                )
            rej = ~accept
            if bool(rej.any()):
                rej_idx = idx[rej]
                eta[rej_idx] = eta[rej_idx] * 0.5
                alive[rej_idx[eta[rej_idx] < GEODESIC_MIN_STEP]] = False
        knots[:, 1:segments] = q_int
        return knots.view(*orig_shape[:-1], segments + 1, n).to(dtype=x_0.dtype, device=x_0.device)

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.solve_geodesic(x_0, x_1, position_scale, GEODESIC_SEGMENTS).movedim(-2, 1)

    def compute_geodesic_knots_along_path(
        self, projected_waypoints_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        sub = self.solve_geodesic(
            projected_waypoints_norm[:, :-1],
            projected_waypoints_norm[:, 1:],
            position_scale,
            SAFE_GEODESIC_SUBSEGMENTS,
        ).movedim(-2, 2)
        prefix = sub[:, :, :-1].reshape(projected_waypoints_norm.shape[0], -1, *projected_waypoints_norm.shape[2:])
        return torch.cat([prefix, projected_waypoints_norm[:, -1:]], dim=1)

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """Evaluate discrete geodesic ``knots (B, K + 1, ...)`` at continuous times ``t (B,)`` in ``[0, 1]``, returning
        ``(x_t, conditional_velocity, tangent_projector)`` on ``t.device``."""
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
        scale = position_scale.to(device=work_device, dtype=knots.dtype)
        lo_phys, hi_phys = self._bounds(knots.dtype, work_device)
        lo, hi = lo_phys / scale, hi_phys / scale
        x_lin = torch.clamp((1.0 - s) * q_start + s * q_end, lo, hi)
        tol = PATH_PROJECTION_TOL if knots.dtype == torch.float64 else EVAL_RESTORE_TOL_F32
        x_t, _, j_tilde = self._closest_point.restore(x_lin, scale, lo, hi, tol=tol, max_iters=EVAL_RESTORE_ITERS)
        v_raw = float(segments) * (q_end - q_start)
        conditional_velocity = self._tangent_projector.project_tangent_cone(x_t, j_tilde, v_raw, lo, hi)
        return (
            x_t.to(device=out_device),
            conditional_velocity.to(device=out_device),
            self._tangent_projector.build_projector(j_tilde.to(device=out_device)),
        )
