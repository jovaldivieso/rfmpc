"""Metric SQP projector and feasibility restorer for obstacle-, body-, box-, and surface-constrained manifolds."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import cho_factor
import torch

from learning.manifolds.manifold_restorer import BoundsFn, ConstraintEvalFn, PROJECTION_MAX_STEP
from learning.manifolds.embedded_manifold import RETRACTION_TOL
from learning.manifolds.manifold_tangent_projector import assemble_block_jacobian, to_cpu_float64
from learning.manifolds.metric_qp_solver import solve_metric_equality_inequality_qp
from learning.manifolds.obstacle_clearance_model import (
    CLEARANCE_SCREEN_MARGIN,
    CLEARANCE_SLACK_PENALTY,
    ObstacleClearanceModel,
)
from learning.manifolds.trajectory_metric import TrajectoryMetric

OBSTACLE_CLEARANCE_TOL = 1e-4  # [m] acceptable residual penetration after retraction/projection
SQP_ACTIVE_MARGIN = 0.02  # [m] clearance margin below which obstacle/body rows enter the SQP subproblem
SQP_BOX_MARGIN = 0.05  # [rad] margin inside joint limits included in the SQP subproblem
OBSTACLE_RESTORE_ITERS = 30  # maximum SQP feasibility restoration iterations
OBSTACLE_PROJECTION_ITERS = 25  # maximum SQP closest-point projection iterations
SQP_STEP_STAGNATION_TOL = 1e-11  # normalized infinity-norm step below which an accepted SQP step stops early
MERIT_EQ_WEIGHT = 100.0  # l1 merit penalty on equality residuals h(y)
MERIT_CLEAR_WEIGHT = 200.0  # l1 merit penalty on negative obstacle/body clearances
MERIT_BOX_WEIGHT = 200.0  # l1 merit penalty on box violations
MERIT_HALVINGS = 10  # maximum line-search backtracking steps in SQP restoration and projection


class ObstacleSqpProjector:
    """Metric SQP closest-point projector and feasibility restorer over batches of obstacle-violating items."""

    def __init__(
        self,
        constraint_and_jacobian: ConstraintEvalFn,
        clearance_model: ObstacleClearanceModel,
        bounds_fn: BoundsFn,
        metric: TrajectoryMetric,
    ) -> None:
        self._constraint_and_jacobian = constraint_and_jacobian
        self._clearance_model = clearance_model
        self._bounds = bounds_fn
        self._metric = metric

    def uses_coupled_items(self, q_norm: torch.Tensor, *, min_ndim: int) -> bool:
        return self._metric.is_temporally_coupled and q_norm.ndim >= min_ndim and q_norm.shape[-2] > 1

    def compute_item_metrics(
        self, q_items: torch.Tensor, scale_64: torch.Tensor, coupled: bool
    ) -> list[np.ndarray | None]:
        """Compute per-item float64 metric matrices ``G(x)`` (``None`` when Euclidean)."""
        if self._metric.is_euclidean:
            return [None] * len(q_items)
        metric_in = q_items.unsqueeze(-2) if (not coupled and self._metric.is_temporally_coupled) else q_items
        g_t = self._metric.compute_metric_matrix(metric_in, scale_64)
        g_np = g_t.detach().cpu().numpy().astype(np.float64)
        return [g_np[idx] for idx in range(len(q_items))]

    @staticmethod
    def _cap_step_by_config(dy: np.ndarray, scale_np: np.ndarray, n: int) -> np.ndarray:
        dy_cfg = (dy.reshape(-1, n) * scale_np).reshape(-1, n)
        max_cfg_norm = max(float(np.linalg.norm(dy_cfg, axis=-1).max()), 1e-12)
        if max_cfg_norm <= PROJECTION_MAX_STEP:
            return dy
        return dy * (PROJECTION_MAX_STEP / max_cfg_norm)

    def _eval_batch_state(
        self, y_batch: np.ndarray, scale_np: np.ndarray, scale_64: torch.Tensor, coupled: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_t = torch.from_numpy(y_batch).to(dtype=torch.float64)
        h_t, j_h_t = self._constraint_and_jacobian(y_t * scale_64)
        j_tilde = j_h_t * scale_64
        j_eff = assemble_block_jacobian(j_tilde) if coupled else j_tilde
        g_clr, a_clr = self._clearance_model.compute_clearance_and_jacobian(
            y_batch * scale_np, screen_margin=CLEARANCE_SCREEN_MARGIN
        )
        return h_t.numpy().reshape(len(y_batch), -1), j_eff.numpy(), g_clr, a_clr

    def _eval_batch_values(
        self, y_batch: np.ndarray, scale_np: np.ndarray, scale_64: torch.Tensor, *, screen_margin: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        y_t = torch.from_numpy(y_batch).to(dtype=torch.float64)
        h_t, _ = self._constraint_and_jacobian(y_t * scale_64)
        g_clr = self._clearance_model.compute_clearances(
            (y_batch * scale_np).reshape(-1, y_batch.shape[-1]), screen_margin=screen_margin
        )
        g_view = g_clr.reshape(len(y_batch), y_batch.shape[1], -1) if y_batch.ndim == 3 else g_clr
        return h_t.numpy().reshape(len(y_batch), -1), g_view

    @staticmethod
    def _quad_cost(y_flat: np.ndarray, x_tgt_flat: np.ndarray | None, g_mat: np.ndarray | None) -> float:
        if x_tgt_flat is None:
            return 0.0
        diff = y_flat - x_tgt_flat
        return 0.5 * float(diff @ diff if g_mat is None else diff @ (g_mat @ diff))

    @classmethod
    def _l1_merit(
        cls,
        y_flat: np.ndarray,
        x_tgt_flat: np.ndarray | None,
        g_mat: np.ndarray | None,
        h_vec: np.ndarray,
        g_clr: np.ndarray,
        lo_flat: np.ndarray,
        hi_flat: np.ndarray,
    ) -> float:
        cost = cls._quad_cost(y_flat, x_tgt_flat, g_mat)
        eq_pen = MERIT_EQ_WEIGHT * float(np.abs(h_vec).sum())
        clr_pen = MERIT_CLEAR_WEIGHT * float(np.maximum(0.0, -g_clr).sum())
        box_pen = MERIT_BOX_WEIGHT * float(
            np.maximum(0.0, lo_flat - y_flat).sum() + np.maximum(0.0, y_flat - hi_flat).sum()
        )
        return cost + eq_pen + clr_pen + box_pen

    @classmethod
    def _is_trial_accepted(
        cls,
        y_flat_cand: np.ndarray,
        x_tgt_flat: np.ndarray | None,
        g_mat: np.ndarray | None,
        h_cand: np.ndarray,
        g_cand: np.ndarray,
        lo_item: np.ndarray,
        hi_item: np.ndarray,
        phi_cur: float,
        cost_cur: float,
        feas_h_tol: float,
    ) -> bool:
        if cls._l1_merit(y_flat_cand, x_tgt_flat, g_mat, h_cand, g_cand, lo_item, hi_item) < phi_cur:
            return True
        if x_tgt_flat is not None:
            h_inf_cand = float(np.abs(h_cand).max()) if len(h_cand) else 0.0
            min_clr_cand = float(g_cand.min()) if g_cand.size else 1.0
            if h_inf_cand < feas_h_tol and min_clr_cand >= -OBSTACLE_CLEARANCE_TOL:
                return cls._quad_cost(y_flat_cand, x_tgt_flat, g_mat) < cost_cur
        return False

    def _sqp_solve_batch(
        self,
        y_init: np.ndarray,
        x_target: np.ndarray | None,
        metrics: list[np.ndarray | None],
        scale_np: np.ndarray,
        scale_64: torch.Tensor,
        lo_norm: np.ndarray,
        hi_norm: np.ndarray,
        coupled: bool,
        tol: float,
        max_iters: int,
    ) -> np.ndarray:
        """Solve closest-point projection or feasibility restoration on ``M_obs`` via metric SQP with SOC.

        Problem (own derivation extending Chen & Lipman Eq. 27 with box and obstacle clearances):
            min_{y}  0.5 ||y - x_target||_{G(x_target)}^2  (or min step when ``x_target is None``)
            s.t.     h(y) = 0,  lo_norm <= y <= hi_norm,  g_clr(y) >= 0.

        Algorithm: pre-factorize fixed ``G``, batch constraint/clearance state and line-search value evaluations
        synchronously across all alive items per outer step (deferred Jacobians), solve the tiny per-item dual
        metric QP, and perform a value-only ``l1`` merit line search with pure-restoration Second-Order Correction
        (``d_des = 0``, Nocedal & Wright, *Numerical Optimization*, §18.4) reusing ``J_cur`` and active ``C_ineq``
        when the unit step fails merit decrease due to constraint curvature (Maratos effect). Accepts post-unit-step
        SOC or backtracked trials whenever the ``l1`` merit decreases or the trial satisfies the Fletcher & Leyffer
        feasible-band filter switching condition (§15.4: within ``max(tol, RETRACTION_TOL)`` and
        ``-OBSTACLE_CLEARANCE_TOL`` with strictly lower metric objective). Stops per item at KKT tolerance ``tol``,
        feasibility (when ``x_target is None``), stagnation, or ``max_iters``.
        """
        k_items = len(y_init)
        is_chunk = y_init.ndim == 3
        item_shape = y_init.shape[1:]
        horizon = y_init.shape[1] if is_chunk else 1
        n = y_init.shape[-1]
        lo_item = np.tile(lo_norm, horizon) if is_chunk else lo_norm
        hi_item = np.tile(hi_norm, horizon) if is_chunk else hi_norm
        box_margin = (SQP_BOX_MARGIN / scale_np).astype(np.float64)
        g_factors = [None if g is None else cho_factor(g, lower=True, check_finite=False) for g in metrics]
        feas_h_tol = max(tol, RETRACTION_TOL)

        y_cur = np.clip(y_init.copy(), lo_norm, hi_norm)
        x_tgt_flat = None if x_target is None else x_target.reshape(k_items, -1)
        zero_des = np.zeros(y_cur[0].size, dtype=np.float64)

        h_cur, j_cur, g_clr, a_clr = self._eval_batch_state(y_cur, scale_np, scale_64, coupled)
        alive = list(range(k_items))
        need_jac = False

        for _ in range(max_iters):
            if x_target is None:
                alive = [
                    idx
                    for idx in alive
                    if not (
                        (float(np.abs(h_cur[idx]).max()) if len(h_cur[idx]) else 0.0) < tol
                        and (float(g_clr[idx].min()) if g_clr[idx].size else 1.0) >= -OBSTACLE_CLEARANCE_TOL
                    )
                ]
                if not alive:
                    break

            if need_jac:
                _, j_sub, _, a_sub = self._eval_batch_state(y_cur[alive], scale_np, scale_64, coupled)
                j_cur[alive] = j_sub
                a_clr[alive] = a_sub

            step_records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], float, float]] = []
            for idx in alive:
                c_ineq, b_ineq, penalties, active_spec = self._clearance_model.build_item_inequalities(
                    y_cur[idx],
                    g_clr[idx],
                    a_clr[idx],
                    scale_np,
                    lo_norm,
                    hi_norm,
                    box_margin_norm=box_margin,
                    clearance_margin=SQP_ACTIVE_MARGIN,
                    rhs_mode="sqp",
                )
                y_flat = y_cur[idx].reshape(-1)
                tgt_flat = None if x_tgt_flat is None else x_tgt_flat[idx]
                d_des = zero_des if tgt_flat is None else (tgt_flat - y_flat)
                dy = solve_metric_equality_inequality_qp(
                    metrics[idx], j_cur[idx], h_cur[idx], d_des, c_ineq, b_ineq, penalties, g_factor=g_factors[idx]
                )
                dy = self._cap_step_by_config(dy, scale_np, n)
                if x_target is not None:
                    h_inf = float(np.abs(h_cur[idx]).max()) if len(h_cur[idx]) else 0.0
                    min_clr = float(g_clr[idx].min()) if g_clr[idx].size else 1.0
                    if float(np.abs(dy).max()) < tol and h_inf < feas_h_tol and min_clr >= -OBSTACLE_CLEARANCE_TOL:
                        continue
                phi_cur = self._l1_merit(y_flat, tgt_flat, metrics[idx], h_cur[idx], g_clr[idx], lo_item, hi_item)
                cost_cur = self._quad_cost(y_flat, tgt_flat, metrics[idx])
                step_records.append((idx, dy, c_ineq, penalties, active_spec, phi_cur, cost_cur))
            if not step_records:
                break

            y_full = np.stack(
                [np.clip((y_cur[r[0]].reshape(-1) + r[1]).reshape(item_shape), lo_norm, hi_norm) for r in step_records]
            )
            h_full, g_full = self._eval_batch_values(y_full, scale_np, scale_64, screen_margin=None)

            accepted_vals: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            soc_cands: list[tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], float, float], np.ndarray]] = []
            halving_recs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], float, float]] = []

            for pos, rec in enumerate(step_records):
                idx, _, c_ineq, _, _, phi_cur, _ = rec
                tgt_flat = None if x_tgt_flat is None else x_tgt_flat[idx]
                if self._l1_merit(y_full[pos].reshape(-1), tgt_flat, metrics[idx], h_full[pos], g_full[pos], lo_item, hi_item) < phi_cur:
                    accepted_vals[idx] = (y_full[pos], h_full[pos], g_full[pos])
                elif len(h_cur[idx]) > 0 or len(c_ineq) > 0:
                    y_full_flat = y_full[pos].reshape(-1)
                    b_soc = self._clearance_model.build_soc_rhs(rec[4], y_full_flat, g_full[pos], lo_item, hi_item)
                    d_corr = solve_metric_equality_inequality_qp(
                        metrics[idx], j_cur[idx], h_full[pos], zero_des, c_ineq, b_soc, rec[3], g_factor=g_factors[idx]
                    )
                    d_corr = self._cap_step_by_config(d_corr, scale_np, n)
                    soc_cands.append((rec, np.clip((y_full_flat + d_corr).reshape(item_shape), lo_norm, hi_norm)))
                else:
                    halving_recs.append(rec)

            if soc_cands:
                y_soc = np.stack([cand for _, cand in soc_cands])
                h_soc, g_soc = self._eval_batch_values(y_soc, scale_np, scale_64, screen_margin=CLEARANCE_SCREEN_MARGIN)
                for pos, (rec, cand) in enumerate(soc_cands):
                    idx, _, _, _, _, phi_cur, cost_cur = rec
                    tgt_flat = None if x_tgt_flat is None else x_tgt_flat[idx]
                    if self._is_trial_accepted(
                        cand.reshape(-1), tgt_flat, metrics[idx], h_soc[pos], g_soc[pos], lo_item, hi_item, phi_cur, cost_cur, feas_h_tol
                    ):
                        accepted_vals[idx] = (cand, h_soc[pos], g_soc[pos])
                    else:
                        halving_recs.append(rec)

            alpha = 0.5
            for _ in range(MERIT_HALVINGS - 1):
                if not halving_recs:
                    break
                y_cand = np.stack(
                    [np.clip((y_cur[r[0]].reshape(-1) + alpha * r[1]).reshape(item_shape), lo_norm, hi_norm) for r in halving_recs]
                )
                h_cand, g_cand = self._eval_batch_values(y_cand, scale_np, scale_64, screen_margin=CLEARANCE_SCREEN_MARGIN)
                next_halving = []
                for pos, rec in enumerate(halving_recs):
                    idx, _, _, _, _, phi_cur, cost_cur = rec
                    tgt_flat = None if x_tgt_flat is None else x_tgt_flat[idx]
                    if self._is_trial_accepted(
                        y_cand[pos].reshape(-1), tgt_flat, metrics[idx], h_cand[pos], g_cand[pos], lo_item, hi_item, phi_cur, cost_cur, feas_h_tol
                    ):
                        accepted_vals[idx] = (y_cand[pos], h_cand[pos], g_cand[pos])
                    else:
                        next_halving.append(rec)
                halving_recs = next_halving
                alpha *= 0.5

            next_alive: list[int] = []
            for rec in step_records:
                idx = rec[0]
                if idx not in accepted_vals:
                    continue
                y_next, h_next, g_next = accepted_vals[idx]
                step_moved = float(np.abs(y_next - y_cur[idx]).max())
                y_cur[idx], h_cur[idx], g_clr[idx] = y_next, h_next, g_next
                if step_moved >= SQP_STEP_STAGNATION_TOL:
                    next_alive.append(idx)
            alive = next_alive
            if not alive:
                break
            need_jac = True
        return y_cur

    def solve_over_items_with_screen(
        self,
        q_norm: torch.Tensor,
        position_scale: torch.Tensor,
        base_out: torch.Tensor,
        *,
        with_target: bool,
        tol: float,
        max_iters: int,
    ) -> tuple[torch.Tensor, np.ndarray, bool]:
        """Screen ``base_out`` and solve SQP on violating items, returning ``(out_64_cpu, g_screen, modified)``."""
        base_64 = to_cpu_float64(base_out)
        scale_64 = to_cpu_float64(position_scale)
        scale_np = scale_64.numpy()
        g_screen = self._clearance_model.compute_clearances(
            (base_64.numpy() * scale_np).reshape(-1, q_norm.shape[-1]), screen_margin=CLEARANCE_SCREEN_MARGIN
        )
        if g_screen.shape[1] == 0 or float(g_screen.min()) >= -OBSTACLE_CLEARANCE_TOL:
            return base_64, g_screen, False

        coupled = self.uses_coupled_items(base_64, min_ndim=3)
        n = base_64.shape[-1]
        horizon = base_64.shape[-2] if coupled else 1
        item_shape = (horizon, n) if coupled else (n,)

        base_items = base_64.reshape(-1, *item_shape)
        x_items = to_cpu_float64(q_norm).reshape(-1, *item_shape) if with_target else None
        g_item_view = g_screen.reshape(len(base_items), horizon, -1) if coupled else g_screen
        viol_idx = np.flatnonzero(g_item_view.min(axis=tuple(range(1, g_item_view.ndim))) < -OBSTACLE_CLEARANCE_TOL)
        if len(viol_idx) == 0:
            return base_64, g_screen, False

        init_viol = base_items[viol_idx]
        restore_metrics: list[np.ndarray | None] = []
        if with_target:
            assert x_items is not None
            restore_metrics = self.compute_item_metrics(init_viol, scale_64, coupled)
            tgt_viol = x_items[viol_idx]
            metrics = self.compute_item_metrics(tgt_viol, scale_64, coupled)
            tgt_np = tgt_viol.numpy()
        else:
            metrics = self.compute_item_metrics(init_viol, scale_64, coupled)
            tgt_np = None
        init_np = init_viol.numpy()

        lo_phys, hi_phys = self._bounds(torch.float64, scale_64.device)
        lo_np = (lo_phys / scale_64).numpy()
        hi_np = (hi_phys / scale_64).numpy()

        start_np = (
            self._sqp_solve_batch(
                init_np, None, restore_metrics, scale_np, scale_64, lo_np, hi_np, coupled, RETRACTION_TOL, OBSTACLE_RESTORE_ITERS
            )
            if with_target
            else init_np
        )
        sol_np = self._sqp_solve_batch(
            start_np, tgt_np, metrics, scale_np, scale_64, lo_np, hi_np, coupled, tol, max_iters
        )
        out_items = base_items.clone()
        out_items[viol_idx] = torch.from_numpy(sol_np)
        return out_items.view(q_norm.shape), g_screen, True

    def solve_over_items(
        self,
        q_norm: torch.Tensor,
        position_scale: torch.Tensor,
        base_out: torch.Tensor,
        *,
        with_target: bool,
        tol: float,
        max_iters: int,
    ) -> torch.Tensor:
        """Screen ``base_out`` for clearance violations and solve SQP restoration/projection on violating items."""
        out_64, _, modified = self.solve_over_items_with_screen(
            q_norm, position_scale, base_out, with_target=with_target, tol=tol, max_iters=max_iters
        )
        if not modified and base_out.device == q_norm.device and base_out.dtype == q_norm.dtype:
            return base_out
        return out_64.to(dtype=q_norm.dtype, device=q_norm.device)

    def project_local_polytope(
        self,
        q_trial_sub: torch.Tensor,
        hit_bound_sub: torch.Tensor,
        g_nodes_sub: torch.Tensor | None,
        g_chol_sub: torch.Tensor | None,
        anchor_np: np.ndarray,
        g_ref_np: np.ndarray,
        a_ref_np: np.ndarray,
        scale_64: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        *,
        coupled: bool,
        horizon: int,
        d_dim: int,
        m_eff: int,
        margin: float,
        restore_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project trial knots onto ``h(y)=0`` and linearized local polytope ``P(anchor)`` via one metric QP + restore."""
        np_sub, interior_k = q_trial_sub.shape[0], q_trial_sub.shape[1]
        tail_shape = q_trial_sub.shape[2:]
        n = q_trial_sub.shape[-1]
        scale_np = scale_64.numpy()
        g_mat_arg = None if g_nodes_sub is None else g_nodes_sub.reshape(-1, d_dim, d_dim)
        g_chol_arg = None if g_chol_sub is None else g_chol_sub.reshape(-1, d_dim, d_dim)
        y_b, h_b, j_b = restore_fn(
            q_trial_sub.reshape(-1, *tail_shape),
            scale_64,
            lo,
            hi,
            held=hit_bound_sub.reshape(-1, *tail_shape),
            fixed_g_mat=g_mat_arg,
            fixed_g_chol=g_chol_arg,
        )
        y_np = y_b.view(np_sub, interior_k, *tail_shape).numpy()
        g_lin = g_ref_np + np.einsum(
            "bkhpn,bkhn->bkhp" if coupled else "bkpn,bkn->bkp", a_ref_np, (y_np - anchor_np) * scale_np
        )
        need_fix = g_lin.min(axis=(-2, -1) if coupled else -1) < -OBSTACLE_CLEARANCE_TOL
        if not bool(need_fix.any()):
            return y_b, h_b, j_b

        j_np = (assemble_block_jacobian(j_b) if coupled else j_b).view(np_sub, interior_k, m_eff, d_dim).numpy()
        h_np = h_b.view(np_sub, interior_k, m_eff).numpy()
        gn_np = None if g_nodes_sub is None else g_nodes_sub.numpy()
        gc_np = None if g_chol_sub is None else g_chol_sub.numpy()
        zero_d = np.zeros(d_dim, dtype=np.float64)
        lo_flat = np.tile(lo.numpy(), horizon) if coupled else lo.numpy()
        hi_flat = np.tile(hi.numpy(), horizon) if coupled else hi.numpy()

        for bi, ki in np.argwhere(need_fix):
            rows_c: list[np.ndarray] = []
            rhs_b: list[float] = []
            if coupled:
                for hi_idx in range(horizon):
                    for p_idx in np.flatnonzero((g_ref_np[bi, ki, hi_idx] <= margin) | (g_lin[bi, ki, hi_idx] < 0.0)):
                        row = np.zeros(d_dim, dtype=np.float64)
                        row[hi_idx * n : (hi_idx + 1) * n] = a_ref_np[bi, ki, hi_idx, p_idx] * scale_np
                        rows_c.append(row)
                        rhs_b.append(float(-g_lin[bi, ki, hi_idx, p_idx]))
            else:
                for p_idx in np.flatnonzero((g_ref_np[bi, ki] <= margin) | (g_lin[bi, ki] < 0.0)):
                    rows_c.append(a_ref_np[bi, ki, p_idx] * scale_np)
                    rhs_b.append(float(-g_lin[bi, ki, p_idx]))
            if rows_c:
                dy = solve_metric_equality_inequality_qp(
                    None if gn_np is None else gn_np[bi, ki],
                    j_np[bi, ki],
                    h_np[bi, ki],
                    zero_d,
                    np.stack(rows_c),
                    np.asarray(rhs_b, dtype=np.float64),
                    CLEARANCE_SLACK_PENALTY,
                    g_factor=None if gc_np is None else (gc_np[bi, ki], True),
                )
                y_np[bi, ki] = np.clip(y_np[bi, ki].reshape(-1) + dy, lo_flat, hi_flat).reshape(tail_shape)
        return restore_fn(
            torch.from_numpy(y_np).reshape(-1, *tail_shape),
            scale_64,
            lo,
            hi,
            fixed_g_mat=g_mat_arg,
            fixed_g_chol=g_chol_arg,
        )
