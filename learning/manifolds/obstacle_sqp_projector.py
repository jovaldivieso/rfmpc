"""Metric SQP projector and feasibility restorer for obstacle-, body-, box-, and surface-constrained manifolds."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor
import torch

from learning.manifolds.manifold_restorer import BoundsFn, ConstraintEvalFn, PROJECTION_MAX_STEP
from learning.manifolds.embedded_manifold import RETRACTION_TOL
from learning.manifolds.manifold_tangent_projector import assemble_block_jacobian, to_cpu_float64
from learning.manifolds.metric_qp_solver import solve_metric_equality_inequality_qp
from learning.manifolds.obstacle_clearance_model import ObstacleClearanceModel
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

    def _eval_item_state(
        self, y_norm: np.ndarray, scale_np: np.ndarray, scale_64: torch.Tensor, coupled: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_t = torch.from_numpy(y_norm).to(dtype=torch.float64)
        h_t, j_h_t = self._constraint_and_jacobian(y_t * scale_64)
        j_tilde = j_h_t * scale_64
        j_eff = assemble_block_jacobian(j_tilde.unsqueeze(0))[0] if coupled else j_tilde
        g_clr, a_clr = self._clearance_model.compute_clearance_and_jacobian(y_norm * scale_np)
        return h_t.numpy().reshape(-1), j_eff.numpy(), g_clr, a_clr

    def _eval_item_values(
        self, y_norm: np.ndarray, scale_np: np.ndarray, scale_64: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        is_chunk = y_norm.ndim == 2
        y_t = torch.from_numpy(y_norm).to(dtype=torch.float64)
        h_t, _ = self._constraint_and_jacobian(y_t * scale_64)
        g_clr = self._clearance_model.compute_clearances((y_norm * scale_np).reshape(-1, y_norm.shape[-1]))
        g_view = g_clr.reshape(y_norm.shape[0], -1) if is_chunk else g_clr[0]
        return h_t.numpy().reshape(-1), g_view

    @staticmethod
    def _l1_merit(
        y_flat: np.ndarray,
        x_tgt_flat: np.ndarray | None,
        g_mat: np.ndarray | None,
        h_vec: np.ndarray,
        g_clr: np.ndarray,
        lo_flat: np.ndarray,
        hi_flat: np.ndarray,
    ) -> float:
        cost = 0.0
        if x_tgt_flat is not None:
            diff = y_flat - x_tgt_flat
            cost = 0.5 * float(diff @ diff if g_mat is None else diff @ (g_mat @ diff))
        eq_pen = MERIT_EQ_WEIGHT * float(np.abs(h_vec).sum())
        clr_pen = MERIT_CLEAR_WEIGHT * float(np.maximum(0.0, -g_clr).sum())
        box_pen = MERIT_BOX_WEIGHT * float(
            np.maximum(0.0, lo_flat - y_flat).sum() + np.maximum(0.0, y_flat - hi_flat).sum()
        )
        return cost + eq_pen + clr_pen + box_pen

    def _sqp_solve_item(
        self,
        y_init: np.ndarray,
        x_target: np.ndarray | None,
        g_mat: np.ndarray | None,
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

        Algorithm: pre-factorize fixed ``G``, linearize constraints only once per outer step (deferred Jacobians),
        solve the dual metric QP, and perform a value-only ``l1`` merit line search with pure-restoration Second-Order
        Correction (``d_des = 0``, Nocedal & Wright, *Numerical Optimization*, §18.4) reusing ``J_cur`` and active
        ``C_ineq`` when the unit step fails merit decrease due to constraint curvature (Maratos effect). Accepts
        post-unit-step SOC or backtracked trials whenever the ``l1`` merit decreases or the trial satisfies the
        Fletcher & Leyffer feasible-band filter switching condition (§15.4: within ``max(tol, RETRACTION_TOL)``
        and ``-OBSTACLE_CLEARANCE_TOL`` with strictly lower metric objective). Stops at KKT tolerance ``tol``,
        feasibility (when ``x_target is None``), stagnation, or ``max_iters``.
        """
        is_chunk = y_init.ndim == 2
        n = y_init.shape[-1]
        horizon = y_init.shape[0] if is_chunk else 1
        lo_item = np.tile(lo_norm, horizon) if is_chunk else lo_norm
        hi_item = np.tile(hi_norm, horizon) if is_chunk else hi_norm
        box_margin = (SQP_BOX_MARGIN / scale_np).astype(np.float64)
        g_factor = None if g_mat is None else cho_factor(g_mat, lower=True, check_finite=False)
        feas_h_tol = max(tol, RETRACTION_TOL)

        y_cur = np.clip(y_init.copy(), lo_norm, hi_norm)
        x_tgt_flat = None if x_target is None else x_target.reshape(-1)
        zero_des = np.zeros_like(y_cur.reshape(-1))

        def compute_quad_cost(y_flat_cand: np.ndarray) -> float:
            if x_tgt_flat is None:
                return 0.0
            diff = y_flat_cand - x_tgt_flat
            return 0.5 * float(diff @ diff if g_mat is None else diff @ (g_mat @ diff))

        def is_trial_accepted(
            y_flat_cand: np.ndarray, h_cand: np.ndarray, g_cand: np.ndarray, phi_cur: float, cost_cur: float
        ) -> bool:
            if self._l1_merit(y_flat_cand, x_tgt_flat, g_mat, h_cand, g_cand, lo_item, hi_item) < phi_cur:
                return True
            if x_tgt_flat is not None:
                h_inf_cand = float(np.abs(h_cand).max()) if len(h_cand) else 0.0
                min_clr_cand = float(g_cand.min()) if g_cand.size else 1.0
                if h_inf_cand < feas_h_tol and min_clr_cand >= -OBSTACLE_CLEARANCE_TOL:
                    return compute_quad_cost(y_flat_cand) < cost_cur
            return False

        h_cur, j_cur, g_clr, a_clr = self._eval_item_state(y_cur, scale_np, scale_64, coupled)
        need_jac = False

        for _ in range(max_iters):
            h_inf = float(np.abs(h_cur).max()) if len(h_cur) else 0.0
            min_clr = float(g_clr.min()) if g_clr.size else 1.0
            if x_target is None and h_inf < tol and min_clr >= -OBSTACLE_CLEARANCE_TOL:
                break

            if need_jac:
                _, j_cur, _, a_clr = self._eval_item_state(y_cur, scale_np, scale_64, coupled)

            c_ineq, b_ineq, penalties, active_spec = self._clearance_model.build_item_inequalities(
                y_cur,
                g_clr,
                a_clr,
                scale_np,
                lo_norm,
                hi_norm,
                box_margin_norm=box_margin,
                clearance_margin=SQP_ACTIVE_MARGIN,
                rhs_mode="sqp",
            )
            y_flat = y_cur.reshape(-1)
            d_des = zero_des if x_tgt_flat is None else (x_tgt_flat - y_flat)
            dy = solve_metric_equality_inequality_qp(
                g_mat, j_cur, h_cur, d_des, c_ineq, b_ineq, penalties, g_factor=g_factor
            )
            dy = self._cap_step_by_config(dy, scale_np, n)

            step_inf = float(np.abs(dy).max())
            if x_target is not None and step_inf < tol and h_inf < feas_h_tol and min_clr >= -OBSTACLE_CLEARANCE_TOL:
                break

            phi_cur = self._l1_merit(y_flat, x_tgt_flat, g_mat, h_cur, g_clr, lo_item, hi_item)
            cost_cur = compute_quad_cost(y_flat)
            accepted = False
            y_next = y_cur
            h_next = h_cur
            g_next = g_clr

            y_full = np.clip((y_flat + dy).reshape(y_cur.shape), lo_norm, hi_norm)
            h_full, g_full = self._eval_item_values(y_full, scale_np, scale_64)
            if self._l1_merit(y_full.reshape(-1), x_tgt_flat, g_mat, h_full, g_full, lo_item, hi_item) < phi_cur:
                y_next, h_next, g_next, accepted = y_full, h_full, g_full, True
            else:
                if len(h_cur) > 0 or len(c_ineq) > 0:
                    y_full_flat = y_full.reshape(-1)
                    b_soc = self._clearance_model.build_soc_rhs(active_spec, y_full_flat, g_full, lo_item, hi_item)
                    d_corr = solve_metric_equality_inequality_qp(
                        g_mat, j_cur, h_full, zero_des, c_ineq, b_soc, penalties, g_factor=g_factor
                    )
                    d_corr = self._cap_step_by_config(d_corr, scale_np, n)
                    y_soc = np.clip((y_full_flat + d_corr).reshape(y_cur.shape), lo_norm, hi_norm)
                    h_soc, g_soc = self._eval_item_values(y_soc, scale_np, scale_64)
                    if is_trial_accepted(y_soc.reshape(-1), h_soc, g_soc, phi_cur, cost_cur):
                        y_next, h_next, g_next, accepted = y_soc, h_soc, g_soc, True

                if not accepted:
                    alpha = 0.5
                    for _ in range(MERIT_HALVINGS - 1):
                        y_cand = np.clip((y_flat + alpha * dy).reshape(y_cur.shape), lo_norm, hi_norm)
                        h_cand, g_cand = self._eval_item_values(y_cand, scale_np, scale_64)
                        if is_trial_accepted(y_cand.reshape(-1), h_cand, g_cand, phi_cur, cost_cur):
                            y_next, h_next, g_next, accepted = y_cand, h_cand, g_cand, True
                            break
                        alpha *= 0.5

            if not accepted:
                break
            step_moved = float(np.abs(y_next - y_cur).max())
            y_cur, h_cur, g_clr = y_next, h_next, g_next
            need_jac = True
            if step_moved < SQP_STEP_STAGNATION_TOL:
                break
        return y_cur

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
        base_64 = to_cpu_float64(base_out)
        scale_64 = to_cpu_float64(position_scale)
        scale_np = scale_64.numpy()
        g_screen = self._clearance_model.compute_clearances((base_64.numpy() * scale_np).reshape(-1, q_norm.shape[-1]))
        if g_screen.shape[1] == 0 or float(g_screen.min()) >= -OBSTACLE_CLEARANCE_TOL:
            return base_out

        coupled = self.uses_coupled_items(base_64, min_ndim=3)
        n = base_64.shape[-1]
        horizon = base_64.shape[-2] if coupled else 1
        item_shape = (horizon, n) if coupled else (n,)

        base_items = base_64.reshape(-1, *item_shape)
        x_items = to_cpu_float64(q_norm).reshape(-1, *item_shape) if with_target else None
        g_item_view = g_screen.reshape(len(base_items), horizon, -1) if coupled else g_screen
        viol_idx = np.flatnonzero(g_item_view.min(axis=tuple(range(1, g_item_view.ndim))) < -OBSTACLE_CLEARANCE_TOL)
        if len(viol_idx) == 0:
            return base_out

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

        out_items = base_items.clone()
        for local_i, global_i in enumerate(viol_idx):
            # Start projection from an obstacle-feasible restoration when base projection violated clearances.
            start_y = (
                self._sqp_solve_item(
                    init_np[local_i],
                    None,
                    restore_metrics[local_i],
                    scale_np,
                    scale_64,
                    lo_np,
                    hi_np,
                    coupled,
                    RETRACTION_TOL,
                    OBSTACLE_RESTORE_ITERS,
                )
                if with_target
                else init_np[local_i]
            )
            sol = self._sqp_solve_item(
                start_y,
                None if tgt_np is None else tgt_np[local_i],
                metrics[local_i],
                scale_np,
                scale_64,
                lo_np,
                hi_np,
                coupled,
                tol,
                max_iters,
            )
            out_items[global_i] = torch.from_numpy(sol)
        return out_items.view(q_norm.shape).to(dtype=q_norm.dtype, device=q_norm.device)
