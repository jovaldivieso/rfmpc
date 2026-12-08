"""Obstacle- and arm-body-constrained surface manifold for hard-aligned Riemannian flow matching (Extreme B ablation)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls
import torch

from learning.manifolds.closest_point_projector import PROJECTION_MAX_STEP, PROJECTION_TOL
from learning.manifolds.embedded_manifold import RETRACTION_TOL, RFM_BASE_NOISE_STD, EmbeddedManifold
from learning.manifolds.manifold_tangent_projector import (
    FLOAT32_BOUND_EPS,
    MANIFOLD_DAMPING,
    PROJECTION_BOUND_EPS,
    assemble_block_jacobian,
    to_cpu_float64,
)
from learning.manifolds.surface_constraint_manifold import SurfaceConstraintManifold
from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

SPHERE_EVAL_CHUNK = 64  # fixed chunk size bounding CasADi sphere-map compilations
CLEARANCE_DIST_FLOOR = 1e-9  # [m] avoids division by zero at exact center overlap
TANGENT_CLEARANCE_EPS_F64 = 1e-4  # [m] clearance threshold activating obstacle tangent-cone rows in float64
TANGENT_CLEARANCE_EPS_F32 = 1e-3  # [m] clearance threshold activating obstacle tangent-cone rows in float32
OBSTACLE_CLEARANCE_TOL = 1e-4  # [m] acceptable residual penetration after retraction/projection
SQP_ACTIVE_MARGIN = 0.02  # [m] clearance margin below which obstacle/body rows enter the SQP subproblem
SQP_BOX_MARGIN = 0.05  # [rad] margin inside joint limits included in the SQP subproblem
OBSTACLE_RESTORE_ITERS = 30  # maximum SQP feasibility restoration iterations
OBSTACLE_PROJECTION_ITERS = 25  # maximum SQP closest-point projection iterations
OBSTACLE_GEODESIC_ITERS = 24  # maximum projected gradient iterations for obstacle-free geodesic refinement
OBSTACLE_GEODESIC_ARMIJO = 1e-4  # Armijo sufficient-decrease coefficient evaluated on displaced knot steps
OBSTACLE_GEODESIC_HALVINGS = 8  # backtracking halvings for obstacle-free geodesic line search
OBSTACLE_GEODESIC_INIT_STEP = 0.5  # initial step size for geodesic gradient descent
OBSTACLE_GEODESIC_MAX_STEP = 0.85  # maximum step size when line search accepts at first try
OBSTACLE_GEODESIC_GROW = 1.25  # step growth multiplier after unhalved acceptance
OBSTACLE_GEODESIC_FEAS_TOL = 1e-5  # maximum surface equality residual accepted along geodesic trial steps
BOX_SLACK_PENALTY = 1e8  # quadratic slack penalty on box bounds inside SQP subproblems
CLEARANCE_SLACK_PENALTY = 1e6  # quadratic slack penalty on obstacle/body clearances inside SQP subproblems
CONE_SLACK_PENALTY = 1e10  # quadratic slack penalty ensuring tangent-cone QP feasibility when rows conflict
MERIT_EQ_WEIGHT = 100.0  # l1 merit penalty on equality residuals h(y)
MERIT_CLEAR_WEIGHT = 200.0  # l1 merit penalty on negative obstacle/body clearances
MERIT_BOX_WEIGHT = 200.0  # l1 merit penalty on box violations
MERIT_HALVINGS = 10  # maximum line-search backtracking steps in SQP restoration and projection
QP_DUAL_JITTER = 1e-12  # initial dual Hessian regularization before escalating
QP_DUAL_ACTIVE_TOL = 1e-12  # primal inequality tolerance for bypassing the dual NNLS solve


def solve_metric_equality_inequality_qp(
    g_mat: np.ndarray | None,
    j_tilde: np.ndarray,
    h_rhs: np.ndarray,
    d_des: np.ndarray,
    c_ineq: np.ndarray,
    b_ineq: np.ndarray,
    slack_penalties: np.ndarray | float,
) -> np.ndarray:
    """Solve the equality- and soft-inequality-constrained metric QP via exact Lagrangian dual NNLS reduction.

    Problem (own derivation):
        min_{dy, s >= 0}  0.5 (dy - d_des)^T G (dy - d_des) + 0.5 sum_k rho_k s_k^2
        s.t.              J dy = -h_rhs,    C dy + s >= b_ineq.

    Method: solve the equality-constrained subproblem ``dy_0 = d_des - G^{-1} J^T Gamma^{-1} (h_rhs + J d_des)``
    with iterative refinement on damped ``Gamma = J G^{-1} J^T + MANIFOLD_DAMPING I``. If ``C dy_0 >= b_ineq``,
    return ``dy_0`` immediately. Otherwise reduce to the dual QP ``min_{mu >= 0} 0.5 mu^T Q mu + r^T mu`` with
    ``Q = C P_J^G G^{-1} C^T + diag(1 / rho)`` and ``r = C dy_0 - b_ineq``, solved via Cholesky factorization
    followed by exact Lawson-Hanson NNLS (``scipy.optimize.nnls``).
    """
    d_dim = len(d_des)
    m_eff = len(h_rhs)

    def apply_g_inv(rhs: np.ndarray) -> np.ndarray:
        if g_mat is None:
            return rhs
        return cho_solve(g_factor, rhs)

    if g_mat is not None:
        g_factor = cho_factor(g_mat, lower=True, check_finite=False)

    if m_eff > 0:
        g_inv_jt = apply_g_inv(j_tilde.T)
        gram = j_tilde @ g_inv_jt + MANIFOLD_DAMPING * np.eye(m_eff, dtype=np.float64)
        gram_factor = cho_factor(gram, lower=True, check_finite=False)

        def solve_gram(rhs: np.ndarray) -> np.ndarray:
            sol = cho_solve(gram_factor, rhs, check_finite=False)
            return sol + cho_solve(gram_factor, MANIFOLD_DAMPING * sol, check_finite=False)

        lam = solve_gram(h_rhs + j_tilde @ d_des)
        dy_0 = d_des - g_inv_jt @ lam
    else:
        g_inv_jt = np.zeros((d_dim, 0), dtype=np.float64)
        solve_gram = None
        dy_0 = d_des.copy()

    if len(b_ineq) == 0:
        return dy_0

    residual = c_ineq @ dy_0 - b_ineq
    if np.all(residual >= -QP_DUAL_ACTIVE_TOL):
        return dy_0

    g_inv_ct = apply_g_inv(c_ineq.T)
    if m_eff > 0:
        assert solve_gram is not None
        proj_c_inv = g_inv_ct - g_inv_jt @ solve_gram(j_tilde @ g_inv_ct)
    else:
        proj_c_inv = g_inv_ct

    penalties = np.broadcast_to(np.asarray(slack_penalties, dtype=np.float64), (len(b_ineq),))
    q_dual = 0.5 * (c_ineq @ proj_c_inv + (c_ineq @ proj_c_inv).T) + np.diag(1.0 / np.maximum(penalties, 1.0))
    chol = None
    jitter = QP_DUAL_JITTER
    eye_k = np.eye(len(b_ineq), dtype=np.float64)
    for _ in range(8):
        try:
            chol = np.linalg.cholesky(q_dual + jitter * eye_k)
            break
        except np.linalg.LinAlgError:
            jitter *= 100.0
    if chol is None:
        return dy_0

    rhs_z = solve_triangular(chol, -residual, lower=True, check_finite=False)
    mu, _ = nnls(chol.T, rhs_z)
    return dy_0 + proj_c_inv @ mu


class ObstacleSurfaceManifold(EmbeddedManifold):
    """Hard-aligned obstacle-, arm-body-, box-, and surface-constrained joint manifold ``M_obs`` (Extreme B).

    Definition:
        M_obs = { q in R^n : h(q) = 0,  lower <= q <= upper,
                  ||c_s(q) - p_o|| - (r_s + R_o + buffer) >= 0,
                  d_body(c_s(q)) - (r_s + margin_body) >= 0 },

    sharing ``base_manifold``'s Riemannian metric ``G`` and surface constraints ``h(q) = 0`` while embedding static
    obstacle and arm-body clearances directly into ``project``, ``retract``, ``project_tangent_cone``,
    ``sample_base``, and discrete geodesics (own derivation extending ``SurfaceConstraintManifold``).
    """

    def __init__(
        self,
        base_manifold: SurfaceConstraintManifold,
        simulator: TripleIntegratorBase,
        clearance_buffer: float = COLLISION_BUFFER,
    ) -> None:
        self.base_manifold = base_manifold
        self.sim = simulator
        self._clearance_buffer = float(clearance_buffer)

    @property
    def simulation_free(self) -> bool:
        return False

    @property
    def includes_obstacles(self) -> bool:
        return True

    def bounds_tensors(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward normalized joint position bounds ``(lower, upper)`` in physical radians."""
        return self.base_manifold.bounds_tensors(dtype, device)

    def compute_constraint_and_jacobian(self, q_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward TCP surface equality residuals ``h`` and Jacobians ``J_h``."""
        return self.base_manifold.compute_constraint_and_jacobian(q_phys)

    def cache_metadata(self) -> dict[str, Any]:
        return {
            **self.base_manifold.cache_metadata(),
            "obstacle_constrained_manifold": True,
            "clearance_buffer": self._clearance_buffer,
        }

    def metric_config(self) -> dict[str, Any]:
        return self.base_manifold.metric_config()

    def compute_velocity_loss(
        self,
        x_t: torch.Tensor,
        pred_velocity: torch.Tensor,
        target_velocity: torch.Tensor,
        position_scale: torch.Tensor,
    ) -> torch.Tensor:
        return self.base_manifold.compute_velocity_loss(x_t, pred_velocity, target_velocity, position_scale)

    def build_tangent_projector(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        return self.base_manifold.build_tangent_projector(q_norm, position_scale)

    def project_tangent(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        return self.base_manifold.project_tangent(q_norm, v_norm, position_scale)

    def _has_clearances(self) -> bool:
        return bool(self.sim.collision.obstacles) or self.sim.surface is not None

    def _eval_sphere_centers_chunked(self, q_phys_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = len(q_phys_2d)
        centers_parts: list[np.ndarray] = []
        radii = np.zeros(0, dtype=float)
        for start in range(0, total, SPHERE_EVAL_CHUNK):
            chunk = q_phys_2d[start : start + SPHERE_EVAL_CHUNK]
            actual = len(chunk)
            if actual < SPHERE_EVAL_CHUNK:
                pad = np.repeat(chunk[-1:], SPHERE_EVAL_CHUNK - actual, axis=0)
                chunk = np.vstack([chunk, pad])
            centers, radii = self.sim.collision_centers_along(chunk)
            centers_parts.append(centers[:actual])
        return np.concatenate(centers_parts, axis=0), radii

    def _eval_spheres_chunked(self, q_phys_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = len(q_phys_2d)
        centers_parts: list[np.ndarray] = []
        jac_parts: list[np.ndarray] = []
        radii = np.zeros(0, dtype=float)
        for start in range(0, total, SPHERE_EVAL_CHUNK):
            chunk = q_phys_2d[start : start + SPHERE_EVAL_CHUNK]
            actual = len(chunk)
            if actual < SPHERE_EVAL_CHUNK:
                pad = np.repeat(chunk[-1:], SPHERE_EVAL_CHUNK - actual, axis=0)
                chunk = np.vstack([chunk, pad])
            centers, jacobians, radii = self.sim.collision_spheres_along(chunk)
            centers_parts.append(centers[:actual])
            jac_parts.append(jacobians[:actual])
        return np.concatenate(centers_parts, axis=0), np.concatenate(jac_parts, axis=0), radii

    def _clearances_from_centers(self, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
        blocks: list[np.ndarray] = []
        if self.sim.collision.obstacles:
            obs_pos = np.array([pos for pos, _ in self.sim.collision.obstacles], dtype=float)
            obs_rad = np.array([rad for _, rad in self.sim.collision.obstacles], dtype=float)
            diff = centers[:, :, None, :] - obs_pos[None, None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            g_obs = dist - (radii[None, :, None] + obs_rad[None, None, :] + self._clearance_buffer)
            blocks.append(g_obs.reshape(len(centers), -1))
        if self.sim.surface is not None:
            d_body, _ = self.sim.surface.compute_body_clearance_and_normal(centers)
            g_body = d_body - (np.asarray(radii, dtype=float)[None, :] + self.sim.surface.sphere_margin)
            blocks.append(g_body)
        return np.concatenate(blocks, axis=1)

    def _compute_clearances_only(self, q_phys_2d: np.ndarray) -> np.ndarray:
        if len(q_phys_2d) == 0 or not self._has_clearances():
            return np.zeros((len(q_phys_2d), 0), dtype=float)
        centers, radii = self._eval_sphere_centers_chunked(q_phys_2d)
        return self._clearances_from_centers(centers, radii)

    def compute_clearance_and_jacobian(self, q_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute signed clearances ``g (..., P)`` [m] and physical Jacobians ``A (..., P, n)`` for all obstacles
        and arm-body surface checks along ``q_phys (..., n)``. Feasible region satisfies ``g >= 0``."""
        q_arr = np.asarray(q_phys, dtype=float)
        orig_prefix = q_arr.shape[:-1]
        n = q_arr.shape[-1]
        q_2d = q_arr.reshape(-1, n)
        if len(q_2d) == 0 or not self._has_clearances():
            return np.zeros((*orig_prefix, 0), dtype=float), np.zeros((*orig_prefix, 0, n), dtype=float)

        centers, jacobians, radii = self._eval_spheres_chunked(q_2d)
        g_blocks: list[np.ndarray] = []
        a_blocks: list[np.ndarray] = []

        if self.sim.collision.obstacles:
            obs_pos = np.array([pos for pos, _ in self.sim.collision.obstacles], dtype=float)
            obs_rad = np.array([rad for _, rad in self.sim.collision.obstacles], dtype=float)
            diff = centers[:, :, None, :] - obs_pos[None, None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            safe_dist = np.maximum(dist, CLEARANCE_DIST_FLOOR)
            normals = diff / safe_dist[..., None]
            g_obs = dist - (radii[None, :, None] + obs_rad[None, None, :] + self._clearance_buffer)
            a_obs = np.einsum("bsod,bsdj->bsoj", normals, jacobians)
            g_blocks.append(g_obs.reshape(len(q_2d), -1))
            a_blocks.append(a_obs.reshape(len(q_2d), -1, n))

        if self.sim.surface is not None:
            d_body, n_body = self.sim.surface.compute_body_clearance_and_normal(centers)
            g_body = d_body - (np.asarray(radii, dtype=float)[None, :] + self.sim.surface.sphere_margin)
            a_body = np.einsum("bsd,bsdj->bsj", n_body, jacobians)
            g_blocks.append(g_body)
            a_blocks.append(a_body)

        g_all = np.concatenate(g_blocks, axis=1)
        a_all = np.concatenate(a_blocks, axis=1)
        return g_all.reshape(*orig_prefix, g_all.shape[1]), a_all.reshape(*orig_prefix, a_all.shape[1], n)

    def _uses_coupled_items(self, q_norm: torch.Tensor, *, min_ndim: int) -> bool:
        return self.base_manifold.metric.is_temporally_coupled and q_norm.ndim >= min_ndim and q_norm.shape[-2] > 1

    def _compute_item_metrics(
        self, q_items: torch.Tensor, scale_64: torch.Tensor, coupled: bool
    ) -> list[np.ndarray | None]:
        metric = self.base_manifold.metric
        if metric.is_euclidean:
            return [None] * len(q_items)
        metric_in = q_items.unsqueeze(-2) if (not coupled and metric.is_temporally_coupled) else q_items
        g_t = metric.compute_metric_matrix(metric_in, scale_64)
        g_np = g_t.detach().cpu().numpy().astype(np.float64)
        return [g_np[idx] for idx in range(len(q_items))]

    def _build_item_inequalities(
        self,
        q_item_norm: np.ndarray,
        g_item: np.ndarray,
        a_phys_item: np.ndarray,
        scale_np: np.ndarray,
        lo_norm: np.ndarray,
        hi_norm: np.ndarray,
        *,
        box_margin_norm: np.ndarray,
        clearance_margin: float,
        rhs_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assemble normalized inequality rows ``(C, b, penalties)`` for one item (single config or coupled chunk)."""
        is_chunk = q_item_norm.ndim == 2
        if is_chunk:
            horizon, n = q_item_norm.shape
            d_dim = horizon * n
            q_flat = q_item_norm.reshape(-1)
            lo_flat = np.tile(lo_norm, horizon)
            hi_flat = np.tile(hi_norm, horizon)
            bmargin_flat = np.tile(box_margin_norm, horizon)
        else:
            horizon, n = 1, q_item_norm.shape[0]
            d_dim = n
            q_flat = q_item_norm
            lo_flat = lo_norm
            hi_flat = hi_norm
            bmargin_flat = box_margin_norm

        c_rows: list[np.ndarray] = []
        b_rows: list[float] = []
        penalties: list[float] = []

        lo_active = np.flatnonzero(q_flat <= lo_flat + bmargin_flat)
        for col in lo_active:
            row = np.zeros(d_dim, dtype=np.float64)
            row[col] = 1.0
            c_rows.append(row)
            b_rows.append(0.0 if rhs_mode == "cone" else float(lo_flat[col] - q_flat[col]))
            penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else BOX_SLACK_PENALTY)

        hi_active = np.flatnonzero(q_flat >= hi_flat - bmargin_flat)
        for col in hi_active:
            row = np.zeros(d_dim, dtype=np.float64)
            row[col] = -1.0
            c_rows.append(row)
            b_rows.append(0.0 if rhs_mode == "cone" else float(q_flat[col] - hi_flat[col]))
            penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else BOX_SLACK_PENALTY)

        if is_chunk:
            for h_idx in range(horizon):
                active_clr = np.flatnonzero(g_item[h_idx] < clearance_margin)
                for p_idx in active_clr:
                    row = np.zeros(d_dim, dtype=np.float64)
                    row[h_idx * n : (h_idx + 1) * n] = a_phys_item[h_idx, p_idx] * scale_np
                    c_rows.append(row)
                    b_rows.append(0.0 if rhs_mode == "cone" else float(-g_item[h_idx, p_idx]))
                    penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else CLEARANCE_SLACK_PENALTY)
        else:
            active_clr = np.flatnonzero(g_item < clearance_margin)
            for p_idx in active_clr:
                c_rows.append(a_phys_item[p_idx] * scale_np)
                b_rows.append(0.0 if rhs_mode == "cone" else float(-g_item[p_idx]))
                penalties.append(CONE_SLACK_PENALTY if rhs_mode == "cone" else CLEARANCE_SLACK_PENALTY)

        if not c_rows:
            return np.zeros((0, d_dim), dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.stack(c_rows), np.asarray(b_rows, dtype=np.float64), np.asarray(penalties, dtype=np.float64)

    def project_tangent_cone(
        self, q_norm: torch.Tensor, v_norm: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            q_64 = to_cpu_float64(q_norm)
            v_64 = to_cpu_float64(v_norm)
            scale_64 = to_cpu_float64(position_scale)
            scale_np = scale_64.numpy()
            eps_clear = TANGENT_CLEARANCE_EPS_F64 if q_norm.dtype == torch.float64 else TANGENT_CLEARANCE_EPS_F32

            q_phys_2d = (q_64.numpy() * scale_np).reshape(-1, q_64.shape[-1])
            g_screen = self._compute_clearances_only(q_phys_2d)
            if g_screen.shape[1] == 0 or float(g_screen.min()) > eps_clear:
                return self.base_manifold.project_tangent_cone(q_norm, v_norm, position_scale)

            coupled = self._uses_coupled_items(q_64, min_ndim=2)
            n = q_64.shape[-1]
            horizon = q_64.shape[-2] if coupled else 1
            item_shape = (horizon, n) if coupled else (n,)
            q_items = q_64.reshape(-1, *item_shape)
            v_items = v_64.reshape(-1, *item_shape)

            g_item_view = g_screen.reshape(len(q_items), horizon, -1) if coupled else g_screen
            active_mask = g_item_view.min(axis=tuple(range(1, g_item_view.ndim))) <= eps_clear
            out_items = self.base_manifold.project_tangent_cone(q_items, v_items, scale_64).clone()

            active_idx = np.flatnonzero(active_mask)
            if len(active_idx) == 0:
                return out_items.view(v_norm.shape).to(dtype=v_norm.dtype, device=v_norm.device)

            q_act = q_items[active_idx]
            v_act = v_items[active_idx]
            q_act_phys = q_act * scale_64
            _, j_act_phys = self.compute_constraint_and_jacobian(q_act_phys)
            j_act_tilde = j_act_phys * scale_64
            j_act_eff = assemble_block_jacobian(j_act_tilde) if coupled else j_act_tilde
            g_clr_act, a_clr_act = self.compute_clearance_and_jacobian(q_act_phys.numpy())
            metrics = self._compute_item_metrics(q_act, scale_64, coupled)

            lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
            lo_np = (lo_phys / scale_64).numpy()
            hi_np = (hi_phys / scale_64).numpy()
            bound_eps = (PROJECTION_BOUND_EPS if q_norm.dtype == torch.float64 else FLOAT32_BOUND_EPS) * np.ones(n)

            q_act_np = q_act.numpy()
            v_act_np = v_act.numpy()
            j_act_np = j_act_eff.numpy()
            d_dim = horizon * n if coupled else n
            zero_h = np.zeros(j_act_np.shape[-2], dtype=np.float64)

            solved = np.empty((len(active_idx), d_dim), dtype=np.float64)
            for row_i in range(len(active_idx)):
                c_ineq, b_ineq, penalties = self._build_item_inequalities(
                    q_act_np[row_i],
                    g_clr_act[row_i],
                    a_clr_act[row_i],
                    scale_np,
                    lo_np,
                    hi_np,
                    box_margin_norm=bound_eps,
                    clearance_margin=eps_clear,
                    rhs_mode="cone",
                )
                solved[row_i] = solve_metric_equality_inequality_qp(
                    metrics[row_i],
                    j_act_np[row_i],
                    zero_h,
                    v_act_np[row_i].reshape(-1),
                    c_ineq,
                    b_ineq,
                    penalties,
                )
            out_items[active_idx] = torch.from_numpy(solved.reshape(-1, *item_shape))
            return out_items.view(v_norm.shape).to(dtype=v_norm.dtype, device=v_norm.device)

    def _cap_step_by_config(self, dy: np.ndarray, scale_np: np.ndarray, n: int) -> np.ndarray:
        dy_cfg = (dy.reshape(-1, n) * scale_np).reshape(-1, n)
        max_cfg_norm = max(float(np.linalg.norm(dy_cfg, axis=-1).max()), 1e-12)
        if max_cfg_norm <= PROJECTION_MAX_STEP:
            return dy
        return dy * (PROJECTION_MAX_STEP / max_cfg_norm)

    def _eval_item_state(
        self, y_norm: np.ndarray, scale_np: np.ndarray, scale_64: torch.Tensor, coupled: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_t = torch.from_numpy(y_norm).to(dtype=torch.float64)
        h_t, j_h_t = self.compute_constraint_and_jacobian(y_t * scale_64)
        j_tilde = j_h_t * scale_64
        j_eff = assemble_block_jacobian(j_tilde.unsqueeze(0))[0] if coupled else j_tilde
        g_clr, a_clr = self.compute_clearance_and_jacobian(y_norm * scale_np)
        return h_t.numpy().reshape(-1), j_eff.numpy(), g_clr, a_clr

    def _l1_merit(
        self,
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
        is_chunk = y_init.ndim == 2
        n = y_init.shape[-1]
        horizon = y_init.shape[0] if is_chunk else 1
        lo_item = np.tile(lo_norm, horizon) if is_chunk else lo_norm
        hi_item = np.tile(hi_norm, horizon) if is_chunk else hi_norm
        box_margin = (SQP_BOX_MARGIN / scale_np).astype(np.float64)

        y_cur = np.clip(y_init.copy(), lo_norm, hi_norm)
        x_tgt_flat = None if x_target is None else x_target.reshape(-1)
        h_cur, j_cur, g_clr, a_clr = self._eval_item_state(y_cur, scale_np, scale_64, coupled)

        for _ in range(max_iters):
            h_inf = float(np.abs(h_cur).max()) if len(h_cur) else 0.0
            min_clr = float(g_clr.min()) if g_clr.size else 1.0
            if x_target is None and h_inf < tol and min_clr >= -OBSTACLE_CLEARANCE_TOL:
                break

            c_ineq, b_ineq, penalties = self._build_item_inequalities(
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
            d_des = np.zeros_like(y_flat) if x_tgt_flat is None else (x_tgt_flat - y_flat)
            dy = solve_metric_equality_inequality_qp(g_mat, j_cur, h_cur, d_des, c_ineq, b_ineq, penalties)
            dy = self._cap_step_by_config(dy, scale_np, n)

            step_inf = float(np.abs(dy).max())
            if x_target is not None and step_inf < tol and h_inf < max(tol, RETRACTION_TOL) and min_clr >= -OBSTACLE_CLEARANCE_TOL:
                break

            phi_cur = self._l1_merit(y_flat, x_tgt_flat, g_mat, h_cur, g_clr, lo_item, hi_item)
            alpha = 1.0
            accepted = False
            for _ in range(MERIT_HALVINGS):
                y_cand = np.clip((y_flat + alpha * dy).reshape(y_cur.shape), lo_norm, hi_norm)
                h_cand, j_cand, g_cand, a_cand = self._eval_item_state(y_cand, scale_np, scale_64, coupled)
                phi_cand = self._l1_merit(y_cand.reshape(-1), x_tgt_flat, g_mat, h_cand, g_cand, lo_item, hi_item)
                if phi_cand < phi_cur:
                    y_cur, h_cur, j_cur, g_clr, a_clr = y_cand, h_cand, j_cand, g_cand, a_cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        return y_cur

    def _run_sqp_over_items(
        self,
        q_norm: torch.Tensor,
        position_scale: torch.Tensor,
        base_out: torch.Tensor,
        *,
        with_target: bool,
        tol: float,
        max_iters: int,
    ) -> torch.Tensor:
        base_64 = to_cpu_float64(base_out)
        scale_64 = to_cpu_float64(position_scale)
        scale_np = scale_64.numpy()
        g_screen = self._compute_clearances_only((base_64.numpy() * scale_np).reshape(-1, q_norm.shape[-1]))
        if g_screen.shape[1] == 0 or float(g_screen.min()) >= -OBSTACLE_CLEARANCE_TOL:
            return base_out

        coupled = self._uses_coupled_items(base_64, min_ndim=3)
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
        if with_target:
            assert x_items is not None
            # Start projection from an obstacle-feasible retraction when base projection violated clearances.
            init_viol_retracted = self._run_sqp_over_items(
                init_viol,
                scale_64,
                init_viol,
                with_target=False,
                tol=RETRACTION_TOL,
                max_iters=OBSTACLE_RESTORE_ITERS,
            )
            init_np = init_viol_retracted.numpy()
            tgt_viol = x_items[viol_idx]
            metrics = self._compute_item_metrics(tgt_viol, scale_64, coupled)
            tgt_np = tgt_viol.numpy()
        else:
            init_np = init_viol.numpy()
            metrics = self._compute_item_metrics(init_viol, scale_64, coupled)
            tgt_np = None

        lo_phys, hi_phys = self.bounds_tensors(torch.float64, scale_64.device)
        lo_np = (lo_phys / scale_64).numpy()
        hi_np = (hi_phys / scale_64).numpy()

        out_items = base_items.clone()
        for local_i, global_i in enumerate(viol_idx):
            sol = self._sqp_solve_item(
                init_np[local_i],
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

    def retract(self, q_norm: torch.Tensor, position_scale: torch.Tensor) -> torch.Tensor:
        """Retract ``q_norm`` onto ``M_obs`` (surface equality, box bounds, and obstacle/body clearances)."""
        with torch.no_grad():
            y_base = self.base_manifold.retract(q_norm, position_scale)
            return self._run_sqp_over_items(
                q_norm,
                position_scale,
                y_base,
                with_target=False,
                tol=RETRACTION_TOL,
                max_iters=OBSTACLE_RESTORE_ITERS,
            )

    def project(
        self, q_norm: torch.Tensor, position_scale: torch.Tensor, *, tol: float | None = None
    ) -> torch.Tensor:
        """Closest-point projection ``pi(x) = argmin_{y in M_obs} ||y - x||_{G(x)}^2`` onto ``M_obs``."""
        with torch.no_grad():
            y_base = self.base_manifold.project(q_norm, position_scale, tol=tol)
            eff_tol = PROJECTION_TOL if tol is None else float(tol)
            return self._run_sqp_over_items(
                q_norm,
                position_scale,
                y_base,
                with_target=True,
                tol=eff_tol,
                max_iters=OBSTACLE_PROJECTION_ITERS,
            )

    def sample_base(
        self, anchor_norm: torch.Tensor, position_scale: torch.Tensor, noise_std: float = RFM_BASE_NOISE_STD
    ) -> torch.Tensor:
        """Wrapped local tangent Gaussian on ``M_obs`` around ``anchor_norm``."""
        with torch.no_grad():
            if anchor_norm.ndim == 3 and anchor_norm.shape[1] > 1:
                anchor_head = anchor_norm[:, :1, :]
                if torch.allclose(anchor_norm, anchor_head.expand_as(anchor_norm)):
                    on_manifold = self.project(anchor_head, position_scale)
                    eps = torch.randn_like(anchor_norm) * noise_std
                    tangent = self.project_tangent(on_manifold.expand_as(anchor_norm), eps, position_scale)
                    return self.project(on_manifold + tangent, position_scale)
            on_manifold = self.project(anchor_norm, position_scale)
            eps = torch.randn_like(on_manifold) * noise_std
            return self.project(on_manifold + self.project_tangent(on_manifold, eps, position_scale), position_scale)

    def _curve_energy_and_grad(
        self, knots_sub: torch.Tensor, scale_64: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(energy (B,), dE_dq_int (B, K-1, ...), neg_riem_grad_int (B, K-1, ...))``."""
        metric = self.base_manifold.metric
        segments = knots_sub.shape[1] - 1
        with torch.enable_grad():
            k_req = knots_sub.detach().clone().requires_grad_(True)
            energy = (
                0.5 * float(segments) * (k_req[:, 1:] - k_req[:, :-1]).pow(2).sum(dim=tuple(range(1, k_req.ndim)))
                if metric.is_euclidean
                else metric.compute_curve_energy(k_req, scale_64)
            )
            grad_all = torch.autograd.grad(energy.sum(), k_req)[0]
        d_e_int = grad_all[:, 1:-1].detach()
        if metric.is_euclidean:
            return energy.detach(), d_e_int, -d_e_int
        coupled = metric.is_temporally_coupled and knots_sub.ndim >= 4 and knots_sub.shape[-2] > 1
        q_int = knots_sub[:, 1:-1]
        b_sz, k_int = q_int.shape[:2]
        if coupled:
            flat_q = q_int.reshape(b_sz * k_int, *q_int.shape[2:])
            g_mats = metric.compute_metric_matrix(flat_q, scale_64)
            rhs = (-d_e_int).reshape(b_sz * k_int, -1, 1)
            sol = torch.linalg.solve(g_mats, rhs).squeeze(-1)
            return energy.detach(), d_e_int, sol.view_as(d_e_int)
        n = q_int.shape[-1]
        flat_q = q_int.reshape(-1, n)
        metric_in = flat_q.unsqueeze(-2) if metric.is_temporally_coupled else flat_q
        g_mats = metric.compute_metric_matrix(metric_in, scale_64).reshape(len(flat_q), n, n)
        rhs = (-d_e_int).reshape(len(flat_q), n, 1)
        sol = torch.linalg.solve(g_mats, rhs).squeeze(-1)
        return energy.detach(), d_e_int, sol.view_as(d_e_int)

    def compute_geodesic_knots(
        self, x_0: torch.Tensor, x_1: torch.Tensor, position_scale: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            knots = self.base_manifold.compute_geodesic_knots(x_0, x_1, position_scale)
            scale_64 = to_cpu_float64(position_scale)
            scale_np = scale_64.numpy()
            knots_64 = to_cpu_float64(knots)
            interior = knots_64[:, 1:-1]
            n = knots_64.shape[-1]
            g_int = self._compute_clearances_only((interior.numpy() * scale_np).reshape(-1, n))
            if g_int.shape[1] == 0 or float(g_int.min()) >= -OBSTACLE_CLEARANCE_TOL:
                return knots

            b_sz = len(knots_64)
            g_per_curve = g_int.reshape(b_sz, -1)
            viol_idx = np.flatnonzero(g_per_curve.min(axis=1) < -OBSTACLE_CLEARANCE_TOL)
            if len(viol_idx) == 0:
                return knots

            sub = knots_64[viol_idx].clone()
            int_shape = sub[:, 1:-1].shape
            sub[:, 1:-1] = self.retract(sub[:, 1:-1].reshape(-1, *int_shape[2:]), scale_64).view(int_shape)

            step_size = torch.full((len(viol_idx),), OBSTACLE_GEODESIC_INIT_STEP, dtype=torch.float64)
            for _ in range(OBSTACLE_GEODESIC_ITERS):
                energy, d_e_int, neg_riem = self._curve_energy_and_grad(sub, scale_64)
                search_dir = self.project_tangent_cone(
                    sub[:, 1:-1].reshape(-1, *int_shape[2:]),
                    neg_riem.reshape(-1, *int_shape[2:]),
                    scale_64,
                ).view(int_shape)
                dir_norm = search_dir.abs().amax(dim=tuple(range(1, search_dir.ndim)))
                if float(dir_norm.max()) < 1e-6:
                    break

                accepted = torch.zeros(len(viol_idx), dtype=torch.bool)
                halved = torch.zeros(len(viol_idx), dtype=torch.bool)
                q_cur = sub[:, 1:-1]
                cur_alphas = step_size.clone()
                for _ in range(OBSTACLE_GEODESIC_HALVINGS):
                    pend = ~accepted
                    if not bool(pend.any()):
                        break
                    a_view = cur_alphas[pend].view(-1, *([1] * (q_cur.ndim - 1)))
                    cand_pend = self.retract(
                        (q_cur[pend] + a_view * search_dir[pend]).reshape(-1, *int_shape[2:]),
                        scale_64,
                    ).view(-1, *int_shape[1:])
                    cand_full = sub[pend].clone()
                    cand_full[:, 1:-1] = cand_pend
                    metric = self.base_manifold.metric
                    segments = cand_full.shape[1] - 1
                    e_cand = (
                        0.5 * float(segments) * (cand_full[:, 1:] - cand_full[:, :-1]).pow(2).sum(dim=tuple(range(1, cand_full.ndim)))
                        if metric.is_euclidean
                        else metric.compute_curve_energy(cand_full, scale_64)
                    )
                    h_cand, _ = self.compute_constraint_and_jacobian(cand_pend * scale_64)
                    g_cand = self._compute_clearances_only((cand_pend.numpy() * scale_np).reshape(-1, n)).reshape(len(cand_pend), -1)
                    clr_ok = (
                        torch.ones(len(cand_pend), dtype=torch.bool)
                        if g_cand.shape[1] == 0
                        else torch.from_numpy(g_cand.min(axis=1) >= -OBSTACLE_CLEARANCE_TOL)
                    )
                    eq_ok = h_cand.abs().amax(dim=tuple(range(1, h_cand.ndim))) < OBSTACLE_GEODESIC_FEAS_TOL
                    lin_dec = (d_e_int[pend] * (q_cur[pend] - cand_pend)).sum(dim=tuple(range(1, cand_pend.ndim))).clamp(min=0.0)
                    armijo_ok = e_cand <= energy[pend] - OBSTACLE_GEODESIC_ARMIJO * lin_dec + 1e-12
                    ok_local = clr_ok & eq_ok & armijo_ok
                    if bool(ok_local.any()):
                        acc_global = torch.flatnonzero(pend)[ok_local]
                        sub[acc_global, 1:-1] = cand_pend[ok_local]
                        accepted[acc_global] = True
                    fail_global = torch.flatnonzero(pend)[~ok_local]
                    cur_alphas[fail_global] *= 0.5
                    halved[fail_global] = True
                if not bool(accepted.any()):
                    break
                grow_mask = accepted & ~halved
                step_size = torch.where(
                    grow_mask,
                    torch.clamp(cur_alphas * OBSTACLE_GEODESIC_GROW, max=OBSTACLE_GEODESIC_MAX_STEP),
                    cur_alphas,
                )

            knots_64[viol_idx] = sub
            return knots_64.to(dtype=knots.dtype, device=knots.device)

    def evaluate_geodesic(
        self, knots: torch.Tensor, t: torch.Tensor, position_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        with torch.no_grad():
            segments = knots.shape[1] - 1
            pos = t.to(dtype=knots.dtype, device=knots.device) * float(segments)
            seg = pos.floor().clamp(0, segments - 1).long()
            s = (pos - seg.to(dtype=knots.dtype)).view(len(t), *([1] * (knots.ndim - 2)))
            rows = torch.arange(len(t), device=knots.device)
            q_start = knots[rows, seg]
            q_end = knots[rows, seg + 1]
            scale = position_scale.to(dtype=knots.dtype, device=knots.device)
            lo_phys, hi_phys = self.bounds_tensors(knots.dtype, knots.device)
            lo, hi = lo_phys / scale, hi_phys / scale
            x_lin = torch.clamp((1.0 - s) * q_start + s * q_end, lo, hi)
            x_t = self.retract(x_lin, position_scale)
            v_raw = float(segments) * (q_end - q_start)
            u_t = self.project_tangent_cone(x_t, v_raw, position_scale)
            return x_t, u_t, self.build_tangent_projector(x_t, position_scale)
