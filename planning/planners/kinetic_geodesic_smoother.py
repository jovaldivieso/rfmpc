"""Variational discrete kinetic-energy geodesic smoother on ``(M_obs, M(q))`` for ``ConstrainedOmplPathGenerator``."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from scipy.optimize import minimize

from systems.collision.sphere_collision_model import COLLISION_BUFFER
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

ARC_STEP = 0.08  # [rad] target joint arc spacing per resampled/chord knot
MIN_KNOTS = 8
MAX_KNOTS = 36
MAX_CHORD_KNOTS = 32
RETRACT_TOL = 1e-5  # manifold residual ||h(q)||_2 stopping tolerance
RETRACT_MAX_ITERS = 15
RETRACT_DAMPING = 1e-6  # Tikhonov damping in M(q)-weighted Gauss-Newton retraction
TANGENT_DAMPING = 1e-9  # Gram regularization in closed-form M-orthogonal tangent projection
BOUND_ACTIVE_EPS = 1e-4  # [rad] margin activating box-limit tangent-cone rows
OBSTACLE_ACTIVE_MARGIN = 0.02  # [m] extra clearance beyond COLLISION_BUFFER activating obstacle cone rows
LBFGS_HISTORY = 8
MAX_SMOOTHER_ITERS = 35
MAX_LINE_SEARCH_STEPS = 8
ARMIJO_COEFF = 1e-4
GRAD_CONVERGENCE_TOL = 1e-4
REL_ENERGY_TOL = 1e-4
SLSQP_TOL = 1e-9
DIST_FLOOR = 1e-9


def _parse_axis_map(model: pin.Model) -> tuple[int, ...]:
    axis_idx = {"X": 0, "Y": 1, "Z": 2}
    return tuple(axis_idx[model.joints[j].shortname()[-1]] for j in range(1, model.njoints))


class KineticGeodesicSmoother:
    """
    Variational discrete kinetic-energy geodesic optimizer on ``(M_obs, M(q))`` for ``ConstrainedOmplPathGenerator``.

    Built from a ``TripleIntegratorBase`` simulator using its Pinocchio rigid-body model (with gravity zeroed) and
    armature inertias, link bounding spheres, spherical obstacles, and optional attached ``TaskConstraint``.

    Exports
    -------
    - ``mass_matrix(q) -> M(q)``: symmetric positive-definite joint-space inertia matrix [kg*m^2/rad^2] including
      rotor armature.
    - ``compute_kinetic_energy(waypoints) -> float``: discrete kinetic curve energy over ``waypoints (M, n)``.
    - ``compute_energy_and_gradient(knots) -> (energy, grad)``: curve energy and exact interior-knot analytical
      gradient ``(K - 1, n)`` via zero-gravity Pinocchio RNEA derivatives.
    - ``build_projected_chord(q_start, q_goal, lower, upper) -> knots | None``: deterministic straight joint chord
      retracted onto ``M`` and screened on ``M_obs``.
    - ``smooth(waypoints, lower, upper) -> knots``: discrete geodesic refinement preserving fixed endpoints.

    Problem (Discrete Variational Kinetic-Energy Geodesic on M_obs)
    ----------------------------------------------------------------
    Decision variables       Interior knots Q = [q_1, ..., q_{K-1}] in R^{(K-1) x n}; fixed q_0, q_K in M_obs.
    Objective                E(Q) = 0.5 sum_{k=0}^{K-1} dq_k^T M(qbar_k) dq_k,
                             dq_k = q_{k+1} - q_k,   qbar_k = 0.5 (q_k + q_{k+1}),
                             M(q) = M_arm(q) + diag(armature)  [kg*m^2/rad^2].
    Analytical gradient      dE/dq_k = M(qbar_{k-1}) dq_{k-1} - M(qbar_k) dq_k + 0.5 (c_{k-1} + c_k),
                             where c_k = 0.5 (dtau/dq(qbar_k, 0, dq_k))^T dq_k via zero-gravity Pinocchio RNEA.
    Constraints              h(q_k) = 0                     attached TaskConstraint manifold (when present),
                             q_lower <= q_k <= q_upper      joint position box bounds,
                             g_obs(q) >= 0, g_body(q) >= 0  obstacle (with COLLISION_BUFFER) and body clearances,
                             in_workspace(q)                evaluated at all knots and segment midpoints qbar_k.
    Stopping criteria        ||P_cone(-M^{-1} grad)|| <= GRAD_CONVERGENCE_TOL, |dE| / max(E, 1e-8) < REL_ENERGY_TOL,
                             MAX_SMOOTHER_ITERS iterations, or no Armijo-feasible backtracking step accepted.

    Solver Choice (M-Preconditioned Riemannian L-BFGS + Tangent-Cone Projection)
    -----------------------------------------------------------------------------
    Two-loop L-BFGS over interior knots preconditioned by block-diagonal M(q_k)^{-1}, using cautious curvature pairs
    (sy > 1e-10 ||s||^2) and automatic memory reset if the search direction is not tangent-cone descent. Each knot k
    first projects onto ker(J_h(q_k)) via M(q_k)-orthogonal Schur complement; only when active bound or near-obstacle
    clearance rows (g_i <= OBSTACLE_ACTIVE_MARGIN) violate linear admissibility does it solve an n-D M-metric QP via
    SciPy SLSQP. Trial steps retract every knot with M(q)-weighted damped Gauss-Newton inside [lower, upper] and accept
    the step via halving Armijo backtracking iff both knots and segment midpoints remain collision- and workspace-free.

    Initial guess strategy
    ----------------------
    ``build_projected_chord`` uniformly subdivides the joint chord q_start -> q_goal by ARC_STEP, snaps interior knots
    onto h(q) = 0, and returns immediately on unobstructed homotopies; otherwise ``smooth`` resamples an OMPL
    RRT-Connect polyline uniformly by arc length onto M_obs and descends from that feasible curve.
    """

    def __init__(self, simulator: TripleIntegratorBase, clearance_buffer: float = COLLISION_BUFFER) -> None:
        self.sim = simulator
        self.n = int(simulator.n)
        self._buffer = float(clearance_buffer)

        pin_model: pin.Model | None = getattr(simulator, "model", None)
        if pin_model is not None:
            self._model = pin_model.copy()
            self._model.gravity.linear[:] = 0.0
            self._data = self._model.createData()
            self._armature = np.asarray(self._model.armature, dtype=float).reshape(self.n).copy()
            self._tcp_id: int | None = getattr(simulator, "tcp_id", None)
            self._axis_indices = _parse_axis_map(self._model)
        else:
            self._model = None
            self._data = None
            self._armature = np.zeros(self.n, dtype=float)
            self._tcp_id = None
            self._axis_indices = ()

        kinematics = getattr(simulator, "kinematics", None)
        sphere_specs = None if kinematics is None else getattr(kinematics, "sphere_specs", None)
        if self._model is not None and sphere_specs:
            self._sphere_parents: tuple[int, ...] = tuple(int(j) for j, _, _ in sphere_specs)
            self._sphere_locals = np.stack([np.asarray(c, dtype=float) for _, c, _ in sphere_specs])
            self._sphere_radii = np.array([float(r) for _, _, r in sphere_specs], dtype=float)
        else:
            self._sphere_parents = ()
            self._sphere_locals = np.zeros((0, 3), dtype=float)
            self._sphere_radii = np.zeros(0, dtype=float)

        if simulator.collision.obstacles and len(self._sphere_radii) > 0:
            self._obs_pos = np.array([p for p, _ in simulator.collision.obstacles], dtype=float)
            self._obs_rad = np.array([r for _, r in simulator.collision.obstacles], dtype=float)
            self._req_clear = self._sphere_radii[:, None] + self._obs_rad[None, :] + self._buffer
        else:
            self._obs_pos = np.zeros((0, 3), dtype=float)
            self._obs_rad = np.zeros(0, dtype=float)
            self._req_clear = np.zeros((0, 0), dtype=float)

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Symmetric positive-definite joint-space inertia matrix ``M(q)`` [kg*m^2/rad^2] including rotor armature."""
        if self._model is None or self._data is None:
            return np.eye(self.n, dtype=float)
        m_mat = np.array(pin.crba(self._model, self._data, np.asarray(q, dtype=float)), dtype=float)
        m_mat = 0.5 * (m_mat + m_mat.T)
        m_mat[np.diag_indices(self.n)] += self._armature
        return m_mat

    def compute_kinetic_energy(self, waypoints: np.ndarray) -> float:
        """Evaluate discrete kinetic curve energy ``0.5 sum dq_k^T M(qbar_k) dq_k`` over ``waypoints (M, n)``."""
        pts = np.asarray(waypoints, dtype=float)
        if len(pts) < 2:
            return 0.0
        dq = np.diff(pts, axis=0)
        q_mid = 0.5 * (pts[:-1] + pts[1:])
        total = 0.0
        for step_dq, mid in zip(dq, q_mid):
            m_mid = self.mass_matrix(mid)
            total += 0.5 * float(step_dq @ m_mid @ step_dq)
        return total

    def compute_energy_and_gradient(self, knots: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact kinetic curve energy and interior-knot gradient ``grad (K-1, n)`` for fixed endpoints."""
        pts = np.asarray(knots, dtype=float)
        num_seg = len(pts) - 1
        dq = np.diff(pts, axis=0)
        q_mid = 0.5 * (pts[:-1] + pts[1:])
        p_vec = np.empty_like(dq)
        c_vec = np.zeros_like(dq)
        zeros_v = np.zeros(self.n, dtype=float)

        energy = 0.0
        for k in range(num_seg):
            m_mid = self.mass_matrix(q_mid[k])
            p_k = m_mid @ dq[k]
            p_vec[k] = p_k
            energy += 0.5 * float(dq[k] @ p_k)
            if self._model is not None and self._data is not None:
                pin.computeRNEADerivatives(self._model, self._data, q_mid[k], zeros_v, dq[k])
                c_vec[k] = 0.5 * (self._data.dtau_dq.T @ dq[k])

        grad = p_vec[:-1] - p_vec[1:] + 0.5 * (c_vec[:-1] + c_vec[1:])
        return float(energy), grad

    def _constraint_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        surface = self.sim.surface
        if surface is None:
            return np.zeros(0, dtype=float), np.zeros((0, self.n), dtype=float)
        if self._model is not None and self._data is not None and self._tcp_id is not None:
            pin.computeJointJacobians(self._model, self._data, q)
            pin.updateFramePlacement(self._model, self._data, self._tcp_id)
            placement = self._data.oMf[self._tcp_id]
            rot = placement.rotation
            e_tcp = rot[:, surface.tcp_axis_index]
            jac6 = pin.getFrameJacobian(self._model, self._data, self._tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            j_pos = jac6[:3, :]
            j_axis = np.cross(jac6[3:6, :].T, e_tcp).T
            h, j_h = surface.compute_equality_constraint_and_jacobian(
                placement.translation[None], rot[None], j_pos[None], j_axis[None]
            )
            return h[0], j_h[0]
        pos, rot, j_pos, j_axis = self.sim.tcp_kinematics_along(q[None])
        h, j_h = surface.compute_equality_constraint_and_jacobian(pos, rot, j_pos, j_axis)
        return h[0], j_h[0]

    def _retract_configuration(self, q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, bool]:
        """``M(q)``-weighted damped Gauss-Newton projection onto ``h(q) = 0`` inside ``[lower, upper]``."""
        q_cur = np.clip(np.asarray(q, dtype=float), lower, upper)
        surface = self.sim.surface
        if surface is None:
            return q_cur, True
        eye_m = RETRACT_DAMPING * np.eye(surface.constraint_dim, dtype=float)
        for _ in range(RETRACT_MAX_ITERS):
            h, jac = self._constraint_and_jacobian(q_cur)
            if float(np.linalg.norm(h)) <= RETRACT_TOL:
                return q_cur, True
            m_inv = np.linalg.inv(self.mass_matrix(q_cur))
            jm_inv = jac @ m_inv
            dq = -jm_inv.T @ np.linalg.solve(jm_inv @ jac.T + eye_m, h)
            q_cur = np.clip(q_cur + dq, lower, upper)
        h_final, _ = self._constraint_and_jacobian(q_cur)
        return q_cur, float(np.linalg.norm(h_final)) <= 1e-4

    def _sphere_clearances(self, q: np.ndarray, *, with_jacobians: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Signed obstacle & body clearances ``g (P,)`` (with ``COLLISION_BUFFER``) and optional Jacobians ``(P, n)``."""
        surface = self.sim.surface
        need_body = surface is not None and surface.has_body_clearance
        if len(self._obs_pos) == 0 and not need_body:
            return np.zeros(0, dtype=float), np.zeros((0, self.n), dtype=float) if with_jacobians else None

        if self._model is not None and self._data is not None and len(self._sphere_parents) > 0:
            pin.forwardKinematics(self._model, self._data, q)
            num_s = len(self._sphere_parents)
            centers = np.empty((num_s, 3), dtype=float)
            for s_i, p_j in enumerate(self._sphere_parents):
                oMi = self._data.oMi[p_j]
                centers[s_i] = oMi.rotation @ self._sphere_locals[s_i] + oMi.translation
            jac_s = None
            if with_jacobians:
                origins = np.stack([self._data.oMi[j].translation for j in range(1, self._model.njoints)])
                omegas = np.stack(
                    [self._data.oMi[j].rotation[:, ax] for j, ax in zip(range(1, self._model.njoints), self._axis_indices)]
                )
                jac_s = np.zeros((num_s, 3, self.n), dtype=float)
                for s_i, p_j in enumerate(self._sphere_parents):
                    rel = centers[s_i][None, :] - origins[:p_j]
                    jac_s[s_i, :, :p_j] = np.cross(omegas[:p_j], rel).T
            radii = self._sphere_radii
        elif with_jacobians:
            centers, jac_s, radii = self.sim.collision_spheres(q)
        else:
            centers, radii = self.sim.collision_centers_along(q[None])
            centers = centers[0]
            jac_s = None

        g_parts: list[np.ndarray] = []
        a_parts: list[np.ndarray] = []
        if len(self._obs_pos) > 0:
            diff = centers[:, None, :] - self._obs_pos[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            g_obs = dist - self._req_clear
            g_parts.append(g_obs.reshape(-1))
            if jac_s is not None:
                normals = diff / np.maximum(dist, DIST_FLOOR)[..., None]
                a_obs = np.einsum("sod,sdn->son", normals, jac_s).reshape(-1, self.n)
                a_parts.append(a_obs)
        if need_body and surface is not None:
            d_body, n_body = surface.compute_body_clearance_and_normal(centers[None])
            g_body = d_body[0] - (radii + surface.sphere_margin)
            g_parts.append(g_body)
            if jac_s is not None:
                a_parts.append(np.einsum("sd,sdn->sn", n_body[0], jac_s))
        g_all = np.concatenate(g_parts)
        a_all = np.concatenate(a_parts, axis=0) if with_jacobians else None
        return g_all, a_all

    def _is_configuration_feasible(self, q: np.ndarray) -> bool:
        if not self.sim.in_workspace(q):
            return False
        g_clr, _ = self._sphere_clearances(q, with_jacobians=False)
        return len(g_clr) == 0 or float(np.min(g_clr)) >= 0.0

    def _is_path_feasible(self, knots: np.ndarray) -> bool:
        for q in knots:
            if not self._is_configuration_feasible(q):
                return False
        for q_mid in 0.5 * (knots[:-1] + knots[1:]):
            if not self._is_configuration_feasible(q_mid):
                return False
        return True

    def build_projected_chord(
        self, q_start: np.ndarray, q_goal: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray | None:
        """Deterministic straight joint chord snapped onto ``M_obs``; returns ``None`` if obstructed."""
        dist = float(np.linalg.norm(q_goal - q_start))
        num_seg = int(np.clip(np.ceil(dist / ARC_STEP), MIN_KNOTS, MAX_CHORD_KNOTS))
        alphas = np.linspace(0.0, 1.0, num_seg + 1)[:, None]
        knots = (1.0 - alphas) * q_start[None, :] + alphas * q_goal[None, :]
        for idx in range(1, num_seg):
            snapped, ok = self._retract_configuration(knots[idx], lower, upper)
            if not ok:
                return None
            knots[idx] = snapped
        knots[0] = q_start
        knots[-1] = q_goal
        return knots if self._is_path_feasible(knots) else None

    def _resample_and_snap(self, waypoints: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        pts = np.asarray(waypoints, dtype=float)
        if len(pts) < 2:
            return pts.copy()
        seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        total = float(cum[-1])
        if total <= 1e-8:
            return pts.copy()
        num_seg = int(np.clip(np.ceil(total / ARC_STEP), MIN_KNOTS, MAX_KNOTS))
        s_grid = np.linspace(0.0, total, num_seg + 1)
        resampled = np.column_stack([np.interp(s_grid, cum, pts[:, j]) for j in range(self.n)])
        resampled[0] = pts[0]
        resampled[-1] = pts[-1]
        for idx in range(1, num_seg):
            snapped, ok = self._retract_configuration(resampled[idx], lower, upper)
            if not ok:
                return pts.copy()
            resampled[idx] = snapped
        return resampled if self._is_path_feasible(resampled) else pts.copy()

    def _project_tangent_cone_knot(
        self, q: np.ndarray, m_mat: np.ndarray, d_vec: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        _, jac = self._constraint_and_jacobian(q)
        m_inv = np.linalg.inv(m_mat)
        if jac.shape[0] > 0:
            jm_inv = jac @ m_inv
            d_eq = d_vec - jm_inv.T @ np.linalg.solve(jm_inv @ jac.T + TANGENT_DAMPING * np.eye(jac.shape[0]), jac @ d_vec)
        else:
            d_eq = d_vec

        c_rows: list[np.ndarray] = []
        for idx in np.flatnonzero(q <= lower + BOUND_ACTIVE_EPS):
            row = np.zeros(self.n, dtype=float)
            row[idx] = 1.0
            c_rows.append(row)
        for idx in np.flatnonzero(q >= upper - BOUND_ACTIVE_EPS):
            row = np.zeros(self.n, dtype=float)
            row[idx] = -1.0
            c_rows.append(row)

        g_clr, a_clr = self._sphere_clearances(q, with_jacobians=True)
        if a_clr is not None and len(g_clr) > 0:
            for row_i in np.flatnonzero(g_clr <= OBSTACLE_ACTIVE_MARGIN):
                c_rows.append(a_clr[row_i])

        if not c_rows:
            return d_eq
        c_mat = np.stack(c_rows)
        if np.all(c_mat @ d_eq >= -SLSQP_TOL):
            return d_eq

        constraints = [{"type": "ineq", "fun": lambda v, c=c_mat: c @ v, "jac": lambda v, c=c_mat: c}]
        if jac.shape[0] > 0:
            constraints.append({"type": "eq", "fun": lambda v, j=jac: j @ v, "jac": lambda v, j=jac: j})
        sol = minimize(
            lambda v: 0.5 * float((v - d_eq) @ m_mat @ (v - d_eq)),
            np.zeros(self.n, dtype=float),
            jac=lambda v: m_mat @ (v - d_eq),
            method="SLSQP",
            constraints=constraints,
            options={"ftol": SLSQP_TOL, "maxiter": 30},
        )
        if sol.success and np.all(np.isfinite(sol.x)):
            return sol.x
        return d_eq

    def _project_curve_tangent_cone(
        self, knots: np.ndarray, vec_int: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        out = np.empty_like(vec_int)
        for idx in range(len(vec_int)):
            q_k = knots[idx + 1]
            out[idx] = self._project_tangent_cone_knot(q_k, self.mass_matrix(q_k), vec_int[idx], lower, upper)
        return out

    def _precondition_gradient(self, knots: np.ndarray, grad_int: np.ndarray) -> np.ndarray:
        r_int = np.empty_like(grad_int)
        for idx in range(len(grad_int)):
            m_k = self.mass_matrix(knots[idx + 1])
            r_int[idx] = np.linalg.solve(m_k, grad_int[idx])
        return r_int

    def _lbfgs_direction(
        self, grad_int: np.ndarray, knots: np.ndarray, s_hist: list[np.ndarray], y_hist: list[np.ndarray], rho_hist: list[float]
    ) -> np.ndarray:
        q_vec = -grad_int.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in reversed(list(zip(s_hist, y_hist, rho_hist))):
            a_k = rho_k * float(np.sum(s_k * q_vec))
            alphas.append(a_k)
            q_vec -= a_k * y_k
        r_vec = self._precondition_gradient(knots, q_vec)
        if s_hist:
            sy = float(np.sum(s_hist[-1] * y_hist[-1]))
            ym_y = float(np.sum(y_hist[-1] * self._precondition_gradient(knots, y_hist[-1])))
            if ym_y > 1e-12:
                r_vec *= max(sy / ym_y, 1e-2)
        for (s_k, y_k, rho_k), a_k in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_k = rho_k * float(np.sum(y_k * r_vec))
            r_vec += (a_k - b_k) * s_k
        return r_vec

    def smooth(self, waypoints: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Minimize discrete kinetic energy along ``waypoints`` on ``M_obs`` preserving endpoints."""
        knots = self._resample_and_snap(waypoints, lower, upper)
        if len(knots) <= 2:
            return knots
        energy, grad = self.compute_energy_and_gradient(knots)
        s_hist: list[np.ndarray] = []
        y_hist: list[np.ndarray] = []
        rho_hist: list[float] = []

        for _ in range(MAX_SMOOTHER_ITERS):
            r_grad = self._project_curve_tangent_cone(knots, self._precondition_gradient(knots, grad), lower, upper)
            grad_norm = float(np.linalg.norm(r_grad))
            if grad_norm <= GRAD_CONVERGENCE_TOL:
                break

            if s_hist:
                raw_dir = self._lbfgs_direction(grad, knots, s_hist, y_hist, rho_hist)
                direction = self._project_curve_tangent_cone(knots, raw_dir, lower, upper)
                if float(np.sum(grad * direction)) >= -1e-10 * grad_norm:
                    s_hist.clear()
                    y_hist.clear()
                    rho_hist.clear()
                    direction = -r_grad
            else:
                direction = -r_grad

            slope = float(np.sum(grad * direction))
            if slope >= 0.0:
                break

            accepted = False
            step = 1.0
            for _ in range(MAX_LINE_SEARCH_STEPS):
                cand = knots.copy()
                retract_ok = True
                for idx in range(len(direction)):
                    snapped, ok = self._retract_configuration(knots[idx + 1] + step * direction[idx], lower, upper)
                    if not ok:
                        retract_ok = False
                        break
                    cand[idx + 1] = snapped
                if retract_ok and self._is_path_feasible(cand):
                    cand_e, cand_g = self.compute_energy_and_gradient(cand)
                    if cand_e <= energy + ARMIJO_COEFF * step * slope:
                        s_k = cand[1:-1] - knots[1:-1]
                        y_k = cand_g - grad
                        sy = float(np.sum(s_k * y_k))
                        if sy > 1e-10 * float(np.sum(s_k * s_k)):
                            if len(s_hist) >= LBFGS_HISTORY:
                                s_hist.pop(0)
                                y_hist.pop(0)
                                rho_hist.pop(0)
                            s_hist.append(s_k)
                            y_hist.append(y_k)
                            rho_hist.append(1.0 / sy)
                        rel_drop = abs(energy - cand_e) / max(energy, 1e-8)
                        knots, energy, grad = cand, cand_e, cand_g
                        accepted = True
                        if rel_drop < REL_ENERGY_TOL:
                            return knots
                        break
                step *= 0.5
            if not accepted:
                break
        return knots
