"""Constrained OMPL ``RRTConnect`` path generator on embedded TCP task manifolds ``h(q) = 0``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pinocchio as pin
from ompl import base as ob

from planning.planner_solve_error import PlannerSolveError
from planning.planners.expert_config import ExpertConfig
from planning.planners.kinetic_geodesic_smoother import KineticGeodesicSmoother
from planning.planners.ompl_path_generator import OmplPathGenerator
from planning.timing.path_geometry import PathGeometry
from planning.timing.spline_path import SplinePath
from systems.dynamics.triple_integrator_base import TripleIntegratorBase

CONSTRAINT_TOLERANCE = 1e-4  # residual norm tolerance ||h(q)||_2 <= tol for OMPL projections
CONSTRAINED_STEP_DELTA = 0.1  # [rad] step size along tangent space in OMPL ProjectedStateSpace
INTERPOLATION_STEP = 0.08  # [rad] target joint spacing for SplinePath dense manifold interpolation
VALIDITY_RESOLUTION = 0.002  # fraction of state space extent between constrained motion checks
DIRECT_CHORD_GOALS = 2  # try deterministic projected-chord kinetic geodesic on closest IK goals first
START_PROJECT_TOL = 1e-4  # residual norm above which start/goal endpoints are Newton-projected onto M
START_PROJECT_MAX_ITERS = 15  # Newton iterations for snapping endpoints onto h(q) = 0
START_PROJECT_DAMPING = 1e-6  # Tikhonov regularization for damped pseudoinverse endpoint projection


class TaskManifoldConstraint(ob.Constraint):
    """OMPL ``Constraint`` wrapper around ``simulator.surface`` (residual ``h(q)`` and Jacobian ``dh/dq``)."""

    def __init__(self, simulator: TripleIntegratorBase) -> None:
        assert simulator.surface is not None
        super().__init__(simulator.n, simulator.surface.constraint_dim)
        self._sim = simulator
        self._surface = simulator.surface
        chain_spec = simulator.serial_chain_spec
        self._pin_model: pin.Model | None = None if chain_spec is None else chain_spec.model
        self._pin_data: pin.Data | None = None if self._pin_model is None else self._pin_model.createData()
        self._tcp_id: int | None = None if chain_spec is None else chain_spec.tcp_id

    def function(self, x: np.ndarray, out: np.ndarray) -> None:
        """Evaluate ``out[:] = h(q)`` on ``TaskConstraint`` for OMPL Newton projection."""
        q = np.asarray(x, dtype=float)
        if self._pin_model is not None and self._pin_data is not None and self._tcp_id is not None:
            pin.forwardKinematics(self._pin_model, self._pin_data, q)
            pin.updateFramePlacement(self._pin_model, self._pin_data, self._tcp_id)
            placement = self._pin_data.oMf[self._tcp_id]
            h = self._surface.compute_equality_constraint(
                placement.translation[None], placement.rotation[None]
            )
            out[:] = h[0]
            return
        pos, rot, _, _ = self._sim.tcp_kinematics_along(q[None])
        out[:] = self._surface.compute_equality_constraint(pos, rot)[0]

    def jacobian(self, x: np.ndarray, out: np.ndarray) -> None:
        """Evaluate ``out[:, :] = dh(q)/dq`` for OMPL tangent-space projection."""
        q = np.asarray(x, dtype=float)
        if self._pin_model is not None and self._pin_data is not None and self._tcp_id is not None:
            pin.computeJointJacobians(self._pin_model, self._pin_data, q)
            pin.updateFramePlacement(self._pin_model, self._pin_data, self._tcp_id)
            placement = self._pin_data.oMf[self._tcp_id]
            rot = placement.rotation
            e_tcp = rot[:, self._surface.tcp_axis_index]
            jac6 = pin.getFrameJacobian(
                self._pin_model, self._pin_data, self._tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            j_pos = jac6[:3, :]
            j_axis = np.cross(jac6[3:6, :].T, e_tcp).T
            _, j_h = self._surface.compute_equality_constraint_and_jacobian(
                placement.translation[None], rot[None], j_pos[None], j_axis[None]
            )
            out[:, :] = j_h[0]
            return
        pos, rot, j_pos, j_z = self._sim.tcp_kinematics_along(q[None])
        _, j_h = self._surface.compute_equality_constraint_and_jacobian(pos, rot, j_pos, j_z)
        out[:, :] = j_h[0]


class ConstrainedOmplPathGenerator(OmplPathGenerator):
    """Global constrained joint-space path planner (``ob.ProjectedStateSpace`` + ``og.RRTConnect``)."""

    _error_prefix = "Constrained OMPL"

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        config: ExpertConfig,
        smoother: KineticGeodesicSmoother | None = None,
    ) -> None:
        if simulator.surface is None:
            raise ValueError("ConstrainedOmplPathGenerator requires a system with an attached 'surface' model.")
        super().__init__(simulator, config)
        self._constraint = TaskManifoldConstraint(simulator)
        self._smoother = KineticGeodesicSmoother(simulator) if smoother is None else smoother

        chain_spec = simulator.serial_chain_spec
        self._pin_model: pin.Model | None = None if chain_spec is None else chain_spec.model
        self._pin_data: pin.Data | None = self._pin_model.createData() if self._pin_model is not None else None
        if chain_spec is not None and self._pin_model is not None and chain_spec.sphere_specs:
            self._sphere_parents = [int(joint) for joint, _, _ in chain_spec.sphere_specs]
            self._sphere_locals = np.stack([np.asarray(center, dtype=float) for _, center, _ in chain_spec.sphere_specs])
            self._sphere_radii = np.array([float(radius) for _, _, radius in chain_spec.sphere_specs], dtype=float)
        else:
            self._sphere_parents = []
            self._sphere_locals = np.zeros((0, 3), dtype=float)
            self._sphere_radii = np.zeros(0, dtype=float)
        if simulator.collision.obstacles and len(self._sphere_radii) > 0:
            self._obs_pos = np.array([pos for pos, _ in simulator.collision.obstacles], dtype=float)
            obs_rad = np.array([rad for _, rad in simulator.collision.obstacles], dtype=float)
            self._min_dist_sq = (self._sphere_radii[:, None] + obs_rad[None, :]) ** 2
        else:
            self._obs_pos = np.zeros((0, 3), dtype=float)
            self._min_dist_sq = np.zeros((0, 0), dtype=float)

    @property
    def path_stat_prefix(self) -> str:
        return "constrained_ompl"

    def geometry(self, waypoints: np.ndarray) -> PathGeometry:
        return SplinePath(waypoints)

    # --- template overrides ----------------------------------------------------

    def _clear_error_detail(self) -> str:
        return "hitting an obstacle or surface body"

    def _is_clear(self, q: np.ndarray) -> bool:
        """Collision and optional surface-body clearance check using fast Pinocchio FK when available."""
        assert self.sim.surface is not None
        need_body = self.sim.surface.has_body_clearance
        if self._pin_model is not None and self._pin_data is not None and self._sphere_parents:
            pin.forwardKinematics(self._pin_model, self._pin_data, q)
            centers = np.empty((len(self._sphere_parents), 3), dtype=float)
            for idx, joint in enumerate(self._sphere_parents):
                oMi = self._pin_data.oMi[joint]
                centers[idx] = oMi.rotation @ self._sphere_locals[idx] + oMi.translation
            if len(self._obs_pos) > 0:
                diff = centers[:, None, :] - self._obs_pos[None, :, :]
                if np.any(np.sum(diff * diff, axis=-1) < self._min_dist_sq):
                    return False
            if need_body and self.sim.surface.body_penetrates(centers[None], self._sphere_radii):
                return False
            return True
        if self.sim.collision.obstacles and not self.sim.collision.is_collision_free(q):
            return False
        if need_body and self.sim.surface_body_penetrates(q[None]):
            return False
        return True

    def _prepare_endpoint(self, q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Project ``q`` onto ``h(q) = 0`` via damped Gauss-Newton within joint bounds when ``||h(q)|| > tol``."""
        assert self.sim.surface is not None
        q_cur = np.clip(np.asarray(q, dtype=float), lower, upper)
        eye_m = START_PROJECT_DAMPING * np.eye(self.sim.surface.constraint_dim, dtype=float)
        converged = False
        for _ in range(START_PROJECT_MAX_ITERS):
            pos, rot, j_pos, j_z = self.sim.tcp_kinematics_along(q_cur[None])
            h, j_h = self.sim.surface.compute_equality_constraint_and_jacobian(pos, rot, j_pos, j_z)
            r = h[0]
            if float(np.linalg.norm(r)) <= START_PROJECT_TOL:
                converged = True
                break
            jac = j_h[0]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + eye_m, -r)
            q_cur = np.clip(q_cur + dq, lower, upper)
        if not converged:
            pos, rot, _, _ = self.sim.tcp_kinematics_along(q_cur[None])
            residual_norm = float(np.linalg.norm(self.sim.surface.compute_equality_constraint(pos, rot)[0]))
            if residual_norm > CONSTRAINT_TOLERANCE:
                raise PlannerSolveError(
                    f"{self._error_prefix}: endpoint could not be projected onto the task manifold."
                )
        return q_cur

    def _goal_sort_key(self, q_start: np.ndarray) -> Callable[[np.ndarray], float]:
        m_start = self._smoother.mass_matrix(q_start)
        return lambda q_g: float((q_g - q_start) @ m_start @ (q_g - q_start))

    def _try_direct_paths(
        self, q_start: np.ndarray, valid_goals: list[np.ndarray], lower: np.ndarray, upper: np.ndarray
    ) -> list[np.ndarray]:
        direct_paths: list[np.ndarray] = []
        for q_goal in valid_goals[:DIRECT_CHORD_GOALS]:
            chord = self._smoother.build_projected_chord(q_start, q_goal, lower, upper)
            if chord is not None:
                direct_paths.append(self._smoother.smooth(chord, lower, upper))
        return direct_paths

    def _postprocess_candidate(self, path: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        return self._smoother.smooth(path, lower, upper)

    def _score_path(self, path: np.ndarray) -> float:
        return self._smoother.compute_kinetic_energy(path)

    def _connect(
        self, q_start: np.ndarray, goals: list[np.ndarray], lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        """Solve constrained RRT-Connect on ``ob.ProjectedStateSpace`` and return manifold-interpolated waypoints."""
        space = self._build_bounded_space(lower, upper)
        self._constraint.setTolerance(CONSTRAINT_TOLERANCE)
        css = ob.ProjectedStateSpace(space, self._constraint)
        css.setDelta(CONSTRAINED_STEP_DELTA)
        csi = ob.ConstrainedSpaceInformation(css)

        def is_valid(state: ob.State) -> bool:
            q = np.array([state[j] for j in range(self.n_joints)], dtype=float)
            if np.any(q < lower) or np.any(q > upper):
                return False
            return self._is_clear(q) and self.sim.in_workspace(q)

        csi.setStateValidityChecker(is_valid)
        csi.setStateValidityCheckingResolution(VALIDITY_RESOLUTION)
        csi.setup()

        problem = ob.ProblemDefinition(csi)
        start_state = css.allocState()
        start_state.copy(q_start.tolist())
        problem.addStartState(start_state)
        goal_states = ob.GoalStates(csi)
        for q_goal in goals:
            g_state = css.allocState()
            g_state.copy(q_goal.tolist())
            goal_states.addState(g_state)
        problem.setGoal(goal_states)

        path = self._solve_rrt_connect(
            csi,
            problem,
            f"Constrained OMPL: RRT-Connect found no manifold path within {self.timeout} s.",
        )
        num_samples = max(2, int(np.ceil(float(path.length()) / INTERPOLATION_STEP)) + 1)
        path.interpolate(num_samples)
        return np.array(
            [[path.getState(k)[j] for j in range(self.n_joints)] for k in range(path.getStateCount())],
            dtype=float,
        )
