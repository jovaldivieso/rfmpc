from __future__ import annotations

import contextlib
import ctypes
import fcntl
import functools
import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Any

import casadi as ca
import numpy as np

from planning.projector.graph_solution import GraphSolution
from planning.projector.surface_constraints import (
    TILT_CONSTRAINT_SCALE,
    linearize_surface_constraints,
    num_tcp_rows,
    num_tcp_slacks,
    surface_slack_indices,
)
from planning.projector.tracking_cost import TrackingCost
from systems.triple_integrator_base import TripleIntegratorBase

SLACK_LINEAR_WEIGHT = 1e3
SLACK_QUADRATIC_WEIGHT = 1.0
SLACK_TOLERANCE = 1e-3  # [m]
QP_ITERATION_LIMIT = 50
ACCEPTED_QP_STATUS = (0, 2)  # ACADOS_SUCCESS (0), ACADOS_MAXITER (2)
LIMIT_TOLERANCE = 1e-6
SURFACE_SQP_PASSES = 8
SURFACE_DAMPING_THRESHOLD = 0.15  # [rad]
ACADOS_DIRECTORY = Path(__file__).resolve().parents[2] / "third_party" / "acados"
CACHE_DIRECTORY = Path(__file__).resolve().parents[2] / ".acados_cache"
SOLVER_OPTIONS: dict[str, Any] = {
    "integrator_type": "DISCRETE",
    "nlp_solver_type": "SQP_RTI",
    "hessian_approx": "GAUSS_NEWTON",
    "qp_solver": "PARTIAL_CONDENSING_HPIPM",
    "hpipm_mode": "SPEED",
    "qp_solver_warm_start": 2,
    "qp_solver_iter_max": QP_ITERATION_LIMIT,
    "print_level": 0,
}


@functools.lru_cache(maxsize=1)
def ensure_acados_loaded() -> tuple[float, Any, Any, Any, Any]:
    """Load acados shared libraries with ``RTLD_GLOBAL`` and return ``acados_template`` symbols lazily."""
    os.environ.setdefault("ACADOS_SOURCE_DIR", str(ACADOS_DIRECTORY))
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    for library in ("blasfeo", "hpipm", "qpOASES_e", "acados"):
        lib_path = Path(os.environ["ACADOS_SOURCE_DIR"]) / "lib" / f"lib{library}{suffix}"
        if lib_path.exists():
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)

    from acados_template import ACADOS_INFTY, AcadosModel, AcadosOcp, AcadosOcpSolver
    from acados_template.utils import get_acados_path

    return ACADOS_INFTY, AcadosModel, AcadosOcp, AcadosOcpSolver, get_acados_path


def acados_commit_hash() -> str:
    """Installed acados git commit hash string (used to key cached compiled C solvers)."""
    _, _, _, _, get_acados_path = ensure_acados_loaded()
    commit_path = Path(get_acados_path()) / "lib" / "git_commit_hash"
    return commit_path.read_text() if commit_path.exists() else ""


def load_cached_solver(ocp: Any) -> Any:
    """Load (or generate/build if absent) the ``AcadosOcpSolver`` for ``ocp`` under an exclusive cache lock."""
    _, _, _, acados_ocp_solver_cls, _ = ensure_acados_loaded()
    directory = Path(ocp.code_gen_options.code_export_directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with open(directory.parent / f"{directory.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with contextlib.redirect_stdout(io.StringIO()):
            return acados_ocp_solver_cls(ocp, generate=False, build=False, verbose=False)


class AcadosKinematicGraph:
    """
    The projection problem of ``TrajectoryProjector``: tracking a reference chunk of joint positions within the plant's
    limits, clear of the obstacles and, on a system with a surface, on it with the arm's spheres above it.

    Without obstacles (``with_obstacles=False``) the problem has no half-spaces and no slack: the plant's limits are its
    only constraints. ``enforce_surface=False`` keeps only the sphere clearances of the surface.

    Problem (Direct Multiple Shooting, Horizon N)
    ---------------------------------------------
    State (nx = 3n)          x_k = [q_k, v_k, a_k]: positions, velocities, and accelerations.
    Action (nu = n)          u_k = j_k: jerks.
    Decision variables       X = [x_0 .. x_N] (nx, N + 1), U = [u_0 .. u_{N-1}] (nu, N), and slack S (num_slacks, N):
                             one per bounding sphere and node, shared by its obstacle half-spaces, one per sphere for its
                             surface clearance, and one each for the TCP standoff, its tilt, and its lateral bounds.
    Parameters               x_init, the reference q_ref (N, n), and the linearized rows (A_k, lb_k, ub_k), P per node.

    Cost                     sum_{k=1..N} ( ||q_k - q_ref,k||^2 + w_v ||v_k||^2 + w_a ||a_k||^2 ) + w_u sum_{k=0..N-1} ||u_k||^2
                             + beta ||x_N[rest]||^2 + w_1 sum(S) + w_2 ||S||_F^2
                             with the weights of ``TrackingCost`` (beta = its terminal weight, on the velocities and
                             accelerations of node N) and w_1 = 10^3, w_2 = 1.

    Constraints              x_0 = x_init
                             x_{k+1} = A_d x_k + B_d u_k + c          triple integrator (``discrete_dynamics_matrices``)
                             -u_max <= u_k <= u_max                   action limits, k = 0 .. N-1
                             x_lower <= x_k <= x_upper                the finite state limits, k = 1 .. N
                             lb_k - s_k <= A_k q_k <= ub_k + s_k      k = 1 .. N, s_k >= 0, the first-order rows of
                               - n^T J_s q_k >= b                       the free-space half-spaces of every sphere
                                                                        (``SphereCollisionModel``), up to MAX_SET_SIZE
                               - |h_0(q_k)| <= tol                      the TCP standoff from the surface
                               - |h_1,2(q_k)| <= sqrt(2) sin(theta/2)   the TCP tilt (half-angle residual, scaled by
                                                                        ``TILT_CONSTRAINT_SCALE``)
                               - lateral rows                           the TCP within the surface patch
                               - d_s(q_k) >= r_s + margin               every sphere above the surface

    Solver Choice (acados, SQP-RTI with HPIPM)
    ------------------------------------------
    The dynamics, the limits and the linearized rows are affine and the cost is a positive definite quadratic, so one
    real-time iteration solves the problem exactly: a convex QP with the stage structure of an optimal control problem,
    which **HPIPM** solves with an interior point method that factorizes the KKT system stage by stage (a Riccati
    recursion, linear in N), in its speed mode. The rows are acados' linear constraints ``lg <= C x_k <= ug``, set before
    every solve; the slacks are shared through ``idxs_rev`` with the cost w_1 s + w_2 s^2 (exact penalty), as in
    SafeFlowMPC's filter. A free-space set holds at most ``MAX_SET_SIZE`` half-spaces per sphere, so the problem does not
    grow with the obstacles. acados reports a QP at its iteration limit as a success; the graph reads the QP status
    itself (``ACCEPTED_QP_STATUS``), checks the plan against the state limits, and takes as its slack the deepest
    violation of a row by that plan. A solution whose slack exceeds the owner's tolerance (``SLACK_TOLERANCE`` unless it
    asks for another) is rejected.

    acados generates and compiles C code that depends only on the dimensions, the dynamics, the slack layout and the
    solver options (weights, limits and rows are set at run time). It is kept in ``CACHE_DIRECTORY`` under a name derived
    from those, built once under a file lock and loaded by every later process.

    Initial guess strategy
    ----------------------
    The owner sets the initial values of ``X`` and ``U`` (``set_initial``) and linearizes the rows along its reference
    (``update_collision_halfspaces``, after ``set_state``); the surface rows are linearized at the first of the reference,
    the initial guess, and the held current position that lies on the surface. HPIPM starts from the previous solve's
    primal and dual solution (``qp_solver_warm_start`` 2): the flow steps of a tick solve nearly the same QP. A failed
    solve, and ``reset``, clear that memory. A solution that penetrates, leaves the surface, or exceeds the slack
    tolerance is relinearized around itself within the same free-space sets and solved again: once without surface rows,
    up to ``SURFACE_SQP_PASSES`` times with them (damped by half when a step exceeds ``SURFACE_DAMPING_THRESHOLD``). The
    best solution by (penetrates, leaves the surface, slack) is kept; a solution still above the slack tolerance, or a
    failed first solve, raises ``RuntimeError``.

    The plan returned is the exact consequence of its actions: the actions are clipped to their limits and the states
    rolled out from x_init through the dynamics.
    """

    def __init__(
        self,
        simulator: TripleIntegratorBase,
        horizon: int,
        cost: TrackingCost,
        with_obstacles: bool = True,
        enforce_surface: bool = True,
    ) -> None:
        acados_infty, _, _, _, _ = ensure_acados_loaded()
        self.sim = simulator
        self.N = int(horizon)
        self.n_joints = n = simulator.n
        nx, nu, N = self.sim.nx, self.sim.nu, self.N

        obs_spheres = self.sim.collision.num_spheres if with_obstacles else 0
        set_size = self.sim.collision.free_space.size if with_obstacles else 0
        self._num_obs_halfspaces = obs_spheres * set_size
        self._num_obs_slacks = obs_spheres if self._num_obs_halfspaces > 0 else 0

        self._enforce_surface_body = bool(with_obstacles and self.sim.surface is not None)
        self._enforce_surface = bool(self._enforce_surface_body and enforce_surface)
        if self._enforce_surface_body:
            assert self.sim.surface is not None
            num_body_spheres = len(self.sim.collision_spheres(np.zeros(n))[2])
            tcp_rows = num_tcp_rows(self.sim.surface) if self._enforce_surface else 0
            tcp_slacks = num_tcp_slacks(self.sim.surface) if self._enforce_surface else 0
            self._num_surface_rows = tcp_rows + num_body_spheres
            self._num_surface_slacks = tcp_slacks + num_body_spheres
            surface_slack_map = self._num_obs_slacks + surface_slack_indices(
                self.sim.surface, num_body_spheres, include_tcp=self._enforce_surface
            )
        else:
            self._num_surface_rows = 0
            self._num_surface_slacks = 0
            surface_slack_map = np.empty(0, dtype=int)

        self.num_halfspaces = P = self._num_obs_halfspaces + self._num_surface_rows
        self.num_slacks = self._num_obs_slacks + self._num_surface_slacks
        obs_slack_map = (
            np.repeat(np.arange(self._num_obs_slacks, dtype=int), set_size)
            if self._num_obs_halfspaces > 0
            else np.empty(0, dtype=int)
        )
        self._row_slack_map = np.concatenate([obs_slack_map, surface_slack_map])
        self._q_current: np.ndarray | None = None
        self._sets: tuple[np.ndarray, np.ndarray] | None = None
        self._q_lin: np.ndarray | None = None

        self._A_d, self._B_d, self._c = self.sim.discrete_dynamics_matrices()

        lower = np.asarray(self.sim.state_lower_bounds, dtype=float)
        upper = np.asarray(self.sim.state_upper_bounds, dtype=float)
        self._bounded = np.flatnonzero(np.isfinite(lower) | np.isfinite(upper))
        self._lower = np.where(np.isfinite(lower), lower, -acados_infty)[self._bounded]
        self._upper = np.where(np.isfinite(upper), upper, acados_infty)[self._bounded]
        self._max_action = np.asarray(self.sim.max_action, dtype=float) * np.ones(nu)

        self._solver = self._load(self._formulation(set_size))
        self._set_cost(cost)
        for k in range(N + 1):
            if k >= 1:
                self._solver.constraints_set(k, "lbx", self._lower)
                self._solver.constraints_set(k, "ubx", self._upper)
            if k < N:
                self._solver.constraints_set(k, "lbu", -self._max_action)
                self._solver.constraints_set(k, "ubu", self._max_action)
        self._x0 = np.zeros(nx)
        self._halfspace_rows = np.zeros((P, nx))
        self._A_lin = np.zeros((N, P, n))
        self._lb_lin = np.zeros((N, P))
        self._ub_lin = np.full((N, P), np.inf)
        self.set_initial(0.0, 0.0)

    def _key(self, set_size: int) -> str:
        """Content-addressed cache directory name covering everything the compiled solver depends on."""
        base_parts = (
            self.sim.nx,
            self.sim.nu,
            self.N,
            self.num_halfspaces,
            self.num_slacks,
            set_size,
            self._bounded,
            self._A_d,
            self._B_d,
            self._c,
            sorted(SOLVER_OPTIONS.items()),
            SLACK_LINEAR_WEIGHT,
            SLACK_QUADRATIC_WEIGHT,
            acados_commit_hash(),
        )
        parts = base_parts + (self._row_slack_map,) if self._num_surface_rows > 0 else base_parts
        digest = hashlib.sha1()
        for part in parts:
            digest.update(repr(part.tolist() if isinstance(part, np.ndarray) else part).encode())
        return digest.hexdigest()[:16]

    def _formulation(self, set_size: int):
        """Construct the parametric ``AcadosOcp`` with placeholders updated at solve time."""
        acados_infty, acados_model_cls, acados_ocp_cls, _, _ = ensure_acados_loaded()
        nx, nu, N, P, S = self.sim.nx, self.sim.nu, self.N, self.num_halfspaces, self.num_slacks
        key = self._key(set_size)
        model = acados_model_cls()
        model.name = f"projection_{key}"
        model.x, model.u = ca.SX.sym("x", nx), ca.SX.sym("u", nu)
        model.disc_dyn_expr = ca.DM(self._A_d) @ model.x + ca.DM(self._B_d) @ model.u + ca.DM(self._c)

        ocp = acados_ocp_cls()
        ocp.model = model
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = float(N)
        for name, value in SOLVER_OPTIONS.items():
            setattr(ocp.solver_options, name, value)
        ocp.solver_options.cost_scaling = np.ones(N + 1)

        ocp.cost.cost_type = ocp.cost.cost_type_0 = ocp.cost.cost_type_e = "LINEAR_LS"
        Vx = np.zeros((nx + nu, nx))
        Vx[:nx, :nx] = np.eye(nx)
        Vu = np.zeros((nx + nu, nu))
        Vu[nx:, :nu] = np.eye(nu)
        ocp.cost.Vx = ocp.cost.Vx_0 = Vx
        ocp.cost.Vu = ocp.cost.Vu_0 = Vu
        ocp.cost.W = ocp.cost.W_0 = np.eye(nx + nu)
        ocp.cost.yref = ocp.cost.yref_0 = np.zeros(nx + nu)
        ocp.cost.Vx_e, ocp.cost.W_e, ocp.cost.yref_e = np.eye(nx), np.eye(nx), np.zeros(nx)

        constraints = ocp.constraints
        constraints.x0 = np.zeros(nx)
        constraints.idxbu, constraints.lbu, constraints.ubu = np.arange(nu), -np.ones(nu), np.ones(nu)
        nb = len(self._bounded)
        constraints.idxbx, constraints.lbx, constraints.ubx = self._bounded, -np.ones(nb), np.ones(nb)
        constraints.idxbx_e, constraints.lbx_e, constraints.ubx_e = self._bounded, -np.ones(nb), np.ones(nb)
        if P > 0:
            constraints.C, constraints.D = np.zeros((P, nx)), np.zeros((P, nu))
            constraints.lg, constraints.ug = -acados_infty * np.ones(P), acados_infty * np.ones(P)
            constraints.C_e, constraints.lg_e, constraints.ug_e = (
                np.zeros((P, nx)),
                -acados_infty * np.ones(P),
                acados_infty * np.ones(P),
            )
            constraints.idxs_rev = np.concatenate([-np.ones(nu + nb, dtype=int), self._row_slack_map])
            constraints.idxs_rev_e = np.concatenate([-np.ones(nb, dtype=int), self._row_slack_map])
            constraints.ls, constraints.us, constraints.ls_e, constraints.us_e = (np.zeros(S) for _ in range(4))
            for suffix in ("", "_e"):
                for side in ("l", "u"):
                    setattr(ocp.cost, f"z{side}{suffix}", SLACK_LINEAR_WEIGHT * np.ones(S))
                    setattr(ocp.cost, f"Z{side}{suffix}", 2.0 * SLACK_QUADRATIC_WEIGHT * np.ones(S))

        directory = CACHE_DIRECTORY / key
        ocp.code_gen_options.code_export_directory = str(directory)
        ocp.code_gen_options.json_file = str(directory / "acados_ocp.json")
        return ocp

    @staticmethod
    def _load(ocp):
        """Load the compiled cached solver for ``ocp``."""
        return load_cached_solver(ocp)

    def _set_cost(self, cost: TrackingCost) -> None:
        n, nu, N = self.n_joints, self.sim.nu, self.N
        state = np.concatenate([np.ones(n), cost.velocity_weight * np.ones(n), cost.acceleration_weight * np.ones(n)])
        stage = 2.0 * np.diag(np.concatenate([state, cost.jerk_weight * np.ones(nu)]))
        terminal = state.copy()
        terminal[list(self.sim.rest_state_indices)] += cost.terminal_weight
        for k in range(N):
            self._solver.cost_set(k, "W", stage)
        self._solver.cost_set(N, "W", 2.0 * np.diag(terminal))

    def set_state(self, x0: np.ndarray) -> None:
        """Set the initial horizon state ``x0``."""
        self._x0 = np.array(x0, dtype=float)
        self._q_current = self._x0[: self.n_joints]
        self._solver.constraints_set(0, "lbx", self._x0)
        self._solver.constraints_set(0, "ubx", self._x0)

    def set_reference(self, q_ref: np.ndarray) -> None:
        """Set reference positions ``(N, n)`` for stages 1 .. N."""
        q_ref = np.asarray(q_ref, dtype=float)
        if q_ref.shape != (self.N, self.n_joints):
            raise ValueError(f"The reference must have shape {(self.N, self.n_joints)}, got {q_ref.shape}.")
        rest = self.sim.nx - self.n_joints
        for k in range(1, self.N):
            self._solver.cost_set(k, "yref", np.concatenate([q_ref[k - 1], np.zeros(rest + self.sim.nu)]))
        self._solver.cost_set(self.N, "yref", np.concatenate([q_ref[-1], np.zeros(rest)]))

    def set_initial(self, states: np.ndarray, actions: np.ndarray) -> None:
        """Set the initial state and action guesses for the next solve."""
        self._initial_states = np.array(np.broadcast_to(states, (self.sim.nx, self.N + 1)), dtype=float)
        self._initial_actions = np.array(np.broadcast_to(actions, (self.sim.nu, self.N)), dtype=float)

    def reset(self) -> None:
        """Clear warm-start guesses and internal solver memory for a fresh episode."""
        self.set_initial(0.0, 0.0)
        self._q_lin = None
        self._solver.reset()

    def _surface_linearization_point(self, q_ref: np.ndarray) -> np.ndarray:
        """On-surface linearization point for the first SQP pass: ``q_ref`` when feasible, else warm/held state."""
        pos_tol = SLACK_TOLERANCE
        tilt_tol = SLACK_TOLERANCE / TILT_CONSTRAINT_SCALE
        q_surf = np.asarray(q_ref, dtype=float)
        if not self.sim.surface_violated(q_surf, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
            return q_surf
        q_init = self._initial_states[: self.n_joints, 1:].T
        if not self.sim.surface_violated(q_init, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
            return q_init.copy()
        if self._q_current is not None:
            q_hold = np.tile(self._q_current, (self.N, 1))
            if not self.sim.surface_violated(q_hold, extra_pos_tol=pos_tol, extra_tilt_tol=tilt_tol):
                return q_hold
        return q_surf

    def update_collision_halfspaces(self, q_ref: np.ndarray) -> None:
        """Update linearized free-space sets and surface constraints around ``q_ref``."""
        if self.num_halfspaces == 0:
            return
        A_parts, lb_parts, ub_parts = [], [], []
        if self._num_obs_halfspaces > 0:
            self._sets, A_obs, b_obs = self.sim.collision.linearized_sets(self._q_current, q_ref)
            A_parts.append(A_obs)
            lb_parts.append(b_obs)
            ub_parts.append(np.full_like(b_obs, np.inf))
        if self._num_surface_rows > 0:
            q_surf = self._surface_linearization_point(q_ref) if self._enforce_surface else np.asarray(q_ref, dtype=float)
            self._q_lin = q_surf.copy()
            A_surf, lb_surf, ub_surf = linearize_surface_constraints(
                self.sim, q_surf, include_tcp=self._enforce_surface
            )
            A_parts.append(A_surf)
            lb_parts.append(lb_surf)
            ub_parts.append(ub_surf)
        self._set_linearization(
            np.concatenate(A_parts, axis=1),
            np.concatenate(lb_parts, axis=1),
            np.concatenate(ub_parts, axis=1),
        )

    def _linearize_sets(self, q_ref: np.ndarray) -> None:
        A_parts, lb_parts, ub_parts = [], [], []
        if self._num_obs_halfspaces > 0:
            A_obs, b_obs = self.sim.collision.linearize(self._sets, q_ref)
            A_parts.append(A_obs)
            lb_parts.append(b_obs)
            ub_parts.append(np.full_like(b_obs, np.inf))
        if self._num_surface_rows > 0:
            self._q_lin = np.asarray(q_ref, dtype=float).copy()
            A_surf, lb_surf, ub_surf = linearize_surface_constraints(
                self.sim, q_ref, include_tcp=self._enforce_surface
            )
            A_parts.append(A_surf)
            lb_parts.append(lb_surf)
            ub_parts.append(ub_surf)
        self._set_linearization(
            np.concatenate(A_parts, axis=1),
            np.concatenate(lb_parts, axis=1),
            np.concatenate(ub_parts, axis=1),
        )

    def _set_linearization(self, A: np.ndarray, lb: np.ndarray, ub: np.ndarray | None = None) -> None:
        """Install linear stage constraints ``lb[k] <= A[k] q_{k+1} <= ub[k]`` across stages 1 .. N."""
        acados_infty, _, _, _, _ = ensure_acados_loaded()
        A = self._A_lin = np.asarray(A, dtype=float).reshape(self.N, self.num_halfspaces, self.n_joints)
        lb = self._lb_lin = np.asarray(lb, dtype=float).reshape(self.N, self.num_halfspaces)
        ub_arr = np.full_like(lb, np.inf) if ub is None else np.asarray(ub, dtype=float).reshape(self.N, self.num_halfspaces)
        self._ub_lin = ub_arr
        lb_acados = np.where(np.isposinf(lb), acados_infty, np.where(np.isneginf(lb), -acados_infty, lb))
        ub_acados = np.where(np.isposinf(ub_arr), acados_infty, np.where(np.isneginf(ub_arr), -acados_infty, ub_arr))
        rows = self._halfspace_rows
        for k in range(1, self.N + 1):
            rows[:, : self.n_joints] = A[k - 1]
            self._solver.constraints_set(k, "C", rows, api="new")
            self._solver.constraints_set(k, "lg", lb_acados[k - 1])
            self._solver.constraints_set(k, "ug", ub_acados[k - 1])

    def solve(self, slack_tolerance: float = SLACK_TOLERANCE) -> GraphSolution:
        """Solve the linearized OCP and run damped SQP relinearization when obstacles/surface/slack fail."""
        states, actions, max_slack, penetrates, violates_surface = self._refine_if_rejected(
            *self._solve_once(), slack_tolerance=slack_tolerance
        )
        if max_slack > slack_tolerance:
            raise RuntimeError(f"The obstacle slack of the solution exceeds {slack_tolerance} m.")
        return GraphSolution(states, actions, max_slack, penetrates, violates_surface)

    def _solve_once(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Run one QP solve from the current initial guesses and return ``(states, actions, max_slack)``."""
        solver = self._solver
        for k in range(self.N + 1):
            solver.set(k, "x", self._initial_states[:, k])
            if k < self.N:
                solver.set(k, "u", self._initial_actions[:, k])
        status = solver.solve()
        qp_status = int(np.atleast_1d(solver.get_stats("qp_stat"))[-1])
        actions = np.stack([solver.get(k, "u") for k in range(self.N)], axis=1)
        if status != 0 or qp_status not in ACCEPTED_QP_STATUS or not np.all(np.isfinite(actions)):
            solver.reset()
            raise RuntimeError(f"The solver failed (return status {status}, QP status {qp_status}).")
        actions = np.clip(actions, -self._max_action[:, None], self._max_action[:, None])
        states = self._rollout(self._x0, actions)
        bounded = states[self._bounded, 1:]
        if np.any(bounded < self._lower[:, None] - LIMIT_TOLERANCE) or np.any(bounded > self._upper[:, None] + LIMIT_TOLERANCE):
            solver.reset()
            raise RuntimeError(f"The solver failed: its plan leaves the state limits (QP status {qp_status}).")
        return states, actions, self._max_violation(states)

    def _max_violation(self, states: np.ndarray) -> float:
        if self.num_halfspaces == 0:
            return 0.0
        q = states[: self.n_joints, 1:].T
        value = np.einsum("kpn,kn->kp", self._A_lin, q)
        lower_viol = np.where(np.isfinite(self._lb_lin), self._lb_lin - value, 0.0)
        upper_viol = np.where(np.isfinite(self._ub_lin), value - self._ub_lin, 0.0)
        return max(0.0, float(np.max(lower_viol)), float(np.max(upper_viol)))

    def _rollout(self, x0: np.ndarray, actions: np.ndarray) -> np.ndarray:
        states = np.empty((len(x0), actions.shape[1] + 1))
        states[:, 0] = x0
        for k in range(actions.shape[1]):
            states[:, k + 1] = self._A_d @ states[:, k] + self._B_d @ actions[:, k] + self._c
        return states

    def _penetrates(self, states: np.ndarray) -> bool:
        q = states[: self.n_joints, 1:].T
        return (not self.sim.collision.trajectory_is_collision_free(q)) or (
            self._enforce_surface_body and self.sim.surface_body_penetrates(q)
        )

    def _violates_surface(self, states: np.ndarray, slack_tolerance: float = SLACK_TOLERANCE) -> bool:
        if not self._enforce_surface:
            return False
        return self.sim.surface_violated(
            states[: self.n_joints, 1:].T,
            extra_pos_tol=slack_tolerance,
            extra_tilt_tol=slack_tolerance / TILT_CONSTRAINT_SCALE,
        )

    @staticmethod
    def _candidate_merit(penetrates: bool, violates_surface: bool, max_slack: float) -> tuple[int, int, float]:
        """Lexicographic SQP acceptance key prioritizing collision/surface feasibility, then slack depth."""
        return (int(penetrates), int(violates_surface), float(max_slack))

    def _refine_if_rejected(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        max_slack: float,
        slack_tolerance: float = SLACK_TOLERANCE,
    ) -> tuple[np.ndarray, np.ndarray, float, bool, bool]:
        """Relinearize and resolve if the initial solve penetrates, violates the surface, or exceeds slack tolerance."""
        penetrates = self._penetrates(states)
        violates_surface = self._violates_surface(states, slack_tolerance)
        if self.num_halfspaces == 0 or not (penetrates or violates_surface or max_slack > slack_tolerance):
            return states, actions, max_slack, penetrates, violates_surface
        best = (states, actions, max_slack, penetrates, violates_surface)
        best_merit = self._candidate_merit(penetrates, violates_surface, max_slack)
        if not self._enforce_surface:
            self.set_initial(states, actions)
            self._linearize_sets(states[: self.n_joints, 1:].T)
            try:
                cand_states, cand_actions, cand_slack = self._solve_once()
            except RuntimeError:
                return best
            cand_penetrates = self._penetrates(cand_states)
            cand_violates = self._violates_surface(cand_states, slack_tolerance)
            if self._candidate_merit(cand_penetrates, cand_violates, cand_slack) < best_merit:
                return cand_states, cand_actions, cand_slack, cand_penetrates, cand_violates
            return best

        cur_states, cur_actions = states, actions
        q_lin = self._q_lin.copy() if self._q_lin is not None else cur_states[: self.n_joints, 1:].T.copy()
        for _ in range(SURFACE_SQP_PASSES):
            q_next = cur_states[: self.n_joints, 1:].T
            step_size = float(np.max(np.abs(q_next - q_lin)))
            weight = 1.0 if step_size <= SURFACE_DAMPING_THRESHOLD else 0.5
            q_lin = (1.0 - weight) * q_lin + weight * q_next
            self.set_initial(cur_states, cur_actions)
            self._linearize_sets(q_lin)
            try:
                next_states, next_actions, next_slack = self._solve_once()
            except RuntimeError:
                break
            next_penetrates = self._penetrates(next_states)
            next_violates = self._violates_surface(next_states, slack_tolerance)
            cur_states, cur_actions = next_states, next_actions
            next_merit = self._candidate_merit(next_penetrates, next_violates, next_slack)
            if next_merit < best_merit:
                best = (next_states, next_actions, next_slack, next_penetrates, next_violates)
                best_merit = next_merit
            if not (next_penetrates or next_violates or next_slack > slack_tolerance):
                break
        return best
