"""Pinocchio and CasADi kinematics of the FR3 arm, built once from ``franka_model`` (see ``franka_kinematics``).

``fk`` maps a configuration to the TCP position (3) and rotation matrix (3 x 3) and is symbolic-friendly, so planners
and projectors can use it inside their own problems. ``inverse_kinematics`` and ``follow_pose`` share one SE(3)
Levenberg-Marquardt solver whose steps are box-constrained QPs within the joint limits.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import casadi as ca
import numpy as np
import pinocchio as pin
import scipy.optimize

from .collision_spheres import fit_collision_spheres
from .franka_model import Q_READY, TCP_FRAME, build_model, build_robot

# The bounding spheres of the links are fitted to the collision meshes with this radius at most: smaller ones fit the arm
# more tightly but cost more constraints in the planners
COLLISION_SPHERE_MAX_RADIUS = 0.08

IK_TOLERANCE = 1e-6  # position error [m] and SO(3) geodesic rotation error [rad]
IK_MAX_ITERATIONS = 100
IK_ATTEMPTS = 30
IK_SOLUTIONS = 5

IK_FOLLOW_MAX_ITERATIONS = 35
IK_FOLLOW_POS_TOL = 1e-4
IK_FOLLOW_ROT_TOL = 1e-3
IK_FOLLOW_ACCEPT_POS_TOL = 5e-4
IK_FOLLOW_ACCEPT_ROT_TOL = 5e-3
IK_FOLLOW_MAX_STEP = 0.25
IK_FOLLOW_CENTERING_GAIN = 0.05  # [rad] posture target step per unit of normalized offset from the middle of the joint range
IK_CENTERING_WEIGHT = 1e-4  # mu: weight of the posture target against the task
IK_FOLLOW_MAX_JUMP = 1.0
IK_CANDIDATE_MIN_DISTANCE = 1e-2  # [rad] minimum Euclidean distance between distinct multi-start IK solutions
LM_INITIAL_DAMPING = 1e-3
LM_DAMPING_DECAY = 0.5
LM_DAMPING_GROWTH = 5.0
LM_MIN_DAMPING = 1e-8
LM_MAX_DAMPING = 1e4
LM_MAX_DAMPING_TRIALS = 8
BOX_QP_MAX_ITERATIONS = 30
BOX_QP_BOUND_TOL = 1e-12
BOX_QP_STEP_EPS = 1e-15
BOX_QP_DUAL_TOL = 1e-10
SE3_SMALL_ANGLE_TOL = 1e-6  # Taylor threshold for sin/cos ratios in SE(3) log and Jlog6
SE3_ANTIPODAL_TOL = 1e-4  # angle margin below pi using Pinocchio fallback near antipodal rotations
_AXIS_COL = {"X": 0, "Y": 1, "Z": 2}


@functools.lru_cache(maxsize=None)
def franka_kinematics() -> FrankaKinematics:
    """The kinematics of the TCP (forward kinematics, link spheres, and SE(3) LM IK), built once per process, with the
    spheres fitted to the collision meshes."""
    model = build_model()
    spheres = fit_collision_spheres(build_robot().collision_model, COLLISION_SPHERE_MAX_RADIUS)
    return FrankaKinematics(model, model.getFrameId(TCP_FRAME), spheres)


def _axis_rotation(axis: str, angle: ca.SX) -> ca.SX:
    cosine, sine = ca.cos(angle), ca.sin(angle)
    rotation = ca.SX.eye(4)
    first, second = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
    rotation[first, first], rotation[first, second] = cosine, -sine
    rotation[second, first], rotation[second, second] = sine, cosine
    return rotation


def _homogeneous(placement: pin.SE3) -> ca.DM:
    return ca.DM(placement.homogeneous)


def _skew_batch(vectors: np.ndarray) -> np.ndarray:
    """Skew-symmetric ``3 x 3`` matrices for batched vectors ``(..., 3)``."""
    zeros = np.zeros(vectors.shape[:-1], dtype=vectors.dtype)
    return np.stack(
        [
            np.stack([zeros, -vectors[..., 2], vectors[..., 1]], axis=-1),
            np.stack([vectors[..., 2], zeros, -vectors[..., 0]], axis=-1),
            np.stack([-vectors[..., 1], vectors[..., 0], zeros], axis=-1),
        ],
        axis=-2,
    )


def _se3_log_and_inv_left_jacobian(r_rel: np.ndarray, p_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact batched SE(3) logarithm ``xi = [rho, phi]`` and inverse left Jacobian ``J_l(xi)^{-1}``.

    Formula (Barfoot, *State Estimation for Robotics*, Eq. 7.85-7.86 / Pinocchio ``log6`` and ``Jlog6(rel^-1)``):
        Phi = (theta / (2 sin theta)) (R - R^T),   J_SO3^{-1} = I - 0.5 Phi + ((1 - (theta/2) cot(theta/2)) / theta^2) Phi^2,
        rho = J_SO3^{-1} p,   J_l(xi)^{-1} = [[J_SO3^{-1}, -J_SO3^{-1} Q(xi) J_SO3^{-1}], [0, J_SO3^{-1}]].
    Falls back to Taylor series for ``theta < SE3_SMALL_ANGLE_TOL`` and Pinocchio near ``theta = pi``.
    Shapes: ``r_rel (H, 3, 3)``, ``p_rel (H, 3)`` -> ``(xi (H, 6), j_inv (H, 6, 6))``.
    """
    batch = len(r_rel)
    trace = np.einsum("hii->h", r_rel)
    theta = np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0))
    antipodal = theta >= np.pi - SE3_ANTIPODAL_TOL
    small = (theta < SE3_SMALL_ANGLE_TOL) & ~antipodal
    regular = (~small) & ~antipodal

    th2 = theta * theta
    a_log = np.where(small, 0.5 + th2 / 12.0, 0.0)
    beta = np.where(small, 1.0 / 12.0 + th2 / 720.0, 0.0)
    c1 = np.where(small, 1.0 / 6.0 - th2 / 120.0, 0.0)
    c2 = np.where(small, -1.0 / 24.0 + th2 / 720.0, 0.0)
    c3 = np.where(small, 1.0 / 120.0 - th2 / 2520.0, 0.0)
    if np.any(regular):
        th = theta[regular]
        th2_r = th * th
        th3_r = th2_r * th
        th4_r = th2_r * th2_r
        th5_r = th4_r * th
        s_th, c_th = np.sin(th), np.cos(th)
        a_log[regular] = th / (2.0 * s_th)
        beta[regular] = (1.0 - 0.5 * th / np.tan(0.5 * th)) / th2_r
        c1[regular] = (th - s_th) / th3_r
        c2[regular] = (th2_r + 2.0 * c_th - 2.0) / (2.0 * th4_r)
        c3[regular] = (2.0 * th - 3.0 * s_th + th * c_th) / (2.0 * th5_r)

    phi_skew = a_log[:, None, None] * (r_rel - np.swapaxes(r_rel, -1, -2))
    phi = np.stack([phi_skew[:, 2, 1], phi_skew[:, 0, 2], phi_skew[:, 1, 0]], axis=-1)
    eye3 = np.broadcast_to(np.eye(3, dtype=np.float64), (batch, 3, 3))
    phi_sq = phi_skew @ phi_skew
    j_so3_inv = eye3 - 0.5 * phi_skew + beta[:, None, None] * phi_sq
    rho = np.einsum("hij,hj->hi", j_so3_inv, p_rel)

    rho_skew = _skew_batch(rho)
    pr = phi_skew @ rho_skew
    rp = rho_skew @ phi_skew
    prp = pr @ phi_skew
    p2r = phi_sq @ rho_skew
    rp2 = rho_skew @ phi_sq
    q_mat = (
        0.5 * rho_skew
        + c1[:, None, None] * (pr + rp + prp)
        + c2[:, None, None] * (p2r + rp2 - 3.0 * prp)
        + c3[:, None, None] * (pr @ phi_sq + phi_sq @ rp)
    )
    q_inv = -j_so3_inv @ q_mat @ j_so3_inv

    xi = np.concatenate([rho, phi], axis=-1)
    j_inv = np.zeros((batch, 6, 6), dtype=np.float64)
    j_inv[:, :3, :3] = j_so3_inv
    j_inv[:, :3, 3:] = q_inv
    j_inv[:, 3:, 3:] = j_so3_inv

    if np.any(antipodal):
        for idx in np.flatnonzero(antipodal):
            rel = pin.SE3(r_rel[idx], p_rel[idx])
            xi[idx] = pin.log6(rel).vector
            j_inv[idx] = np.array(pin.Jlog6(rel.inverse()), dtype=float)
    return xi, j_inv


def _solve_spd(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ x = rhs`` for a symmetric positive-definite matrix using Cholesky with a safe fallback."""
    try:
        factor = np.linalg.cholesky(matrix)
        return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    except np.linalg.LinAlgError:
        return np.linalg.solve(matrix, rhs)


def _solve_box_qp(
    H: np.ndarray,
    g: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    max_iter: int = BOX_QP_MAX_ITERATIONS,
) -> np.ndarray:
    """Solve ``min_{lo <= x <= hi} 0.5 x^T H x + g^T x`` for a small SPD ``H`` with a primal active-set method from
    ``x = 0`` (feasible: ``lo <= 0 <= hi``), one bound added or released per iteration; SciPy's ``lsq_linear`` on the
    Cholesky factor solves it if that does not finish within ``max_iter`` iterations."""
    n = H.shape[0]
    x = np.clip(np.zeros(n, dtype=float), lo, hi)
    active = np.zeros(n, dtype=np.int8)  # -1 = lower bound, +1 = upper bound, 0 = free
    for _ in range(max_iter):
        free = active == 0
        x_try = np.where(active < 0, lo, np.where(active > 0, hi, x))
        if np.any(free):
            rhs = -(g[free] + H[np.ix_(free, ~free)] @ x_try[~free])
            x_cand = x_try.copy()
            x_cand[free] = _solve_spd(H[np.ix_(free, free)], rhs)
        else:
            x_cand = x_try

        d = x_cand - x
        alpha = 1.0
        block_idx = -1
        block_side = 0
        for i in range(n):
            if active[i] != 0:
                continue
            if x_cand[i] < lo[i] - BOX_QP_BOUND_TOL and d[i] < -BOX_QP_STEP_EPS:
                step_alpha = (lo[i] - x[i]) / d[i]
                if step_alpha < alpha:
                    alpha = step_alpha
                    block_idx = i
                    block_side = -1
            elif x_cand[i] > hi[i] + BOX_QP_BOUND_TOL and d[i] > BOX_QP_STEP_EPS:
                step_alpha = (hi[i] - x[i]) / d[i]
                if step_alpha < alpha:
                    alpha = step_alpha
                    block_idx = i
                    block_side = 1
        if block_idx >= 0:
            x = np.clip(x + max(0.0, alpha) * d, lo, hi)
            active[block_idx] = block_side
            continue

        x = np.clip(x_cand, lo, hi)
        grad = H @ x + g
        worst_idx = -1
        worst_dual = -BOX_QP_DUAL_TOL
        for i in range(n):
            if active[i] < 0 and grad[i] < worst_dual:
                worst_dual = grad[i]
                worst_idx = i
            elif active[i] > 0 and -grad[i] < worst_dual:
                worst_dual = -grad[i]
                worst_idx = i
        if worst_idx >= 0:
            active[worst_idx] = 0
            continue
        return x

    factor = np.linalg.cholesky(H)
    target = -np.linalg.solve(factor, g)
    return scipy.optimize.lsq_linear(factor.T, target, bounds=(lo, hi)).x


class FrankaKinematics:
    """
    CasADi symbolic kinematics, link bounding spheres, and box-constrained SE(3) Levenberg-Marquardt IK of the FR3 arm.

    Built once from the reduced Pinocchio model (see ``franka_kinematics``) for a serial chain of revolute joints
    about their X, Y, or Z axes.

    Exports
    -------
    - ``fk(q) -> (p, R)``: TCP position ``p`` (3,) and rotation matrix ``R`` (3, 3) as a symbolic-friendly ``SX`` function.
    - ``collision_spheres(q) -> (centers, jacobians, radii)``: centers (S, 3), analytical position Jacobians
      ``J_s = dp_s/dq`` (S, 3, n), and radii (S,) of the bounding spheres of the links; ``collision_spheres_along`` does
      the same for the rows of a trajectory in one call, and ``collision_centers_along`` gives only the centers and the
      radii (the Jacobians are most of the cost, and the collision checks do not need them).
    - ``inverse_kinematics(p_d, R_d, q_init, ...) -> q``: SE(3) Levenberg-Marquardt from ``q_init`` within the joint
      limits.
    - ``follow_pose(q_prev, p_d, R_d) -> q``: the same, warm-started from the previous configuration of a path, with a
      joint-centering cost and a check against jumps between IK branches.

    Problem (Box-Constrained SE(3) Inverse Kinematics)
    --------------------------------------------------
    Decision variable        q in R^n (n = 7): joint angles.
    Error twist              xi(q) = log6(T_tcp(q)^-1 T_d) in se(3) ~ R^6, with xi(q + dq) = xi(q) - J dq to first order,
                             J = Jlog6(rel^-1) J_local (J_local the body Jacobian of the TCP, rel = T_tcp^-1 T_d).
    Cost                     min_q  0.5 ||xi(q)||_2^2 + 0.5 mu ||q - q_c||^2
                             q_c = q_init - k (q_init - q_mid) / half_range: a posture target a step of at most k per
                             joint toward the middle of the joint range, fixed for the solve (k = ``centering_gain``,
                             mu = ``IK_CENTERING_WEIGHT`` when k > 0, else 0)
    Constraints              q_lower <= q <= q_upper            joint position limits
    Solution                 ||rel.translation|| <= pos_tol and ||log3(rel.rotation)|| <= rot_tol (``IK_TOLERANCE``).

    Solver Choice (Levenberg-Marquardt with box-constrained steps, Pinocchio)
    -------------------------------------------------------------------------
    The task residual is zero at a solution, so Gauss-Newton converges quadratically near it; the damping lambda makes
    every step a descent direction far from it. Each step solves the box QP
        min_dq 0.5 ||xi - J dq||^2 + 0.5 mu ||q + dq - q_c||^2 + 0.5 lambda ||dq||^2,
        max(q_lower - q, -s) <= dq <= min(q_upper - q, s)
    (``_solve_box_qp``), so every iterate stays within the joint limits and s bounds the step per joint. The posture
    cost is small against the task: it moves the arm mainly where the task leaves it free, by at most k per solve,
    so a path followed pose after pose drifts toward the middle of the joint range without jumps.
    A step is accepted only if the cost decreases (lambda halves), else lambda grows 5x, at most 8 times per iteration;
    no accepted step ends the solve. Pinocchio gives the exact FK and Jacobians, so an iteration costs a few FK
    evaluations and a 7-D box QP. A solve that ends outside the acceptance
    tolerances (a local minimum, often against the joint limits) raises ``RuntimeError``.

    Initial guess strategy
    ----------------------
    ``inverse_kinematics`` starts from ``q_init`` clipped into the joint limits and returns it without iterating if it
    already reaches the pose. ``solve_ik`` is the multi-start around it: ``Q_READY``, then the reference configuration,
    then up to ``IK_ATTEMPTS`` uniformly random starts (a fixed seed), keeping up to ``IK_SOLUTIONS`` valid solutions and
    returning the one nearest ``Q_READY``. ``follow_pose`` starts from the previous configuration with small steps and
    the centering cost, and retries a plain solve from there if that fails.
    """

    def __init__(self, model: pin.Model, frame_id: int, spheres: list[tuple[int, np.ndarray, float]]) -> None:
        """``spheres``: the bounding spheres of the links as ``(joint, center in its frame, radius)``."""
        frame = model.frames[frame_id]
        if frame.parentJoint != model.njoints - 1 or any(model.parents[joint] != joint - 1 for joint in range(1, model.njoints)):
            raise ValueError("The kinematics need a serial chain with the frame on its last joint.")
        self._model = model
        self._data = model.createData()
        self._frame_id = frame_id
        self.n = model.nq
        self.lower, self.upper = model.lowerPositionLimit.copy(), model.upperPositionLimit.copy()
        self._q_mid = 0.5 * (self.lower + self.upper)
        self._half_range = np.maximum(0.5 * (self.upper - self.lower), 1e-6)

        q = ca.SX.sym("q", self.n)
        transform = ca.SX.eye(4)
        joint_frames: list[ca.SX] = []
        joint_axes: list[ca.SX] = []
        for joint in range(1, model.njoints):
            axis = model.joints[joint].shortname()[-1]
            if model.joints[joint].shortname() != f"JointModelR{axis}":
                raise ValueError(f"Joint {model.names[joint]} is not a revolute joint about a coordinate axis.")
            transform = transform @ _homogeneous(model.jointPlacements[joint]) @ _axis_rotation(axis, q[model.joints[joint].idx_q])
            joint_frames.append(transform)
            joint_axes.append(transform[:3, _AXIS_COL[axis]])
        transform = transform @ _homogeneous(frame.placement)
        tcp_origin = transform[:3, 3]
        tcp_rotation = transform[:3, :3]
        self.fk = ca.Function("fk", [q], [tcp_origin, tcp_rotation])
        pos_jac = ca.jacobian(tcp_origin, q)
        self._tcp_kin_fns = tuple(
            ca.Function(f"tcp_kin_{ax}", [q], [tcp_origin, tcp_rotation, pos_jac, ca.jacobian(tcp_rotation[:, ax], q)])
            for ax in range(3)
        )
        j_v = ca.horzcat(*[ca.cross(joint_axes[j], tcp_origin - joint_frames[j][:3, 3]) for j in range(self.n)])
        j_w = ca.horzcat(*joint_axes)
        j_local = ca.vertcat(tcp_rotation.T @ j_v, tcp_rotation.T @ j_w)
        self._tcp_local_jac_fn = ca.Function("tcp_local_jac", [q], [tcp_origin, tcp_rotation, j_local])
        self._tcp_kin_maps: dict[tuple[int, int], ca.Function] = {}
        self._tcp_local_jac_maps: dict[int, ca.Function] = {}

        # Bounding spheres covering the collision meshes of the moving links, fixed in the frame of their joint
        self.sphere_specs: tuple[tuple[int, np.ndarray, float], ...] = tuple(
            (int(joint), np.asarray(center, dtype=np.float64).copy(), float(radius)) for joint, center, radius in spheres
        )
        sphere_centers = [(joint_frames[joint - 1] @ ca.DM([*center, 1.0]))[:3] for joint, center, _ in spheres]
        self.sphere_radii = np.array([radius for _, _, radius in spheres], dtype=float)
        centers_mat = ca.vertcat(*[c.T for c in sphere_centers])
        jacobians_mat = ca.vertcat(*[ca.jacobian(c, q) for c in sphere_centers])
        self._spheres_fn = ca.Function("spheres", [q], [centers_mat, jacobians_mat])
        self._centers_fn = ca.Function("centers", [q], [centers_mat])
        self._spheres_maps: dict[int, ca.Function] = {}  # by the number of configurations, built when first asked for
        self._centers_maps: dict[int, ca.Function] = {}

    def __deepcopy__(self, memo: dict) -> FrankaKinematics:
        """Return this very instance instead of a copy.

        This is deliberate. Building the symbolic kinematics graphs is expensive and those objects cannot be copied. The
        instance is shared by the whole process through ``franka_kinematics`` (a singleton, ``functools.lru_cache``).
        Systems are deep-copied (the safe flow policy keeps a private copy of the simulator it is built from, rollouts
        copy it), and a copy has to share the kinematics, not rebuild or duplicate them.
        """
        return self

    def collision_spheres(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounding sphere centers (S, 3), position Jacobians (S, 3, n), and radii (S,) at configuration ``q``."""
        centers, jacobians = self._spheres_fn(q)
        s = len(self.sphere_radii)
        return np.array(centers, dtype=float), np.array(jacobians, dtype=float).reshape(s, 3, self.n), self.sphere_radii

    def collision_spheres_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``collision_spheres`` at every row of ``q_trajectory`` (H, n) in one call: centers (H, S, 3), position Jacobians
        (H, S, 3, n), and radii (S,)."""
        q_traj = np.asarray(q_trajectory, dtype=float)
        horizon, s = len(q_traj), len(self.sphere_radii)
        if horizon == 0:
            return np.zeros((0, s, 3)), np.zeros((0, s, 3, self.n)), self.sphere_radii
        if horizon not in self._spheres_maps:
            self._spheres_maps[horizon] = self._spheres_fn.map(horizon)
        centers, jacobians = self._spheres_maps[horizon](q_traj.T)
        centers = np.array(centers, dtype=float).reshape(s, horizon, 3).transpose(1, 0, 2)  # (S, 3H) holds node after node
        jacobians = np.array(jacobians, dtype=float).reshape(s, 3, horizon, self.n).transpose(2, 0, 1, 3)  # (3S, nH) likewise
        return centers, jacobians, self.sphere_radii

    def collision_centers_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The centers (H, S, 3) and the radii (S,) of ``collision_spheres_along``, without the Jacobians."""
        q_traj = np.asarray(q_trajectory, dtype=float)
        horizon, s = len(q_traj), len(self.sphere_radii)
        if horizon == 0:
            return np.zeros((0, s, 3)), self.sphere_radii
        if horizon not in self._centers_maps:
            self._centers_maps[horizon] = self._centers_fn.map(horizon)
        centers = np.array(self._centers_maps[horizon](q_traj.T), dtype=float).reshape(s, horizon, 3).transpose(1, 0, 2)
        return centers, self.sphere_radii

    def tcp_kinematics_along(
        self, q_trajectory: np.ndarray, *, axis_index: int = 2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """TCP ``(positions (H, 3), rotations (H, 3, 3), pos_jacobians (H, 3, n), axis_jacobians (H, 3, n))``."""
        q_traj = np.asarray(q_trajectory, dtype=float)
        horizon = len(q_traj)
        if horizon == 0:
            return (
                np.zeros((0, 3)),
                np.zeros((0, 3, 3)),
                np.zeros((0, 3, self.n)),
                np.zeros((0, 3, self.n)),
            )
        ax = int(axis_index)
        key = (ax, horizon)
        if key not in self._tcp_kin_maps:
            self._tcp_kin_maps[key] = self._tcp_kin_fns[ax].map(horizon)
        pos, rot, pos_jac, axis_jac = self._tcp_kin_maps[key](q_traj.T)
        return (
            np.array(pos, dtype=float).T,
            np.array(rot, dtype=float).reshape(3, horizon, 3).transpose(1, 0, 2),
            np.array(pos_jac, dtype=float).reshape(3, horizon, self.n).transpose(1, 0, 2),
            np.array(axis_jac, dtype=float).reshape(3, horizon, self.n).transpose(1, 0, 2),
        )

    def _se3_error(self, q: np.ndarray, target: pin.SE3) -> tuple[pin.SE3, np.ndarray, float, float]:
        """Relative SE(3) error twist ``xi = log6(T_tcp(q)^-1 T_d)`` along with position and SO(3) norms."""
        pin.forwardKinematics(self._model, self._data, q)
        pin.updateFramePlacement(self._model, self._data, self._frame_id)
        rel = self._data.oMf[self._frame_id].actInv(target)
        xi = pin.log6(rel).vector
        pos_err = float(np.linalg.norm(rel.translation))
        rot_err = float(np.linalg.norm(pin.log3(rel.rotation)))
        return rel, xi, pos_err, rot_err

    def compute_se3_jacobian(self, q: np.ndarray, relative: pin.SE3) -> np.ndarray:
        """Exact left-perturbed SE(3) error Jacobian ``J = Jlog6(relative^-1) @ J_local`` in the TCP body frame.

        Formula (Pinocchio Lie-group calculus): with ``relative = T_tcp(q)^-1 T_d`` and body twist ``nu = J_local dq``,
        ``log6(exp(-nu) relative) = xi - J dq + O(||dq||^2)`` where ``J = Jlog6(relative^-1) J_local``.
        Shapes: ``q (n,)``, ``relative in SE(3)`` -> ``J (6, n)``.
        """
        pin.computeJointJacobians(self._model, self._data, q)
        pin.updateFramePlacement(self._model, self._data, self._frame_id)
        j_local = np.array(pin.getFrameJacobian(self._model, self._data, self._frame_id, pin.LOCAL))
        return np.array(pin.Jlog6(relative.inverse())) @ j_local

    def compute_se3_error_and_jacobian(
        self, q: np.ndarray, target: pin.SE3
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Relative SE(3) error twist ``xi = log6(T_tcp(q)^-1 T_d)``, its Jacobian ``J (6, n)``, and position error [m]."""
        rel, xi, pos_err = self._se3_error(q, target)[:3]
        return xi, self.compute_se3_jacobian(q, rel), pos_err

    def compute_se3_errors_and_jacobians_along(
        self, q_trajectory: np.ndarray, target: pin.SE3
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched ``compute_se3_error_and_jacobian`` along ``q_trajectory (H, n)``."""
        q_traj = np.asarray(q_trajectory, dtype=float)
        horizon = len(q_traj)
        if horizon == 0:
            return np.zeros((0, 6), dtype=float), np.zeros((0, 6, self.n), dtype=float), np.zeros(0, dtype=float)
        if horizon not in self._tcp_local_jac_maps:
            self._tcp_local_jac_maps[horizon] = self._tcp_local_jac_fn.map(horizon)
        pos_ca, rot_ca, j_local_ca = self._tcp_local_jac_maps[horizon](q_traj.T)
        p_tcp = np.array(pos_ca, dtype=float).T
        r_tcp = np.array(rot_ca, dtype=float).reshape(3, horizon, 3).transpose(1, 0, 2)
        j_local = np.array(j_local_ca, dtype=float).reshape(6, horizon, self.n).transpose(1, 0, 2)
        r_tcp_t = r_tcp.transpose(0, 2, 1)
        r_rel = np.einsum("hij,jk->hik", r_tcp_t, target.rotation)
        p_rel = np.einsum("hij,hj->hi", r_tcp_t, target.translation - p_tcp)
        distances = np.linalg.norm(p_rel, axis=-1)
        xi, j_inv = _se3_log_and_inv_left_jacobian(r_rel, p_rel)
        return xi, j_inv @ j_local, distances

    def reaches_pose(self, q: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> bool:
        """True if ``q`` already achieves the target TCP ``(position, rotation)`` within ``IK_TOLERANCE``."""
        q_clipped = np.clip(np.asarray(q, dtype=float), self.lower, self.upper)
        target = pin.SE3(np.asarray(rotation, dtype=float), np.asarray(position, dtype=float))
        _, _, pos_err, rot_err = self._se3_error(q_clipped, target)
        return pos_err <= IK_TOLERANCE and rot_err <= IK_TOLERANCE

    def inverse_kinematics(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        q_init: np.ndarray,
        *,
        pos_tol: float = IK_TOLERANCE,
        rot_tol: float = IK_TOLERANCE,
        accept_pos_tol: float | None = None,
        accept_rot_tol: float | None = None,
        max_iterations: int = IK_MAX_ITERATIONS,
        max_step: float = 1.0,
        centering_gain: float = 0.0,
    ) -> np.ndarray:
        """Solve inverse kinematics for ``(position, rotation)`` via box-constrained SE(3) Levenberg-Marquardt from
        ``q_init``, with steps of at most ``max_step`` per joint, biased toward the middle of the joint range by
        ``centering_gain``. Raises ``RuntimeError`` if it fails to reach the acceptance tolerances."""
        accept_pos = pos_tol if accept_pos_tol is None else accept_pos_tol
        accept_rot = rot_tol if accept_rot_tol is None else accept_rot_tol
        target = pin.SE3(np.asarray(rotation, dtype=float), np.asarray(position, dtype=float))
        q = np.clip(np.asarray(q_init, dtype=float), self.lower, self.upper)

        rel, xi, pos_err, rot_err = self._se3_error(q, target)
        if pos_err <= pos_tol and rot_err <= rot_tol:
            return q
        mu = IK_CENTERING_WEIGHT if centering_gain > 0.0 else 0.0
        q_center = q - centering_gain * (q - self._q_mid) / self._half_range  # the posture target, fixed for the solve

        def objective(q_eval: np.ndarray, xi_eval: np.ndarray) -> float:
            return 0.5 * float(xi_eval @ xi_eval) + 0.5 * mu * float((q_eval - q_center) @ (q_eval - q_center))

        cost = objective(q, xi)
        lam = LM_INITIAL_DAMPING
        eye = np.eye(self.n, dtype=float)

        for _ in range(max_iterations):
            if pos_err <= pos_tol and rot_err <= rot_tol:
                break
            J = self.compute_se3_jacobian(q, rel)
            JTJ = J.T @ J
            g = -(J.T @ xi) + mu * (q - q_center)
            lo = np.maximum(self.lower - q, -max_step)
            hi = np.minimum(self.upper - q, max_step)

            accepted = False
            for _ in range(LM_MAX_DAMPING_TRIALS):
                dq = _solve_box_qp(JTJ + (lam + mu) * eye, g, lo, hi)
                q_new = np.clip(q + dq, self.lower, self.upper)  # the QP's bounds hold already; only rounding
                rel_new, xi_new, pe_new, re_new = self._se3_error(q_new, target)
                cost_new = objective(q_new, xi_new)
                if cost_new < cost:
                    q, rel, xi, pos_err, rot_err, cost = q_new, rel_new, xi_new, pe_new, re_new, cost_new
                    lam = max(lam * LM_DAMPING_DECAY, LM_MIN_DAMPING)
                    accepted = True
                    break
                lam = min(lam * LM_DAMPING_GROWTH, LM_MAX_DAMPING)
            if not accepted:
                break

        if pos_err > accept_pos or rot_err > accept_rot:
            raise RuntimeError("Inverse kinematics did not converge; the pose may be unreachable.")
        return q

    def follow_pose(self, q_prev: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Warm-started continuous SE(3) LM IK from ``q_prev`` with the joint-centering cost and a branch-jump check."""
        q_start = np.clip(np.asarray(q_prev, dtype=float), self.lower, self.upper)
        try:
            q_sol = self.inverse_kinematics(
                position,
                rotation,
                q_start,
                pos_tol=IK_FOLLOW_POS_TOL,
                rot_tol=IK_FOLLOW_ROT_TOL,
                accept_pos_tol=IK_FOLLOW_ACCEPT_POS_TOL,
                accept_rot_tol=IK_FOLLOW_ACCEPT_ROT_TOL,
                max_iterations=IK_FOLLOW_MAX_ITERATIONS,
                max_step=IK_FOLLOW_MAX_STEP,
                centering_gain=IK_FOLLOW_CENTERING_GAIN,
            )
        except RuntimeError:
            q_sol = self.inverse_kinematics(
                position,
                rotation,
                q_start,
                pos_tol=IK_FOLLOW_POS_TOL,
                rot_tol=IK_FOLLOW_ROT_TOL,
                accept_pos_tol=IK_FOLLOW_ACCEPT_POS_TOL,
                accept_rot_tol=IK_FOLLOW_ACCEPT_ROT_TOL,
                max_iterations=IK_MAX_ITERATIONS,
                max_step=1.0,
                centering_gain=0.0,
            )
        if float(np.linalg.norm(q_sol - q_start)) > IK_FOLLOW_MAX_JUMP:
            raise RuntimeError("Continuous IK jumped across joint-space branches.")
        return q_sol

    def solve_ik_candidates(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        is_valid: Callable[[np.ndarray], bool] | None = None,
        *,
        max_solutions: int = IK_SOLUTIONS,
    ) -> list[np.ndarray]:
        """Diverse valid inverse-kinematics solutions for ``(position, rotation)`` from ``Q_READY`` and deterministic
        random starts (deduplicated in joint space). Raises ``RuntimeError`` if none converges."""
        valid = (lambda q: True) if is_valid is None else is_valid
        found: list[np.ndarray] = []

        def _try_seed(q_seed: np.ndarray) -> None:
            try:
                candidate = self.inverse_kinematics(position, rotation, q_seed)
            except RuntimeError:
                return
            if valid(candidate) and all(
                float(np.linalg.norm(candidate - existing)) > IK_CANDIDATE_MIN_DISTANCE for existing in found
            ):
                found.append(candidate)

        _try_seed(Q_READY)
        rng = np.random.default_rng(0)
        for _ in range(IK_ATTEMPTS):
            if len(found) >= max_solutions:
                break
            _try_seed(rng.uniform(self.lower, self.upper))
        if not found:
            raise RuntimeError("Inverse kinematics did not converge from any start; the pose may be unreachable.")
        return found

    def solve_ik(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        q_reference: np.ndarray = Q_READY,
        is_valid: Callable[[np.ndarray], bool] | None = None,
    ) -> np.ndarray:
        """Multi-start inverse kinematics: tries ``Q_READY``, ``q_reference``, and up to ``IK_ATTEMPTS`` random starts,
        returning the valid solution nearest to ``Q_READY``."""
        valid = (lambda q: True) if is_valid is None else is_valid
        q_ref = np.clip(q_reference, self.lower, self.upper)
        for q_seed in (Q_READY, q_ref):
            try:
                solution = self.inverse_kinematics(position, rotation, q_seed)
                if valid(solution):
                    return solution
            except RuntimeError:
                pass
        rng = np.random.default_rng(0)
        found: list[np.ndarray] = []
        for _ in range(IK_ATTEMPTS):
            try:
                q_start = rng.uniform(self.lower, self.upper)
                candidate = self.inverse_kinematics(position, rotation, q_start)
                if valid(candidate):
                    found.append(candidate)
            except RuntimeError:
                continue
            if len(found) == IK_SOLUTIONS:
                break
        if not found:
            raise RuntimeError("Inverse kinematics did not converge from any start; the pose may be unreachable.")
        return min(found, key=lambda q: float(np.linalg.norm(q - Q_READY)))
