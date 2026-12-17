"""``TripleIntegratorBase``: the abstract core of the triple-integrator systems (``FrankaSystem`` and ``PointMassSystem``).

State  x = [q, v, a]  (positions, velocities, accelerations), nx = 3 * n
Action u = j          (jerk), nu = n

Every axis (or joint) is a triple integrator with piecewise constant jerk, limited in velocity, acceleration, and jerk
(and, for a system that sets them, in position). The base class holds the exact plant step,
the limits, the goal and tolerances, the ``SphereCollisionModel`` of its obstacles and bounding spheres (``collision``), and the
start sampling; a concrete system supplies its goal space, its bounding spheres, and what its policy observes.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Mapping

import numpy as np

from systems.collision.sphere_collision_model import SphereCollisionModel
from systems.dynamics.discrete_integrator import condensed_state_matrices, step_matrices
from systems.dynamics.plant_limits import PlantLimits
from systems.manifolds.task_constraint import TaskConstraint
from systems.system_simulator import SystemSimulator

SAMPLING_ATTEMPTS = 256
JACOBIAN_DAMPING = 1e-3  # of the damped pseudo-inverse of the task Jacobian (``compute_goal_step``)


class TripleIntegratorBase(SystemSimulator):
    """Abstract triple-integrator system with state ``[q, v, a]`` and jerk action ``u = j``."""

    def __init__(
        self,
        config: Mapping[str, Any],
        fields: Mapping[str, Any],
        *,
        limits: PlantLimits,
        default_goal: np.ndarray,
    ) -> None:
        """The plant of ``limits``, and the goal, tolerances, sampling and obstacles of ``fields``, the fields
        ``validate_config`` returns for ``config``; the goal is ``default_goal`` if ``fields`` has none."""
        super().__init__(config)
        n = limits.n
        self._n = n
        self._nx = 3 * n
        self._max_acceleration = np.asarray(limits.max_acceleration, dtype=float).copy()
        self._max_action = np.asarray(limits.max_jerk, dtype=float).copy()
        self._state_lower_bounds = np.concatenate([limits.lower_position, -limits.max_velocity, -self._max_acceleration])
        self._state_upper_bounds = np.concatenate([limits.upper_position, limits.max_velocity, self._max_acceleration])
        path_lower = limits.lower_position if limits.path_lower is None else limits.path_lower
        path_upper = limits.upper_position if limits.path_upper is None else limits.path_upper
        self._path_lower = np.asarray(path_lower, dtype=float).copy()
        self._path_upper = np.asarray(path_upper, dtype=float).copy()

        self._goal = np.asarray(fields["goal"] if "goal" in fields else default_goal, dtype=float).copy()
        self._randomize_goal = bool(fields["randomize_goal"])
        self.min_start_goal_distance = float(fields["min_start_goal_distance"])
        self.pos_tol = float(fields["pos_tol"])
        self.rot_tol = float(fields["rot_tol"])
        self.vel_tol = float(fields["vel_tol"])
        obstacles = [(np.asarray(obs["position"], dtype=float).copy(), float(obs["radius"])) for obs in fields["obstacles"]]
        self.collision = SphereCollisionModel(
            obstacles, self.collision_spheres, self.collision_spheres_along, self.collision_centers_along, n
        )
        self.surface: TaskConstraint | None = None

    # --- the properties the base class declares ---------------------------------

    @property
    def n(self) -> int:
        return self._n

    @property
    def nx(self) -> int:
        return self._nx

    @property
    def nu(self) -> int:
        return self._n

    @property
    def obs_dim(self) -> int:
        return self.goal_dim + self._nx

    @property
    def max_acceleration(self) -> np.ndarray:
        """The largest magnitude of every coordinate acceleration, ``(n,)``."""
        return self._max_acceleration

    @property
    def max_action(self) -> np.ndarray:
        return self._max_action

    @property
    def state_lower_bounds(self) -> np.ndarray:
        return self._state_lower_bounds

    @property
    def state_upper_bounds(self) -> np.ndarray:
        return self._state_upper_bounds

    @property
    def goal(self) -> np.ndarray:
        return self._goal

    @goal.setter
    def goal(self, value: np.ndarray) -> None:
        self._goal = np.asarray(value, dtype=float).copy()

    @property
    def randomize_goal(self) -> bool:
        return self._randomize_goal

    @property
    def path_lower(self) -> np.ndarray:
        return self._path_lower

    @property
    def path_upper(self) -> np.ndarray:
        return self._path_upper

    @property
    def position_scale(self) -> np.ndarray:
        """Half the range of every coordinate's path box: the scale the positions of a policy's chunk are normalized by."""
        return (self._path_upper - self._path_lower) / 2.0

    @property
    def rest_state_indices(self) -> tuple[int, ...]:
        return tuple(range(self.n, self.nx))  # velocity and acceleration

    # --- the plant --------------------------------------------------------------

    def predict_next_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """The plant step of a triple integrator with state ``[q, v, a]``: the jerk, then the acceleration and the
        velocity are saturated, and each coordinate stops at its position limit."""
        state_array = np.asarray(state, dtype=float)
        jerk = np.asarray(action, dtype=float)
        n, dt = self.n, self.dt
        lower, upper = self.state_lower_bounds, self.state_upper_bounds
        q, v, a = state_array[:n], state_array[n : 2 * n], state_array[2 * n :]
        a_next = np.clip(a + dt * np.clip(jerk, -self.max_action, self.max_action), lower[2 * n :], upper[2 * n :])
        v_next = np.clip(v + dt * (a + a_next) / 2, lower[n : 2 * n], upper[n : 2 * n])
        q_free = q + dt * (v + v_next) / 2 - dt**2 * (a_next - a) / 12
        q_next = np.clip(q_free, lower[:n], upper[:n])
        stopped = q_next != q_free
        return np.concatenate([q_next, np.where(stopped, 0.0, v_next), np.where(stopped, 0.0, a_next)])

    def discrete_dynamics_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact affine discrete dynamics ``(A_d, B_d, c)`` with ``x_{k+1} = A_d x_k + B_d u_k + c``."""
        a_d, b_d = step_matrices(self.n, self.dt)
        return a_d, b_d, np.zeros(self.nx, dtype=float)

    def _free_rollout(self, steps: int) -> tuple[np.ndarray, np.ndarray]:
        """The maps ``P`` (steps * nx, nx) and ``G`` (steps * nx, steps * nu) of the states after 1..``steps`` steps of the
        plant that nothing saturates: ``states = P x_0 + G u`` (the actions stacked), the step being the one of
        ``discrete_dynamics_matrices``."""
        return condensed_state_matrices(self.n, steps, self.dt)

    def rollout_states(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """The states ``(len(actions) + 1, nx)`` of the plant applying ``actions`` from ``state``, row 0 the current one.
        As long as no jerk, state limit or position limit saturates, the plant is linear and the rollout is one matrix
        product; a rollout that saturates somewhere is stepped through ``predict_next_state``."""
        state_array, actions = np.asarray(state, dtype=float), np.asarray(actions, dtype=float)
        if len(actions) == 0 or np.any(np.abs(actions) > self.max_action):
            return super().rollout_states(state_array, actions)
        free_from_state, free_to_state = self._free_rollout(len(actions))
        states = (free_from_state @ state_array + free_to_state @ actions.ravel()).reshape(len(actions), self.nx)
        if np.any(states < self.state_lower_bounds) or np.any(states > self.state_upper_bounds):
            return super().rollout_states(state_array, actions)
        return np.vstack([state_array[None], states])

    # --- goal and kinematics: what a concrete system supplies -------------------

    @abstractmethod
    def compute_goal_errors(self, state: np.ndarray, goal: np.ndarray | None = None) -> tuple[float, float]:
        """Position error of ``state`` with respect to ``goal`` (or ``self.goal``), and orientation error (0 if none)."""

    @abstractmethod
    def collision_spheres(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounding sphere centers (S, d), position Jacobians (S, d, n), and radii (S,) at configuration ``q``."""

    @abstractmethod
    def collision_spheres_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``collision_spheres`` at every row of ``q_trajectory`` (H, n) in one call: centers (H, S, d), position
        Jacobians (H, S, d, n), and radii (S,)."""

    def collision_centers_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The centers (H, S, d) and the radii (S,) of ``collision_spheres_along``, which a system whose Jacobians cost
        more than its centers computes without them."""
        centers, _, radii = self.collision_spheres_along(q_trajectory)
        return centers, radii

    @abstractmethod
    def goal_configuration(self, goal: np.ndarray, q_reference: np.ndarray) -> np.ndarray:
        """The configuration the planners drive to for ``goal``, the nearest one to ``q_reference`` if there are several.
        Raises ``RuntimeError`` if none reaches the goal."""

    def local_goal_configuration(self, goal: np.ndarray, q_reference: np.ndarray) -> np.ndarray | None:
        """A valid configuration reaching ``goal`` in the local basin of ``q_reference``, or ``None`` if unavailable."""
        try:
            return self.goal_configuration(goal, q_reference)
        except RuntimeError:
            return None

    def goal_configurations(self, goal: np.ndarray, q_reference: np.ndarray) -> list[np.ndarray]:
        """Valid configurations reaching ``goal``, with any local solution near ``q_reference`` listed first."""
        return [self.goal_configuration(goal, q_reference)]

    @abstractmethod
    def compute_goal_task_error(self, q: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """What moves the configuration ``q`` toward ``goal``: the task-space error ``e`` (m,) (the position error, then
        the orientation error where there is one), the Jacobian ``J`` (m, n) of the error with ``e(q + dq) = e(q) - J dq``
        to first order, and the distance of the configuration to the goal position."""

    def compute_goal_task_errors_along(
        self, q_trajectory: np.ndarray, goal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched ``compute_goal_task_error`` along ``q_trajectory (H, n)``: ``(errors (H, m), jacobians (H, m, n), distances (H,))``."""
        q_arr = np.asarray(q_trajectory, dtype=float)
        if len(q_arr) == 0:
            raise ValueError("'q_trajectory' must contain at least one configuration.")
        errors, jacobians, distances = (
            np.array(values) for values in zip(*(self.compute_goal_task_error(q, goal) for q in q_arr))
        )
        return errors, jacobians, distances

    @abstractmethod
    def tcp_position(self, q: np.ndarray) -> np.ndarray:
        """The 3-D position the viewers draw for the configuration ``q``."""

    def in_workspace(self, q: np.ndarray) -> bool:
        """Whether the configuration ``q`` is in the region the path planners keep the system in. Every configuration is,
        unless a system has such a region."""
        return True

    def surface_violated(
        self,
        q_trajectory: np.ndarray,
        extra_pos_tol: float = 0.0,
        extra_tilt_tol: float = 0.0,
    ) -> bool:
        """Whether ``q_trajectory`` (H, n) violates an attached surface manifold constraint."""
        del q_trajectory, extra_pos_tol, extra_tilt_tol
        return False

    def surface_body_penetrates(self, q_trajectory: np.ndarray) -> bool:
        """Whether any arm bounding sphere penetrates an attached surface along ``q_trajectory`` (H, n)."""
        del q_trajectory
        return False

    @abstractmethod
    def goal_transform(self, goal: np.ndarray) -> np.ndarray:
        """The 4x4 homogeneous transform the viewers place the goal marker at."""

    @property
    @abstractmethod
    def coordinate_names(self) -> list[str]:
        """Names of the ``n`` coordinates (of the dataset feature metadata)."""

    @abstractmethod
    def _sample_configuration(self, rng: np.random.Generator) -> np.ndarray:
        """A random collision-free configuration to start from or to take a goal from."""

    @abstractmethod
    def _sample_goal(self, rng: np.random.Generator) -> np.ndarray:
        """A random reachable goal."""

    def goal_ratio(self, state: np.ndarray, goal: np.ndarray | None = None) -> float:
        """The pose error of ``state`` in units of the goal set: the larger of the position error over ``pos_tol`` and the
        orientation error over ``rot_tol``, below 1 in the goal set."""
        position_error, rotation_error = self.compute_goal_errors(np.asarray(state, dtype=float), goal=goal)
        return float(max(position_error / self.pos_tol, rotation_error / self.rot_tol))

    def at_goal_pose(self, state: np.ndarray) -> bool:
        """In the goal set: the position within ``pos_tol`` of the goal position and the orientation within ``rot_tol`` of the
        goal orientation (``goal_ratio`` below 1), whatever the configuration and the velocity."""
        return self.goal_ratio(state) < 1.0

    @staticmethod
    def compute_goal_step(errors: np.ndarray, jacobians: np.ndarray) -> np.ndarray:
        """The damped Gauss-Newton step dq = (J^T J + a I)^-1 J^T e of the task errors ``e`` (..., m) with the Jacobians
        ``J`` (..., m, n) of ``compute_goal_task_error``: the move of the joints that closes the pose error to first order,
        with no part in the nullspace of the pose."""
        jacobians = np.asarray(jacobians, dtype=float)
        transposed = np.swapaxes(jacobians, -1, -2)
        damped = transposed @ jacobians + JACOBIAN_DAMPING * np.eye(jacobians.shape[-1])
        return np.linalg.solve(damped, transposed @ np.asarray(errors, dtype=float)[..., None])[..., 0]

    def is_done(self, state: np.ndarray) -> bool:
        """At the goal pose (``at_goal_pose``) and at rest (every velocity within ``vel_tol``)."""
        state_array = np.asarray(state, dtype=float)
        return self.at_goal_pose(state_array) and bool(np.abs(state_array[self.n : 2 * self.n]).max() < self.vel_tol)

    def history_names(self, length: int) -> list[str]:
        return [f"{name}.pos[t-{length - 1 - k}]" for k in range(length) for name in self.coordinate_names]

    def plan_names(self, rows: int) -> list[str]:
        return [f"{name}.pos[t+{k + 1}]" for k in range(rows) for name in self.coordinate_names]

    # --- sampling ---------------------------------------------------------------

    def _sample_start(self, rng: np.random.Generator) -> np.ndarray:
        """A random start state: at rest at a random configuration."""
        return np.concatenate([self._sample_configuration(rng), np.zeros(2 * self.n)])

    def random_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        """A random start state at least ``min_start_goal_distance`` (position error) from the goal."""
        for _ in range(SAMPLING_ATTEMPTS):
            state = self._sample_start(rng)
            if self.compute_goal_errors(state)[0] > self.min_start_goal_distance:
                return state
        raise RuntimeError(
            f"Unable to sample a start {self.min_start_goal_distance} away from the goal in {SAMPLING_ATTEMPTS} attempts."
        )

    def randomize_goal_for_reset(self, rng: np.random.Generator) -> None:
        if self.randomize_goal:
            self.set_goal(self._sample_goal(rng))
