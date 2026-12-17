"""Franka FR3 arm (7 joints) with the gripper as fixed geometry.

State  x = [q, v, a]  (joint positions, velocities, accelerations), nx = 21
Action u = j          (joint jerks), nu = 7
Goal   g = target TCP pose [position (3), rotation matrix row-major (9)], 12 numbers
Observation o = [g, x] (obs_dim = 33), what the planners read. The policy sees the goal in the TCP frame instead,
T_rel = T_tcp^-1 T_goal as [p_rel, R_rel] with p_rel = R^T (p_d - p) and R_rel = R^T R_d (``policy_observation``, the same
12-number encoding): the LeRobot frame stores it as ``observation.environment_state`` and x as ``observation.state``.
The policy sees no joint configuration of the goal: inverse kinematics is the experts' privilege (the planners reach it
through ``goal_configuration``), so it has to learn to reach a pose from the pose itself. Next to the goal it sees where
its own body is: the centers of its bounding spheres in the base frame (forward kinematics of the state, no obstacle
information), which lets it relate its body to fixed obstacles without perceiving them.

Kinematic model: inherits the triple-integrator plant from ``TripleIntegratorBase`` with SafeFlowMPC's FR3 limits (the
joint position limits narrowed by ``JOINT_LIMIT_MARGIN``, the velocity limits scaled by ``VELOCITY_LIMIT_SCALE``,
acceleration and jerk limits from the config). No masses or torques: a joint tracking controller is assumed to
follow the motion.

The model comes from the franka_description xacro via Pinocchio, the finger joints locked open. A start (at rest) and
a goal are drawn in the workspace in front of the arm (``workspace_sampler`` / ``surface_sampler``): the start is a configuration, the goal a pose,
both of TCP positions and hand directions that inverse kinematics reaches well inside the joint limits and free of
spherical obstacles. The goal is reached when the TCP is within ``pos_tol`` of the goal position, its orientation within ``rot_tol`` of the goal
orientation and the arm is at rest (``goal_errors`` reports both errors).
"""

from __future__ import annotations

from typing import Any, Mapping

import coal
import numpy as np
import pinocchio as pin

from .franka_config import (
    FRANKA_CONFIG_KEYS,
    FRANKA_NUM_JOINTS,
    POSE_COMPONENTS,
    POSE_DIM,
    validate_franka_config,
)
from .franka_kinematics import franka_kinematics
from .franka_model import Q_READY, TCP_FRAME, build_model, build_robot
from systems.dynamics.plant_limits import PlantLimits
from systems.dynamics.triple_integrator_base import TripleIntegratorBase
from systems.manifolds.task_constraint_factory import TaskConstraintFactory
from .surface_sampler import SurfaceSampler
from .workspace_sampler import WorkspaceSampler, workspace_contains


# Sampled configurations stay JOINT_SAMPLING_MARGIN (a fraction of the range) inside the joint limits, with every joint
# frame at least FLOOR_CLEARANCE above the floor (z = 0)
JOINT_SAMPLING_MARGIN = 0.1
FLOOR_CLEARANCE = 0.1


class FrankaSystem(TripleIntegratorBase):
    """Triple-integrator 7-joint FR3 with jerk as the action; the goal is a TCP pose."""

    task_description = "reach target pose"

    @classmethod
    def config_keys(cls) -> set[str]:
        return set(FRANKA_CONFIG_KEYS)

    @classmethod
    def validate_config(cls, raw_config: Mapping[str, Any]) -> dict[str, Any]:
        return validate_franka_config(raw_config)

    def __init__(self, config: Mapping[str, Any]):
        model = build_model()
        n = model.nv
        if n != FRANKA_NUM_JOINTS:
            raise ValueError(f"Expected {FRANKA_NUM_JOINTS} joints, the reduced franka_description has {n}.")
        kinematics = franka_kinematics()
        ready_position, ready_rotation = kinematics.fk(Q_READY)
        fields = self.validate_config(config)
        super().__init__(
            config,
            fields,
            limits=PlantLimits(
                n=n,
                lower_position=model.lowerPositionLimit,
                upper_position=model.upperPositionLimit,
                max_velocity=model.velocityLimit,
                max_acceleration=np.asarray(fields["max_acceleration"], dtype=float),
                max_jerk=np.asarray(fields["max_jerk"], dtype=float),
            ),
            default_goal=np.concatenate([np.array(ready_position).ravel(), np.array(ready_rotation).ravel()]),
        )
        self.model = model
        self._data = model.createData()
        self.kinematics = kinematics
        self.tcp_id = model.getFrameId(TCP_FRAME)
        if "surface" in fields:
            self.surface = TaskConstraintFactory.create(fields["surface"])
            self.sampler = SurfaceSampler(
                self.surface,
                self.kinematics.inverse_kinematics,
                self.kinematics.lower,
                self.kinematics.upper,
                self._is_valid,
            )
            # Pick a deterministic valid goal on the surface if no explicit goal was specified in config.
            if "goal" not in fields:
                self.set_goal(self.sampler.goal(np.random.default_rng(0)))
        else:
            self.sampler = WorkspaceSampler(
                self.kinematics.inverse_kinematics,
                self.kinematics.lower,
                self.kinematics.upper,
                self._is_valid,
            )
        self._mesh_collision: tuple | None = None  # (obstacles, geometry model, geometry data), built on first use
        self._last_collision: tuple[str, int] = ("?", -1)
        self._cached_goal: np.ndarray | None = None  # the goal whose joint configuration is cached, and that configuration
        self._cached_q_goal: np.ndarray | None = None
        self._cached_goal_candidates: tuple[np.ndarray, list[np.ndarray]] | None = None

    @property
    def environment_dim(self) -> int:
        return POSE_DIM + 3 * len(self.kinematics.sphere_radii)

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        """Reset for a new rollout. The cached joint configuration of the goal is dropped, so one rollout never reuses
        what was solved for another."""
        state = super().reset(initial_state)
        self._cached_goal = None
        self._cached_q_goal = None
        self._cached_goal_candidates = None
        return state

    def collides(self, state: np.ndarray) -> bool:
        """True if a collision mesh of the arm (the real geometry, hand and fingers included) touches an obstacle, or
        if a bounding sphere penetrates an attached surface."""
        self._last_collision = ("?", -1)
        q = np.asarray(state, dtype=float)[: self.n]
        if self.collision.obstacles:
            key = tuple((tuple(position), radius) for position, radius in self.collision.obstacles)
            if self._mesh_collision is None or self._mesh_collision[0] != key:
                geometry_model = build_robot().collision_model
                robot_objects = len(geometry_model.geometryObjects)
                for index, (position, radius) in enumerate(self.collision.obstacles):
                    geometry_model.addGeometryObject(pin.GeometryObject(f"obstacle{index}", 0, pin.SE3(np.eye(3), position), coal.Sphere(radius)))
                    for robot_object in range(robot_objects):
                        geometry_model.addCollisionPair(pin.CollisionPair(robot_object, robot_objects + index))
                self._mesh_collision = (key, geometry_model, pin.GeometryData(geometry_model))
            _, geometry_model, geometry_data = self._mesh_collision
            if pin.computeCollisions(self.model, self._data, geometry_model, geometry_data, q, True):
                for index, result in enumerate(geometry_data.collisionResults):
                    if result.isCollision():
                        pair = geometry_model.collisionPairs[index]
                        self._last_collision = (
                            geometry_model.geometryObjects[pair.first].name,
                            int(geometry_model.geometryObjects[pair.second].name[len("obstacle") :]),
                        )
                        break
                return True
        if self.surface is not None and self.surface.has_body_clearance:
            centers, radii = self.collision_centers_along(q[None])
            if self.surface.body_penetrates(centers, radii):
                self._last_collision = ("surface", -1)
                return True
        return False

    def last_collision_contact(self) -> tuple[str, int]:
        """Link name and obstacle index of the first contact found by the last ``collides`` call,
        ``('surface', -1)`` for a surface penetration, or ``('?', -1)`` if none."""
        return self._last_collision

    def policy_observation(self, obs: np.ndarray, history: np.ndarray) -> dict[str, np.ndarray]:
        """The goal pose in the TCP frame (``T_tcp^-1 T_goal``) and the centers of the arm's bounding spheres in the base
        frame, the state, and the history of positions."""
        obs_array = np.asarray(obs, dtype=float)
        goal, state = obs_array[:POSE_DIM], obs_array[POSE_DIM:]
        relative = self.tcp_placement(state[: self.n]).actInv(self.decode_pose_vector(goal))
        sphere_centers = self.collision_spheres(state[: self.n])[0]
        return {
            "observation.environment_state": np.concatenate([self.encode_pose_vector(relative), sphere_centers.ravel()]).astype(
                np.float32
            ),
            "observation.state": state.astype(np.float32),
            "observation.history": np.asarray(history, dtype=np.float32),
        }

    def observation_from_policy(self, environment_state: np.ndarray, state: np.ndarray) -> np.ndarray:
        """The observation ``[goal, state]`` of a policy observation: the goal in the TCP frame in the given state
        gives the goal pose, ``T_goal = T_tcp T_rel``."""
        state_array = np.asarray(state, dtype=float)
        goal = self.tcp_placement(state_array[: self.n]) * self.decode_pose_vector(
            np.asarray(environment_state, dtype=float)[:POSE_DIM]
        )
        return np.concatenate([self.encode_pose_vector(goal), state_array])

    def compute_goal_errors(self, state: np.ndarray, goal: np.ndarray | None = None) -> tuple[float, float]:
        """TCP position error [m] and orientation error [rad] of ``state`` with respect to ``goal`` (or ``self.goal``)."""
        target_goal = self.goal if goal is None else np.asarray(goal, dtype=float)
        pose, goal_pose = self.tcp_placement(np.asarray(state, dtype=float)[: self.n]), self.decode_pose_vector(target_goal)
        position_error = np.linalg.norm(pose.translation - goal_pose.translation)
        return float(position_error), float(np.linalg.norm(pin.log3(pose.rotation.T @ goal_pose.rotation)))

    # --- kinematics ----------------------------------------------------------

    @staticmethod
    def encode_pose_vector(pose: pin.SE3) -> np.ndarray:
        """A pose as ``[position, rotation matrix row-major]``."""
        return np.concatenate([pose.translation, pose.rotation.ravel()])

    @staticmethod
    def decode_pose_vector(vector: np.ndarray) -> pin.SE3:
        """The pose of a ``[position, rotation matrix row-major]`` vector."""
        vector = np.asarray(vector, dtype=float)
        return pin.SE3(vector[3:].reshape(3, 3), vector[:3])

    def tcp_placement(self, q: np.ndarray) -> pin.SE3:
        pin.forwardKinematics(self.model, self._data, q)
        pin.updateFramePlacements(self.model, self._data)
        return self._data.oMf[self.tcp_id].copy()

    def compute_goal_task_error(self, q: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The pose error of the TCP to the goal as the logarithm ``xi = log(T^-1 T_goal)`` in se(3) (translation part
        ``rho``, rotation vector ``phi``, in the TCP frame, like the policy observes the goal), its 6 x n Jacobian in ``q``
        with ``xi(q + dq) = xi(q) - J dq`` to first order, and the distance [m] of the TCP to the goal position.

        With the twist ``nu = J_b dq`` of the TCP in its own frame (the body Jacobian), ``T`` moves as ``T exp(nu)``, so
        ``T^-1 T_goal`` moves as ``exp(-nu) T^-1 T_goal``, a left perturbation: ``d xi = -J_l(xi)^-1 nu`` (``J_l`` the left
        Jacobian of SE(3)). ``rho`` is the translation of the screw that carries the TCP onto the goal, which couples to
        the rotation; it equals the position error in the TCP frame when there is no rotation error.
        """
        q_arr = np.asarray(q, dtype=float)[: self.n]
        return self.kinematics.compute_se3_error_and_jacobian(q_arr, self.decode_pose_vector(goal))

    def compute_goal_task_errors_along(
        self, q_trajectory: np.ndarray, goal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched SE(3) goal errors, Jacobians, and distances along ``q_trajectory (H, n)``."""
        return self.kinematics.compute_se3_errors_and_jacobians_along(
            np.asarray(q_trajectory, dtype=float)[:, : self.n], self.decode_pose_vector(goal)
        )

    def tcp_position(self, q: np.ndarray) -> np.ndarray:
        """The 3-D position of the TCP in configuration ``q`` (what the viewers draw)."""
        return self.tcp_placement(q).translation

    def goal_transform(self, goal: np.ndarray) -> np.ndarray:
        """The 4x4 homogeneous transform of the goal TCP pose."""
        return self.decode_pose_vector(goal).homogeneous

    def collision_spheres(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounding sphere centers (S, 3), position Jacobians (S, 3, n), and radii (S,) at configuration ``q``."""
        return self.kinematics.collision_spheres(np.asarray(q, dtype=float)[: self.n])

    def collision_spheres_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounding sphere centers (H, S, 3), position Jacobians (H, S, 3, n), and radii (S,) at every row of ``q_trajectory``."""
        return self.kinematics.collision_spheres_along(np.asarray(q_trajectory, dtype=float)[:, : self.n])

    def collision_centers_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bounding sphere centers (H, S, 3) and radii (S,) at every row of ``q_trajectory``."""
        return self.kinematics.collision_centers_along(np.asarray(q_trajectory, dtype=float)[:, : self.n])

    def tcp_kinematics_along(
        self, q_trajectory: np.ndarray, *, axis_index: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """TCP positions, rotations, position Jacobians, and selected TCP-axis Jacobians along ``q_trajectory``."""
        resolved = (2 if self.surface is None else self.surface.tcp_axis_index) if axis_index is None else int(axis_index)
        return self.kinematics.tcp_kinematics_along(np.asarray(q_trajectory, dtype=float)[:, : self.n], axis_index=resolved)

    def surface_errors_along(self, q_trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-node standoff distance errors [m] and tool tilt angles [rad] along ``q_trajectory``."""
        if self.surface is None:
            raise RuntimeError("Surface errors requested on a system without an attached surface.")
        positions, rotations, _, _ = self.tcp_kinematics_along(q_trajectory)
        return self.surface.compute_tcp_surface_errors(positions, rotations)

    def surface_violated(
        self,
        q_trajectory: np.ndarray,
        extra_pos_tol: float = 0.0,
        extra_tilt_tol: float = 0.0,
    ) -> bool:
        if self.surface is None:
            return False
        q_traj = np.asarray(q_trajectory, dtype=float)[:, : self.n]
        positions, rotations, _, _ = self.tcp_kinematics_along(q_traj)
        centers, radii = self.collision_centers_along(q_traj)
        return self.surface.violates(positions, rotations, centers, radii, extra_pos_tol, extra_tilt_tol)

    def surface_body_penetrates(self, q_trajectory: np.ndarray) -> bool:
        if self.surface is None or not self.surface.has_body_clearance:
            return False
        centers, radii = self.collision_centers_along(np.asarray(q_trajectory, dtype=float)[:, : self.n])
        return self.surface.body_penetrates(centers, radii)

    def is_configuration_clear_of_body(self, q: np.ndarray) -> bool:
        """True if ``q`` touches neither obstacles nor the body-clearance region of an attached surface."""
        q_arr = np.asarray(q, dtype=float)[: self.n]
        if not self.collision.is_collision_free(q_arr):
            return False
        if self.surface is not None and self.surface.has_body_clearance:
            centers, radii = self.collision_centers_along(q_arr[None])
            if self.surface.body_penetrates(centers, radii):
                return False
        return True

    def goal_configuration(self, goal: np.ndarray, q_reference: np.ndarray = Q_READY) -> np.ndarray:
        """The collision-free joint configuration of the ``goal`` pose (cached per goal)."""
        pose = self.decode_pose_vector(goal)
        q_ref = np.clip(q_reference, self.kinematics.lower, self.kinematics.upper)
        if self.kinematics.reaches_pose(q_ref, pose.translation, pose.rotation) and self.is_configuration_clear_of_body(q_ref):
            return q_ref
        if self._cached_goal is not None and np.array_equal(goal, self._cached_goal):
            return self._cached_q_goal.copy()
        solution = self.kinematics.solve_ik(pose.translation, pose.rotation, q_ref, self.is_configuration_clear_of_body)
        self._cached_goal, self._cached_q_goal = np.asarray(goal, dtype=float).copy(), solution.copy()
        return solution

    def local_goal_configuration(self, goal: np.ndarray, q_reference: np.ndarray = Q_READY) -> np.ndarray | None:
        """Warm-started local IK for ``goal`` from ``q_reference`` (preserving its nullspace basin), or ``None``."""
        pose = self.decode_pose_vector(goal)
        q_ref = np.clip(np.asarray(q_reference, dtype=float)[: self.n], self.kinematics.lower, self.kinematics.upper)
        if self.kinematics.reaches_pose(q_ref, pose.translation, pose.rotation) and self.is_configuration_clear_of_body(q_ref):
            return q_ref
        try:
            candidate = self.kinematics.inverse_kinematics(pose.translation, pose.rotation, q_ref)
        except RuntimeError:
            return None
        return candidate if self.is_configuration_clear_of_body(candidate) else None

    def goal_configurations(self, goal: np.ndarray, q_reference: np.ndarray = Q_READY) -> list[np.ndarray]:
        """Valid IK configurations for ``goal``: local warm-started solution near ``q_reference`` first, then cached
        diverse multi-start IK solutions."""
        pose = self.decode_pose_vector(goal)
        q_local = self.local_goal_configuration(goal, q_reference)
        if self._cached_goal_candidates is None or not np.array_equal(goal, self._cached_goal_candidates[0]):
            try:
                cached = self.kinematics.solve_ik_candidates(
                    pose.translation, pose.rotation, self.is_configuration_clear_of_body
                )
            except RuntimeError:
                cached = []
            self._cached_goal_candidates = (np.asarray(goal, dtype=float).copy(), [c.copy() for c in cached])
        else:
            cached = [c.copy() for c in self._cached_goal_candidates[1]]

        solutions: list[np.ndarray] = []
        if q_local is not None:
            solutions.append(q_local)
        for candidate in cached:
            if q_local is None or float(np.linalg.norm(candidate - q_local)) > 1e-2:
                solutions.append(candidate)
        if not solutions:
            raise RuntimeError("Inverse kinematics did not converge from any start; the pose may be unreachable.")
        return solutions

    # --- dataset metadata and sampling ---------------------------------------

    @property
    def coordinate_names(self) -> list[str]:
        return list(self.model.names[1:])

    @property
    def environment_state_names(self) -> list[str]:
        return [f"goal_in_tcp.{component}" for component in POSE_COMPONENTS] + [
            f"collision_sphere_{sphere}.{axis}" for sphere in range(len(self.kinematics.sphere_radii)) for axis in "xyz"
        ]

    @property
    def state_names(self) -> list[str]:
        return [f"{name}.{kind}" for kind in ("pos", "vel", "acc") for name in self.coordinate_names]

    def _sample_configuration(self, rng: np.random.Generator) -> np.ndarray:
        return self.sampler.configuration(rng)

    def _sample_goal(self, rng: np.random.Generator) -> np.ndarray:
        return self.sampler.goal(rng)

    def in_workspace(self, q: np.ndarray) -> bool:
        """Whether the TCP is in the workspace box the starts and goals are drawn in."""
        return workspace_contains(self.tcp_position(q))

    def _is_valid(self, q: np.ndarray) -> bool:
        """Inside the joint margins, the TCP in the workspace, every joint frame at least ``FLOOR_CLEARANCE`` above the
        floor, no obstacle touched, and within any attached surface manifold."""
        margin = JOINT_SAMPLING_MARGIN * (self.model.upperPositionLimit - self.model.lowerPositionLimit)
        if np.any(q < self.model.lowerPositionLimit + margin) or np.any(q > self.model.upperPositionLimit - margin):
            return False
        if not self.in_workspace(q):
            return False
        pin.forwardKinematics(self.model, self._data, q)
        if not (all(joint.translation[2] >= FLOOR_CLEARANCE for joint in self._data.oMi[1:]) and self.collision.is_collision_free(q)):
            return False
        return self.surface is None or not self.surface_violated(q[None])
