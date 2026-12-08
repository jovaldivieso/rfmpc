"""1 kHz torque-controlled MuJoCo PD + inverse-dynamics simulator for evaluating 10 Hz policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from systems.franka.franka_system import FrankaSystem
from .franka_mujoco_builder import (
    DEFAULT_PHYSICS_DT,
    FR3_TORQUE_LIMITS,
    FR3_TORQUE_RATE_LIMITS,
    GOAL_SITE_NAME,
    OBSTACLE_GEOM_PREFIX,
    ROBOT_COLLISION_GROUP,
    SURFACE_GEOM_PREFIX,
    TCP_SITE_NAME,
    FrankaMujocoBuilder,
)
from .reference_interpolator import ReferenceInterpolator, ZohJerkInterpolator

DEFAULT_FR3_KP = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0)
DEFAULT_FR3_KD = (50.0, 50.0, 50.0, 50.0, 20.0, 15.0, 8.0)


@dataclass(frozen=True)
class PdControllerConfig:
    """Joint-space PD + gravity/Coriolis + optional inverse-dynamics feedforward gains and FR3 limits."""

    kp: tuple[float, ...] = DEFAULT_FR3_KP
    kd: tuple[float, ...] = DEFAULT_FR3_KD
    use_inverse_dynamics_ff: bool = True
    torque_limits: tuple[float, ...] = tuple(FR3_TORQUE_LIMITS.tolist())
    torque_rate_limits: tuple[float, ...] = tuple(FR3_TORQUE_RATE_LIMITS.tolist())


@dataclass(frozen=True)
class PhysicsStepTelemetry:
    """Physics telemetry accumulated across one 10 Hz control period (100 substeps at 1 kHz)."""

    rms_joint_tracking_error_rad: float
    max_joint_tracking_error_rad: float
    peak_torque_utilization: float
    peak_torque_rate_utilization: float
    obstacle_contact_substeps: int
    surface_contact_substeps: int
    max_obstacle_force_n: float
    max_surface_force_n: float


@dataclass(frozen=True)
class PhysicsRolloutMetrics:
    """Aggregate closed-loop physics metrics across a full episode."""

    rms_joint_tracking_error_rad: float
    max_joint_tracking_error_rad: float
    peak_torque_utilization: float
    peak_torque_rate_utilization: float
    obstacle_contact_substeps: int
    surface_contact_substeps: int
    max_obstacle_force_n: float
    max_surface_force_n: float


def aggregate_rollout_metrics(steps: list[PhysicsStepTelemetry]) -> PhysicsRolloutMetrics:
    """Aggregate per-control-period physics telemetry over an episode."""
    if not steps:
        return PhysicsRolloutMetrics(0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0)
    return PhysicsRolloutMetrics(
        rms_joint_tracking_error_rad=float(np.sqrt(np.mean([s.rms_joint_tracking_error_rad ** 2 for s in steps]))),
        max_joint_tracking_error_rad=float(max(s.max_joint_tracking_error_rad for s in steps)),
        peak_torque_utilization=float(max(s.peak_torque_utilization for s in steps)),
        peak_torque_rate_utilization=float(max(s.peak_torque_rate_utilization for s in steps)),
        obstacle_contact_substeps=int(sum(s.obstacle_contact_substeps for s in steps)),
        surface_contact_substeps=int(sum(s.surface_contact_substeps for s in steps)),
        max_obstacle_force_n=float(max(s.max_obstacle_force_n for s in steps)),
        max_surface_force_n=float(max(s.max_surface_force_n for s in steps)),
    )


class MujocoPdSimulator:
    """Executes 10 Hz kinematic policy chunks on a 1 kHz torque-controlled MuJoCo FR3 physics plant.

    Control law at each physics substep (``dt_phys = model.opt.timestep``):
        ``tau_des = K_p (q_ref - q) + K_d (qd_ref - qd) + qfrc_bias + M(q) qdd_ref``
    clamped to FR3 torque-rate (``1000 N*m/s``) and torque limits (``[87, 87, 87, 87, 12, 12, 12] N*m``).
    """

    def __init__(
        self,
        simulator: FrankaSystem,
        *,
        interpolator: ReferenceInterpolator | None = None,
        controller_config: PdControllerConfig | None = None,
        physics_dt: float = DEFAULT_PHYSICS_DT,
        use_dynamics_yaml_armature: bool = True,
        include_scene: bool = True,
    ) -> None:
        self.sim = simulator
        self.controller_config = PdControllerConfig() if controller_config is None else controller_config
        self.interpolator: ReferenceInterpolator = ZohJerkInterpolator() if interpolator is None else interpolator
        self.model = FrankaMujocoBuilder.build_model(
            simulator,
            physics_dt=physics_dt,
            use_dynamics_yaml_armature=use_dynamics_yaml_armature,
            include_scene=include_scene,
        )
        self.data = mujoco.MjData(self.model)
        self.tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE_NAME)
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, GOAL_SITE_NAME)

        self._kp = np.asarray(self.controller_config.kp, dtype=float)
        self._kd = np.asarray(self.controller_config.kd, dtype=float)
        self._torque_limits = np.asarray(self.controller_config.torque_limits, dtype=float)
        self._torque_rate_limits = np.asarray(self.controller_config.torque_rate_limits, dtype=float)
        self._mass_buf = np.zeros((simulator.n, simulator.n), dtype=np.float64)
        self._force_buf = np.zeros(6, dtype=np.float64)

        self._robot_geom_ids: set[int] = set()
        self._obstacle_geom_ids: set[int] = set()
        self._surface_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith(OBSTACLE_GEOM_PREFIX):
                self._obstacle_geom_ids.add(gid)
            elif name.startswith(SURFACE_GEOM_PREFIX):
                self._surface_geom_ids.add(gid)
            elif int(self.model.geom_group[gid]) == ROBOT_COLLISION_GROUP:
                self._robot_geom_ids.add(gid)

        self._prev_tau = np.zeros(simulator.n, dtype=float)
        self._est_acc = np.zeros(simulator.n, dtype=float)

    def reset(self, initial_state: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
        """Reset MuJoCo plant state to ``initial_state = [q, v, a]`` and return the synced 21-D state."""
        n = self.sim.n
        state = np.asarray(initial_state, dtype=float)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:n] = state[:n]
        self.data.qvel[:n] = state[n : 2 * n]
        self._est_acc = state[2 * n : 3 * n].copy()
        if goal is not None and self.goal_site_id >= 0:
            self.model.site_pos[self.goal_site_id] = np.asarray(goal, dtype=float)[:3]
        mujoco.mj_forward(self.model, self.data)
        self._prev_tau = np.clip(self.data.qfrc_bias[:n].copy(), -self._torque_limits, self._torque_limits)
        return self.read_plant_state()

    def set_kinematic_state(self, state: np.ndarray) -> None:
        """Set joint configuration/velocities kinematically without torque actuation (visualization/replay)."""
        n = self.sim.n
        state_arr = np.asarray(state, dtype=float)
        self.data.qpos[:n] = state_arr[:n]
        self.data.qvel[:n] = state_arr[n : 2 * n]
        self._est_acc = state_arr[2 * n : 3 * n].copy()
        mujoco.mj_forward(self.model, self.data)

    def read_plant_state(self) -> np.ndarray:
        """Return ``[qpos, qvel, est_acc]`` in the same 3*n format expected by ``FrankaSystem`` policies."""
        n = self.sim.n
        return np.concatenate([self.data.qpos[:n].copy(), self.data.qvel[:n].copy(), self._est_acc.copy()])

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Current world-frame ``(position (3,), rotation (3, 3))`` of the MuJoCo ``fr3_hand_tcp`` site."""
        return self.data.site_xpos[self.tcp_site_id].copy(), self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()

    def mass_matrix(self) -> np.ndarray:
        """Dense ``(n, n)`` joint-space inertia matrix (including armature) at the current MuJoCo state."""
        mujoco.mj_fullM(self.model, self.data, self._mass_buf)
        return self._mass_buf.copy()

    def _inspect_contacts(self) -> tuple[int, int, float, float]:
        obs_contacts = 0
        surf_contacts = 0
        max_obs_force = 0.0
        max_surf_force = 0.0
        for idx in range(self.data.ncon):
            con = self.data.contact[idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            is_obs = (g1 in self._robot_geom_ids and g2 in self._obstacle_geom_ids) or (
                g2 in self._robot_geom_ids and g1 in self._obstacle_geom_ids
            )
            is_surf = (g1 in self._robot_geom_ids and g2 in self._surface_geom_ids) or (
                g2 in self._robot_geom_ids and g1 in self._surface_geom_ids
            )
            if not (is_obs or is_surf):
                continue
            mujoco.mj_contactForce(self.model, self.data, idx, self._force_buf)
            normal_force = float(abs(self._force_buf[0]))
            if is_obs:
                obs_contacts += 1
                max_obs_force = max(max_obs_force, normal_force)
            if is_surf:
                surf_contacts += 1
                max_surf_force = max(max_surf_force, normal_force)
        return obs_contacts, surf_contacts, max_obs_force, max_surf_force

    def step_control_period(
        self,
        action_chunk: np.ndarray,
        *,
        dt: float | None = None,
        reference_state: np.ndarray | None = None,
        on_substep: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, PhysicsStepTelemetry]:
        """Track ``action_chunk`` over one control period via ``1 kHz`` gravity-compensated PD + optional M*qdd FF."""
        n = self.sim.n
        control_dt = float(self.sim.dt if dt is None else dt)
        dt_phys = float(self.model.opt.timestep)
        substeps = max(1, int(round(control_dt / dt_phys)))
        start_state = self.read_plant_state() if reference_state is None else np.asarray(reference_state, dtype=float)
        self.interpolator.bind(self.sim, start_state, action_chunk, control_dt)

        max_dtau = self._torque_rate_limits * dt_phys
        sq_errs: list[float] = []
        max_err = 0.0
        peak_torque_util = 0.0
        peak_rate_util = 0.0
        obs_substeps = 0
        surf_substeps = 0
        max_obs_f = 0.0
        max_surf_f = 0.0

        for sub in range(substeps):
            tau_eval = (sub + 1) * dt_phys
            ref = self.interpolator.evaluate(tau_eval)
            q = self.data.qpos[:n]
            qd = self.data.qvel[:n]
            err_norm = float(np.linalg.norm(ref.q - q))
            sq_errs.append(err_norm * err_norm / float(n))
            max_err = max(max_err, float(np.max(np.abs(ref.q - q))))

            tau_cmd = self._kp * (ref.q - q) + self._kd * (ref.qd - qd) + self.data.qfrc_bias[:n]
            if self.controller_config.use_inverse_dynamics_ff:
                mujoco.mj_fullM(self.model, self.data, self._mass_buf)
                tau_cmd = tau_cmd + self._mass_buf @ ref.qdd
            tau_cmd = np.clip(tau_cmd, self._prev_tau - max_dtau, self._prev_tau + max_dtau)
            tau_cmd = np.clip(tau_cmd, -self._torque_limits, self._torque_limits)

            peak_torque_util = max(peak_torque_util, float(np.max(np.abs(tau_cmd) / self._torque_limits)))
            peak_rate_util = max(
                peak_rate_util,
                float(np.max(np.abs(tau_cmd - self._prev_tau) / max_dtau)),
            )
            self._prev_tau = tau_cmd.copy()

            prev_qd = qd.copy()
            self.data.ctrl[:n] = tau_cmd
            mujoco.mj_step(self.model, self.data)
            self._est_acc = np.clip((self.data.qvel[:n] - prev_qd) / dt_phys, -self.sim.max_acceleration, self.sim.max_acceleration)

            n_obs, n_surf, f_obs, f_surf = self._inspect_contacts()
            if n_obs > 0:
                obs_substeps += 1
                max_obs_f = max(max_obs_f, f_obs)
            if n_surf > 0:
                surf_substeps += 1
                max_surf_f = max(max_surf_f, f_surf)
            if on_substep is not None:
                on_substep()

        mujoco.mj_forward(self.model, self.data)
        telemetry = PhysicsStepTelemetry(
            rms_joint_tracking_error_rad=float(np.sqrt(np.mean(sq_errs))),
            max_joint_tracking_error_rad=max_err,
            peak_torque_utilization=peak_torque_util,
            peak_torque_rate_utilization=peak_rate_util,
            obstacle_contact_substeps=obs_substeps,
            surface_contact_substeps=surf_substeps,
            max_obstacle_force_n=max_obs_f,
            max_surface_force_n=max_surf_f,
        )
        return self.read_plant_state(), telemetry
