"""1 kHz torque-controlled MuJoCo PD + inverse-dynamics simulator for evaluating 10 Hz policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from systems.franka.franka_system import FrankaSystem
from .franka_mujoco_builder import (
    CUP_BODY_NAME,
    CUP_HALF_HEIGHT,
    CUP_JOINT_NAME,
    CUP_SPAWN_CLEARANCE,
    DEFAULT_PHYSICS_DT,
    FR3_TORQUE_LIMITS,
    FR3_TORQUE_RATE_LIMITS,
    GOAL_SITE_NAME,
    OBSTACLE_GEOM_PREFIX,
    ROBOT_COLLISION_GROUP,
    SURFACE_GEOM_PREFIX,
    TCP_SITE_NAME,
    TRAY_TOP_SITE_NAME,
    FrankaMujocoBuilder,
)
from .reference_interpolator import ReferenceInterpolator, ZohJerkInterpolator

DEFAULT_FR3_KP = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0)
DEFAULT_FR3_KD = (50.0, 50.0, 50.0, 50.0, 20.0, 15.0, 8.0)
CUP_DROP_TILT_DEG = 30.0  # [deg] cup tilt threshold flagging a tip-over
CUP_DROP_SLIP_M = 0.06  # [m] horizontal slip from tray center flagging cup loss
CUP_DROP_Z_MARGIN = 0.02  # [m] vertical drop below tray top surface flagging cup fall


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
    has_cup: bool = False
    max_cup_tilt_deg: float = 0.0
    max_cup_slip_m: float = 0.0
    cup_dropped: bool = False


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
    has_cup: bool = False
    max_cup_tilt_deg: float = 0.0
    max_cup_slip_m: float = 0.0
    cup_dropped: bool = False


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
        has_cup=any(s.has_cup for s in steps),
        max_cup_tilt_deg=float(max(s.max_cup_tilt_deg for s in steps)),
        max_cup_slip_m=float(max(s.max_cup_slip_m for s in steps)),
        cup_dropped=any(s.cup_dropped for s in steps),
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
        self.tray_top_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, TRAY_TOP_SITE_NAME)
        self.cup_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, CUP_BODY_NAME)
        self.cup_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, CUP_JOINT_NAME)
        self._cup_qpos_adr = int(self.model.jnt_qposadr[self.cup_joint_id]) if self.cup_joint_id >= 0 else -1
        self._cup_qvel_adr = int(self.model.jnt_dofadr[self.cup_joint_id]) if self.cup_joint_id >= 0 else -1

        self._kp = np.asarray(self.controller_config.kp, dtype=float)
        self._kd = np.asarray(self.controller_config.kd, dtype=float)
        self._torque_limits = np.asarray(self.controller_config.torque_limits, dtype=float)
        self._torque_rate_limits = np.asarray(self.controller_config.torque_rate_limits, dtype=float)
        self._mass_buf = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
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

    @property
    def has_cup(self) -> bool:
        """True if an unattached free-body cup is present on the horizontal gripper tray."""
        return self.cup_body_id >= 0 and self.tray_top_site_id >= 0 and self._cup_qpos_adr >= 0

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
        if self.has_cup:
            tray_pos = self.data.site_xpos[self.tray_top_site_id].copy()
            q_adr, v_adr = self._cup_qpos_adr, self._cup_qvel_adr
            self.data.qpos[q_adr : q_adr + 3] = tray_pos + np.array([0.0, 0.0, CUP_HALF_HEIGHT + CUP_SPAWN_CLEARANCE])
            self.data.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[v_adr : v_adr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
        self._prev_tau = np.clip(self.data.qfrc_bias[:n].copy(), -self._torque_limits, self._torque_limits)
        return self.read_plant_state()

    def set_full_qpos(self, qpos: np.ndarray) -> None:
        """Set full MuJoCo ``qpos`` (arm + any free bodies) and run ``mj_forward`` for playback."""
        q_arr = np.asarray(qpos, dtype=float)
        self.data.qpos[: len(q_arr)] = q_arr
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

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
        n = self.sim.n
        mujoco.mj_fullM(self.model, self.data, self._mass_buf)
        return self._mass_buf[:n, :n].copy()

    def _inspect_cup(self) -> tuple[float, float, bool]:
        if not self.has_cup:
            return 0.0, 0.0, False
        cup_pos = self.data.xpos[self.cup_body_id]
        cup_rot = self.data.xmat[self.cup_body_id].reshape(3, 3)
        tray_pos = self.data.site_xpos[self.tray_top_site_id]
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(cup_rot[2, 2], -1.0, 1.0))))
        cup_bottom = cup_pos - CUP_HALF_HEIGHT * cup_rot[:, 2]
        slip_m = float(np.linalg.norm(cup_bottom[:2] - tray_pos[:2]))
        dropped = (
            tilt_deg > CUP_DROP_TILT_DEG
            or slip_m > CUP_DROP_SLIP_M
            or float(cup_pos[2]) < float(tray_pos[2]) - CUP_DROP_Z_MARGIN
        )
        return tilt_deg, slip_m, dropped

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
        has_cup = self.has_cup
        max_cup_tilt = 0.0
        max_cup_slip = 0.0
        cup_dropped = False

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
                tau_cmd = tau_cmd + self._mass_buf[:n, :n] @ ref.qdd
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
            if has_cup:
                c_tilt, c_slip, c_drop = self._inspect_cup()
                max_cup_tilt = max(max_cup_tilt, c_tilt)
                max_cup_slip = max(max_cup_slip, c_slip)
                cup_dropped = cup_dropped or c_drop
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
            has_cup=has_cup,
            max_cup_tilt_deg=max_cup_tilt,
            max_cup_slip_m=max_cup_slip,
            cup_dropped=cup_dropped,
        )
        return self.read_plant_state(), telemetry
