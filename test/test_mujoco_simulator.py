"""Mathematical and physical contract tests for the 1 kHz MuJoCo evaluation backend."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pinocchio as pin

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.dagger.utils import sample_initial_state
from planning.config import load_and_validate_system_config, validate_system_config
from systems.franka.franka_model import Q_READY
from systems.franka.franka_system import FrankaSystem
from systems.mujoco.franka_mujoco_builder import FR3_TORQUE_LIMITS
from systems.mujoco.mujoco_pd_simulator import MujocoPdSimulator, PdControllerConfig
from systems.mujoco.reference_interpolator import CubicSplineInterpolator, ZohJerkInterpolator


class MujocoSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.franka_cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml"))
        cls.sink_cfg = load_and_validate_system_config(os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sink_wipe_config.yaml"))
        cls.sim = FrankaSystem(cls.franka_cfg)
        cls.mj_sim = MujocoPdSimulator(cls.sim, include_scene=False)

    def test_pinocchio_vs_mujoco_tcp_fk_matches_across_configurations(self) -> None:
        rng = np.random.default_rng(42)
        lo = self.sim.state_lower_bounds[: self.sim.n]
        hi = self.sim.state_upper_bounds[: self.sim.n]
        configs = [Q_READY] + [rng.uniform(lo + 0.1, hi - 0.1) for _ in range(8)]
        for q in configs:
            pin_pose = self.sim.tcp_placement(q)
            self.mj_sim.set_kinematic_state(np.concatenate([q, np.zeros(2 * self.sim.n)]))
            mj_pos = self.mj_sim.data.site_xpos[self.mj_sim.tcp_site_id].copy()
            mj_rot = self.mj_sim.data.site_xmat[self.mj_sim.tcp_site_id].reshape(3, 3).copy()
            self.assertLess(float(np.linalg.norm(mj_pos - pin_pose.translation)), 1e-4)
            rot_err = float(np.linalg.norm(pin.log3(pin_pose.rotation.T @ mj_rot)))
            self.assertLess(rot_err, 1e-4)

    def test_mujoco_mass_matrix_is_spd_and_reflects_armature(self) -> None:
        mj_no_arm = MujocoPdSimulator(self.sim, use_dynamics_yaml_armature=False, include_scene=False)
        for q in (Q_READY, Q_READY + np.array([0.3, -0.2, 0.25, 0.2, -0.3, 0.15, -0.4])):
            zeros = np.zeros(2 * self.sim.n)
            self.mj_sim.set_kinematic_state(np.concatenate([q, zeros]))
            mj_no_arm.set_kinematic_state(np.concatenate([q, zeros]))
            m_mj = self.mj_sim.mass_matrix()
            m_raw = mj_no_arm.mass_matrix()
            np.testing.assert_allclose(m_mj, m_mj.T, atol=1e-10)
            self.assertTrue(bool(np.all(np.linalg.eigvalsh(m_mj) > 0.0)))
            np.testing.assert_allclose(
                np.diag(m_mj - m_raw),
                self.sim.model.armature - mj_no_arm.model.dof_armature,
                atol=1e-10,
            )
            # Check positive inertia coupling against Pinocchio crba + armature.
            pdata = self.sim.model.createData()
            pin.crba(self.sim.model, pdata, q)
            m_pin = np.triu(pdata.M) + np.triu(pdata.M, 1).T + np.diag(self.sim.model.armature)
            np.testing.assert_allclose(np.sign(np.diag(m_mj)), np.sign(np.diag(m_pin)))
            self.assertGreater(float(np.corrcoef(np.diag(m_mj), np.diag(m_pin))[0, 1]), 0.90)

    def test_gravity_compensated_pd_holds_rest_configuration(self) -> None:
        rest = np.concatenate([Q_READY, np.zeros(2 * self.sim.n)])
        self.mj_sim.reset(rest)
        zero_chunk = np.zeros((4, self.sim.nu), dtype=float)
        max_drift = 0.0
        for _ in range(5):
            state, telemetry = self.mj_sim.step_control_period(zero_chunk)
            max_drift = max(max_drift, float(np.max(np.abs(state[: self.sim.n] - Q_READY))))
            self.assertLessEqual(telemetry.peak_torque_utilization, 1.0 + 1e-9)
            self.assertLessEqual(telemetry.peak_torque_rate_utilization, 1.0 + 1e-9)
        self.assertLess(max_drift, 5e-3)

    def test_zoh_jerk_and_cubic_spline_interpolators_track_smooth_motion(self) -> None:
        # Exact polynomial / boundary derivative checks.
        q0 = Q_READY.copy()
        v0 = np.array([0.05, -0.04, 0.03, 0.02, -0.03, 0.04, -0.02])
        a0 = np.zeros(self.sim.n)
        state = np.concatenate([q0, v0, a0])
        chunk = np.tile(np.array([0.8, -0.6, 0.5, 0.4, -0.7, 0.5, -0.4]), (6, 1))
        zoh = ZohJerkInterpolator()
        zoh.bind(self.sim, state, chunk, self.sim.dt)
        ref_start = zoh.evaluate(0.0)
        ref_end = zoh.evaluate(self.sim.dt)
        expected_next = self.sim.predict_next_state(state, chunk[0])
        np.testing.assert_allclose(ref_start.q, q0, atol=1e-12)
        np.testing.assert_allclose(ref_start.qd, v0, atol=1e-12)
        np.testing.assert_allclose(ref_end.q, expected_next[: self.sim.n], atol=1e-12)
        np.testing.assert_allclose(ref_end.qd, expected_next[self.sim.n : 2 * self.sim.n], atol=1e-12)

        spline = CubicSplineInterpolator()
        spline.bind(self.sim, state, chunk, self.sim.dt)
        np.testing.assert_allclose(spline.evaluate(0.0).q, q0, atol=1e-12)
        np.testing.assert_allclose(spline.evaluate(0.0).qd, v0, atol=1e-12)
        np.testing.assert_allclose(spline.evaluate(self.sim.dt).q, expected_next[: self.sim.n], atol=1e-10)

        for interp in (ZohJerkInterpolator(), CubicSplineInterpolator()):
            mj = MujocoPdSimulator(self.sim, interpolator=interp, include_scene=False)
            st = mj.reset(np.concatenate([Q_READY, np.zeros(2 * self.sim.n)]))
            for k in range(5):
                u_k = np.tile(1.2 * np.sin(0.5 * (k + 1)) * np.array([1, -1, 1, 0.5, -1, 0.8, -0.6]), (6, 1))
                st, tel = mj.step_control_period(u_k)
                self.assertLess(tel.max_joint_tracking_error_rad, 0.03)
                self.assertLessEqual(tel.peak_torque_utilization, 1.0 + 1e-9)
                self.assertLessEqual(tel.peak_torque_rate_utilization, 1.0 + 1e-9)
                self.assertTrue(bool(np.all(np.abs(mj.data.ctrl[: self.sim.n]) <= FR3_TORQUE_LIMITS + 1e-9)))

    def test_sink_interior_is_hollow_and_obstacle_contact_detected(self) -> None:
        sink_sim = FrankaSystem(self.sink_cfg)
        sink_mj = MujocoPdSimulator(sink_sim, include_scene=True)
        for seed in (0, 2):
            init = sample_initial_state(sink_sim, seed)
            sink_mj.reset(init, goal=sink_sim.goal)
            _, tel = sink_mj.step_control_period(np.zeros((4, sink_sim.nu)))
            self.assertEqual(tel.surface_contact_substeps, 0)
            self.assertEqual(tel.obstacle_contact_substeps, 0)

        # Placing an obstacle overlapping the TCP hand/fingers must trigger physical contact force.
        init0 = sample_initial_state(sink_sim, 0)
        tcp_pos = sink_sim.tcp_position(init0[: sink_sim.n])
        obs_cfg = validate_system_config({**self.sink_cfg, "obstacles": [{"position": tcp_pos.tolist(), "radius": 0.12}]})
        obs_sim = FrankaSystem(obs_cfg)
        obs_mj = MujocoPdSimulator(obs_sim, controller_config=PdControllerConfig(), include_scene=True)
        obs_mj.reset(init0, goal=obs_sim.goal)
        _, obs_tel = obs_mj.step_control_period(np.zeros((4, obs_sim.nu)), dt=0.02)
        self.assertGreater(obs_tel.obstacle_contact_substeps, 0)
        self.assertGreater(obs_tel.max_obstacle_force_n, 0.0)

    def test_continue_on_collision_simulates_past_first_impact_and_logs_both(self) -> None:
        import torch
        from scripts.mujoco_policy import PolicyRolloutAdapter, run_mujoco_rollout

        class _ZeroJerkPolicy:
            history_length = 2
            execution_horizon = 1

            def reset(self) -> None:
                pass

            def select_action(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
                del obs_dict
                return torch.zeros((1, 4, self.nu), dtype=torch.float32)

        sink_sim = FrankaSystem(self.sink_cfg)
        init0 = sample_initial_state(sink_sim, 0)
        tcp_pos = sink_sim.tcp_position(init0[: sink_sim.n])
        far_goal = sink_sim.goal.copy()
        far_goal[0] += 0.25  # keep rollout from terminating as "reached" on step 1
        obs_cfg = validate_system_config({**self.sink_cfg, "obstacles": [{"position": tcp_pos.tolist(), "radius": 0.12}]})
        obs_sim = FrankaSystem(obs_cfg)
        obs_sim.set_goal(far_goal)
        obs_mj = MujocoPdSimulator(obs_sim, controller_config=PdControllerConfig(), include_scene=True)
        policy = _ZeroJerkPolicy()
        policy.nu = obs_sim.nu

        stop_res = run_mujoco_rollout(
            obs_sim, obs_mj, PolicyRolloutAdapter(policy), init0, 0, num_steps=4, device=torch.device("cpu"),
            action_noise_seed=0, continue_on_collision=False,
        )
        self.assertEqual(stop_res.outcome, "collision")
        self.assertEqual(stop_res.steps, 1)
        self.assertEqual(stop_res.kin_collision_steps, 1)

        cont_res = run_mujoco_rollout(
            obs_sim, obs_mj, PolicyRolloutAdapter(policy), init0, 0, num_steps=4, device=torch.device("cpu"),
            action_noise_seed=0, continue_on_collision=True,
        )
        self.assertEqual(cont_res.outcome, "timeout")
        self.assertEqual(cont_res.steps, 4)
        self.assertGreaterEqual(cont_res.kin_collision_steps, 1)
        self.assertTrue(bool(cont_res.first_kin_collision))
        self.assertGreater(cont_res.physics.obstacle_contact_substeps, 0)
        self.assertGreater(cont_res.physics.max_obstacle_force_n, 0.0)

    def test_expert_planner_rollout_runs_in_mujoco_cubic_spline_mode(self) -> None:
        import torch
        from planning.planner_factory import PlannerFactory
        from scripts.mujoco_policy import PlannerRolloutAdapter, run_mujoco_rollout

        upright_cfg = load_and_validate_system_config(
            os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")
        )
        upright_sim = FrankaSystem(upright_cfg)
        mj_sim = MujocoPdSimulator(
            upright_sim, interpolator=CubicSplineInterpolator(), controller_config=PdControllerConfig()
        )
        planner = PlannerFactory.create(upright_cfg["expert"], upright_sim, upright_cfg)
        init0 = sample_initial_state(upright_sim, 0)
        res = run_mujoco_rollout(
            upright_sim,
            mj_sim,
            PlannerRolloutAdapter(planner),
            init0,
            0,
            num_steps=80,
            device=torch.device("cpu"),
            action_noise_seed=0,
        )
        self.assertEqual(res.outcome, "reached")
        self.assertEqual(res.kin_collision_steps, 0)
        self.assertEqual(res.physics.obstacle_contact_substeps, 0)
        self.assertTrue(res.physics.has_cup)
        self.assertFalse(res.physics.cup_dropped)
        self.assertLess(res.physics.max_cup_tilt_deg, 15.0)
        self.assertEqual(res.playback_qpos.shape[1], mj_sim.model.nq)
        self.assertIsNotNone(res.surface)
        assert res.surface is not None
        self.assertTrue(res.surface.within_tolerance)
        self.assertGreater(len(res.playback_qpos), res.steps)

    def test_unattached_cup_drops_when_gripper_tilts_sharply(self) -> None:
        upright_cfg = load_and_validate_system_config(
            os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")
        )
        upright_sim = FrankaSystem(upright_cfg)
        mj_sim = MujocoPdSimulator(
            upright_sim, interpolator=CubicSplineInterpolator(), controller_config=PdControllerConfig()
        )
        init0 = sample_initial_state(upright_sim, 0)
        mj_sim.reset(init0, goal=upright_sim.goal)
        # Apply wrist + shoulder jerk over 1.0 s so the unattached free-body cup slides/tips off the tray.
        twist_action = np.array([[0.0, 0.0, 0.0, 15.0, 0.0, 15.0, 0.0]] * 4, dtype=float)
        dropped = False
        for _ in range(10):
            _, tel = mj_sim.step_control_period(twist_action)
            dropped = dropped or tel.cup_dropped
        self.assertTrue(dropped)


if __name__ == "__main__":
    unittest.main()
