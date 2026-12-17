from __future__ import annotations

import dataclasses
import os
import sys
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from systems.franka.franka_system import FrankaSystem
from learning.dagger.utils import sample_initial_state
from planning.config import load_and_validate_system_config
from planning.plan import Plan
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from planning.planners.constrained_ompl_path_generator import ConstrainedOmplPathGenerator
from planning.planners.ompl_path_generator import OmplPathGenerator
from planning.planners.path_tracking_planner import PathTrackingPlanner
from planning.planners.surface_path_generator import SurfacePathGenerator
from test.planner_fixtures import pinned_config

N = 7
HORIZON = 20
WIPE_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_window_wipe_config.yaml")
UPRIGHT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_upright_transport_config.yaml")


class _HoldStill(Planner):
    """The smallest expert: the plan holds the configuration of the observation."""

    def __init__(self, simulator: FrankaSystem) -> None:
        self.sim = simulator

    def reset(self) -> None:
        pass

    def plan(self, observation: np.ndarray) -> Plan:
        q = self.sim.invert_obs(observation)[:N]
        return Plan(positions=np.tile(q, (3, 1)), actions=np.zeros((3, N)))


class PlannerInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = pinned_config()
        cls.simulator = FrankaSystem(cls.config)
        cls.start = sample_initial_state(cls.simulator, 3)  # also sets the goal of the sample
        cls.observation = cls.simulator.observe(cls.start)

        cls.surface_config = {**load_and_validate_system_config(WIPE_CONFIG_PATH), "horizon": HORIZON}
        cls.surface_simulator = FrankaSystem(cls.surface_config)
        cls.surface_start = sample_initial_state(cls.surface_simulator, 0)
        cls.surface_observation = cls.surface_simulator.observe(cls.surface_start)

        cls.upright_config = {**load_and_validate_system_config(UPRIGHT_CONFIG_PATH), "horizon": HORIZON}
        cls.upright_simulator = FrankaSystem(cls.upright_config)
        cls.upright_start = sample_initial_state(cls.upright_simulator, 0)
        cls.upright_observation = cls.upright_simulator.observe(cls.upright_start)

    def _for_planner(self, name: str) -> tuple[FrankaSystem, dict, np.ndarray, type, str]:
        if name == "surface_casadi":
            return self.surface_simulator, self.surface_config, self.surface_observation, SurfacePathGenerator, "surface_paths"
        if name == "constrained_ompl_casadi":
            return (
                self.upright_simulator,
                self.upright_config,
                self.upright_observation,
                ConstrainedOmplPathGenerator,
                "constrained_ompl_paths",
            )
        return self.simulator, self.config, self.observation, OmplPathGenerator, "ompl_paths"

    def test_the_abstract_interface_cannot_be_instantiated(self) -> None:
        with self.assertRaises(TypeError):
            Planner()

    def test_a_planner_keeps_no_statistics_unless_it_says_so(self) -> None:
        self.assertEqual(_HoldStill(self.simulator).statistics, {})

    def test_a_planner_plans_from_the_observation_to_a_plan_of_joint_positions(self) -> None:
        planner = _HoldStill(self.simulator)

        plan = planner.plan(self.observation)

        self.assertIsInstance(plan, Plan)
        np.testing.assert_allclose(plan.positions, np.tile(self.start[:N], (3, 1)))

    def test_a_plan_is_immutable(self) -> None:
        plan = Plan(positions=np.zeros((3, 2)), actions=np.zeros((3, 2)))

        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.actions = np.zeros((3, 2))

    def test_the_factory_has_all_registered_planners(self) -> None:
        self.assertEqual(PlannerFactory.names(), ("ompl_casadi", "surface_casadi", "constrained_ompl_casadi"))

    def test_the_factory_builds_the_planner_of_every_name(self) -> None:
        for name in PlannerFactory.names():
            sim, cfg, _, expected_generator_cls, _ = self._for_planner(name)
            with self.subTest(name=name):
                planner = PlannerFactory.create(name, sim, cfg)

                self.assertIsInstance(planner, Planner)
                self.assertIsInstance(planner, PathTrackingPlanner)
                self.assertIsInstance(planner._generator, expected_generator_cls)

    def test_the_factory_rejects_an_unknown_name(self) -> None:
        with self.assertRaises(ValueError):
            PlannerFactory.create("rrt", self.simulator, self.config)

    def test_the_planner_of_the_factory_takes_its_settings_from_the_config(self) -> None:
        config = pinned_config(horizon=7, replan_distance=0.3)

        planner = PlannerFactory.create("ompl_casadi", self.simulator, config)

        self.assertEqual((planner.config.horizon, planner.config.replan_distance), (7, 0.3))

    def test_every_planner_can_be_the_expert_of_a_rollout_label(self) -> None:
        for name in PlannerFactory.names():
            sim, cfg, obs, _, _ = self._for_planner(name)
            with self.subTest(name=name):
                planner = PlannerFactory.create(name, sim, cfg)

                plan = planner.plan(obs)

                self.assertEqual(plan.positions.shape, (HORIZON, N))
                self.assertEqual(plan.actions.shape, (HORIZON, sim.nu))
                self.assertEqual(plan.actions[0].shape, (sim.nu,))

    def test_a_planner_can_be_reset(self) -> None:
        for name in PlannerFactory.names():
            sim, cfg, obs, _, stat_key = self._for_planner(name)
            with self.subTest(name=name):
                planner = PlannerFactory.create(name, sim, cfg)
                planner.plan(obs)

                planner.reset()

                self.assertEqual(planner.statistics[stat_key], 1)  # the counters are cumulative


if __name__ == "__main__":
    unittest.main()
