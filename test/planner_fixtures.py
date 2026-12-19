"""Settings and helpers the planner tests share.

Behaviour tests pin the settings they depend on, so tuning ``scripts/config/franka_config.yaml`` cannot break them.
"""

from __future__ import annotations

import os

import numpy as np
import yaml

from systems.franka.franka_system import Q_READY, FrankaSystem
from planning.config import validate_system_config
from planning.planners.ompl_path_generator import initialize_ompl

initialize_ompl(0)  # the entry point of the planner tests: OMPL's seed and log level are set once per process

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml")

PINNED_EXPERT_SETTINGS = {
    "expert": "ompl_casadi",
    "horizon": 20,
    "ompl_timeout": 5.0,
    "ompl_seed": 0,
    "replan_distance": 0.5,
    "progress_window": 1.5,
    "path_velocity_scale": 0.8,
    "path_acceleration_scale": 0.7,
    "path_jerk_scale": 0.8,
    "path_max_deviation": 0.05,
    "pos_tol": 0.005,
    "rot_tol": 0.20,
    "vel_tol": 0.05,
}


def pinned_config(**overrides) -> dict:
    """The expert config with the pinned settings, validated."""
    with open(EXPERT_CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    raw_config.update(PINNED_EXPERT_SETTINGS)
    raw_config.update(overrides)
    return validate_system_config(raw_config=raw_config)


def rest_state(simulator: FrankaSystem) -> np.ndarray:
    """The ready pose with the wrist turned by 0.3 rad, at rest."""
    q = Q_READY.copy()
    q[6] += 0.3
    return np.concatenate([q, np.zeros(2 * simulator.n)])


def pose_goal(simulator: FrankaSystem, q: np.ndarray) -> np.ndarray:
    """The goal pose of the TCP in the configuration ``q``."""
    return simulator.encode_pose_vector(simulator.tcp_placement(q))


def goal_jacobian(simulator: FrankaSystem, q: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Exact left-perturbed SE(3) goal-error Jacobian ``J (6, n)`` at ``q`` for ``goal``."""
    q_arr = np.asarray(q, dtype=float)[: simulator.n]
    relative = simulator.tcp_placement(q_arr).actInv(simulator.decode_pose_vector(goal))
    return simulator.kinematics.compute_se3_jacobian(q_arr, relative)
