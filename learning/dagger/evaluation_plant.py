"""Evaluation plant abstractions wrapping kinematic or 1 kHz MuJoCo physics execution for DAgger evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from systems.franka.franka_system import FrankaSystem
from systems.mujoco.mujoco_pd_simulator import (
    MujocoPdSimulator,
    PhysicsRolloutMetrics,
    PhysicsStepTelemetry,
    aggregate_rollout_metrics,
)
from systems.mujoco.reference_interpolator import CubicSplineInterpolator
from systems.system_simulator import SystemSimulator

PLANNED_STATE_RESEED_TOL = 0.02  # [rad] max joint tracking error before re-seeding Eq. 10 planned x_0 from plant


@dataclass(frozen=True)
class PhysicsEvalMetrics:
    """Aggregate 1 kHz MuJoCo physics and cup-stability metrics across evaluated episodes."""

    mean_rms_tracking_error_rad: float
    max_tracking_error_rad: float
    peak_torque_utilization: float
    physical_collision_episodes: int
    has_cup: bool = False
    cup_intact_episodes: int = 0
    cup_dropped_episodes: int = 0
    mean_max_cup_slip_mm: float = 0.0
    worst_cup_slip_mm: float = 0.0
    mean_max_cup_tilt_deg: float = 0.0
    worst_cup_tilt_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize tracking, torque, physical contact, and (when present) cup metrics for round summaries."""
        summary: dict[str, Any] = {
            "mean_rms_tracking_error_rad": self.mean_rms_tracking_error_rad,
            "max_tracking_error_rad": self.max_tracking_error_rad,
            "peak_torque_utilization": self.peak_torque_utilization,
            "physical_collision_episodes": self.physical_collision_episodes,
        }
        if self.has_cup:
            summary.update(
                {
                    "cup_intact_episodes": self.cup_intact_episodes,
                    "cup_dropped_episodes": self.cup_dropped_episodes,
                    "mean_max_cup_slip_mm": self.mean_max_cup_slip_mm,
                    "worst_cup_slip_mm": self.worst_cup_slip_mm,
                    "mean_max_cup_tilt_deg": self.mean_max_cup_tilt_deg,
                    "worst_cup_tilt_deg": self.worst_cup_tilt_deg,
                }
            )
        return summary


def aggregate_physics_eval(episode_stats: list[PhysicsRolloutMetrics]) -> PhysicsEvalMetrics:
    """Aggregate per-episode MuJoCo rollout metrics across an evaluation pass."""
    physical_collision_episodes = sum(
        int((st.obstacle_contact_substeps + st.surface_contact_substeps) > 0) for st in episode_stats
    )
    has_cup = any(st.has_cup for st in episode_stats)
    cup_stats = [st for st in episode_stats if st.has_cup]
    cup_dropped_episodes = sum(int(st.cup_dropped) for st in cup_stats)
    cup_intact_episodes = len(cup_stats) - cup_dropped_episodes
    return PhysicsEvalMetrics(
        mean_rms_tracking_error_rad=float(np.mean([st.rms_joint_tracking_error_rad for st in episode_stats])),
        max_tracking_error_rad=float(max(st.max_joint_tracking_error_rad for st in episode_stats)),
        peak_torque_utilization=float(max(st.peak_torque_utilization for st in episode_stats)),
        physical_collision_episodes=physical_collision_episodes,
        has_cup=has_cup,
        cup_intact_episodes=cup_intact_episodes,
        cup_dropped_episodes=cup_dropped_episodes,
        mean_max_cup_slip_mm=float(np.mean([1000.0 * st.max_cup_slip_m for st in cup_stats])) if cup_stats else 0.0,
        worst_cup_slip_mm=float(max(1000.0 * st.max_cup_slip_m for st in cup_stats)) if cup_stats else 0.0,
        mean_max_cup_tilt_deg=float(np.mean([st.max_cup_tilt_deg for st in cup_stats])) if cup_stats else 0.0,
        worst_cup_tilt_deg=float(max(st.max_cup_tilt_deg for st in cup_stats)) if cup_stats else 0.0,
    )


class EvaluationPlant(ABC):
    """Steps a policy action chunk forward during evaluation and reports step-level failure causes."""

    @abstractmethod
    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        """Reset the plant to ``initial_state`` and return the realized initial state."""

    @abstractmethod
    def step(self, state: np.ndarray, action_chunk: np.ndarray) -> tuple[np.ndarray, str | None]:
        """Advance one control period using ``action_chunk`` and return ``(next_state, failure_reason)``."""

    @abstractmethod
    def episode_physics(self) -> PhysicsRolloutMetrics | None:
        """Return aggregated MuJoCo telemetry for the completed episode, or ``None`` for kinematic plants."""

    def current_planner_state(self) -> np.ndarray | None:
        """Optional Eq. 10/12 planned state ``x_0`` for the safety filter; ``None`` uses the measured state."""
        return None


class KinematicEvaluationPlant(EvaluationPlant):
    """Evaluates rollouts directly against the kinematic ``SystemSimulator`` dynamics and collision oracle."""

    def __init__(self, simulator: SystemSimulator) -> None:
        self.simulator = simulator

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        return self.simulator.reset(initial_state)

    def step(self, state: np.ndarray, action_chunk: np.ndarray) -> tuple[np.ndarray, str | None]:
        next_state = self.simulator.step(state, action_chunk[0])
        return next_state, ("collision" if self.simulator.collides(next_state) else None)

    def episode_physics(self) -> PhysicsRolloutMetrics | None:
        return None


class MujocoEvaluationPlant(EvaluationPlant):
    """Evaluates Franka rollouts on the 1 kHz torque-controlled MuJoCo PD plant with cubic-spline interpolation."""

    def __init__(self, simulator: FrankaSystem, physics_sim: MujocoPdSimulator | None = None) -> None:
        self.simulator = simulator
        self.mj_sim = (
            MujocoPdSimulator(simulator, interpolator=CubicSplineInterpolator())
            if physics_sim is None
            else physics_sim
        )
        self._telemetry: list[PhysicsStepTelemetry] = []
        self._planned_state: np.ndarray | None = None

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        state = self.simulator.reset(initial_state)
        self._telemetry = []
        measured = self.mj_sim.reset(state, goal=self.simulator.goal)
        self._planned_state = measured.copy()
        return measured

    def current_planner_state(self) -> np.ndarray | None:
        """Return the continuous planned kinematic state ``x_0`` (SafeFlowMPC Eq. 10 & Eq. 12)."""
        return None if self._planned_state is None else self._planned_state.copy()

    def step_with_telemetry(
        self,
        state: np.ndarray,
        action_chunk: np.ndarray,
        *,
        on_substep: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, PhysicsStepTelemetry]:
        """Advance MuJoCo one period using the continuous Eq. 10/12 planned ``reference_state`` and return telemetry."""
        ref_state = state if self._planned_state is None else self._planned_state
        next_measured, telemetry = self.mj_sim.step_control_period(
            action_chunk, reference_state=ref_state, on_substep=on_substep
        )
        next_planned = self.simulator.step(ref_state, action_chunk[0])
        tracking_err = float(np.max(np.abs(next_measured[: self.simulator.n] - next_planned[: self.simulator.n])))
        self._planned_state = next_measured.copy() if tracking_err > PLANNED_STATE_RESEED_TOL else next_planned
        self._telemetry.append(telemetry)
        return next_measured, telemetry

    def step(self, state: np.ndarray, action_chunk: np.ndarray) -> tuple[np.ndarray, str | None]:
        next_measured, telemetry = self.step_with_telemetry(state, action_chunk)
        if telemetry.obstacle_contact_substeps > 0 or telemetry.surface_contact_substeps > 0:
            return next_measured, "collision"
        if telemetry.cup_dropped:
            return next_measured, "cup_drop"
        return next_measured, None

    def episode_physics(self) -> PhysicsRolloutMetrics:
        if not self._telemetry:
            return PhysicsRolloutMetrics(0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, has_cup=self.mj_sim.has_cup)
        return aggregate_rollout_metrics(self._telemetry)


def build_evaluation_plant(simulator: SystemSimulator) -> EvaluationPlant:
    """Select the 1 kHz MuJoCo plant for ``FrankaSystem`` and the kinematic plant for other simulators."""
    if isinstance(simulator, FrankaSystem):
        return MujocoEvaluationPlant(simulator)
    return KinematicEvaluationPlant(simulator)
