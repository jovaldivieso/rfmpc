from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from learning.action_policy import ActionPolicy
from planning.planner import Planner
from planning.planner_solve_error import PlannerSolveError
from systems.mujoco.mujoco_pd_simulator import PhysicsRolloutMetrics
from systems.rollout.position_history import PositionHistory
from systems.rollout.rollout_termination_tracker import RolloutTerminationTracker
from systems.rollout.seed_utils import action_noise_rng_for_rollout, torch_inference_seed_for_rollout
from systems.system_simulator import SystemSimulator

from .episode_starts import EpisodeStarts
from .episode_surface_stats import EpisodeSurfaceStats, compute_trajectory_surface_stats
from .evaluation_plant import EvaluationPlant, KinematicEvaluationPlant, build_evaluation_plant
from .policy_action import apply_execution_noise, make_policy_action_chunk_fn
from .utils import isolated_torch_rng_state


class EvalEpisodeResult(NamedTuple):
    """Per-episode evaluation outcome and inference timing summary."""

    reached_goal: bool
    rollout_steps: int
    failure_reason: str | None
    is_config_sourced: bool
    inference_seconds: float  # the wall-clock time of the policy calls of the episode that returned an action
    inference_calls: int
    surface: EpisodeSurfaceStats | None = None
    physics: PhysicsRolloutMetrics | None = None


class RolloutEvaluator:
    """Rolls the policy out from the episodes' starts without an expert and tells how each episode ended."""

    def __init__(
        self,
        simulator: SystemSimulator,
        settings: EvaluationSettings,
        action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        reset_fn: Callable[[], None] | None = None,
        *,
        plant: EvaluationPlant,
        execution_horizon: int | None = None,
    ) -> None:
        self.simulator = simulator
        self.settings = settings
        self.action_fn = action_fn
        self.reset_fn = reset_fn
        self.plant = plant
        self.execution_horizon = settings.execution_horizon if execution_horizon is None else execution_horizon

    def __call__(self, task: tuple[int, int]) -> EvalEpisodeResult:
        """The task of a pool worker: the episode index and the seed spec of its start."""
        return self.run_episode(*task)

    def run_episode(self, episode_idx: int, seed_spec: int) -> EvalEpisodeResult:
        with isolated_torch_rng_state():
            settings = self.settings
            initial_state = settings.starts.begin(self.simulator, episode_idx, seed_spec)
            torch.manual_seed(torch_inference_seed_for_rollout(settings.action_noise_seed, seed_spec=seed_spec))
            call_times: list[float] = []
            visited_q: list[np.ndarray] | None = [] if getattr(self.simulator, "surface", None) is not None else None
            reached_goal, rollout_steps, failure_reason = rollout_policy_with_action_fn(
                simulator=self.simulator,
                initial_state=initial_state,
                num_steps=settings.num_steps,
                action_fn=self.action_fn,
                history_length=settings.history_length,
                reset_fn=self.reset_fn,
                action_noise_std=settings.action_noise_std,
                action_noise_rng=action_noise_rng_for_rollout(settings.action_noise_seed, seed_spec=seed_spec),
                call_times=call_times,
                visited_q=visited_q,
                plant=self.plant,
                execution_horizon=self.execution_horizon,
            )
            surface_stats = (
                compute_trajectory_surface_stats(self.simulator, np.asarray(visited_q, dtype=float))
                if visited_q
                else None
            )
            return EvalEpisodeResult(
                reached_goal,
                int(rollout_steps),
                failure_reason,
                settings.starts.is_provided(episode_idx),
                sum(call_times),
                len(call_times),
                surface=surface_stats,
                physics=self.plant.episode_physics(),
            )


def rollout_policy_with_action_fn(
    simulator: SystemSimulator,
    initial_state: np.ndarray,
    num_steps: int,
    action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    history_length: int,
    reset_fn: Callable[[], None] | None = None,
    action_noise_std: float = 0.0,
    action_noise_rng: np.random.Generator | None = None,
    call_times: list[float] | None = None,
    visited_q: list[np.ndarray] | None = None,
    *,
    plant: EvaluationPlant | None = None,
    execution_horizon: int | None = None,
) -> tuple[bool, int, str | None]:
    """Returns (reached_goal, steps_taken, failure_reason). The wall-clock duration of every ``action_fn`` call that
    returned actions is appended to ``call_times``. ``action_fn`` takes the observation and the history of the last
    ``history_length`` positions of the rollout and returns the action chunk ``(steps, nu)``; up to
    ``execution_horizon`` steps are executed before it is called again, passing the remaining tail to ``plant``.

    failure_reason is None on success, else one of "timeout" (ran out of steps
    without reaching tolerance), "solve_failure" (action_fn itself raised),
    "collision" (kinematic collision or MuJoCo obstacle/surface contact), or
    "cup_drop" (cup slipped, tilted, or fell off the tray in MuJoCo) -- see
    DaggerEvalMetrics for why these are tracked separately rather than folded
    into one failure count.
    """
    active_plant = KinematicEvaluationPlant(simulator) if plant is None else plant
    state = active_plant.reset(initial_state)
    if visited_q is not None:
        visited_q.append(np.asarray(state[: simulator.n], dtype=float).copy())
    termination = RolloutTerminationTracker(simulator)
    history = PositionHistory(simulator.n, history_length)
    history.reset(state)
    if reset_fn is not None:
        reset_fn()
    if termination.update(state):
        return True, 0, None
    step = 0
    while step < num_steps:
        call_start = time.perf_counter()
        try:
            actions = action_fn(simulator.observe(state), history.flat)
        except PlannerSolveError as exc:
            # No expert running alongside evaluation to fall back to (unlike collect_dagger_rollouts) -- treat like any
            # other episode failure rather than crashing the whole evaluation/training run over one solver hiccup. No
            # step of this call was executed, so the steps taken are the ones before it.
            print(f"Safeflow policy solve failed during evaluation at step={step + 1}: {exc}")
            return False, step, "solve_failure"
        if call_times is not None:
            call_times.append(time.perf_counter() - call_start)
        actions_arr = np.asarray(actions, dtype=float)
        steps_in_block = (
            len(actions_arr) if execution_horizon is None else min(int(execution_horizon), len(actions_arr))
        )
        for block_idx in range(steps_in_block):
            if step >= num_steps:
                break
            step += 1
            remaining = actions_arr[block_idx:]
            if action_noise_std > 0.0:
                remaining = remaining.copy()
                remaining[0] = apply_execution_noise(remaining[0], action_noise_std, action_noise_rng)
            state, step_failure = active_plant.step(state, remaining)
            if visited_q is not None:
                visited_q.append(np.asarray(state[: simulator.n], dtype=float).copy())
            history.push(state)
            if step_failure is not None:
                return False, step, step_failure
            if termination.update(state):
                return True, step, None
    return False, num_steps, "timeout"


@dataclass(frozen=True)
class EvaluationSettings:
    """Picklable evaluation rollout settings that build a worker's ``RolloutEvaluator``."""

    num_steps: int
    action_noise_std: float
    action_noise_seed: int
    history_length: int
    starts: EpisodeStarts
    execution_horizon: int | None = None

    def build_runner(
        self,
        simulator: SystemSimulator,
        expert_planner: Planner | None,
        policy: ActionPolicy,
        *,
        plant: EvaluationPlant | None = None,
    ) -> RolloutEvaluator:
        del expert_planner
        exec_horizon = policy.execution_horizon if self.execution_horizon is None else self.execution_horizon
        active_plant = build_evaluation_plant(simulator) if plant is None else plant
        return RolloutEvaluator(
            simulator,
            self,
            make_policy_action_chunk_fn(simulator, policy, planner_state_fn=active_plant.current_planner_state),
            policy.reset,
            plant=active_plant,
            execution_horizon=exec_horizon,
        )
