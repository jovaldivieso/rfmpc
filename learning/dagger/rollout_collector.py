from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from learning.data_utils import format_dataset_frame
from planning.planner import Planner
from planning.planner_solve_error import PlannerSolveError
from systems.dynamics.triple_integrator_base import TripleIntegratorBase
from systems.rollout.position_history import PositionHistory
from systems.rollout.rollout_termination_tracker import RolloutTerminationTracker
from systems.rollout.seed_utils import (
    action_noise_seed_for_rollout,
    expert_mixing_seed_for_rollout,
    initial_state_seed_for_rollout,
    torch_inference_seed_for_rollout,
)
from systems.system_simulator import SystemSimulator

from .episode_starts import EpisodeStarts
from .policy_action import apply_execution_noise, make_policy_action_fn
from .utils import isolated_torch_rng_state

MAX_CAUSE_LENGTH = 100  # characters of a failure cause kept for the round summary


@dataclass
class CollectionEpisode:
    """Mutable per-attempt state tracked during one DAgger collection rollout."""

    attempt_index: int
    state: np.ndarray
    initial_state: np.ndarray
    noise_seed: int
    noise_rng: np.random.Generator
    mixing_rng: np.random.Generator
    termination: RolloutTerminationTracker
    rollout_steps: int
    frames: list[dict[str, object]]
    actor_is_expert: list[bool]
    history: PositionHistory
    block_is_expert: bool = True  # who acts in the block of ``execution_horizon`` steps under way
    block_actions: np.ndarray | None = None  # the policy's jerks of the block, when it acts
    planner_failures: int = 0
    policy_solve_fallbacks: int = 0
    skipped_fallback_frames: int = 0
    failure_cause: str | None = None
    reached_goal: bool = False


class CollectionAttemptResult(NamedTuple):
    """Summary and collected frames produced by one DAgger rollout attempt."""

    frames: list[dict[str, object]] | None
    discard_reason: str | None
    failure_cause: str | None
    reached_goal: bool
    rollout_steps: int
    expert_executed_steps: int
    total_executed_steps: int
    planner_failures: int
    policy_solve_fallbacks: int
    skipped_fallback_frames: int
    expert_statistics: dict[str, int]


def _failure_cause(error: Exception) -> str:
    """The first line of what made a solve fail: the solver's own error when there is one, else the error itself."""
    lines = str(error.__cause__ or error).strip().splitlines()
    return lines[0][:MAX_CAUSE_LENGTH] if lines else type(error).__name__


class RolloutCollector:
    """Collects the episodes of a DAgger round: every visited state is labeled with the expert's planned positions from it,
    whoever executes the step (the expert, with the jerks that track them, or the policy, mixed by ``expert_mixing_beta``).

    The policy is asked once per block of ``execution_horizon`` steps, and a block is the expert's or the policy's as a whole,
    drawn by ``expert_mixing_beta`` at its first step: the policy executes the first jerks of its chunk one after the other,
    the expert plans again at every step.

    An episode whose expert planner fails to solve ends there and keeps the states it labeled before (``failure_cause``);
    when that is its first state, nothing is left and the episode is discarded (``discard_reason``). A failed policy
    solve falls back to the expert's action of that step.
    """

    def __init__(
        self,
        simulator: SystemSimulator,
        expert_planner: Planner,
        settings: CollectionSettings,
        *,
        policy_action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        policy_reset_fn: Callable[[float | None], None] | None = None,
        policy_external_step_fn: Callable[[], None] | None = None,
    ) -> None:
        self.simulator = simulator
        self.expert_planner = expert_planner
        self.settings = settings
        self.policy_action_fn = policy_action_fn
        self.policy_reset_fn = policy_reset_fn
        self.policy_external_step_fn = policy_external_step_fn

    def __call__(self, attempt_index: int) -> CollectionAttemptResult:
        """The task of a pool worker: one attempt."""
        return self.run_attempt(attempt_index)

    def run_attempt(self, attempt_index: int) -> CollectionAttemptResult:
        """Roll out one episode (attempts are counted from 1) with isolated deterministic policy seeding."""
        with isolated_torch_rng_state():
            if self.policy_action_fn is not None:
                torch.manual_seed(
                    torch_inference_seed_for_rollout(
                        self.settings.action_noise_seed,
                        rollout_index=attempt_index,
                        round_index=self.settings.round_index,
                    )
                )
            stats_before = dict(self.expert_planner.statistics)
            episode = self._begin_episode(attempt_index)
            for step in range(1, self.settings.steps_per_trajectory + 1):
                if not self._run_step(episode, step):
                    break
            return self._result(episode, stats_before)

    def _begin_episode(self, attempt_index: int) -> CollectionEpisode:
        settings = self.settings
        sampled_initial_state = settings.starts.begin(
            self.simulator,
            attempt_index - 1,
            initial_state_seed_for_rollout(
                settings.initial_state_seed, rollout_index=attempt_index, round_index=settings.initial_state_round_index
            ),
        )
        state = self.simulator.reset(sampled_initial_state)
        noise_seed = action_noise_seed_for_rollout(
            settings.action_noise_seed, rollout_index=attempt_index, round_index=settings.round_index
        )
        mixing_seed = expert_mixing_seed_for_rollout(
            settings.action_noise_seed, rollout_index=attempt_index, round_index=settings.round_index
        )
        if self.policy_reset_fn is not None:
            if isinstance(self.simulator, TripleIntegratorBase):
                self.policy_reset_fn(self.simulator.compute_goal_errors(state)[0])
            else:
                self.policy_reset_fn()
        self.expert_planner.reset()
        history = PositionHistory(self.simulator.n, settings.history_length)
        history.reset(state)
        return CollectionEpisode(
            attempt_index=attempt_index,
            state=state,
            initial_state=state.copy(),
            noise_seed=noise_seed,
            noise_rng=np.random.default_rng(noise_seed),
            mixing_rng=np.random.default_rng(mixing_seed),
            termination=RolloutTerminationTracker(self.simulator),
            rollout_steps=settings.steps_per_trajectory,
            frames=[],
            actor_is_expert=[],
            history=history,
        )

    def _run_step(self, episode: CollectionEpisode, step: int) -> bool:
        """Label the state of the episode and execute one step; whether the episode goes on."""
        settings, simulator = self.settings, self.simulator
        observation = simulator.observe(episode.state)
        try:
            expert_plan = self.expert_planner.plan(observation)
        except PlannerSolveError as exc:
            print(
                f"Planner failed to solve (attempt={episode.attempt_index}, step={step}, "
                f"action_noise_std={settings.action_noise_std:.6f}, noise_seed={episode.noise_seed}): {exc} "
                f"initial_state={np.array2string(np.asarray(episode.initial_state), precision=6)}, "
                f"current_state={np.array2string(np.asarray(episode.state), precision=6)}, "
                f"goal={np.array2string(np.asarray(simulator.goal), precision=6)}"
            )
            episode.planner_failures += 1
            episode.failure_cause = _failure_cause(exc)
            episode.rollout_steps = step - 1
            return False

        block_step = (step - 1) % settings.execution_horizon
        if block_step == 0:
            episode.block_is_expert = bool(episode.mixing_rng.random() < settings.expert_mixing_beta)
            episode.block_actions = None
            if not episode.block_is_expert and settings.should_query_policy and self.policy_action_fn is not None:
                episode.block_actions = self._query_policy(episode, step, observation)
                if episode.block_actions is None:
                    episode.block_is_expert = True
            if episode.block_is_expert and self.policy_external_step_fn is not None:
                self.policy_external_step_fn()
        use_expert_action = episode.block_is_expert
        if expert_plan.is_fallback:
            episode.skipped_fallback_frames += 1
        else:
            built_frame = format_dataset_frame(
                self.simulator,
                observation,
                episode.history.flat,
                expert_plan.positions[: settings.prediction_horizon],
            )
            episode.frames.append({"task": simulator.task_description, **built_frame})
        episode.actor_is_expert.append(use_expert_action)
        base_action = expert_plan.actions[0] if use_expert_action else episode.block_actions[block_step]
        episode.state = simulator.step(
            episode.state,
            apply_execution_noise(base_action, settings.action_noise_std, episode.noise_rng),
        )
        episode.history.push(episode.state)
        if episode.termination.update(episode.state):
            episode.reached_goal = True
            episode.rollout_steps = step
            return False
        return True

    def _query_policy(self, episode: CollectionEpisode, step: int, observation: np.ndarray) -> np.ndarray | None:
        """The policy's actions of the block (execution_horizon, nu), or none if its solve failed. Unlike an expert-planner
        failure the episode survives this: the block falls back to the expert and the episode goes on instead of being
        discarded. Those steps count as expert steps, since that is what gets executed."""
        try:
            return self.policy_action_fn(observation, episode.history.flat)
        except PlannerSolveError as exc:
            print(
                "Policy actions unavailable, falling back to the "
                f"expert for the block (attempt={episode.attempt_index}, step={step}): {exc}"
            )
            episode.policy_solve_fallbacks += 1
            return None

    def _result(self, episode: CollectionEpisode, stats_before: dict[str, int]) -> CollectionAttemptResult:
        stats_delta = {
            name: count - stats_before.get(name, 0) for name, count in self.expert_planner.statistics.items()
        }
        discarded = not episode.frames
        if discarded and episode.failure_cause is not None:
            discard_reason = f"the expert planner failed to solve at the first state: {episode.failure_cause}"
        elif discarded:
            discard_reason = "every step of the episode used a fallback plan"
        else:
            discard_reason = None
        return CollectionAttemptResult(
            frames=None if discarded else episode.frames,
            discard_reason=discard_reason,
            failure_cause=episode.failure_cause,
            reached_goal=episode.reached_goal,
            rollout_steps=episode.rollout_steps,
            expert_executed_steps=sum(episode.actor_is_expert),
            total_executed_steps=len(episode.actor_is_expert),
            planner_failures=episode.planner_failures,
            policy_solve_fallbacks=episode.policy_solve_fallbacks,
            skipped_fallback_frames=episode.skipped_fallback_frames,
            expert_statistics=stats_delta,
        )


@dataclass(frozen=True)
class CollectionSettings:
    """Picklable collection rollout settings that build a worker's ``RolloutCollector``."""

    steps_per_trajectory: int
    action_noise_std: float
    action_noise_seed: int
    initial_state_seed: int
    initial_state_round_index: int | None
    expert_mixing_beta: float
    prediction_horizon: int
    history_length: int
    execution_horizon: int
    round_index: int
    starts: EpisodeStarts
    should_query_policy: bool

    def build_runner(self, simulator: SystemSimulator, expert_planner: Planner | None, policy) -> RolloutCollector:
        queries_policy = self.should_query_policy and policy is not None
        return RolloutCollector(
            simulator,
            expert_planner,
            self,
            policy_action_fn=make_policy_action_fn(simulator, policy) if queries_policy else None,
            policy_reset_fn=policy.reset if queries_policy else None,
            policy_external_step_fn=policy.notify_external_step if queries_policy else None,
        )
