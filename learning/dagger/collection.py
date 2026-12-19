from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import gc
from typing import Any

import numpy as np
import torch

from learning.action_policy import ActionPolicy
from learning.data_utils import build_dataset_features
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from systems.system_factory import SystemFactory
from systems.system_simulator import SystemSimulator

from .dagger_config import DaggerConfig
from .dagger_eval_metrics import DaggerEvalMetrics
from .dataset_repository import DatasetRepository
from .episode_starts import EpisodeStarts
from .policy_action import build_policy_action_chunk
from .rollout_collector import CollectionAttemptResult, CollectionSettings, RolloutCollector
from .rollout_pool import RolloutPool, RolloutWorkerSpec
from .utils import print_rollout_metrics


class CollectionTally:
    """The episodes a collection has kept so far and what it took to get them."""

    def __init__(self, expert_planner: Planner, trajectories: int, dataset_writer) -> None:
        self.trajectories = trajectories
        self.dataset_writer = dataset_writer
        self.successful_episodes = self.attempted_episodes = self.reached_goal_count = 0
        self.steps_taken: list[int] = []
        self.expert_executed_steps = self.total_executed_steps = 0
        self.planner_failures = self.discarded_episodes = self.policy_solve_fallbacks = self.skipped_fallback_frames = 0
        self.truncated_episodes = 0
        self.expert_failure_causes: Counter[str] = Counter()
        self.expert_statistics: dict[str, int] = {name: 0 for name in expert_planner.statistics}

    def record(self, result: CollectionAttemptResult) -> None:
        """Count an attempt and, unless it was discarded, write its episode to the dataset."""
        self.attempted_episodes += 1
        self.planner_failures += result.planner_failures
        self.policy_solve_fallbacks += result.policy_solve_fallbacks
        self.skipped_fallback_frames += result.skipped_fallback_frames
        for name, delta in result.expert_statistics.items():
            self.expert_statistics[name] = self.expert_statistics.get(name, 0) + delta
        if result.failure_cause is not None:
            self.expert_failure_causes[result.failure_cause] += 1
        if result.discard_reason is not None:
            self.discarded_episodes += 1
            print(
                f"Discarding DAgger episode ({result.discard_reason}); "
                "retrying with a new initial state and goal."
            )
            return
        self.truncated_episodes += int(result.failure_cause is not None)
        self.total_executed_steps += result.total_executed_steps
        self.expert_executed_steps += result.expert_executed_steps
        if not result.frames:
            raise RuntimeError("DAgger produced an empty frame buffer for a non-discarded episode.")
        for frame_data in result.frames:
            self.dataset_writer.add_frame(frame_data)
        self.dataset_writer.save_episode()
        self.successful_episodes += 1
        self.reached_goal_count += int(result.reached_goal)
        self.steps_taken.append(int(result.rollout_steps))
        if self.successful_episodes % 10 == 0:
            print(f"Collected {self.successful_episodes}/{self.trajectories} trajectories")

    def metrics(self) -> DaggerEvalMetrics:
        return DaggerEvalMetrics(
            success_rate=float(self.reached_goal_count) / float(self.successful_episodes),
            mean_steps=float(np.mean(np.asarray(self.steps_taken, dtype=float))),
            min_steps=min(self.steps_taken),
            max_steps=max(self.steps_taken),
            num_episodes=self.successful_episodes,
            attempted_episodes=self.attempted_episodes,
            discarded_episodes=self.discarded_episodes,
            planner_failures=self.planner_failures,
            policy_solve_fallbacks=self.policy_solve_fallbacks,
            skipped_fallback_frames=self.skipped_fallback_frames,
            truncated_episodes=self.truncated_episodes,
            expert_failure_causes=dict(self.expert_failure_causes),
            expert_statistics=self.expert_statistics,
        )


def collect_dagger_rollouts(
    simulator: SystemSimulator,
    expert_planner: Planner,
    dataset_writer,
    trajectories_per_iteration: int,
    steps_per_trajectory: int,
    action_noise_std: float,
    action_noise_seed: int,
    initial_state_seed: int,
    expert_mixing_beta: float,
    prediction_horizon: int,
    history_length: int,
    execution_horizon: int,
    policy_action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    policy_reset_fn: Callable[[float | None], None] | None = None,
    policy_external_step_fn: Callable[[], None] | None = None,
    initial_states: list[np.ndarray] | None = None,
    goal_states: list[np.ndarray] | None = None,
    round_index: int = 0,
    restart_initial_state_round: bool = False,
    num_workers: int = 1,
    worker_spec: RolloutWorkerSpec | None = None,
) -> DaggerEvalMetrics:
    """Collect DAgger trajectories with expert relabeling and mixed execution.

    Every visited state is labeled with the expert's plan from that state (its next ``prediction_horizon`` planned
    positions, the length of the policy's chunk, up to the last collision-free one), whoever executes the step. An episode whose expert planner fails to
    solve ends there and keeps the states labeled before the failure; one that fails at its first state has none, and is
    dropped and retried from a fresh initial state and goal.
    """
    # Scoped to initial-state/goal sampling only: action-noise and expert-mixing
    # randomness always keep varying by round_index, regardless of this flag.
    initial_state_round_index = None if restart_initial_state_round else round_index
    if policy_action_fn is None and expert_mixing_beta < 1.0:
        raise ValueError("'policy_action_fn' is required when 'expert_mixing_beta' is less than 1.0.")
    settings = CollectionSettings(
        steps_per_trajectory=steps_per_trajectory,
        action_noise_std=action_noise_std,
        action_noise_seed=action_noise_seed,
        initial_state_seed=initial_state_seed,
        initial_state_round_index=initial_state_round_index,
        expert_mixing_beta=expert_mixing_beta,
        prediction_horizon=prediction_horizon,
        history_length=history_length,
        execution_horizon=execution_horizon,
        round_index=round_index,
        starts=EpisodeStarts.from_specs(simulator, initial_states, goal_states),
        should_query_policy=policy_action_fn is not None and expert_mixing_beta < 1.0,
    )
    tally = CollectionTally(expert_planner, trajectories_per_iteration, dataset_writer)
    max_attempts = max(trajectories_per_iteration * 3, trajectories_per_iteration)

    def too_many_failed_attempts() -> RuntimeError:
        return RuntimeError(
            "Too many failed DAgger rollout attempts. "
            f"Collected {tally.successful_episodes}/{trajectories_per_iteration} episodes."
        )

    if num_workers > 1 and worker_spec is not None and trajectories_per_iteration > 1:
        with RolloutPool(worker_spec, settings, num_workers, trajectories_per_iteration) as pool:
            while tally.successful_episodes < trajectories_per_iteration:
                needed = trajectories_per_iteration - tally.successful_episodes
                batch = list(range(tally.attempted_episodes + 1, min(tally.attempted_episodes + needed, max_attempts) + 1))
                if not batch:
                    raise too_many_failed_attempts()
                for result in pool.map(batch):
                    tally.record(result)
    else:
        collector = RolloutCollector(
            simulator,
            expert_planner,
            settings,
            policy_action_fn=policy_action_fn,
            policy_reset_fn=policy_reset_fn,
            policy_external_step_fn=policy_external_step_fn,
        )
        while tally.successful_episodes < trajectories_per_iteration:
            if tally.attempted_episodes + 1 > max_attempts:
                raise too_many_failed_attempts()
            tally.record(collector.run_attempt(tally.attempted_episodes + 1))

    if tally.total_executed_steps > 0:
        print(
            "Execution mixing stats: "
            f"requested_beta={expert_mixing_beta:.3f}, "
            f"realized_expert_fraction={float(tally.expert_executed_steps) / float(tally.total_executed_steps):.3f}, "
            f"executed_steps={tally.total_executed_steps}"
        )
    return tally.metrics()


def run_aggregation_round(
    cfg: DaggerConfig,
    collection_config: dict[str, Any],
    repo: DatasetRepository,
    rollout_policy: ActionPolicy,
    worker_spec: RolloutWorkerSpec,
    rollout_device: torch.device,
    *,
    schedule: int,
    display: int,
    initial_state_seed: int,
    action_noise_seed: int,
    prediction_horizon: int,
) -> DaggerEvalMetrics:
    """Resolve one round's curriculum, collect labeled DAgger rollouts into ``repo``, and log metrics."""
    mode = (
        cfg.training_curriculum[schedule]
        if cfg.training_curriculum is not None
        else ("config" if cfg.initial_states or cfg.goal_states else "random")
    )
    round_initial_states = cfg.initial_states if mode == "config" else None
    round_goal_states = cfg.goal_states if mode == "config" else None
    round_initial_state_seed = cfg.round_seeds[schedule] if cfg.round_seeds is not None else initial_state_seed
    round_beta = cfg.expert_beta_per_iteration[schedule]
    print(f"Aggregation goal source: {mode}")

    simulator = SystemFactory.create(collection_config["system"], collection_config)
    planner = PlannerFactory.create(collection_config["expert"], simulator, collection_config)
    print(f"Aggregation execution policy: expert_beta={round_beta:.3f}")

    features = build_dataset_features(simulator, prediction_horizon, cfg.history_length)
    writer = repo.open_writer(
        fps=int(1 / simulator.dt),
        features=features,
        start_with_aggregation=cfg.start_with_aggregation,
    )
    try:
        def action_fn(obs: np.ndarray, history: np.ndarray) -> np.ndarray:
            return build_policy_action_chunk(simulator, rollout_policy, obs, history, rollout_device)

        metrics = collect_dagger_rollouts(
            simulator=simulator,
            expert_planner=planner,
            dataset_writer=writer,
            trajectories_per_iteration=cfg.trajectories_per_iteration[schedule],
            steps_per_trajectory=cfg.steps_per_trajectory,
            action_noise_std=cfg.action_noise_std,
            action_noise_seed=action_noise_seed,
            initial_state_seed=round_initial_state_seed,
            initial_states=round_initial_states,
            goal_states=round_goal_states,
            expert_mixing_beta=round_beta,
            prediction_horizon=prediction_horizon,
            history_length=cfg.history_length,
            execution_horizon=cfg.execution_horizon,
            round_index=schedule,
            restart_initial_state_round=cfg.restart_round_seed,
            policy_action_fn=action_fn,
            policy_reset_fn=rollout_policy.reset,
            policy_external_step_fn=rollout_policy.notify_external_step,
            num_workers=cfg.num_workers,
            worker_spec=worker_spec,
        )
        if metrics.num_episodes == 0:
            raise RuntimeError("DAgger aggregation produced no valid episodes; skipping retraining.")
    finally:
        writer.finalize()
        del writer
        gc.collect()

    label = f"Round {display} aggregation" if cfg.start_with_aggregation else f"Refinement {display} aggregation"
    print_rollout_metrics(label=label, prefix="aggregation", metrics=metrics)
    print(f"aggregation_goal_source: {mode}")
    return metrics
