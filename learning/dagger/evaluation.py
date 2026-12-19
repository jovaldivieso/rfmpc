from __future__ import annotations

from collections.abc import Callable

import numpy as np

from learning.action_policy import ActionPolicy
from systems.system_simulator import SystemSimulator

from .dagger_eval_metrics import DaggerEvalMetrics
from .episode_starts import EpisodeStarts
from .episode_surface_stats import aggregate_surface_eval
from .evaluation_plant import EvaluationPlant, aggregate_physics_eval, build_evaluation_plant
from .rollout_evaluator import EvalEpisodeResult, EvaluationSettings, RolloutEvaluator
from .rollout_pool import RolloutPool, RolloutWorkerSpec
from .utils import evaluation_seed_specs


def _summarize_evaluation(results: list[EvalEpisodeResult]) -> DaggerEvalMetrics:
    """The metrics of the episodes, also split by whether an episode came from the provided starts (likely memorized or
    specialized) or was sampled (generalization), so the two are never averaged together without being visible on
    their own -- see DaggerEvalMetrics."""
    successes = config_successes = config_episodes = random_successes = random_episodes = 0
    timeout_failures = solve_failures = collision_failures = cup_drop_failures = 0
    steps_taken: list[int] = []
    inference_seconds = sum(res.inference_seconds for res in results)
    inference_calls = sum(res.inference_calls for res in results)
    for res in results:
        successes += int(res.reached_goal)
        steps_taken.append(res.rollout_steps)
        if res.failure_reason == "timeout":
            timeout_failures += 1
        elif res.failure_reason == "solve_failure":
            solve_failures += 1
        elif res.failure_reason == "collision":
            collision_failures += 1
        elif res.failure_reason == "cup_drop":
            cup_drop_failures += 1
        if res.is_config_sourced:
            config_successes += int(res.reached_goal)
            config_episodes += 1
        else:
            random_successes += int(res.reached_goal)
            random_episodes += 1
    surface_stats = [res.surface for res in results if res.surface is not None]
    surface_metrics = (
        aggregate_surface_eval(surface_stats, [res.reached_goal for res in results if res.surface is not None])
        if surface_stats
        else None
    )
    physics_stats = [res.physics for res in results if res.physics is not None]
    physics_metrics = aggregate_physics_eval(physics_stats) if physics_stats else None
    return DaggerEvalMetrics(
        success_rate=float(successes) / float(len(results)),
        mean_steps=float(np.mean(np.asarray(steps_taken, dtype=float))),
        min_steps=min(steps_taken),
        max_steps=max(steps_taken),
        num_episodes=len(results),
        config_successes=config_successes,
        config_num_episodes=config_episodes,
        random_successes=random_successes,
        random_num_episodes=random_episodes,
        timeout_failures=timeout_failures,
        solve_failures=solve_failures,
        collision_failures=collision_failures,
        cup_drop_failures=cup_drop_failures,
        mean_inference_ms=1000.0 * inference_seconds / inference_calls if inference_calls else None,
        surface=surface_metrics,
        physics=physics_metrics,
    )


def evaluate_policy_rollouts(
    simulator: SystemSimulator,
    num_episodes: int,
    num_steps: int,
    seed_start: int,
    action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    history_length: int = 1,
    reset_fn: Callable[[], None] | None = None,
    action_noise_std: float = 0.0,
    action_noise_seed: int = 0,
    initial_states: list[np.ndarray] | None = None,
    goal_states: list[np.ndarray] | None = None,
    num_workers: int = 1,
    worker_spec: RolloutWorkerSpec | None = None,
    execution_horizon: int | None = None,
    plant: EvaluationPlant | None = None,
    *,
    policy: ActionPolicy | None = None,
) -> DaggerEvalMetrics | None:
    if num_episodes == 0:
        return None
    if num_steps <= 0:
        raise ValueError("'num_steps' must be positive.")
    seed_specs = evaluation_seed_specs(num_episodes, seed_start)
    settings = EvaluationSettings(
        num_steps=num_steps,
        action_noise_std=action_noise_std,
        action_noise_seed=action_noise_seed,
        history_length=history_length,
        starts=EpisodeStarts.from_specs(simulator, initial_states, goal_states),
        execution_horizon=execution_horizon,
    )
    if num_workers > 1 and worker_spec is not None and num_episodes > 1:
        with RolloutPool(worker_spec, settings, num_workers, num_episodes) as pool:
            results = pool.map(list(enumerate(seed_specs)))
    else:
        if policy is not None:
            evaluator = settings.build_runner(simulator, None, policy, plant=plant)
        else:
            if action_fn is None:
                raise ValueError("Provide either 'policy' or 'action_fn' to evaluate_policy_rollouts.")
            active_plant = build_evaluation_plant(simulator) if plant is None else plant
            evaluator = RolloutEvaluator(simulator, settings, action_fn, reset_fn, plant=active_plant)
        results = [evaluator.run_episode(episode_idx, seed_spec) for episode_idx, seed_spec in enumerate(seed_specs)]
    return _summarize_evaluation(results)
