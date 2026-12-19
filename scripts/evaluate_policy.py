"""Roll out a trained policy against its expert planner across seeded starts and report metrics."""

from __future__ import annotations

import argparse
import ast
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.action_policy import ActionPolicy
from learning.checkpoint_loader import checkpoint_policy_type, load_policy
from learning.dagger.episode_surface_stats import EpisodeSurfaceStats, compute_trajectory_surface_stats
from learning.dagger.policy_action import apply_execution_noise, build_policy_action_chunk
from learning.dagger.utils import apply_config_overrides, rng_for_seed_spec, sample_initial_state
from learning.policy_factory import PolicyFactory
from planning.config import load_and_validate_system_config, validate_system_config
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from planning.planner_solve_error import PlannerSolveError
from planning.planners.ompl_path_generator import initialize_ompl
from scripts.evaluation_reporting import (
    print_evaluation_summary,
    save_evaluation_trajectories,
    summarize_evaluation_runs,
)
from systems.rollout.initial_state_utils import (
    normalize_goal_state_specs,
    normalize_initial_state_specs,
    parse_goal_states_argument,
    parse_initial_states_argument,
)
from systems.rollout.position_history import PositionHistory
from systems.rollout.rollout_termination_tracker import RolloutTerminationTracker
from systems.rollout.seed_utils import (
    DEFAULT_SINGLE_ROBOT_SEED,
    action_noise_seed_for_rollout,
    default_action_noise_seed_for_config,
)
from systems.system_factory import SystemFactory
from systems.system_simulator import SystemSimulator


def parse_seed_argument(raw_seeds: str | None) -> list[int]:
    if raw_seeds is None:
        return []
    text = raw_seeds.strip()
    if text == "":
        return []
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parts = [chunk.strip() for chunk in text.split(",") if chunk.strip()]
        if len(parts) > 1:
            return [int(part) for part in parts]
        return [int(text)]
    if isinstance(parsed, int):
        return [parsed]
    if isinstance(parsed, list) and (len(parsed) == 0 or all(isinstance(x, int) for x in parsed)):
        return [int(x) for x in parsed]
    raise ValueError("Unable to parse seeds. Use an int (e.g. '42') or a list (e.g. '[42, 7]').")


def normalize_seed_specs(seeds: list[int] | None) -> list[int]:
    if seeds is None or len(seeds) == 0:
        seeds = [DEFAULT_SINGLE_ROBOT_SEED]
    return [int(seed) for seed in seeds]


def get_inference_device() -> torch.device:
    """Return the best available device for policy inference."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _synchronize_device(device: torch.device) -> None:
    """Block until pending async accelerator work completes, for fair wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def rollout_planner(
    simulator: SystemSimulator,
    planner: Planner,
    initial_state: np.ndarray,
    num_steps: int,
    action_noise_std: float = 0.0,
    rollout_id: int | None = None,
    seed_value: Any | None = None,
    initial_state_source: str | None = None,
    action_noise_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Roll out the expert planner from ``initial_state``, returning ``(trajectory, solve_times)``."""
    state = simulator.reset(initial_state)
    termination = RolloutTerminationTracker(simulator)
    planner.reset()
    trajectory = [state.copy()]
    solve_times: list[float] = []
    if termination.update(state):
        return np.asarray(trajectory), solve_times

    for _ in range(num_steps):
        obs = simulator.observe(state)
        solve_start = time.perf_counter()
        try:
            action = planner.plan(obs).actions[0]
        except PlannerSolveError as exc:
            rollout_label = "?" if rollout_id is None else str(rollout_id)
            print(
                "Expert planner failed during evaluation "
                f"(rollout={rollout_label}, source={initial_state_source}, seed={seed_value}, "
                f"action_noise_std={action_noise_std:.6f}): {exc} "
                f"initial_state={np.array2string(np.asarray(initial_state), precision=6)}, "
                f"current_state={np.array2string(np.asarray(state), precision=6)}, "
                f"goal_state={np.array2string(np.asarray(simulator.goal), precision=6)}"
            )
            break
        solve_times.append(time.perf_counter() - solve_start)

        executed_action = apply_execution_noise(
            action=action,
            action_noise_std=action_noise_std,
            rng=action_noise_rng,
        )
        state = simulator.step(state, executed_action)
        trajectory.append(state.copy())
        if termination.update(state):
            break

    return np.asarray(trajectory), solve_times


def rollout_policy(
    simulator: SystemSimulator,
    policy: ActionPolicy,
    device: torch.device,
    initial_state: np.ndarray,
    num_steps: int,
    action_noise_std: float = 0.0,
    action_noise_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool, int, bool, list[float]]:
    """Roll out ``policy`` from ``initial_state``, returning ``(traj, reached_goal, steps, solve_failed, times)``."""
    state = simulator.reset(initial_state)
    termination = RolloutTerminationTracker(simulator)
    trajectory = [state.copy()]
    policy.reset()
    history = PositionHistory(simulator.n, policy.history_length)
    history.reset(state)
    solve_times: list[float] = []
    if termination.update(state):
        return np.asarray(trajectory), True, 0, False, solve_times

    step = 0
    while step < num_steps:
        observation = simulator.observe(state)
        _synchronize_device(device)
        solve_start = time.perf_counter()
        try:
            actions = build_policy_action_chunk(
                simulator=simulator,
                policy=policy,
                observation=observation,
                history=history.flat,
                device=device,
            )[: policy.execution_horizon]
        except PlannerSolveError as exc:
            print(f"Policy rollout solve failed (step={step + 1}): {exc}")
            return np.asarray(trajectory), False, len(trajectory) - 1, True, solve_times
        _synchronize_device(device)
        solve_times.append(time.perf_counter() - solve_start)

        for action in actions:
            if step >= num_steps:
                break
            step += 1
            executed_action = apply_execution_noise(
                action=action,
                action_noise_std=action_noise_std,
                rng=action_noise_rng,
            )
            state = simulator.step(state, executed_action)
            history.push(state)
            trajectory.append(state.copy())
            if termination.update(state):
                return np.asarray(trajectory), True, step, False, solve_times

    return np.asarray(trajectory), False, len(trajectory) - 1, False, solve_times


def _build_rollout_plan(
    seed_specs: list[int],
    initial_state_specs: list[Any],
    goal_state_specs: list[Any],
) -> list[tuple[Any, str, int, Any, int | None]]:
    total_rollouts = max(len(seed_specs), len(initial_state_specs), len(goal_state_specs))
    if initial_state_specs:
        print(
            f"evaluating {total_rollouts} trajectories "
            f"({len(initial_state_specs)} explicit initial states + seeded/RNG fallback)"
        )
    else:
        print(f"evaluating {total_rollouts} trajectories ({len(seed_specs)} seeded + goal/RNG fallback)")
    plan: list[tuple[Any, str, int, Any, int | None]] = []
    for idx in range(total_rollouts):
        if idx < len(initial_state_specs):
            has_seed = idx < len(seed_specs)
            seed_spec = seed_specs[idx] if has_seed else None
            plan.append(
                (
                    np.asarray(initial_state_specs[idx], dtype=float).copy(),
                    "provided",
                    int(seed_spec) if has_seed else idx + 1,
                    None,
                    seed_spec,
                )
            )
        elif idx < len(seed_specs):
            seed_spec = seed_specs[idx]
            plan.append((seed_spec, "seeded", int(seed_spec), seed_spec, seed_spec))
        else:
            plan.append((None, "rng_fallback", idx + 1, None, None))
    return plan


def run_evaluation(
    policy_type: str,
    config: Mapping[str, Any],
    model_dir: str,
    num_steps: int = 200,
    seeds: list[int] | None = None,
    initial_states: Any | None = None,
    goal_states: Any | None = None,
    tolerance_overrides: Mapping[str, float] | None = None,
    action_noise_std: float = 0.0,
    output_path: str | None = None,
    device_override: str | None = None,
    policy_config: str | Path | None = None,
) -> dict[str, Any]:
    if tolerance_overrides:
        config = apply_config_overrides(config, tolerance_overrides)
    validated_config = validate_system_config(raw_config=config)
    action_noise_seed = default_action_noise_seed_for_config(validated_config)

    simulator = SystemFactory.create(validated_config["system"], validated_config)
    seed_specs = normalize_seed_specs(seeds=seeds)
    initial_state_specs = normalize_initial_state_specs(simulator=simulator, initial_states=initial_states)
    goal_state_specs = normalize_goal_state_specs(simulator=simulator, goal_states=goal_states)

    device = torch.device(device_override) if device_override else get_inference_device()
    if device.type == "cpu":
        torch.set_num_threads(1)
    print(f"running inference on {device}")
    print(f"action noise seed: {action_noise_seed}")

    policy = load_policy(
        policy_type, model_dir, simulator, validated_config, device, policy_config=policy_config
    )
    expert_planner = PlannerFactory.create(validated_config["expert"], simulator, validated_config)
    expert_trajectories: list[np.ndarray] = []
    policy_trajectories: list[np.ndarray] = []
    rollout_goal_states: list[np.ndarray] = []
    per_seed_metrics: list[dict[str, Any]] = []
    has_surface = getattr(simulator, "surface", None) is not None
    policy_surface_stats: list[EpisodeSurfaceStats] = []
    expert_surface_stats: list[EpisodeSurfaceStats] = []
    expert_ok_flags: list[bool] = []

    rollout_plan = _build_rollout_plan(seed_specs, initial_state_specs, goal_state_specs)
    baseline_goal = simulator.goal.copy()
    for rollout_idx, (rollout_spec, source, torch_seed, seed_value, noise_seed_spec) in enumerate(rollout_plan, start=1):
        torch.manual_seed(torch_seed)
        explicit_goal = rollout_idx - 1 < len(goal_state_specs)
        simulator.set_goal(goal_state_specs[rollout_idx - 1] if explicit_goal else baseline_goal)

        if source == "seeded":
            if explicit_goal:
                initial_state = simulator.random_initial_state(rng_for_seed_spec(rollout_spec))
            else:
                initial_state = sample_initial_state(simulator=simulator, seed_spec=rollout_spec)
        elif source == "provided":
            if not explicit_goal:
                rng = rng_for_seed_spec(noise_seed_spec) if noise_seed_spec is not None else np.random.default_rng(torch_seed)
                simulator.randomize_goal_for_reset(rng)
            initial_state = np.asarray(rollout_spec, dtype=float).copy()
        elif explicit_goal:
            initial_state = simulator.random_initial_state(rng_for_seed_spec(torch_seed))
        else:
            initial_state = sample_initial_state(simulator=simulator, seed_spec=torch_seed)

        rollout_noise_seed = (
            action_noise_seed_for_rollout(action_noise_seed, seed_spec=noise_seed_spec)
            if noise_seed_spec is not None
            else action_noise_seed_for_rollout(action_noise_seed, rollout_index=rollout_idx)
        )
        goal_state = simulator.goal.copy()

        expert_trajectory, expert_solve_times = rollout_planner(
            simulator=simulator,
            planner=expert_planner,
            initial_state=initial_state,
            num_steps=num_steps,
            action_noise_std=action_noise_std,
            rollout_id=rollout_idx,
            seed_value=seed_value,
            initial_state_source=source,
            action_noise_rng=np.random.default_rng(rollout_noise_seed),
        )
        policy_trajectory, reached_goal, _, policy_solve_failed, policy_solve_times = rollout_policy(
            simulator=simulator,
            policy=policy,
            device=device,
            initial_state=initial_state,
            num_steps=num_steps,
            action_noise_std=action_noise_std,
            action_noise_rng=np.random.default_rng(rollout_noise_seed),
        )

        policy_collided = any(simulator.collides(state) for state in policy_trajectory)
        policy_pos_err, policy_rot_err = simulator.compute_goal_errors(policy_trajectory[-1])
        expert_pos_err, expert_rot_err = simulator.compute_goal_errors(expert_trajectory[-1])
        policy_surface = compute_trajectory_surface_stats(simulator, policy_trajectory) if has_surface else None
        expert_surface = compute_trajectory_surface_stats(simulator, expert_trajectory) if has_surface else None
        if policy_surface is not None and expert_surface is not None:
            policy_surface_stats.append(policy_surface)
            expert_surface_stats.append(expert_surface)
            expert_ok_flags.append(
                bool(simulator.is_done(expert_trajectory[-1]) and not any(simulator.collides(s) for s in expert_trajectory))
            )

        expert_trajectories.append(expert_trajectory)
        policy_trajectories.append(policy_trajectory)
        rollout_goal_states.append(goal_state)
        per_seed_metrics.append(
            {
                "seed": seed_value,
                "initial_state_source": source,
                "goal_state": goal_state,
                "initial_state": initial_state,
                "policy_reached_goal": reached_goal,
                "policy_solve_failed": policy_solve_failed,
                "policy_collided": policy_collided,
                "policy_steps": max(len(policy_trajectory) - 1, 0),
                "expert_steps": max(len(expert_trajectory) - 1, 0),
                "policy_goal_position_error": policy_pos_err,
                "policy_goal_rotation_error": policy_rot_err,
                "expert_goal_position_error": expert_pos_err,
                "expert_goal_rotation_error": expert_rot_err,
                "expert_solve_time_mean_s": float(np.mean(expert_solve_times)) if expert_solve_times else None,
                "policy_solve_time_mean_s": float(np.mean(policy_solve_times)) if policy_solve_times else None,
                "expert_solve_times": expert_solve_times,
                "policy_solve_times": policy_solve_times,
                **(
                    {"policy_surface": policy_surface.to_dict(), "expert_surface": expert_surface.to_dict()}
                    if policy_surface is not None and expert_surface is not None
                    else {}
                ),
            }
        )

    if output_path is not None:
        output_path = save_evaluation_trajectories(
            output_path, rollout_goal_states, expert_trajectories, policy_trajectories
        )
    metrics, policy_surface_summary, expert_surface_summary = summarize_evaluation_runs(
        policy_type=policy_type,
        seed_specs=seed_specs,
        device=device,
        action_noise_std=action_noise_std,
        per_seed_metrics=per_seed_metrics,
        has_surface=has_surface,
        policy_surface_stats=policy_surface_stats,
        expert_surface_stats=expert_surface_stats,
        expert_ok_flags=expert_ok_flags,
        output_path=output_path,
    )
    print_evaluation_summary(metrics, policy_surface_summary, expert_surface_summary)
    return metrics


def main() -> None:
    """Evaluate a trained policy against its expert planner on the Franka arm."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True, help="DAgger checkpoint path")
    parser.add_argument(
        "--policy-type", type=str.lower, choices=list(PolicyFactory.names()), default=None,
        help="default: the checkpoint's own policy type",
    )
    parser.add_argument(
        "--expert-config", type=str, default=os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml"),
        help="expert yaml config (default: %(default)s)",
    )
    parser.add_argument("--policy-config", type=Path, default=None, help="policy yaml overriding checkpoint config")
    parser.add_argument("--seeds", type=str, default="[10000]", help="seeds list, e.g. '[10000, 10001]'")
    parser.add_argument("--num-steps", type=int, default=200, help="maximum steps per rollout (default: %(default)s)")
    parser.add_argument("--initial-states", type=str, default=None, help="explicit initial states list")
    parser.add_argument("--goal-states", type=str, default=None, help="explicit goal states list")
    parser.add_argument(
        "--tolerance-overrides", type=str, default=None,
        help="dict of pos_tol / rot_tol / vel_tol overriding config tolerances",
    )
    parser.add_argument("--action-noise-std", type=float, default=0.0, help="Gaussian execution noise std-dev")
    parser.add_argument("--output-path", type=str, default=None, help="optional .npz path to save trajectories")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"], help="policy device")

    args = parser.parse_args()
    config = load_and_validate_system_config(config_path=args.expert_config)
    initialize_ompl(config["ompl_seed"])

    tolerance_overrides = None
    if args.tolerance_overrides:
        try:
            tolerance_overrides = ast.literal_eval(args.tolerance_overrides)
        except (SyntaxError, ValueError) as exc:
            parser.error(f"Unable to parse --tolerance-overrides: {exc}")
        if not isinstance(tolerance_overrides, dict):
            parser.error("--tolerance-overrides must evaluate to a dict.")

    run_evaluation(
        policy_type=args.policy_type or checkpoint_policy_type(args.model_dir),
        config=config,
        model_dir=args.model_dir,
        num_steps=args.num_steps,
        seeds=parse_seed_argument(args.seeds),
        initial_states=parse_initial_states_argument(args.initial_states),
        goal_states=parse_goal_states_argument(args.goal_states),
        tolerance_overrides=tolerance_overrides,
        action_noise_std=args.action_noise_std,
        output_path=args.output_path,
        device_override=args.device,
        policy_config=args.policy_config,
    )


if __name__ == "__main__":
    main()
