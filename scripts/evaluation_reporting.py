"""Aggregation, console reporting, and ``.npz`` trajectory saving for ``scripts/evaluate_policy.py``."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from learning.dagger.episode_surface_stats import EpisodeSurfaceStats, aggregate_surface_eval


def _pooled_mean_or_none(per_seed_metrics: list[dict[str, Any]], key: str) -> float | None:
    pooled = [t for metric in per_seed_metrics for t in metric[key]]
    return float(np.mean(pooled)) if pooled else None


def _format_solve_time(value: float | None) -> str:
    return f"{value * 1000.0:.3f} ms" if value is not None else "n/a"


def summarize_evaluation_runs(
    policy_type: str,
    seed_specs: list[int],
    device: torch.device,
    action_noise_std: float,
    per_seed_metrics: list[dict[str, Any]],
    has_surface: bool,
    policy_surface_stats: list[EpisodeSurfaceStats],
    expert_surface_stats: list[EpisodeSurfaceStats],
    expert_ok_flags: list[bool],
    output_path: str | None,
) -> tuple[dict[str, Any], Any, Any]:
    """Aggregate per-seed rollout results into the summary dictionary and surface summaries."""
    total_runs = len(per_seed_metrics)
    total_successes = sum(
        1 for metric in per_seed_metrics if metric["policy_reached_goal"] and not metric["policy_collided"]
    )
    success_rate = (total_successes / total_runs) if total_runs > 0 else 0.0
    mean_policy_position_error = (
        float(np.mean([metric["policy_goal_position_error"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_policy_rotation_error = (
        float(np.mean([metric["policy_goal_rotation_error"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_expert_position_error = (
        float(np.mean([metric["expert_goal_position_error"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_expert_rotation_error = (
        float(np.mean([metric["expert_goal_rotation_error"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_policy_steps = (
        float(np.mean([metric["policy_steps"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_expert_steps = (
        float(np.mean([metric["expert_steps"] for metric in per_seed_metrics])) if total_runs > 0 else 0.0
    )
    mean_expert_solve_time = _pooled_mean_or_none(per_seed_metrics, "expert_solve_times")
    mean_policy_solve_time = _pooled_mean_or_none(per_seed_metrics, "policy_solve_times")

    unique_goal_states = {
        tuple(np.asarray(metric["goal_state"], dtype=float).tolist()) for metric in per_seed_metrics
    }
    summary_goal_state: list[float] | None = None
    if len(unique_goal_states) == 1:
        summary_goal_state = np.asarray(next(iter(unique_goal_states)), dtype=float).tolist()

    policy_solve_failure_rate = (
        np.mean([metric["policy_solve_failed"] for metric in per_seed_metrics]) if total_runs > 0 else 0.0
    )
    policy_collision_rate = (
        np.mean([metric["policy_collided"] for metric in per_seed_metrics]) if total_runs > 0 else 0.0
    )
    policy_timeout_rate = (
        np.mean(
            [
                (not metric["policy_reached_goal"])
                and (not metric["policy_solve_failed"])
                and (not metric["policy_collided"])
                for metric in per_seed_metrics
            ]
        )
        if total_runs > 0
        else 0.0
    )

    policy_surface_summary = (
        aggregate_surface_eval(
            policy_surface_stats,
            [bool(m["policy_reached_goal"] and not m["policy_collided"]) for m in per_seed_metrics],
        )
        if has_surface and policy_surface_stats
        else None
    )
    expert_surface_summary = (
        aggregate_surface_eval(expert_surface_stats, expert_ok_flags)
        if has_surface and expert_surface_stats
        else None
    )
    metrics = {
        "policy_type": policy_type,
        "seeds": seed_specs,
        "device": str(device),
        "action_noise_std": action_noise_std,
        "goal_state": summary_goal_state,
        "goal_state_varies_by_seed": len(unique_goal_states) > 1,
        "num_trajectories": total_runs,
        "policy_successes": total_successes,
        "success_rate": success_rate,
        "policy_timeout_rate": float(policy_timeout_rate),
        "policy_solve_failure_rate": float(policy_solve_failure_rate),
        "policy_collision_rate": float(policy_collision_rate),
        "mean_policy_steps": mean_policy_steps,
        "mean_expert_steps": mean_expert_steps,
        "mean_policy_goal_position_error": mean_policy_position_error,
        "mean_policy_goal_rotation_error": mean_policy_rotation_error,
        "mean_expert_goal_position_error": mean_expert_position_error,
        "mean_expert_goal_rotation_error": mean_expert_rotation_error,
        "mean_expert_solve_time_s": mean_expert_solve_time,
        "mean_policy_solve_time_s": mean_policy_solve_time,
        "policy_surface": policy_surface_summary.to_dict() if policy_surface_summary is not None else None,
        "expert_surface": expert_surface_summary.to_dict() if expert_surface_summary is not None else None,
        "per_seed": per_seed_metrics,
        "output_path": output_path,
    }
    return metrics, policy_surface_summary, expert_surface_summary


def print_evaluation_summary(
    metrics: dict[str, Any],
    policy_surface_summary: Any,
    expert_surface_summary: Any,
) -> None:
    """Print the formatted console evaluation summary matching ``evaluate_policy.py`` output."""
    total_runs = metrics["num_trajectories"]
    print("\n--- Evaluation Summary ---")
    print(f"policy_type: {metrics['policy_type']}")
    print(f"seeds: {metrics['seeds']}")
    print(f"device: {metrics['device']}")
    print(f"action_noise_std: {metrics['action_noise_std']:.6f}")
    if metrics["goal_state"] is not None:
        only_goal = np.asarray(metrics["goal_state"], dtype=float)
        print(f"goal_state: {np.array2string(only_goal, precision=4)}")
    else:
        print("goal_state: varies per seed (goal randomization enabled)")
    print(f"num_trajectories: {total_runs}")
    print(f"policy_successes: {metrics['policy_successes']}/{total_runs}")
    print(f"success_rate: {metrics['success_rate']:.4f}")
    print(f"policy_timeout_rate: {metrics['policy_timeout_rate']:.4f}")
    print(f"policy_solve_failure_rate: {metrics['policy_solve_failure_rate']:.4f}")
    print(f"policy_collision_rate: {metrics['policy_collision_rate']:.4f}")
    print(f"mean_policy_steps: {metrics['mean_policy_steps']:.3f}")
    print(f"mean_expert_steps: {metrics['mean_expert_steps']:.3f}")
    print(f"mean_policy_goal_position_error: {metrics['mean_policy_goal_position_error']:.6f} m")
    print(f"mean_policy_goal_rotation_error: {metrics['mean_policy_goal_rotation_error']:.6f} rad")
    print(f"mean_expert_goal_position_error: {metrics['mean_expert_goal_position_error']:.6f} m")
    print(f"mean_expert_goal_rotation_error: {metrics['mean_expert_goal_rotation_error']:.6f} rad")
    print(f"mean_expert_solve_time (CasADi MPC solve): {_format_solve_time(metrics['mean_expert_solve_time_s'])} / step")
    print(f"mean_policy_solve_time (single policy call): {_format_solve_time(metrics['mean_policy_solve_time_s'])} / step")
    if policy_surface_summary is not None and expert_surface_summary is not None:
        for role, s in (("policy", policy_surface_summary), ("expert", expert_surface_summary)):
            print(
                f"{role}_surface: strict_success={s.strict_successes}/{total_runs} "
                f"({100.0 * s.strict_success_rate:.1f}%), sum={s.mean_sum_standoff_mm:.1f} mm "
                f"({s.mean_integrated_standoff_mm_s:.2f} mm*s), mean={s.mean_standoff_mm:.2f} mm, "
                f"mean_max={s.mean_max_standoff_mm:.2f} mm, worst={s.worst_standoff_mm:.2f} mm, "
                f"tilt_mean={s.mean_tilt_deg:.2f} deg, tilt_worst={s.worst_tilt_deg:.2f} deg"
            )


def save_evaluation_trajectories(
    output_path: str,
    rollout_goal_states: list[np.ndarray],
    expert_trajectories: list[np.ndarray],
    policy_trajectories: list[np.ndarray],
) -> str:
    """Save per-rollout expert/policy state trajectories and goals to an ``.npz`` archive."""
    if not output_path.endswith(".npz"):
        output_path += ".npz"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    trajectory_arrays: dict[str, np.ndarray] = {}
    for rollout_idx, (expert_trajectory, policy_trajectory) in enumerate(zip(expert_trajectories, policy_trajectories)):
        trajectory_arrays[f"expert_trajectory_{rollout_idx}"] = expert_trajectory
        trajectory_arrays[f"policy_trajectory_{rollout_idx}"] = policy_trajectory
    np.savez(output_path, goals=np.asarray(rollout_goal_states), **trajectory_arrays)
    print(f"Trajectories saved to {output_path}")
    return output_path
