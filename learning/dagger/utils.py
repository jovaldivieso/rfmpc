from __future__ import annotations

import contextlib
import math
import random
from typing import Mapping

import numpy as np
import torch

from systems.system_simulator import SystemSimulator

from .dagger_config import DaggerConfig
from .dagger_eval_metrics import DaggerEvalMetrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@contextlib.contextmanager
def isolated_torch_rng_state():
    """Snapshots/restores torch's global RNG state(s) around a block so evaluation/collection never perturbs training RNG."""
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


def with_seeded_initial_state_config(
    config: Mapping[str, object],
    base_seed: int,
) -> dict[str, object]:
    """Ensure all simulator RNG entrypoints get deterministic initial-state seeds."""
    seeded_config = dict(config)
    seeded_config.setdefault("initial_state_seed", int(base_seed))
    return seeded_config


def apply_config_overrides(
    config: Mapping[str, object],
    overrides: Mapping[str, object],
) -> dict[str, object]:
    """Merge flat key/value overrides into a config dict."""
    merged_config = dict(config)
    if not overrides:
        return merged_config
    merged_config.update(overrides)
    return merged_config


def resolve_initial_state_seed(config: Mapping[str, object], fallback_seed: int) -> int:
    return int(config.get("initial_state_seed", fallback_seed))


def resolve_round_steps(
    num_frames: int,
    batch_size: int,
    target_epochs_per_round: float,
    max_train_steps: int | None,
) -> tuple[int, float]:
    if num_frames <= 0:
        raise ValueError("Training dataset must contain at least one frame.")
    if batch_size <= 0:
        raise ValueError("'batch_size' must be positive.")
    if target_epochs_per_round <= 0:
        raise ValueError("'target_epochs_per_round' must be positive.")
    steps = math.ceil(float(target_epochs_per_round) * float(num_frames) / float(batch_size))
    if max_train_steps is not None:
        steps = min(steps, int(max_train_steps))
    if steps <= 0:
        raise ValueError("Per-round training steps must remain positive.")
    return steps, float(steps) * float(batch_size) / float(num_frames)


def print_rollout_metrics(label: str, prefix: str, metrics: DaggerEvalMetrics) -> None:
    print(
        f"{label}: {prefix}_success_rate={100.0 * metrics.success_rate:.1f}% "
        f"{prefix}_mean_steps={metrics.mean_steps:.2f} "
        f"{prefix}_min_steps={metrics.min_steps} {prefix}_max_steps={metrics.max_steps} "
        f"episodes={metrics.num_episodes}"
    )
    # Only evaluate_policy_rollouts populates this split (curriculum
    # initial_states/goal_states vs simulator RNG fallback); other
    # DaggerEvalMetrics producers (e.g. aggregation's own success
    # accounting) leave both counts at 0, so there's nothing worth a second
    # line for them.
    if metrics.config_num_episodes > 0 or metrics.random_num_episodes > 0:
        config_rate = (
            100.0 * metrics.config_successes / metrics.config_num_episodes
            if metrics.config_num_episodes > 0
            else None
        )
        random_rate = (
            100.0 * metrics.random_successes / metrics.random_num_episodes
            if metrics.random_num_episodes > 0
            else None
        )
        config_display = (
            f"{metrics.config_successes}/{metrics.config_num_episodes} ({config_rate:.1f}%)"
            if config_rate is not None
            else "n/a (0 episodes)"
        )
        random_display = (
            f"{metrics.random_successes}/{metrics.random_num_episodes} ({random_rate:.1f}%)"
            if random_rate is not None
            else "n/a (0 episodes)"
        )
        print(
            f"  {prefix}_success_by_source: config={config_display} random={random_display}"
        )
    total_failures = (
        metrics.timeout_failures + metrics.solve_failures + metrics.collision_failures + metrics.cup_drop_failures
    )
    if total_failures > 0:
        print(
            f"  {prefix}_failure_breakdown: timeout={metrics.timeout_failures} "
            f"solve_failure={metrics.solve_failures} collision={metrics.collision_failures} "
            f"cup_drop={metrics.cup_drop_failures} (of {total_failures} failures)"
        )
    if metrics.mean_inference_ms is not None:
        print(f"  {prefix}_mean_inference_time: {metrics.mean_inference_ms:.1f} ms per policy call")
    if metrics.surface is not None:
        s = metrics.surface
        print(
            f"  {prefix}_surface: strict_success={s.strict_successes}/{metrics.num_episodes} "
            f"({100.0 * s.strict_success_rate:.1f}%), sum={s.mean_sum_standoff_mm:.1f} mm "
            f"({s.mean_integrated_standoff_mm_s:.2f} mm*s), mean={s.mean_standoff_mm:.2f} mm, "
            f"mean_max={s.mean_max_standoff_mm:.2f} mm, worst={s.worst_standoff_mm:.2f} mm, "
            f"tilt_mean={s.mean_tilt_deg:.2f} deg, tilt_worst={s.worst_tilt_deg:.2f} deg"
        )
    if metrics.physics is not None:
        p = metrics.physics
        cup_part = ""
        if p.has_cup:
            cup_part = (
                f", cup_ok={p.cup_intact_episodes}/{p.cup_intact_episodes + p.cup_dropped_episodes} "
                f"(slip={p.mean_max_cup_slip_mm:.1f}/{p.worst_cup_slip_mm:.1f}mm "
                f"tilt={p.mean_max_cup_tilt_deg:.1f}/{p.worst_cup_tilt_deg:.1f}deg)"
            )
        print(
            f"  {prefix}_physics: phys_col={p.physical_collision_episodes}/{metrics.num_episodes}, "
            f"track_rms={p.mean_rms_tracking_error_rad:.4f}rad max={p.max_tracking_error_rad:.4f}rad, "
            f"max_torque={100.0 * p.peak_torque_utilization:.1f}%{cup_part}"
        )


def evaluation_seed_specs(
    num_episodes: int,
    seed_start: int,
) -> list[int]:
    if num_episodes < 0:
        raise ValueError("'num_episodes' must be non-negative.")
    return [int(seed_start) + idx for idx in range(num_episodes)]


def rng_for_seed_spec(seed_spec: int) -> np.random.Generator:
    """Build the RNG for a seed spec, like sample_initial_state does."""
    return np.random.default_rng(int(seed_spec))


def sample_initial_state(simulator: SystemSimulator, seed_spec: int) -> np.ndarray:
    rng = rng_for_seed_spec(seed_spec)
    simulator.randomize_goal_for_reset(rng)
    return simulator.random_initial_state(rng)


def select_training_device() -> torch.device:
    """Select the fastest available training device (CUDA, then MPS, else CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_training_banner(
    system_name: str,
    cfg: DaggerConfig,
    device: torch.device,
    rollout_device: torch.device,
    action_noise_seed: int,
) -> None:
    """Print the run configuration summary at the start of DAgger training."""
    print(f"Starting DAgger training for {system_name} ({cfg.policy_type})")
    print(f"Device: {device} (rollouts on {rollout_device}); dataset_root={cfg.dataset_root}")
    print(
        "Schedule: "
        f"rounds={cfg.dagger_iterations}, "
        f"trajectories_per_round={cfg.trajectories_per_iteration}, "
        f"steps_per_trajectory={cfg.steps_per_trajectory}, "
        f"target_epochs={cfg.target_epochs_per_round}, "
        f"expert_beta={cfg.expert_beta_per_iteration}"
    )
    print(
        "Noise: "
        f"aggregation_std={cfg.action_noise_std:.6f}, "
        f"eval_std={cfg.eval_action_noise_std:.6f}, "
        f"seed={action_noise_seed}"
    )
    if cfg.start_with_aggregation:
        if cfg.dataset_root.exists():
            print("Mode: continue DAgger collection on existing dataset (skipping initial offline pretraining)")
        else:
            print("Mode: fresh DAgger collection before any offline pretraining")
    else:
        print("Mode: resume from existing expert dataset")
