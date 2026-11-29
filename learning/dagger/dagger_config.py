from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SOURCES = ("random", "config")  # the entries of the training curriculum


def _per_round(values: list[Any], rounds: int, name: str) -> list[Any]:
    """One value per round: a single value is repeated for every round, else there must be exactly one per round."""
    if len(values) == 1:
        return list(values) * rounds if rounds else list(values)
    if len(values) != rounds:
        raise ValueError(f"'{name}' must contain one value or exactly one per round ({rounds}), got {len(values)}.")
    return list(values)


@dataclass(frozen=True)
class DaggerConfig:
    """Resolved and validated settings of a DAgger run."""

    experiment_config: dict[str, Any]
    repo_id: str
    dataset_root: Path
    start_with_aggregation: bool
    dagger_iterations: int
    trajectories_per_iteration: list[int]
    steps_per_trajectory: int
    action_noise_std: float
    expert_beta_per_iteration: list[float]
    target_epochs_per_round: list[float]
    eval_episodes: int
    eval_steps: int | None
    eval_seed_start: int
    eval_action_noise_std: float
    batch_size: int
    learning_rate: float
    prediction_horizon: int
    execution_horizon: int
    history_length: int
    policy_type: str
    checkpoint_dir: Path
    seed: int
    max_train_steps: int | None
    policy_params: dict[str, Any] = field(default_factory=dict)
    initial_states: list[np.ndarray] | None = None
    goal_states: list[np.ndarray] | None = None
    training_curriculum: list[str] | None = None
    round_seeds: list[int] | None = None
    restart_round_seed: bool = False
    tolerance_overrides: dict[str, float] | None = None
    eval_tolerance_overrides: dict[str, float] | None = None
    num_workers: int = 1
    init_checkpoint: Path | None = None  # weights and optimizer state the run starts from

    def __post_init__(self) -> None:
        if self.dagger_iterations < 0:
            raise ValueError("'dagger_iterations' must be non-negative.")
        rounds = self.dagger_iterations
        for name in ("trajectories_per_iteration", "expert_beta_per_iteration", "target_epochs_per_round"):
            object.__setattr__(self, name, _per_round(getattr(self, name), rounds, name))
        for name in ("training_curriculum", "round_seeds"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _per_round(getattr(self, name), rounds, name))
        self._validate_dataset()
        self._validate_schedule()
        self._validate_evaluation()
        self._validate_model_train()
        self._validate_runtime()

    def _validate_dataset(self) -> None:
        if not self.dataset_root.exists() and not self.start_with_aggregation:
            raise FileNotFoundError(self.dataset_root)

    def _validate_schedule(self) -> None:
        if any(v <= 0 for v in self.trajectories_per_iteration):
            raise ValueError("Trajectory targets must be positive.")
        if self.steps_per_trajectory <= 0:
            raise ValueError("'steps_per_trajectory' must be positive.")
        if self.action_noise_std < 0:
            raise ValueError("Action noise must be non-negative.")
        if any(not 0.0 <= v <= 1.0 for v in self.expert_beta_per_iteration):
            raise ValueError("Expert beta values must be in [0, 1].")
        if any(v <= 0 for v in self.target_epochs_per_round):
            raise ValueError("Epoch targets must be positive.")
        if self.training_curriculum is not None and any(mode not in SOURCES for mode in self.training_curriculum):
            raise ValueError(f"'training_curriculum' entries must be one of {SOURCES}.")
        if self.tolerance_overrides is not None and any(v <= 0 for v in self.tolerance_overrides.values()):
            raise ValueError("'tolerance_overrides' values must be positive.")

    def _validate_evaluation(self) -> None:
        if self.eval_action_noise_std < 0:
            raise ValueError("Action noise must be non-negative.")
        if self.eval_episodes < 0 or (self.eval_steps is not None and self.eval_steps <= 0):
            raise ValueError("Evaluation counts must be valid.")
        if self.eval_tolerance_overrides is not None and any(
            value <= 0 for value in self.eval_tolerance_overrides.values()
        ):
            raise ValueError("'eval_tolerance_overrides' values must be positive.")

    def _validate_model_train(self) -> None:
        if self.batch_size <= 0 or self.learning_rate <= 0:
            raise ValueError("Batch size and learning rate must be positive.")
        if self.prediction_horizon <= 0:
            raise ValueError("'prediction_horizon' must be positive.")
        if not 1 <= self.execution_horizon <= self.prediction_horizon:
            raise ValueError(
                f"'execution_horizon' must be in [1, {self.prediction_horizon}], got {self.execution_horizon}."
            )
        if self.history_length <= 0:
            raise ValueError("'history_length' must be positive.")
        if self.max_train_steps is not None and self.max_train_steps <= 0:
            raise ValueError("Max train steps must be positive.")

    def _validate_runtime(self) -> None:
        if self.num_workers <= 0:
            raise ValueError("'num_workers' must be positive.")
        if self.init_checkpoint is not None and not self.init_checkpoint.is_file():
            raise FileNotFoundError(self.init_checkpoint)
