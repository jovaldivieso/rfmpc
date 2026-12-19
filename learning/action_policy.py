"""Abstract continuous-action imitation learning policy interface and observation flattener."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn


class TrainingBatchLoader(Protocol):
    """Epoch-iterable batch loader protocol returned by ``DatasetRepository.build_train_loader``."""

    def __len__(self) -> int:
        ...

    def __iter__(self) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor] | None]]:
        ...

    def close(self) -> None:
        ...


TrainingLoaderFactory = Callable[
    [Mapping[str, torch.Tensor], torch.Tensor, np.ndarray, int, int],
    TrainingBatchLoader,
]


@dataclass(frozen=True)
class PreparedTrainingData:
    """Policy-prepared per-frame training extras and usability mask consumed by the DAgger loader."""

    usable_mask: np.ndarray | None = None
    collate_extras: Callable[[np.ndarray], dict[str, torch.Tensor]] | None = None
    build_loader: TrainingLoaderFactory | None = None


class ActionPolicy(ABC):
    """Abstract base class for all continuous-action imitation learning policies."""

    @property
    @abstractmethod
    def execution_horizon(self) -> int:
        """How many control periods the first jerks of the selected chunk are executed before the policy is asked again."""

    @property
    @abstractmethod
    def history_length(self) -> int:
        """How many configurations of the arm's last positions (the current one last) the policy is conditioned on."""

    @property
    @abstractmethod
    def network(self) -> nn.Module:
        """The ``nn.Module`` holding the learned weights."""

    @abstractmethod
    def select_action(self, observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The jerks ``(1, H, nu)`` executing the policy's plan, of which the first control period is applied."""

    @abstractmethod
    def reset(self) -> None:
        """Reset episode-local state at the start of an episode."""

    def notify_external_step(self) -> None:
        """Called when another actor (e.g. the DAgger expert) executes a block, invalidating cross-tick warm starts."""

    @abstractmethod
    def compute_loss(
        self,
        observation_dict: Mapping[str, torch.Tensor],
        targets: torch.Tensor,
        extras: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute the training loss for ``targets (B, H, n)`` with optional policy-specific batch ``extras``."""

    def prepare_training_data(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        num_workers: int,
        seed: int,
    ) -> PreparedTrainingData:
        """Prepare optional offline per-frame caches and batch collation extras prior to training."""
        return PreparedTrainingData()

    def checkpoint_metadata(self) -> dict[str, Any]:
        """Policy-specific configuration persisted into checkpoints for standalone evaluation."""
        return {}

    def checkpoint_architecture_metadata(self) -> dict[str, Any]:
        """Architecture metadata validated when resuming from an initialization checkpoint."""
        return {}


def observation_features(observation_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Flat conditioning vector ``[observation.environment_state, observation.history]``: the policy is conditioned on what
    it sees of the world and the positions of the arm in its last configurations, not on its velocity and acceleration
    (``observation.state``, which the guidance and the projection start from)."""
    return torch.cat(
        [
            observation_dict["observation.environment_state"],
            observation_dict["observation.history"],
        ],
        dim=-1,
    )
