"""LeRobot dataset repository encapsulating schema validation, persistence, slicing, and batching."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

from learning.action_policy import PreparedTrainingData, TrainingBatchLoader
from learning.data_utils import OBSERVATION_KEYS, make_random_batch_sampler


def validate_resumable_dataset_schema(
    existing_features: Mapping[str, Any],
    expected_features: Mapping[str, Any],
) -> None:
    """Fail fast when a dataset being resumed does not match the current observation/action schema."""
    for name, expected_info in expected_features.items():
        expected_shape = tuple(int(value) for value in expected_info.get("shape", ()))
        expected_dtype = expected_info.get("dtype")
        expected_names = list(expected_info.get("names") or [])
        existing_info = existing_features.get(name)
        if existing_info is None:
            existing_shape = None
            existing_dtype = None
            existing_names = None
        else:
            existing_shape = tuple(int(value) for value in existing_info.get("shape", ()))
            existing_dtype = existing_info.get("dtype")
            existing_names = list(existing_info.get("names") or [])
        if (existing_shape, existing_dtype, existing_names) != (expected_shape, expected_dtype, existing_names):
            raise ValueError(
                "Cannot resume DAgger collection: the on-disk dataset's "
                f"'{name}' feature is (shape={existing_shape}, dtype={existing_dtype}, names={existing_names}), "
                f"but the current run's observation schema expects "
                f"(shape={expected_shape}, dtype={expected_dtype}, names={expected_names}). "
                "The dataset was likely recorded with a different observation feature layout. "
                "Start a fresh dataset (omit --repo-id/--dataset-root) or resume a dataset recorded "
                "with the current schema."
            )


class InMemoryBatchLoader:
    """Contiguous RAM batch iterator yielding ``(obs_dict, action_chunks, extras)`` without per-item disk reads."""

    def __init__(
        self,
        obs_tensors: Mapping[str, torch.Tensor],
        action_tensors: torch.Tensor,
        usable_indices: np.ndarray,
        *,
        batch_size: int,
        seed: int,
        collate_extras: Callable[[np.ndarray], dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self._obs_tensors = dict(obs_tensors)
        self._action_tensors = action_tensors
        self._usable_indices = np.asarray(usable_indices, dtype=np.int64)
        self._batch_size = int(batch_size)
        self._collate_extras = collate_extras
        self._sampler = make_random_batch_sampler(len(self._usable_indices), self._batch_size, int(seed))

    def __len__(self) -> int:
        return len(self._sampler)

    def __iter__(self) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor] | None]]:
        for batch_pos_list in self._sampler:
            batch_pos = torch.as_tensor(batch_pos_list, dtype=torch.long)
            obs = {key: tensor[batch_pos] for key, tensor in self._obs_tensors.items()}
            actions = self._action_tensors[batch_pos]
            extras = (
                None
                if self._collate_extras is None
                else self._collate_extras(self._usable_indices[batch_pos.numpy()])
            )
            yield obs, actions, extras

    def close(self) -> None:
        """No worker resources to release for in-process batching."""


class DatasetRepository:
    """Adapter around ``LeRobotDataset`` hiding storage, HuggingFace table slicing, and collate filtering."""

    def __init__(
        self,
        repo_id: str,
        root: Path,
        prediction_horizon: int,
        position_dim: int,
    ) -> None:
        self.repo_id = repo_id
        self.root = root
        self.prediction_horizon = int(prediction_horizon)
        self.position_dim = int(position_dim)

    def validate_if_exists(self, expected_features: Mapping[str, Any]) -> None:
        if self.root.exists():
            existing_meta = LeRobotDatasetMetadata(repo_id=self.repo_id, root=self.root)
            validate_resumable_dataset_schema(existing_meta.features, expected_features)

    def open_dataset(self) -> LeRobotDataset:
        return LeRobotDataset(repo_id=self.repo_id, root=self.root)

    def open_writer(
        self,
        *,
        fps: int,
        features: Mapping[str, Any],
        start_with_aggregation: bool,
    ) -> LeRobotDataset:
        if start_with_aggregation and not self.root.exists():
            return LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=fps,
                root=self.root,
                features=features,
            )
        existing_meta = LeRobotDatasetMetadata(repo_id=self.repo_id, root=self.root)
        validate_resumable_dataset_schema(existing_meta.features, features)
        return LeRobotDataset.resume(repo_id=self.repo_id, root=self.root)

    def load_state_action_slice(self, dataset: Any, start: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract ``(states, labels)`` arrays starting at frame ``start`` from ``dataset.hf_dataset``."""
        rows = dataset.hf_dataset.select(range(start, len(dataset)))
        states = np.asarray([row.numpy() for row in rows["observation.state"]], dtype=float)
        labels = np.asarray([row.numpy() for row in rows["action"]], dtype=float)
        return states, labels.reshape(-1, self.prediction_horizon, self.position_dim)

    def _preload_hf_tensors(
        self, dataset: Any, usable: np.ndarray | None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, np.ndarray]:
        total = len(dataset)
        usable_indices = np.arange(total, dtype=np.int64) if usable is None else np.asarray(usable, dtype=np.int64)
        hf_np = dataset.hf_dataset.with_format("numpy")[:]
        row_indices = np.asarray(hf_np["index"]).reshape(-1)
        if not np.array_equal(row_indices, np.arange(total, dtype=row_indices.dtype)):
            raise ValueError("Dataset row positions do not match the 'index' column.")
        obs_tensors = {
            key: torch.from_numpy(np.ascontiguousarray(np.asarray(hf_np[key])[usable_indices], dtype=np.float32))
            for key in OBSERVATION_KEYS
        }
        raw_actions = np.ascontiguousarray(np.asarray(hf_np["action"])[usable_indices], dtype=np.float32)
        action_tensors = torch.from_numpy(
            raw_actions.reshape(len(usable_indices), self.prediction_horizon, self.position_dim)
        )
        return obs_tensors, action_tensors, usable_indices

    def build_train_loader(
        self,
        dataset: Any,
        *,
        batch_size: int,
        seed: int,
        policy_type: str,
        prepared: PreparedTrainingData | None = None,
    ) -> tuple[TrainingBatchLoader, int]:
        """Filter usable frames from ``prepared`` and construct the training batch loader."""
        usable: np.ndarray | None = None
        if prepared is not None and prepared.usable_mask is not None:
            usable = np.flatnonzero(prepared.usable_mask)
            if len(usable) == 0:
                raise RuntimeError(f"No valid frame of the dataset is available to train the {policy_type} policy on.")

        obs_tensors, action_tensors, usable_indices = self._preload_hf_tensors(dataset, usable)
        if prepared is not None and prepared.build_loader is not None:
            loader = prepared.build_loader(obs_tensors, action_tensors, usable_indices, batch_size, seed)
            return loader, len(usable_indices)
        return (
            InMemoryBatchLoader(
                obs_tensors,
                action_tensors,
                usable_indices,
                batch_size=batch_size,
                seed=seed,
                collate_extras=None if prepared is None else prepared.collate_extras,
            ),
            len(usable_indices),
        )
