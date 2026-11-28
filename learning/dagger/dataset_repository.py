"""LeRobot dataset repository encapsulating schema validation, persistence, slicing, and batching."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from torch.utils.data import DataLoader, Subset

from learning.dagger.conditional_samples import ConditionalSamples
from learning.dagger.safe_pairs import SafePairs
from learning.data_utils import create_collate_fn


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
        if (existing_shape, existing_dtype, existing_names) != (expected_shape, expected_dtype, expected_names):
            raise ValueError(
                "Cannot resume DAgger collection: the on-disk dataset's "
                f"'{name}' feature is (shape={existing_shape}, dtype={existing_dtype}, names={existing_names}), "
                f"but the current run's observation schema expects "
                f"(shape={expected_shape}, dtype={expected_dtype}, names={expected_names}). "
                "The dataset was likely recorded with a different observation feature layout. "
                "Start a fresh dataset (omit --repo-id/--dataset-root) or resume a dataset recorded "
                "with the current schema."
            )


class DatasetRepository:
    """Adapter around ``LeRobotDataset`` hiding storage, HuggingFace table slicing, and collate filtering."""

    def __init__(
        self,
        repo_id: str,
        root: Path,
        prediction_horizon: int,
        action_dim: int,
    ) -> None:
        self.repo_id = repo_id
        self.root = root
        self.prediction_horizon = int(prediction_horizon)
        self.action_dim = int(action_dim)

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
        return states, labels.reshape(-1, self.prediction_horizon, self.action_dim)

    def build_train_loader(
        self,
        dataset: Any,
        *,
        batch_size: int,
        seed: int,
        policy_type: str,
        pairs: SafePairs | None,
        samples: ConditionalSamples | None = None,
    ) -> tuple[DataLoader, int]:
        """Filter usable safe-pair / conditional-sample frames and construct the training ``DataLoader``."""
        training_set: Any = dataset
        valid = np.ones(len(dataset), dtype=bool)
        if pairs is not None:
            valid &= np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1)
        if samples is not None:
            valid &= np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1)
        if pairs is not None or samples is not None:
            usable = np.flatnonzero(valid)
            if len(usable) == 0:
                raise RuntimeError(f"No valid frame of the dataset is available to train the {policy_type} policy on.")
            training_set = Subset(dataset, usable.tolist())
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            training_set,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=create_collate_fn(self.prediction_horizon, pairs, samples),
        )
        return loader, len(training_set)
