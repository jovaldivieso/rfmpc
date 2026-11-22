"""Atomic checkpoint persistence and resume validation for ``DaggerTrainer``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from learning.models.exponential_moving_average import ExponentialMovingAverage
from learning.models.action_policy import ActionPolicy


def atomic_torch_save(payload: Mapping[str, Any], target_path: Path) -> None:
    """Persist ``payload`` to ``target_path`` atomically via a temporary sibling file and ``os.replace``."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class CheckpointStore:
    """Manages reading/validating initialization checkpoints and atomically writing round checkpoints."""

    def __init__(self, checkpoint_dir: Path, prefix: str = "flow_dagger") -> None:
        self.checkpoint_dir = checkpoint_dir
        self.prefix = prefix

    def latest_path(self) -> Path:
        return self.checkpoint_dir / f"{self.prefix}_checkpoint.pt"

    def iteration_path(self, training_round: int) -> Path:
        return self.checkpoint_dir / f"{self.prefix}_iter_{training_round:03d}.pt"

    def load_init(
        self,
        path: Path,
        policy: ActionPolicy,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        expected_metadata: Mapping[str, Any],
    ) -> tuple[ExponentialMovingAverage, int]:
        """Validate architecture & weight finiteness from ``path`` and load weights, EMA, and optimizer state."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        for key, value in expected_metadata.items():
            if checkpoint[key] != value:
                raise ValueError(f"Cannot start from {path}: its '{key}' is {checkpoint[key]}, this run's is {value}.")
        for name in ("model_state_dict", "ema_model_state_dict"):
            if not all(torch.isfinite(t).all() for t in checkpoint[name].values() if t.is_floating_point()):
                raise ValueError(f"Cannot start from {path}: its '{name}' has non-finite weights.")
        policy.load_network_state_dict(checkpoint["ema_model_state_dict"])
        ema = ExponentialMovingAverage(policy)
        policy.load_network_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return ema, int(checkpoint["iteration"])

    def save(self, training_round: int, payload: Mapping[str, Any]) -> tuple[Path, Path]:
        """Atomically save both latest and per-iteration checkpoints."""
        latest = self.latest_path()
        iteration = self.iteration_path(training_round)
        atomic_torch_save(payload, latest)
        atomic_torch_save(payload, iteration)
        return latest, iteration
