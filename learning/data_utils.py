from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import BatchSampler, RandomSampler

from systems.system_simulator import SystemSimulator

OBSERVATION_KEYS = ("observation.environment_state", "observation.state", "observation.history")


def build_dataset_features(simulator: SystemSimulator, prediction_horizon: int, history_length: int) -> dict[str, Any]:
    """The LeRobot features of ``simulator``'s dataset: what its policy observes (the environment, the state and the last
    ``history_length`` positions) and the expert's planned positions of the next ``prediction_horizon`` control periods
    flattened row by row (the ``action`` of a frame)."""
    environment_names, state_names = simulator.environment_state_names, simulator.state_names
    history_names, plan_names = simulator.history_names(history_length), simulator.plan_names(prediction_horizon)
    return {
        "observation.environment_state": {"dtype": "float32", "shape": (len(environment_names),), "names": environment_names},
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "observation.history": {"dtype": "float32", "shape": (len(history_names),), "names": history_names},
        "action": {"dtype": "float32", "shape": (len(plan_names),), "names": plan_names},
    }


def format_dataset_frame(simulator: SystemSimulator, obs: np.ndarray, history: np.ndarray, positions: np.ndarray) -> dict[str, np.ndarray]:
    """An observation, the history of positions of its rollout and the expert's planned positions
    ``(prediction_horizon, n)`` in the LeRobot format (without ``task``, which the caller adds)."""
    positions_array = np.asarray(positions, dtype=float)
    if positions_array.ndim != 2 or positions_array.shape[1] != simulator.n:
        raise ValueError(f"positions must have shape (prediction_horizon, {simulator.n}), got {positions_array.shape}.")
    return {**simulator.policy_observation(obs, history), "action": positions_array.reshape(-1).astype(np.float32)}


def make_random_batch_sampler(num_items: int, batch_size: int, seed: int) -> BatchSampler:
    """Deterministic shuffled ``BatchSampler`` shared by in-memory and worker-overlapped training loaders."""
    return BatchSampler(
        RandomSampler(range(int(num_items)), generator=torch.Generator().manual_seed(int(seed))),
        batch_size=int(batch_size),
        drop_last=False,
    )
