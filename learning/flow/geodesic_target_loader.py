"""Worker-overlapped geodesic target evaluation overlapping CPU ``evaluate_geodesic_target`` with GPU training."""

from __future__ import annotations

import gc
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from learning.data_utils import make_random_batch_sampler
from learning.flow.flow_velocity_net import TIME_BETA_ALPHA, TIME_BETA_BETA
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.manifold_factory import ManifoldFactory
from systems.system_factory import SystemFactory

DEFAULT_PREFETCH_FACTOR = 2  # worker batches queued ahead of main MPS/GPU optimizer step
MIN_ASYNC_TARGET_WORKERS = 2  # single-worker runs stay in-process; >= 2 overlaps CPU target build with MPS/GPU

_WORKER_CONTEXT: dict[str, Any] = {}


@dataclass(frozen=True)
class GeodesicTargetWorkerSpec:
    """Picklable worker configuration reconstructing the system manifold and mmap'd caches inside DataLoader workers."""

    planner_config: dict[str, Any]
    metric_config: dict[str, Any]
    include_obstacles: bool
    position_scale: tuple[float, ...]
    knots_path: Path
    slopes_path: Path | None
    is_conditional_samples: bool = False
    beta_alpha: float = TIME_BETA_ALPHA
    beta_beta: float = TIME_BETA_BETA

    def build_manifold(self) -> EmbeddedManifold:
        """Instantiate the system simulator and ``EmbeddedManifold`` configured by this spec."""
        simulator = SystemFactory.create(self.planner_config["system"], self.planner_config)
        return ManifoldFactory.create_for_system(
            simulator,
            trajectory_metric=str(self.metric_config["trajectory_metric"]),
            sobolev_alpha=float(self.metric_config["sobolev_alpha"]),
            include_obstacles=self.include_obstacles,
            geodesic_interpolation=str(self.metric_config["geodesic_interpolation"]),
        )


def _init_worker_state(spec: GeodesicTargetWorkerSpec, seed: int, worker_id: int) -> None:
    torch.set_num_threads(1)
    worker_seed = int(seed) + 1009 * (int(worker_id) + 1)
    torch.manual_seed(worker_seed)
    knots = np.load(spec.knots_path, mmap_mode="r")
    slopes = None if spec.slopes_path is None else np.load(spec.slopes_path, mmap_mode="r")
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "manifold": spec.build_manifold(),
            "scale": torch.as_tensor(spec.position_scale, dtype=torch.float32),
            "knots": knots,
            "slopes": slopes,
            "beta": torch.distributions.Beta(float(spec.beta_alpha), float(spec.beta_beta)),
            "rng": np.random.default_rng([int(seed), int(worker_id)]),
        }
    )


class GeodesicTargetWorkerInit:
    """Picklable ``DataLoader`` worker initializer building one manifold and mmap handle per spawned worker."""

    def __init__(self, spec: GeodesicTargetWorkerSpec, seed: int) -> None:
        self.spec = spec
        self.seed = int(seed)

    def __call__(self, worker_id: int) -> None:
        _init_worker_state(self.spec, self.seed, worker_id)


class GeodesicTargetIndexDataset(Dataset):
    """Map-style dataset taking whole batch-position lists and returning ``(batch_pos, precomputed_extras)``."""

    def __init__(self, usable_indices: np.ndarray, spec: GeodesicTargetWorkerSpec, seed: int) -> None:
        self.usable_indices = np.asarray(usable_indices, dtype=np.int64)
        self.spec = spec
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.usable_indices)

    def __getitem__(
        self, batch_positions: list[int] | np.ndarray | int
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if not _WORKER_CONTEXT:
            _init_worker_state(self.spec, self.seed, 0)
        pos_arr = np.atleast_1d(np.asarray(batch_positions, dtype=np.int64))
        frame_indices = self.usable_indices[pos_arr]

        knots_mmap: np.ndarray = _WORKER_CONTEXT["knots"]
        slopes_mmap: np.ndarray | None = _WORKER_CONTEXT["slopes"]
        if self.spec.is_conditional_samples:
            rng: np.random.Generator = _WORKER_CONTEXT["rng"]
            drawn = rng.integers(0, knots_mmap.shape[1], size=len(frame_indices))
            knots_np = np.ascontiguousarray(knots_mmap[frame_indices, drawn], dtype=np.float32)
            slopes_np = (
                None
                if slopes_mmap is None
                else np.ascontiguousarray(slopes_mmap[frame_indices, drawn], dtype=np.float32)
            )
        else:
            knots_np = np.ascontiguousarray(knots_mmap[frame_indices], dtype=np.float32)
            slopes_np = (
                None
                if slopes_mmap is None
                else np.ascontiguousarray(slopes_mmap[frame_indices], dtype=np.float32)
            )

        knots_t = torch.from_numpy(knots_np)
        slopes_t = None if slopes_np is None else torch.from_numpy(slopes_np)
        beta_dist: torch.distributions.Beta = _WORKER_CONTEXT["beta"]
        t = 1.0 - beta_dist.sample((len(frame_indices),)).to(dtype=torch.float32)

        manifold: EmbeddedManifold = _WORKER_CONTEXT["manifold"]
        scale_t: torch.Tensor = _WORKER_CONTEXT["scale"]
        target = manifold.evaluate_geodesic_target(knots_t, t, scale_t, knot_slopes=slopes_t)

        extras: dict[str, np.ndarray] = {
            "precomputed_t": t.numpy(),
            "x_t": target.x_t.numpy(),
            "target_velocity": target.target_velocity.numpy(),
        }
        if target.proj_jacobian is not None:
            extras["proj_jacobian"] = target.proj_jacobian.numpy()
        if target.proj_left_op is not None:
            extras["proj_left_op"] = target.proj_left_op.numpy()
        if target.metric_matrix is not None:
            extras["metric_matrix"] = target.metric_matrix.numpy()
        return pos_arr, extras


class GeodesicTargetIterator:
    """Plain iterator pairing main-process RAM tensors with worker-evaluated targets without a generator frame."""

    def __init__(
        self,
        obs_tensors: Mapping[str, torch.Tensor],
        action_tensors: torch.Tensor,
        worker_iter: Iterator[tuple[np.ndarray, dict[str, np.ndarray]]],
    ) -> None:
        self._obs_tensors = obs_tensors
        self._action_tensors = action_tensors
        self._worker_iter: Iterator[tuple[np.ndarray, dict[str, np.ndarray]]] | None = worker_iter

    def __iter__(self) -> GeodesicTargetIterator:
        return self

    def __next__(self) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        if self._worker_iter is None:
            raise StopIteration
        batch_pos_np, extras_np = next(self._worker_iter)
        batch_pos = torch.from_numpy(batch_pos_np)
        obs = {key: tensor[batch_pos] for key, tensor in self._obs_tensors.items()}
        actions = self._action_tensors[batch_pos]
        extras = {key: torch.from_numpy(arr) for key, arr in extras_np.items()}
        return obs, actions, extras

    def close(self) -> None:
        """Drop the underlying DataLoader worker iterator reference immediately."""
        self._worker_iter = None


class GeodesicTargetLoader:
    """Persistent multi-worker loader pairing main-process RAM observations with worker-computed geodesic targets."""

    def __init__(
        self,
        obs_tensors: Mapping[str, torch.Tensor],
        action_tensors: torch.Tensor,
        usable_indices: np.ndarray,
        spec: GeodesicTargetWorkerSpec,
        *,
        batch_size: int,
        seed: int,
        num_workers: int,
        prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
    ) -> None:
        self._obs_tensors = dict(obs_tensors)
        self._action_tensors = action_tensors
        self._batch_size = int(batch_size)
        self._dataset = GeodesicTargetIndexDataset(usable_indices, spec, seed)
        worker_count = max(0, int(num_workers))
        sampler = make_random_batch_sampler(len(self._dataset), self._batch_size, int(seed))
        kwargs: dict[str, Any] = {
            "batch_size": None,
            "sampler": sampler,
            "num_workers": worker_count,
            "collate_fn": GeodesicTargetLoader.identity_collate,
        }
        if worker_count > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = int(prefetch_factor)
            kwargs["worker_init_fn"] = GeodesicTargetWorkerInit(spec, seed)
        self._loader: DataLoader | None = DataLoader(self._dataset, **kwargs)
        self._active_iter: GeodesicTargetIterator | None = None

    @staticmethod
    def identity_collate(batch: Any) -> Any:
        """Pass worker-evaluated NumPy arrays through ``DataLoader`` without triggering tensor shared-memory IPC."""
        return batch

    def __len__(self) -> int:
        return (len(self._dataset) + self._batch_size - 1) // self._batch_size

    def __iter__(self) -> GeodesicTargetIterator:
        if self._loader is None:
            raise RuntimeError("GeodesicTargetLoader has been closed.")
        if self._active_iter is not None:
            self._active_iter.close()
        self._active_iter = GeodesicTargetIterator(self._obs_tensors, self._action_tensors, iter(self._loader))
        return self._active_iter

    def close(self) -> None:
        """Release worker iterator and persistent worker pool cleanly."""
        if self._active_iter is not None:
            self._active_iter.close()
        self._active_iter = None
        self._loader = None
        _WORKER_CONTEXT.clear()
        gc.collect()
