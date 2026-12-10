from __future__ import annotations

import multiprocessing
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from learning.flow.conditional_samples import (
    SIMULATION_CHUNK,
    TRAJECTORIES_PER_FRAME,
    simulate_conditional_samples,
)
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION
from learning.manifolds.manifold_factory import build_manifold_for_system
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA
from systems.system_factory import SystemFactory

_worker_manifold: EmbeddedManifold | None = None
_worker_scale: torch.Tensor | None = None
_worker_seed: int = 0
_worker_trajectories: int = TRAJECTORIES_PER_FRAME


def _init_sample_worker(
    config: Mapping[str, Any],
    seed: int,
    trajectories_per_frame: int,
    trajectory_metric: str = "euclidean",
    sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
    use_obstacle_manifold: bool = False,
    geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
) -> None:
    global _worker_manifold, _worker_scale, _worker_seed, _worker_trajectories
    torch.set_num_threads(1)
    simulator = SystemFactory.create(config["system"], config)
    _worker_manifold = build_manifold_for_system(
        simulator,
        trajectory_metric=trajectory_metric,
        sobolev_alpha=sobolev_alpha,
        include_obstacles=use_obstacle_manifold,
        geodesic_interpolation=geodesic_interpolation,
    )
    _worker_scale = torch.as_tensor(simulator.position_scale, dtype=torch.float32)
    _worker_seed = int(seed)
    _worker_trajectories = int(trajectories_per_frame)


def _samples_of_task(
    task: tuple[np.ndarray, np.ndarray, int],
) -> np.ndarray:
    assert _worker_manifold is not None and _worker_scale is not None
    states, labels, first_index = task
    return simulate_conditional_samples(
        _worker_manifold,
        _worker_scale,
        states,
        labels,
        first_index,
        _worker_seed,
        trajectories_per_frame=_worker_trajectories,
    )


class PooledConditionalSamples:
    """Computes discrete geodesic knots across a pool of CPU worker processes for ``ConditionalSamples.update``.

    Each worker holds only the lightweight ``EmbeddedManifold`` (no U-Net, no MPS round-trips) and processes tasks of
    ``TASK_CHUNK`` frames with deterministic seeding by ``first_index``.
    """

    TASK_CHUNK = SIMULATION_CHUNK  # frames per worker task

    def __init__(
        self,
        config: Mapping[str, Any],
        seed: int,
        workers: int,
        *,
        trajectories_per_frame: int = TRAJECTORIES_PER_FRAME,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        use_obstacle_manifold: bool = False,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> None:
        self._initargs = (
            dict(config),
            int(seed),
            int(trajectories_per_frame),
            str(trajectory_metric),
            float(sobolev_alpha),
            bool(use_obstacle_manifold),
            str(geodesic_interpolation),
        )
        self._workers = int(workers)
        self._pool: Any = None

    def __enter__(self) -> PooledConditionalSamples:
        self._pool = multiprocessing.get_context("spawn").Pool(
            self._workers, initializer=_init_sample_worker, initargs=self._initargs
        )
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._pool.terminate()
        self._pool.join()
        self._pool = None

    def __call__(
        self, states: np.ndarray, labels: np.ndarray, first_index: int
    ) -> np.ndarray:
        tasks = [
            (states[start : start + self.TASK_CHUNK], labels[start : start + self.TASK_CHUNK], first_index + start)
            for start in range(0, len(states), self.TASK_CHUNK)
        ]
        parts = list(self._pool.imap(_samples_of_task, tasks))
        return np.concatenate(parts)
