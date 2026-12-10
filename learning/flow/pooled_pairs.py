from __future__ import annotations

import multiprocessing
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from learning.flow.safe_source import SafeSource, resolve_safe_source_scales, select_projector_class
from learning.manifolds.euclidean_manifold import EuclideanManifold
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION
from learning.manifolds.manifold_factory import build_manifold_for_system
from learning.manifolds.trajectory_metric import DEFAULT_SOBOLEV_ALPHA
from planning.projector.projection_config import ProjectionConfig
from systems.system_factory import SystemFactory

_worker_source: SafeSource | None = None  # the one of this process of a pool


def _init_pair_worker(
    config: Mapping[str, Any],
    horizon: int,
    seed: int,
    reuse_safe_targets: bool = False,
    use_manifold: bool = False,
    trajectory_metric: str = "euclidean",
    sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
    use_surface_projector: bool = False,
    use_obstacle_manifold: bool = False,
    use_dynamics_only_projector: bool = False,
    geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
) -> None:
    global _worker_source
    torch.set_num_threads(1)
    simulator = SystemFactory.create(config["system"], config)
    projector_cls = select_projector_class(
        use_surface_projector=use_surface_projector,
        use_dynamics_only_projector=use_dynamics_only_projector,
    )
    projector = projector_cls(simulator, ProjectionConfig.from_mapping(config), horizon=horizon)
    action_scale, retry_scale = resolve_safe_source_scales(simulator)
    manifold = (
        build_manifold_for_system(
            simulator,
            trajectory_metric=trajectory_metric,
            sobolev_alpha=sobolev_alpha,
            include_obstacles=use_obstacle_manifold,
            geodesic_interpolation=geodesic_interpolation,
        )
        if use_manifold
        else EuclideanManifold()
    )
    _worker_source = SafeSource(
        simulator,
        projector,
        horizon,
        seed,
        reuse_safe_targets=reuse_safe_targets,
        source_action_scale=action_scale,
        source_retry_scale=retry_scale,
        manifold=manifold,
    )


def _paths_of_chunk(task: tuple[np.ndarray, np.ndarray, int]) -> np.ndarray:
    assert _worker_source is not None
    states, labels, first_index = task
    return _worker_source.build_safe_paths(states, labels, first_index)


class PooledPairs:
    """The paths of consecutive frames computed by a pool of worker processes, chunk by chunk, to be used as the
    ``paths_of`` of ``SafePairs.update`` inside a ``with`` block. The path of a frame depends on its index alone, so they are
    the ones a single process computes."""

    CHUNK = 200  # frames per task

    def __init__(
        self,
        config: Mapping[str, Any],
        horizon: int,
        seed: int,
        workers: int,
        *,
        reuse_safe_targets: bool = False,
        use_manifold: bool = False,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = DEFAULT_SOBOLEV_ALPHA,
        use_surface_projector: bool = False,
        use_obstacle_manifold: bool = False,
        use_dynamics_only_projector: bool = False,
        geodesic_interpolation: str = DEFAULT_GEODESIC_INTERPOLATION,
    ) -> None:
        self._initargs = (
            dict(config),
            int(horizon),
            int(seed),
            bool(reuse_safe_targets),
            bool(use_manifold),
            str(trajectory_metric),
            float(sobolev_alpha),
            bool(use_surface_projector),
            bool(use_obstacle_manifold),
            bool(use_dynamics_only_projector),
            str(geodesic_interpolation),
        )
        self._workers = int(workers)
        self._pool: Any = None

    def __enter__(self) -> PooledPairs:
        self._pool = multiprocessing.get_context("spawn").Pool(self._workers, initializer=_init_pair_worker, initargs=self._initargs)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._pool.terminate()
        self._pool.join()
        self._pool = None

    def __call__(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        tasks = [(states[start : start + self.CHUNK], labels[start : start + self.CHUNK], first_index + start) for start in range(0, len(states), self.CHUNK)]
        chunks = []
        for done, chunk in enumerate(self._pool.imap(_paths_of_chunk, tasks), start=1):
            chunks.append(chunk)
            print(f"  safe sources: {min(done * self.CHUNK, len(states))}/{len(states)} frames")
        return np.concatenate(chunks)
