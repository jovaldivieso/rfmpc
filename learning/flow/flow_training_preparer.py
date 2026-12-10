from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from learning.flow.conditional_samples import ConditionalSamples, simulate_conditional_samples
from learning.flow.pooled_conditional_samples import PooledConditionalSamples
from learning.flow.pooled_pairs import PooledPairs
from learning.flow.safe_pairs import SafePairs
from learning.flow.safe_source import (
    PATH_SEGMENTS,
    SafeSource,
    build_safe_source_metadata,
    resolve_safe_source_scales,
    select_projector_class,
)
from learning.action_policy import PreparedTrainingData
from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION
from planning.projector.projection_config import ProjectionConfig
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class FlowTrainingPreparer:
    """Prepares offline safe paths (``SafePairs``) and unshielded geodesic knots (``ConditionalSamples``)."""

    def __init__(
        self,
        *,
        simulator: TripleIntegratorBase,
        planner_config: Mapping[str, Any],
        manifold: EmbeddedManifold,
        prediction_horizon: int,
        position_scale: torch.Tensor,
        use_safe_paths: bool,
        reuse_safe_targets: bool,
        use_surface_projector: bool = False,
        use_dynamics_only_projector: bool = False,
    ) -> None:
        self._simulator = simulator
        self._planner_config = dict(planner_config)
        self._manifold = manifold
        self._prediction_horizon = int(prediction_horizon)
        self._position_scale = position_scale.detach().cpu().to(torch.float32)
        self._use_safe_paths = bool(use_safe_paths)
        self._reuse_safe_targets = bool(reuse_safe_targets)
        self._use_surface_projector = bool(use_surface_projector)
        self._use_dynamics_only_projector = bool(use_dynamics_only_projector)
        self._safe_source: SafeSource | None = None

    def prepare_training_data(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        num_workers: int,
        seed: int,
    ) -> PreparedTrainingData:
        """Populate or resume disk caches for safe paths and/or geodesic knots and return collate hooks."""
        pairs = self._prepare_safe_pairs(
            dataset_size, load_slice, dataset_root, position_dim, num_workers, seed
        )
        samples = self._prepare_conditional_samples(
            dataset_size, load_slice, dataset_root, position_dim, num_workers, seed
        )
        if pairs is None and samples is None:
            return PreparedTrainingData()

        valid = np.ones(dataset_size, dtype=bool)
        if pairs is not None:
            valid &= np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1)
        if samples is not None:
            valid &= np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1)

        def collate_extras(indices: np.ndarray) -> dict[str, torch.Tensor]:
            extras: dict[str, torch.Tensor] = {}
            if pairs is not None:
                extras["paths"] = torch.from_numpy(pairs.paths[indices])
            if samples is not None:
                drawn = torch.randint(samples.knots.shape[1], (len(indices),)).numpy()
                extras["conditional_knots"] = torch.from_numpy(samples.knots[indices, drawn])
            return extras

        return PreparedTrainingData(usable_mask=valid, collate_extras=collate_extras)

    def _prepare_safe_pairs(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        num_workers: int,
        seed: int,
    ) -> SafePairs | None:
        if not self._use_safe_paths:
            return None
        action_scale, retry_scale = resolve_safe_source_scales(self._simulator)
        num_segments = PATH_SEGMENTS if self._manifold.simulation_free else GEODESIC_SEGMENTS
        pairs = SafePairs(
            dataset_root,
            self._prediction_horizon,
            position_dim,
            metadata=build_safe_source_metadata(
                seed,
                action_scale,
                retry_scale,
                manifold=self._manifold,
                use_surface_projector=self._use_surface_projector,
                use_dynamics_only_projector=self._use_dynamics_only_projector,
            ),
            num_segments=num_segments,
        )
        started, before = time.perf_counter(), len(pairs)
        if num_workers > 1 and dataset_size - before > PooledPairs.CHUNK:
            metric_cfg = self._manifold.metric_config()
            with PooledPairs(
                self._planner_config,
                self._prediction_horizon,
                seed,
                num_workers,
                reuse_safe_targets=self._reuse_safe_targets,
                use_manifold=not self._manifold.simulation_free,
                trajectory_metric=str(metric_cfg["trajectory_metric"]),
                sobolev_alpha=float(metric_cfg["sobolev_alpha"]),
                use_surface_projector=self._use_surface_projector,
                use_obstacle_manifold=self._manifold.includes_obstacles,
                use_dynamics_only_projector=self._use_dynamics_only_projector,
                geodesic_interpolation=str(metric_cfg.get("geodesic_interpolation", DEFAULT_GEODESIC_INTERPOLATION)),
            ) as pairs_of:
                pairs.update(dataset_size, load_slice, pairs_of)
        else:
            if self._safe_source is None:
                projector_cls = select_projector_class(
                    use_surface_projector=self._use_surface_projector,
                    use_dynamics_only_projector=self._use_dynamics_only_projector,
                )
                projector = projector_cls(
                    self._simulator,
                    ProjectionConfig.from_mapping(self._planner_config),
                    horizon=self._prediction_horizon,
                )
                self._safe_source = SafeSource(
                    self._simulator,
                    projector,
                    self._prediction_horizon,
                    seed,
                    reuse_safe_targets=self._reuse_safe_targets,
                    source_action_scale=action_scale,
                    source_retry_scale=retry_scale,
                    manifold=self._manifold,
                )
            pairs.update(dataset_size, load_slice, self._safe_source.build_safe_paths)
        usable = float(np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1).mean())
        print(
            f"Safe sources: {len(pairs) - before} new frames, {len(pairs)} in all ({100 * usable:.0f}% with a path), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return pairs

    def _prepare_conditional_samples(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        num_workers: int,
        seed: int,
    ) -> ConditionalSamples | None:
        if self._manifold.simulation_free or self._use_safe_paths:
            return None
        samples = ConditionalSamples(
            dataset_root,
            self._prediction_horizon,
            position_dim,
            metadata={"seed": int(seed), **self._manifold.cache_metadata()},
        )
        started, before = time.perf_counter(), len(samples)
        if num_workers > 1 and dataset_size - before > PooledConditionalSamples.TASK_CHUNK:
            metric_cfg = self._manifold.metric_config()
            with PooledConditionalSamples(
                self._planner_config,
                seed,
                num_workers,
                trajectory_metric=str(metric_cfg["trajectory_metric"]),
                sobolev_alpha=float(metric_cfg["sobolev_alpha"]),
                use_obstacle_manifold=self._manifold.includes_obstacles,
                geodesic_interpolation=str(metric_cfg.get("geodesic_interpolation", DEFAULT_GEODESIC_INTERPOLATION)),
            ) as samples_of:
                samples.update(dataset_size, load_slice, samples_of)
        else:

            def samples_of(states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
                return simulate_conditional_samples(
                    self._manifold, self._position_scale, states, labels, first_index, seed
                )

            samples.update(dataset_size, load_slice, samples_of)

        usable = float(np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1).mean())
        print(
            f"Conditional samples: {len(samples) - before} new frames, {len(samples)} in all ({100 * usable:.0f}% finite), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return samples
