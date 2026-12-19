from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from learning.action_policy import PreparedTrainingData, TrainingBatchLoader, TrainingLoaderFactory
from learning.flow.geodesic_target_loader import (
    MIN_ASYNC_TARGET_WORKERS,
    GeodesicTargetLoader,
    GeodesicTargetWorkerSpec,
)
from learning.flow.pooled_pairs import PooledPairs
from learning.flow.safe_pairs import SafePairs
from learning.flow.safe_path_strategy import EuclideanChordPathStrategy, SafePathStrategy
from learning.flow.safe_source import (
    SafeSource,
    build_safe_source_metadata,
    resolve_safe_source_scales,
    select_projector_class,
)
from planning.projector.projection_config import ProjectionConfig
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class FlowTrainingPreparer:
    """Prepares offline safe paths (``SafePairs``) and unshielded geodesic knots (``ConditionalSamples``)."""

    def __init__(
        self,
        *,
        simulator: TripleIntegratorBase,
        planner_config: Mapping[str, Any],
        prediction_horizon: int,
        position_scale: torch.Tensor,
        use_safe_paths: bool,
        reuse_safe_targets: bool,
        path_strategy: SafePathStrategy | None = None,
        use_surface_projector: bool = False,
    ) -> None:
        self._simulator = simulator
        self._planner_config = dict(planner_config)
        self._path_strategy: SafePathStrategy = EuclideanChordPathStrategy() if path_strategy is None else path_strategy
        self._prediction_horizon = int(prediction_horizon)
        self._position_scale = position_scale.detach().cpu().to(torch.float32)
        self._use_safe_paths = bool(use_safe_paths)
        self._reuse_safe_targets = bool(reuse_safe_targets)
        self._use_surface_projector = bool(use_surface_projector)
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
        samples = self._path_strategy.prepare_conditional_samples(
            dataset_size,
            load_slice,
            dataset_root,
            position_dim,
            self._prediction_horizon,
            num_workers,
            seed,
            planner_config=self._planner_config,
            position_scale=self._position_scale,
            use_safe_paths=self._use_safe_paths,
        )
        if pairs is None and samples is None:
            return PreparedTrainingData()

        valid = np.ones(dataset_size, dtype=bool)
        if pairs is not None:
            valid &= np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1)
        if samples is not None:
            valid &= np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1)

        pair_slopes: np.ndarray | None = None
        sample_slopes: np.ndarray | None = None
        worker_spec: GeodesicTargetWorkerSpec | None = None
        scale_np = self._position_scale.numpy()
        if pairs is not None:
            slope_meta = {
                "source_metadata": build_safe_source_metadata(
                    seed,
                    *resolve_safe_source_scales(self._simulator),
                    path_strategy=self._path_strategy,
                    use_surface_projector=self._use_surface_projector,
                ),
                "position_scale": scale_np.tolist(),
            }
            pair_slopes, worker_spec = self._path_strategy.build_slope_cache_and_worker_spec(
                dataset_root,
                "safe_pairs",
                slope_meta,
                pairs.paths,
                valid,
                self._position_scale,
                already_normalized=False,
                planner_config=self._planner_config,
                is_conditional_samples=False,
            )
        elif samples is not None:
            sample_meta = {
                "seed": int(seed),
                **self._path_strategy.extra_metadata(),
                "position_scale": scale_np.tolist(),
            }
            sample_meta.pop("path_construction", None)
            sample_slopes, worker_spec = self._path_strategy.build_slope_cache_and_worker_spec(
                dataset_root,
                "conditional_samples",
                sample_meta,
                samples.knots,
                valid,
                self._position_scale,
                already_normalized=True,
                planner_config=self._planner_config,
                is_conditional_samples=True,
            )

        def collate_extras(indices: np.ndarray) -> dict[str, torch.Tensor]:
            extras: dict[str, torch.Tensor] = {}
            if pairs is not None:
                extras["paths"] = torch.from_numpy(np.ascontiguousarray(pairs.paths[indices]))
                if pair_slopes is not None:
                    extras["path_slopes"] = torch.from_numpy(np.ascontiguousarray(pair_slopes[indices]))
            if samples is not None:
                drawn = torch.randint(samples.knots.shape[1], (len(indices),)).numpy()
                extras["conditional_knots"] = torch.from_numpy(np.ascontiguousarray(samples.knots[indices, drawn]))
                if sample_slopes is not None:
                    extras["conditional_slopes"] = torch.from_numpy(np.ascontiguousarray(sample_slopes[indices, drawn]))
            return extras

        build_loader: TrainingLoaderFactory | None = None
        if worker_spec is not None and num_workers >= MIN_ASYNC_TARGET_WORKERS:
            spec = worker_spec

            def _make_loader(
                obs_tensors: Mapping[str, torch.Tensor],
                action_tensors: torch.Tensor,
                usable_indices: np.ndarray,
                batch_size: int,
                loader_seed: int,
            ) -> TrainingBatchLoader:
                return GeodesicTargetLoader(
                    obs_tensors,
                    action_tensors,
                    usable_indices,
                    spec,
                    batch_size=batch_size,
                    seed=loader_seed,
                    num_workers=num_workers,
                )

            build_loader = _make_loader

        return PreparedTrainingData(usable_mask=valid, collate_extras=collate_extras, build_loader=build_loader)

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
        pairs = SafePairs(
            dataset_root,
            self._prediction_horizon,
            position_dim,
            metadata=build_safe_source_metadata(
                seed,
                action_scale,
                retry_scale,
                path_strategy=self._path_strategy,
                use_surface_projector=self._use_surface_projector,
            ),
            num_segments=self._path_strategy.num_segments,
        )
        started, before = time.perf_counter(), len(pairs)
        if num_workers > 1 and dataset_size - before > PooledPairs.CHUNK:
            with PooledPairs(
                self._planner_config,
                self._prediction_horizon,
                seed,
                num_workers,
                reuse_safe_targets=self._reuse_safe_targets,
                use_surface_projector=self._use_surface_projector,
                **self._path_strategy.pooled_pairs_kwargs(),
            ) as pairs_of:
                pairs.update(dataset_size, load_slice, pairs_of)
        else:
            if self._safe_source is None:
                projector_cls = select_projector_class(use_surface_projector=self._use_surface_projector)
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
                    path_strategy=self._path_strategy,
                )
            pairs.update(dataset_size, load_slice, self._safe_source.build_safe_paths)
        usable = float(np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1).mean())
        print(
            f"Safe sources: {len(pairs) - before} new frames, {len(pairs)} in all ({100 * usable:.0f}% with a path), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return pairs
