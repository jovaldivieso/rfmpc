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
from learning.flow.safe_source import SafeSource, build_safe_source_metadata, resolve_safe_source_scales
from learning.action_policy import PreparedTrainingData
from learning.manifolds.embedded_manifold import EmbeddedManifold
from planning.projector.projection_config import ProjectionConfig
from planning.projector.trajectory_projector import TrajectoryProjector
from systems.dynamics.triple_integrator_base import TripleIntegratorBase


class FlowTrainingPreparer:
    """Prepares offline safe paths (SafeFlow) and discrete geodesic knots (Riemannian Flow) before policy updates."""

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
    ) -> None:
        self._simulator = simulator
        self._planner_config = dict(planner_config)
        self._manifold = manifold
        self._prediction_horizon = int(prediction_horizon)
        self._position_scale = position_scale.detach().cpu().to(torch.float32)
        self._use_safe_paths = bool(use_safe_paths)
        self._reuse_safe_targets = bool(reuse_safe_targets)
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
            dataset_size, load_slice, dataset_root, position_dim, num_workers, seed, pairs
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
        pairs = SafePairs(
            dataset_root,
            self._prediction_horizon,
            position_dim,
            metadata=build_safe_source_metadata(seed, action_scale, retry_scale),
        )
        started, before = time.perf_counter(), len(pairs)
        if num_workers > 1 and dataset_size - before > PooledPairs.CHUNK:
            with PooledPairs(
                self._planner_config,
                self._prediction_horizon,
                seed,
                num_workers,
                reuse_safe_targets=self._reuse_safe_targets,
            ) as pairs_of:
                pairs.update(dataset_size, load_slice, pairs_of)
        else:
            if self._safe_source is None:
                projector = TrajectoryProjector(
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
        pairs: SafePairs | None,
    ) -> ConditionalSamples | None:
        if self._manifold.simulation_free:
            return None
        source_metadata = (
            build_safe_source_metadata(seed, *resolve_safe_source_scales(self._simulator))
            if pairs is not None
            else {"seed": int(seed)}
        )
        samples = ConditionalSamples(
            dataset_root,
            self._prediction_horizon,
            position_dim,
            safe_paths=pairs is not None,
            metadata={**source_metadata, **self._manifold.cache_metadata()},
        )
        started, before = time.perf_counter(), len(samples)
        paths_array = None if pairs is None else pairs.paths
        if num_workers > 1 and dataset_size - before > PooledConditionalSamples.TASK_CHUNK:
            with PooledConditionalSamples(
                self._planner_config,
                seed,
                num_workers,
                paths=paths_array,
            ) as samples_of:
                samples.update(dataset_size, load_slice, samples_of)
        else:

            def samples_of(states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
                chunk_paths = None if paths_array is None else paths_array[first_index : first_index + len(states)]
                return simulate_conditional_samples(
                    self._manifold, self._position_scale, states, labels, chunk_paths, first_index, seed
                )

            samples.update(dataset_size, load_slice, samples_of)

        usable = float(np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1).mean())
        print(
            f"Conditional samples: {len(samples) - before} new frames, {len(samples)} in all ({100 * usable:.0f}% finite), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return samples
