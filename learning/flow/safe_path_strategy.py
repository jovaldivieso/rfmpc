"""Strategy hierarchy separating Euclidean projected chords from Riemannian discrete geodesic paths."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from learning.flow.conditional_samples import ConditionalSamples, simulate_conditional_samples
from learning.flow.geodesic_slope_cache import GeodesicSlopeCache
from learning.flow.geodesic_target_loader import GeodesicTargetWorkerSpec
from learning.flow.pooled_conditional_samples import PooledConditionalSamples
from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.embedded_manifold import EmbeddedManifold
from learning.manifolds.geodesic_interpolator import DEFAULT_GEODESIC_INTERPOLATION

if TYPE_CHECKING:
    from learning.flow.safe_source import SafeSource

PATH_SEGMENTS = 10  # Euclidean projected chord steps between source and target
SAFE_SOURCE_GEODESIC_BATCH = 64  # batched frame count per Riemannian projection and geodesic solve


class SafePathStrategy(ABC):
    """Strategy governing safe-path construction, cache metadata, and offline manifold targets."""

    @property
    @abstractmethod
    def num_segments(self) -> int:
        """Number of flow segments per safe path."""

    @abstractmethod
    def extra_metadata(self) -> dict[str, Any]:
        """Additional ``SafePairs`` cache-key metadata specific to this path geometry."""

    @abstractmethod
    def pooled_pairs_kwargs(self) -> dict[str, Any]:
        """Keyword arguments forwarded to ``PooledPairs`` workers to reconstruct this strategy."""

    @abstractmethod
    def is_clearance_feasible(self, trajectory: np.ndarray, position_scale: torch.Tensor) -> bool:
        """Whether a candidate physical trajectory satisfies any embedded obstacle/body clearances."""

    @abstractmethod
    def build_safe_path(
        self,
        source_builder: SafeSource,
        state: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        index: int,
        used_retry: bool,
    ) -> np.ndarray | None:
        """Construct one safe path ``(num_segments + 1, H, n)`` between ``source`` and ``target``."""

    @abstractmethod
    def build_safe_paths(
        self, source_builder: SafeSource, states: np.ndarray, labels: np.ndarray, first_index: int
    ) -> np.ndarray:
        """Construct safe paths ``(N, num_segments + 1, H, n)`` with NaN rows where none exists."""

    @abstractmethod
    def prepare_conditional_samples(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        horizon: int,
        num_workers: int,
        seed: int,
        *,
        planner_config: Mapping[str, Any],
        position_scale: torch.Tensor,
        use_safe_paths: bool,
    ) -> ConditionalSamples | None:
        """Prepare unshielded geodesic knots when training without safe-pair projection."""

    @abstractmethod
    def build_slope_cache_and_worker_spec(
        self,
        dataset_root: Path,
        cache_name: str,
        metadata: dict[str, Any],
        raw_knots: np.ndarray,
        valid: np.ndarray,
        position_scale: torch.Tensor,
        *,
        already_normalized: bool,
        planner_config: Mapping[str, Any],
        is_conditional_samples: bool,
    ) -> tuple[np.ndarray | None, GeodesicTargetWorkerSpec | None]:
        """Optionally precompute knot slopes on disk and return an async target worker specification."""


class EuclideanChordPathStrategy(SafePathStrategy):
    """Euclidean straight-line chord strategy with per-segment safety-filter projection."""

    @property
    def num_segments(self) -> int:
        return PATH_SEGMENTS

    def extra_metadata(self) -> dict[str, Any]:
        return {}

    def pooled_pairs_kwargs(self) -> dict[str, Any]:
        return {"use_manifold": False}

    def is_clearance_feasible(self, trajectory: np.ndarray, position_scale: torch.Tensor) -> bool:
        del trajectory, position_scale
        return True

    def build_safe_path(
        self,
        source_builder: SafeSource,
        state: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        index: int,
        used_retry: bool,
    ) -> np.ndarray | None:
        del index, used_retry
        path = [source]
        for segment in range(1, PATH_SEGMENTS):
            point = source + segment / PATH_SEGMENTS * (target - source)
            if not source_builder.is_trajectory_feasible(point):
                point = source_builder.make_safe(state, point)
                if point is None:
                    return None
            path.append(point)
        path.append(target)
        return np.stack(path)

    def build_safe_paths(
        self, source_builder: SafeSource, states: np.ndarray, labels: np.ndarray, first_index: int
    ) -> np.ndarray:
        paths = np.full(
            (len(states), self.num_segments + 1, source_builder.horizon, source_builder.position_dim),
            np.nan,
            dtype=np.float32,
        )
        for row, (state, label) in enumerate(zip(states, labels)):
            found = source_builder.build_safe_path(state, label, first_index + row)
            if found is not None:
                paths[row] = found
        return paths

    def prepare_conditional_samples(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        horizon: int,
        num_workers: int,
        seed: int,
        *,
        planner_config: Mapping[str, Any],
        position_scale: torch.Tensor,
        use_safe_paths: bool,
    ) -> ConditionalSamples | None:
        del dataset_size, load_slice, dataset_root, position_dim, horizon, num_workers, seed
        del planner_config, position_scale, use_safe_paths
        return None

    def build_slope_cache_and_worker_spec(
        self,
        dataset_root: Path,
        cache_name: str,
        metadata: dict[str, Any],
        raw_knots: np.ndarray,
        valid: np.ndarray,
        position_scale: torch.Tensor,
        *,
        already_normalized: bool,
        planner_config: Mapping[str, Any],
        is_conditional_samples: bool,
    ) -> tuple[np.ndarray | None, GeodesicTargetWorkerSpec | None]:
        del dataset_root, cache_name, metadata, raw_knots, valid, position_scale
        del already_normalized, planner_config, is_conditional_samples
        return None, None


class RiemannianGeodesicPathStrategy(SafePathStrategy):
    """Riemannian discrete variational geodesic strategy on an embedded constraint manifold ``M``."""

    def __init__(self, manifold: EmbeddedManifold) -> None:
        self.manifold = manifold

    @property
    def num_segments(self) -> int:
        return GEODESIC_SEGMENTS

    def extra_metadata(self) -> dict[str, Any]:
        return {"path_construction": "pure_geodesic", **self.manifold.cache_metadata()}

    def pooled_pairs_kwargs(self) -> dict[str, Any]:
        metric_cfg = self.manifold.metric_config()
        return {
            "use_manifold": True,
            "trajectory_metric": str(metric_cfg["trajectory_metric"]),
            "sobolev_alpha": float(metric_cfg["sobolev_alpha"]),
            "use_obstacle_manifold": self.manifold.includes_obstacles,
            "geodesic_interpolation": str(metric_cfg.get("geodesic_interpolation", DEFAULT_GEODESIC_INTERPOLATION)),
        }

    def is_clearance_feasible(self, trajectory: np.ndarray, position_scale: torch.Tensor) -> bool:
        scale_np = position_scale.detach().cpu().numpy().astype(float)
        traj_t = torch.as_tensor(trajectory / scale_np, dtype=torch.float32).unsqueeze(0)
        return bool(self.manifold.are_clearances_feasible(traj_t, position_scale).item())

    def _project_endpoints_with_retry(
        self,
        source_builder: SafeSource,
        states_chunk: list[np.ndarray],
        indices_chunk: list[int],
        used_retry_chunk: list[bool],
        sources_b: torch.Tensor,
        targets_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        pos_scale = source_builder.position_scale
        scale_np = source_builder.position_scale_np
        x_0 = self.manifold.project(sources_b, pos_scale)
        x_1 = self.manifold.project(targets_b, pos_scale)
        ok_0 = self.manifold.is_feasible(x_0, pos_scale)
        ok_1 = self.manifold.is_feasible(x_1, pos_scale)
        if source_builder.has_retry_scale:
            for item_i in range(len(states_chunk)):
                if not used_retry_chunk[item_i] and not ok_0[item_i].item() and ok_1[item_i].item():
                    used_retry_chunk[item_i] = True
                    retry_src = source_builder.sample_retry_source(states_chunk[item_i], indices_chunk[item_i])
                    if retry_src is None:
                        continue
                    cand = self.manifold.project(
                        torch.as_tensor(retry_src / scale_np, dtype=torch.float32).unsqueeze(0), pos_scale
                    )
                    if bool(self.manifold.is_feasible(cand, pos_scale).item()):
                        x_0[item_i] = cand[0]
                        ok_0[item_i] = True
        return x_0, x_1, (ok_0 & ok_1).detach().cpu().numpy()

    def _build_path_with_retry_source(
        self, source_builder: SafeSource, state: np.ndarray, index: int, x_1_item: torch.Tensor
    ) -> np.ndarray | None:
        pos_scale = source_builder.position_scale
        scale_np = source_builder.position_scale_np
        retry_src = source_builder.sample_retry_source(state, index)
        if retry_src is None:
            return None
        x_0_r = self.manifold.project(
            torch.as_tensor(retry_src / scale_np, dtype=torch.float32).unsqueeze(0), pos_scale
        )
        if not bool(self.manifold.is_feasible(x_0_r, pos_scale).item()):
            return None
        knots_r = self.manifold.compute_geodesic_knots(x_0_r, x_1_item.unsqueeze(0), pos_scale)
        knots_ok = bool(self.manifold.is_feasible(knots_r.reshape(-1, *knots_r.shape[2:]), pos_scale).all().item())
        if not knots_ok:
            return None
        geodesic_knots = knots_r[0].detach().cpu().numpy().astype(float) * scale_np
        return geodesic_knots if np.isfinite(geodesic_knots).all() else None

    def build_safe_path(
        self,
        source_builder: SafeSource,
        state: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        index: int,
        used_retry: bool,
    ) -> np.ndarray | None:
        pos_scale = source_builder.position_scale
        scale_np = source_builder.position_scale_np
        src_b = torch.as_tensor(source / scale_np, dtype=torch.float32).unsqueeze(0)
        tgt_b = torch.as_tensor(target / scale_np, dtype=torch.float32).unsqueeze(0)
        used_chunk = [used_retry]
        x_0, x_1, ok_mask = self._project_endpoints_with_retry(
            source_builder, [state], [int(index)], used_chunk, src_b, tgt_b
        )
        if not ok_mask[0]:
            return None
        knots_t = self.manifold.compute_geodesic_knots(x_0, x_1, pos_scale)
        knots_ok = bool(self.manifold.is_feasible(knots_t.reshape(-1, *knots_t.shape[2:]), pos_scale).all().item())
        geodesic_knots = knots_t[0].detach().cpu().numpy().astype(float) * scale_np
        found = geodesic_knots if (knots_ok and np.isfinite(geodesic_knots).all()) else None
        if found is None and not used_chunk[0] and source_builder.has_retry_scale:
            return self._build_path_with_retry_source(source_builder, state, int(index), x_1[0])
        return found

    def build_safe_paths(
        self, source_builder: SafeSource, states: np.ndarray, labels: np.ndarray, first_index: int
    ) -> np.ndarray:
        paths = np.full(
            (len(states), self.num_segments + 1, source_builder.horizon, source_builder.position_dim),
            np.nan,
            dtype=np.float32,
        )
        pending: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, bool]] = []
        for row, (state, label) in enumerate(zip(states, labels)):
            state_arr = np.asarray(state, dtype=float)
            frame_idx = first_index + row
            endpoints = source_builder.sample_safe_endpoints(state_arr, np.asarray(label, dtype=float), frame_idx)
            if endpoints is not None:
                source, target, used_retry = endpoints
                pending.append((row, state_arr, frame_idx, source, target, used_retry))

        pos_scale = source_builder.position_scale
        scale_np = source_builder.position_scale_np
        for start in range(0, len(pending), SAFE_SOURCE_GEODESIC_BATCH):
            chunk = pending[start : start + SAFE_SOURCE_GEODESIC_BATCH]
            used_chunk = [item[5] for item in chunk]
            sources_b = torch.as_tensor(np.stack([item[3] for item in chunk]) / scale_np, dtype=torch.float32)
            targets_b = torch.as_tensor(np.stack([item[4] for item in chunk]) / scale_np, dtype=torch.float32)
            x_0, x_1, ok_mask = self._project_endpoints_with_retry(
                source_builder, [item[1] for item in chunk], [item[2] for item in chunk], used_chunk, sources_b, targets_b
            )
            valid_idx = np.flatnonzero(ok_mask)
            if len(valid_idx) == 0:
                continue
            knots_t = self.manifold.compute_geodesic_knots(x_0[valid_idx], x_1[valid_idx], pos_scale)
            knots_ok = (
                self.manifold.is_feasible(knots_t.reshape(-1, *knots_t.shape[2:]), pos_scale)
                .view(len(valid_idx), -1)
                .all(dim=1)
                .detach()
                .cpu()
                .numpy()
            )
            knots_np = knots_t.detach().cpu().numpy().astype(float) * scale_np
            for ok_knot, local_i, geodesic_knots in zip(knots_ok, valid_idx, knots_np):
                idx_i = int(local_i)
                row, state_arr, frame_idx, _, _, _ = chunk[idx_i]
                found = geodesic_knots if (ok_knot and np.isfinite(geodesic_knots).all()) else None
                if found is None and not used_chunk[idx_i] and source_builder.has_retry_scale:
                    found = self._build_path_with_retry_source(source_builder, state_arr, frame_idx, x_1[idx_i])
                if found is not None:
                    paths[row] = found
        return paths

    def prepare_conditional_samples(
        self,
        dataset_size: int,
        load_slice: Callable[[int], tuple[np.ndarray, np.ndarray]],
        dataset_root: Path,
        position_dim: int,
        horizon: int,
        num_workers: int,
        seed: int,
        *,
        planner_config: Mapping[str, Any],
        position_scale: torch.Tensor,
        use_safe_paths: bool,
    ) -> ConditionalSamples | None:
        if use_safe_paths:
            return None
        samples = ConditionalSamples(
            dataset_root,
            horizon,
            position_dim,
            metadata={"seed": int(seed), **self.manifold.cache_metadata()},
        )
        started, before = time.perf_counter(), len(samples)
        if num_workers > 1 and dataset_size - before > PooledConditionalSamples.TASK_CHUNK:
            metric_cfg = self.manifold.metric_config()
            with PooledConditionalSamples(
                planner_config,
                seed,
                num_workers,
                trajectory_metric=str(metric_cfg["trajectory_metric"]),
                sobolev_alpha=float(metric_cfg["sobolev_alpha"]),
                use_obstacle_manifold=self.manifold.includes_obstacles,
                geodesic_interpolation=str(metric_cfg.get("geodesic_interpolation", DEFAULT_GEODESIC_INTERPOLATION)),
            ) as samples_of:
                samples.update(dataset_size, load_slice, samples_of)
        else:

            def samples_of(states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
                return simulate_conditional_samples(
                    self.manifold, position_scale, states, labels, first_index, seed
                )

            samples.update(dataset_size, load_slice, samples_of)

        usable = float(np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1).mean())
        print(
            f"Conditional samples: {len(samples) - before} new frames, {len(samples)} in all ({100 * usable:.0f}% finite), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return samples

    def build_slope_cache_and_worker_spec(
        self,
        dataset_root: Path,
        cache_name: str,
        metadata: dict[str, Any],
        raw_knots: np.ndarray,
        valid: np.ndarray,
        position_scale: torch.Tensor,
        *,
        already_normalized: bool,
        planner_config: Mapping[str, Any],
        is_conditional_samples: bool,
    ) -> tuple[np.ndarray | None, GeodesicTargetWorkerSpec | None]:
        started = time.perf_counter()
        scale_np = position_scale.numpy()
        cache = GeodesicSlopeCache(dataset_root, cache_name, metadata=metadata)
        slopes_path = cache.update(
            raw_knots,
            valid,
            position_scale,
            already_normalized=already_normalized,
            compute_slopes=self.manifold.precompute_geodesic_slopes,
        )
        slopes = cache.slopes
        if slopes is not None:
            noun = "frames" if is_conditional_samples else "pairs"
            label = "Conditional" if is_conditional_samples else "Geodesic"
            print(f"{label} knot slopes ready for {int(valid.sum())} {noun} in {time.perf_counter() - started:.1f} s")
        spec = GeodesicTargetWorkerSpec(
            planner_config=dict(planner_config),
            metric_config=dict(self.manifold.metric_config()),
            include_obstacles=self.manifold.includes_obstacles,
            position_scale=tuple(float(v) for v in scale_np.tolist()),
            knots_path=cache.knots_path,
            slopes_path=slopes_path,
            is_conditional_samples=is_conditional_samples,
        )
        return slopes, spec
