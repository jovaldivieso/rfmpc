from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from learning.dagger.utils import isolated_torch_rng_state
from learning.models.embedded_manifold import (
    GEODESIC_MAX_ITERS,
    GEODESIC_SEGMENTS,
    GEODESIC_TOL,
    PATH_PROJECTION_TOL,
    PROJECTION_RESTORE_TOL_FLOOR,
    PROJECTION_RESTORE_TOL_RATIO,
    PROJECTION_TOL,
    RFM_BASE_NOISE_STD,
    SAFE_GEODESIC_SUBSEGMENTS,
    EmbeddedManifold,
)
from learning.models.safe_source import PATH_SEGMENTS

SAMPLES_FILE = "conditional_samples.npz"
SAFE_SAMPLES_FILE = "safe_conditional_samples.npz"
SIMULATION_CHUNK = 256  # frames per seeded simulation block (shared by serial and pooled runs)
TRAJECTORIES_PER_FRAME = 4  # independent base noise draws x_0 per frame for maniflow

# Precomputed discrete geodesic knots of consecutive frames:
# (states, labeled chunks, index of the first frame) -> knots (frames, T, K + 1, H, n), in normalized units
SamplesOfFrames = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def _simulate_block(
    manifold: EmbeddedManifold,
    action_scale: torch.Tensor,
    states: np.ndarray,
    labels: np.ndarray,
    paths: np.ndarray | None,
    first_index: int,
    seed: int,
    trajectories_per_frame: int,
) -> np.ndarray:
    n_traj = 1 if paths is not None else int(trajectories_per_frame)
    num_knots = (
        GEODESIC_SEGMENTS + 1
        if paths is None
        else (int(paths.shape[1]) - 1) * SAFE_GEODESIC_SUBSEGMENTS + 1
    )
    n_frames = len(states)
    action_dim = int(labels.shape[-1])
    knots_out = np.full((n_frames, n_traj, num_knots, *labels.shape[1:]), np.nan, dtype=np.float32)

    usable = (
        np.ones(n_frames, dtype=bool)
        if paths is None
        else np.isfinite(paths).reshape(n_frames, -1).all(axis=1)
    )
    if not bool(usable.any()):
        return knots_out

    with isolated_torch_rng_state():
        torch.manual_seed(int(seed) + int(first_index))
        scale = action_scale.detach().cpu().to(torch.float32)
        pos_t = torch.as_tensor(labels[usable], dtype=torch.float32)
        anchor_q = torch.as_tensor(states[usable, :action_dim], dtype=torch.float32)

        if paths is not None:
            paths_t = torch.as_tensor(paths[usable], dtype=torch.float32)
            knots_chunk = manifold.geodesic_knots_along_path(paths_t / scale, scale).unsqueeze(1)
        else:
            n_usable, horizon = pos_t.shape[0], pos_t.shape[1]
            # Expand anchor across (T * H) so sample_base projects each frame's anchor once and all base draws together.
            anchor_norm = (anchor_q / scale).unsqueeze(1).expand(n_usable, n_traj * horizon, action_dim)
            x_0 = manifold.sample_base(anchor_norm, scale).view(n_usable * n_traj, horizon, action_dim)
            x_1_once = manifold.project(pos_t / scale, scale)
            x_1 = x_1_once.unsqueeze(1).expand(n_usable, n_traj, horizon, action_dim).reshape(
                n_usable * n_traj, horizon, action_dim
            )
            knots_chunk = manifold.geodesic_knots(x_0, x_1, scale).view(
                n_usable, n_traj, num_knots, horizon, action_dim
            )

    knots_np = knots_chunk.cpu().numpy().astype(np.float32)
    finite = np.isfinite(knots_np).reshape(len(pos_t), -1).all(axis=1)
    if not bool(finite.all()):
        knots_np[~finite] = np.nan
    knots_out[usable] = knots_np
    return knots_out


def simulate_conditional_samples(
    manifold: EmbeddedManifold,
    action_scale: torch.Tensor,
    states: np.ndarray,
    labels: np.ndarray,
    paths: np.ndarray | None,
    first_index: int,
    seed: int,
    *,
    trajectories_per_frame: int = TRAJECTORIES_PER_FRAME,
) -> np.ndarray:
    """Compute discrete geodesic knots on CPU for a chunk of frames.

    Frames are processed in blocks of ``SIMULATION_CHUNK`` seeded by ``seed + block_first_index``, so serial and
    pooled runs produce identical knots. Without ``paths`` (``maniflow``), draws ``trajectories_per_frame`` independent
    base samples ``x_0`` per frame so training covers the base distribution while drawing fresh continuous ``t`` on
    every step. With ``paths`` (``safemaniflow``), computes the discrete geodesic along the safe path segments.
    Non-finite rows are marked NaN so the loader excludes them.
    """
    if len(states) <= SIMULATION_CHUNK:
        return _simulate_block(
            manifold, action_scale, states, labels, paths, first_index, seed, trajectories_per_frame
        )
    parts = []
    for start in range(0, len(states), SIMULATION_CHUNK):
        stop = start + SIMULATION_CHUNK
        block_paths = None if paths is None else paths[start:stop]
        parts.append(
            _simulate_block(
                manifold,
                action_scale,
                states[start:stop],
                labels[start:stop],
                block_paths,
                first_index + start,
                seed,
                trajectories_per_frame,
            )
        )
    return np.concatenate(parts)


class ConditionalSamples:
    """Precomputed discrete geodesic knots of every frame of a dataset, kept in the dataset's folder, for a policy
    whose geodesics are solved numerically on ``M`` (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10).

    The knots do not depend on the network or the flow time ``t``, so solving geodesics runs once per frame instead of
    at every training step, and each training step picks one trajectory per frame and evaluates it at a fresh continuous
    ``t ~ 1 - Beta(1.5, 1)``. The frames of a dataset only ever get appended, so ``update`` computes the ones added
    since. Rows are NaN where the frame has no safe path or fails geodesic computation (excluded from training).
    """

    CHUNK = 2048  # frames processed per batch

    def __init__(
        self,
        root: Path,
        horizon: int,
        action_dim: int,
        *,
        safe_paths: bool,
        metadata: Mapping[str, Any],
    ) -> None:
        self._path = Path(root) / (SAFE_SAMPLES_FILE if safe_paths else SAMPLES_FILE)
        num_trajectories = 1 if safe_paths else TRAJECTORIES_PER_FRAME
        num_knots = (
            PATH_SEGMENTS * SAFE_GEODESIC_SUBSEGMENTS + 1
            if safe_paths
            else GEODESIC_SEGMENTS + 1
        )
        self._metadata = {
            **metadata,
            "trajectories_per_frame": num_trajectories,
            "rfm_base_noise_std": RFM_BASE_NOISE_STD,
            "geodesic_segments": GEODESIC_SEGMENTS,
            "safe_geodesic_subsegments": SAFE_GEODESIC_SUBSEGMENTS,
            "geodesic_max_iters": GEODESIC_MAX_ITERS,
            "geodesic_tol": GEODESIC_TOL,
            "projection_tol": PROJECTION_TOL,
            "path_projection_tol": PATH_PROJECTION_TOL,
            "projection_restore_tol_ratio": PROJECTION_RESTORE_TOL_RATIO,
            "projection_restore_tol_floor": PROJECTION_RESTORE_TOL_FLOOR,
        }
        self.knots = np.zeros((0, num_trajectories, num_knots, horizon, action_dim), dtype=np.float32)
        if self._path.is_file():
            with np.load(self._path) as stored:
                stored_meta = json.loads(str(stored["meta"].item()))
                if stored_meta != self._metadata:
                    raise ValueError(f"{self._path} metadata {stored_meta} does not match expected {self._metadata}.")
                if stored["knots"].shape[1:] != self.knots.shape[1:]:
                    raise ValueError(
                        f"{self._path} holds knots of {stored['knots'].shape[1:]}, not {self.knots.shape[1:]}."
                    )
                self.knots = stored["knots"]

    def __len__(self) -> int:
        return len(self.knots)

    def update(self, total: int, load: Callable[[int], tuple[np.ndarray, np.ndarray]], samples_of: SamplesOfFrames) -> int:
        """Compute the geodesic knots of the frames beyond the ones kept, of a dataset of ``total`` frames;
        ``load(start)`` returns the states (frames, state_dim) and the labeled chunks (frames, horizon, action_dim) of
        the frames from ``start`` on. The number of frames computed."""
        known = len(self)
        if total < known:
            raise ValueError(f"The dataset has {total} frames, fewer than the {known} that have samples.")
        if total == known:
            return 0
        states, labels = load(known)
        parts = []
        for start in range(0, len(states), self.CHUNK):
            stop = start + self.CHUNK
            parts.append(samples_of(states[start:stop], labels[start:stop], known + start))
            print(f"  conditional samples: {min(stop, len(states))}/{len(states)} frames")
        knots = np.concatenate(parts).astype(np.float32)
        self.knots = np.concatenate([self.knots, knots])
        tmp_path = self._path.with_name(f".{self._path.stem}.tmp.npz")
        np.savez(
            tmp_path,
            knots=self.knots,
            meta=np.array(json.dumps(self._metadata, sort_keys=True)),
        )
        os.replace(tmp_path, self._path)
        return total - known
