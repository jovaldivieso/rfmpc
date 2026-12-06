from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from learning.dagger.utils import isolated_torch_rng_state
from learning.manifolds.discrete_geodesic_solver import GEODESIC_SEGMENTS
from learning.manifolds.embedded_manifold import EmbeddedManifold

SAMPLES_FILE = "conditional_samples.npz"
SIMULATION_CHUNK = 256  # frames per seeded simulation block (shared by serial and pooled runs)
TRAJECTORIES_PER_FRAME = 4  # independent base noise draws x_0 per frame for maniflow

# Precomputed discrete geodesic knots of consecutive frames:
# (states, labeled chunks, index of the first frame) -> knots (frames, T, K + 1, H, n), in normalized units
SamplesOfFrames = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def _simulate_block(
    manifold: EmbeddedManifold,
    position_scale: torch.Tensor,
    states: np.ndarray,
    labels: np.ndarray,
    first_index: int,
    seed: int,
    trajectories_per_frame: int,
) -> np.ndarray:
    n_traj = int(trajectories_per_frame)
    num_knots = GEODESIC_SEGMENTS + 1
    n_frames = len(states)
    position_dim = int(labels.shape[-1])
    knots_out = np.full((n_frames, n_traj, num_knots, *labels.shape[1:]), np.nan, dtype=np.float32)

    with isolated_torch_rng_state():
        torch.manual_seed(int(seed) + int(first_index))
        scale = position_scale.detach().cpu().to(torch.float32)
        pos_t = torch.as_tensor(labels, dtype=torch.float32)
        anchor_q = torch.as_tensor(states[:, :position_dim], dtype=torch.float32)

        n_usable, horizon = pos_t.shape[0], pos_t.shape[1]
        # Tile per-trajectory anchor (N*T, H, n) so horizon-coupled metrics evaluate at horizon H cleanly.
        anchor_norm = (
            (anchor_q / scale)
            .unsqueeze(1)
            .unsqueeze(2)
            .expand(n_usable, n_traj, horizon, position_dim)
            .reshape(n_usable * n_traj, horizon, position_dim)
        )
        x_0 = manifold.sample_base(anchor_norm, scale)
        x_1_once = manifold.project(pos_t / scale, scale)
        x_1 = x_1_once.unsqueeze(1).expand(n_usable, n_traj, horizon, position_dim).reshape(
            n_usable * n_traj, horizon, position_dim
        )
        knots_chunk = manifold.compute_geodesic_knots(x_0, x_1, scale).view(
            n_usable, n_traj, num_knots, horizon, position_dim
        )

    knots_np = knots_chunk.cpu().numpy().astype(np.float32)
    finite = np.isfinite(knots_np).reshape(len(pos_t), -1).all(axis=1)
    if not bool(finite.all()):
        knots_np[~finite] = np.nan
    knots_out[:] = knots_np
    return knots_out


def simulate_conditional_samples(
    manifold: EmbeddedManifold,
    position_scale: torch.Tensor,
    states: np.ndarray,
    labels: np.ndarray,
    first_index: int,
    seed: int,
    *,
    trajectories_per_frame: int = TRAJECTORIES_PER_FRAME,
) -> np.ndarray:
    """Compute discrete geodesic knots on CPU for a chunk of frames.

    Frames are processed in blocks of ``SIMULATION_CHUNK`` seeded by ``seed + block_first_index``, so serial and
    pooled runs produce identical knots; draws ``trajectories_per_frame`` independent base samples ``x_0`` per frame
    while training draws fresh continuous ``t`` on every step. Non-finite rows are marked NaN so the loader excludes them.
    """
    if len(states) <= SIMULATION_CHUNK:
        return _simulate_block(
            manifold, position_scale, states, labels, first_index, seed, trajectories_per_frame
        )
    parts = []
    for start in range(0, len(states), SIMULATION_CHUNK):
        stop = start + SIMULATION_CHUNK
        parts.append(
            _simulate_block(
                manifold,
                position_scale,
                states[start:stop],
                labels[start:stop],
                first_index + start,
                seed,
                trajectories_per_frame,
            )
        )
    return np.concatenate(parts)


class ConditionalSamples:
    """Precomputed discrete geodesic knots of every frame of a dataset, kept in the dataset's folder, for unshielded
    Riemannian flow matching whose geodesics are solved numerically on ``M`` (Chen & Lipman, ICLR 2024, Sec. 3.1, Eq. 10).

    The knots do not depend on the network or the flow time ``t``, so solving geodesics runs once per frame instead of
    at every training step, and each training step picks one trajectory per frame and evaluates it at a fresh continuous
    ``t ~ 1 - Beta(1.5, 1)``. The frames of a dataset only ever get appended, so ``update`` computes the ones added
    since. Rows are NaN where geodesic computation fails (excluded from training).
    """

    CHUNK = 1024  # frames processed per logged checkpoint batch (matches 4 workers x SIMULATION_CHUNK)

    def __init__(
        self,
        root: Path,
        horizon: int,
        position_dim: int,
        *,
        metadata: Mapping[str, Any],
    ) -> None:
        self._path = Path(root) / SAMPLES_FILE
        num_trajectories = TRAJECTORIES_PER_FRAME
        num_knots = GEODESIC_SEGMENTS + 1
        self._metadata = {
            **metadata,
            "trajectories_per_frame": num_trajectories,
        }
        self.knots = np.zeros((0, num_trajectories, num_knots, horizon, position_dim), dtype=np.float32)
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
        ``load(start)`` returns the states (frames, state_dim) and the labeled chunks (frames, horizon, position_dim) of
        the frames from ``start`` on. The number of frames computed."""
        known = len(self)
        if total < known:
            raise ValueError(f"The dataset has {total} frames, fewer than the {known} that have samples.")
        if total == known:
            return 0
        states, labels = load(known)
        started = time.perf_counter()
        parts = []
        for start in range(0, len(states), self.CHUNK):
            stop = start + self.CHUNK
            parts.append(samples_of(states[start:stop], labels[start:stop], known + start))
            print(
                f"  conditional samples: {min(stop, len(states))}/{len(states)} frames ({time.perf_counter() - started:.0f} s)",
                flush=True,
            )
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
