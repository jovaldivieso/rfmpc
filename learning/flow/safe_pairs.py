from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from learning.flow.safe_source import PATH_SEGMENTS

PAIRS_FILE = "safe_pairs.npz"

# Projected paths of consecutive frames: (states, labeled chunks, index of first frame) -> (frames, segments + 1, H, n)
PathsOfFrames = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


class SafePairs:
    """The safe path from the safe source to the safe target of every frame of a dataset (``SafeSource``), kept in the
    dataset's folder.

    The frames of a dataset only ever get appended, so the paths of the frames that are there are final and ``update``
    computes the ones of the frames added since. A path is NaN where none was found (the frame is then left out of the training).
    """

    def __init__(
        self,
        root: Path,
        horizon: int,
        position_dim: int,
        *,
        metadata: Mapping[str, Any],
        num_segments: int = PATH_SEGMENTS,
    ) -> None:
        self._path = Path(root) / PAIRS_FILE
        self._metadata = dict(metadata)
        shape = (0, int(num_segments) + 1, horizon, position_dim)
        self.paths = np.zeros(shape, dtype=np.float32)
        if self._path.is_file():
            with np.load(self._path) as stored:
                self.paths = stored["paths"]
                if self.paths.shape[1:] != shape[1:]:
                    raise ValueError(f"{self._path} holds paths of {self.paths.shape[1:]}, not {shape[1:]}.")
                if "meta" not in stored:
                    raise ValueError(
                        f"{self._path} has no metadata; cannot verify compatibility with {self._metadata}. "
                        "Regenerate the safe pairs cache."
                    )
                stored_meta = json.loads(str(stored["meta"].item()))
                if stored_meta != self._metadata:
                    raise ValueError(f"{self._path} metadata {stored_meta} does not match expected {self._metadata}.")

    def __len__(self) -> int:
        return len(self.paths)

    def update(self, total: int, load: Callable[[int], tuple[np.ndarray, np.ndarray]], paths_of: PathsOfFrames) -> int:
        """Compute the paths of the frames beyond the ones kept, of a dataset of ``total`` frames; ``load(start)`` returns
        the states (frames, state_dim) and the labeled chunks (frames, horizon, position_dim) of the frames from ``start``
        on, and ``paths_of`` their paths. The number of frames computed."""
        known = len(self)
        if total < known:
            raise ValueError(f"The dataset has {total} frames, fewer than the {known} that have paths.")
        if total == known:
            return 0
        paths = paths_of(*load(known), known)
        self.paths = np.concatenate([self.paths, paths])
        tmp_path = self._path.with_name(f".{self._path.stem}.tmp.npz")
        np.savez(tmp_path, paths=self.paths, meta=np.array(json.dumps(self._metadata, sort_keys=True)))
        os.replace(tmp_path, self._path)
        return total - known
