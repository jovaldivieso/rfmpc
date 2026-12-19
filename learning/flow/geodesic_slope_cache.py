"""Incremental memory-mappable disk cache for normalized geodesic knots and tangent-cone slopes."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _write_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    with tmp_path.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(array, dtype=np.float32))
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.json")
    tmp_path.write_text(json.dumps(dict(payload), sort_keys=True))
    os.replace(tmp_path, path)


class GeodesicSlopeCache:
    """Persist normalized geodesic knots and optional precomputed tangent-cone slopes as mmap-friendly ``.npy`` files.

    Because dataset frames are strictly appended across DAgger rounds, ``update`` computes normalized knots and
    tangent-cone slopes only for frames beyond those already cached whenever ``metadata`` matches.
    """

    def __init__(self, root: Path, prefix: str, *, metadata: Mapping[str, Any]) -> None:
        self.root = Path(root)
        self.prefix = str(prefix)
        self.metadata = json.loads(json.dumps(dict(metadata), sort_keys=True))
        self.knots_path = self.root / f"{self.prefix}_knots.npy"
        self.slopes_path = self.root / f"{self.prefix}_slopes.npy"
        self._meta_path = self.root / f"{self.prefix}_slopes_meta.json"
        self.has_slopes = False
        self.slopes: np.ndarray | None = None

    def _matches_existing(self, total: int, tail_shape: tuple[int, ...]) -> tuple[int, bool] | None:
        if not (self._meta_path.is_file() and self.knots_path.is_file()):
            return None
        try:
            stored = json.loads(self._meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if stored.get("metadata") != self.metadata or tuple(stored.get("tail_shape", ())) != tuple(tail_shape):
            return None
        known = int(stored.get("num_frames", -1))
        has_slopes = bool(stored.get("has_slopes", False))
        if known < 0 or known > total:
            return None
        expected_shape = (known, *tail_shape)
        try:
            if np.load(self.knots_path, mmap_mode="r").shape != expected_shape:
                return None
            if has_slopes:
                if not self.slopes_path.is_file():
                    return None
                if np.load(self.slopes_path, mmap_mode="r").shape != expected_shape:
                    return None
        except (OSError, ValueError):
            return None
        return known, has_slopes

    @staticmethod
    def _compute_masked_slopes(
        knots: np.ndarray,
        valid_mask: np.ndarray,
        position_scale: torch.Tensor,
        compute_slopes: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None],
    ) -> np.ndarray | None:
        valid_idx = np.flatnonzero(valid_mask)
        if len(valid_idx) == 0:
            return None
        sub = knots[valid_idx]
        flat = torch.from_numpy(sub.reshape(-1, *sub.shape[-3:]) if sub.ndim == 5 else sub).to(torch.float32)
        computed = compute_slopes(flat, position_scale)
        if computed is None:
            return None
        out = np.zeros_like(knots, dtype=np.float32)
        out[valid_idx] = computed.detach().cpu().numpy().reshape(sub.shape)
        return out

    def update(
        self,
        raw_knots: np.ndarray,
        valid_mask: np.ndarray,
        position_scale: torch.Tensor,
        *,
        already_normalized: bool,
        compute_slopes: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None],
    ) -> Path | None:
        """Ensure normalized knots and tangent slopes are up to date for all ``len(raw_knots)`` frames.

        Returns ``self.slopes_path`` when slopes exist, or ``None`` if the interpolator uses no slopes.
        """
        total = int(len(raw_knots))
        tail_shape = tuple(int(dim) for dim in raw_knots.shape[1:])
        match = self._matches_existing(total, tail_shape)
        scale_np = position_scale.detach().cpu().numpy().astype(np.float32)

        if match is not None and match[0] == total:
            self.has_slopes = match[1]
            self.slopes = np.load(self.slopes_path, mmap_mode="r") if self.has_slopes else None
            return self.slopes_path if self.has_slopes else None

        known = 0 if match is None else match[0]
        old_has_slopes = False if match is None else match[1]
        if known > 0:
            old_knots = np.array(np.load(self.knots_path, mmap_mode="r"), dtype=np.float32)
            new_raw = np.asarray(raw_knots[known:], dtype=np.float32)
            new_knots = new_raw if already_normalized else (new_raw / scale_np)
            all_knots = np.concatenate([old_knots, np.ascontiguousarray(new_knots, dtype=np.float32)], axis=0)
            old_slopes = (
                np.array(np.load(self.slopes_path, mmap_mode="r"), dtype=np.float32) if old_has_slopes else None
            )
        else:
            raw_arr = np.asarray(raw_knots, dtype=np.float32)
            all_knots = np.ascontiguousarray(raw_arr if already_normalized else (raw_arr / scale_np), dtype=np.float32)
            old_slopes = None

        new_slopes = self._compute_masked_slopes(all_knots[known:], valid_mask[known:], position_scale, compute_slopes)
        if new_slopes is None and known > 0 and old_has_slopes:
            new_slopes = np.zeros((total - known, *tail_shape), dtype=np.float32)

        all_slopes: np.ndarray | None = None
        if known > 0 and new_slopes is not None:
            if old_slopes is None:
                prefix_slopes = self._compute_masked_slopes(
                    all_knots[:known], valid_mask[:known], position_scale, compute_slopes
                )
                old_slopes = (
                    np.zeros((known, *tail_shape), dtype=np.float32) if prefix_slopes is None else prefix_slopes
                )
            all_slopes = np.concatenate([old_slopes, new_slopes], axis=0)
        elif known == 0 and new_slopes is not None:
            all_slopes = new_slopes

        _write_npy_atomic(self.knots_path, all_knots)
        if all_slopes is not None:
            _write_npy_atomic(self.slopes_path, all_slopes)
            self.has_slopes = True
            self.slopes = np.load(self.slopes_path, mmap_mode="r")
        else:
            if self.slopes_path.is_file():
                self.slopes_path.unlink()
            self.has_slopes = False
            self.slopes = None

        _write_json_atomic(
            self._meta_path,
            {
                "metadata": self.metadata,
                "num_frames": total,
                "tail_shape": list(tail_shape),
                "has_slopes": self.has_slopes,
            },
        )
        return self.slopes_path if self.has_slopes else None
