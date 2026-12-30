"""Load preprocessed sharded patch archives (see preprocess_dataset.py)."""

from __future__ import annotations

import bisect
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedPatchDataset(Dataset):
    """
    Reads `manifest.json` plus train/val/test `.npz` shards written by preprocess_dataset.
    Each shard stores `images` (N,1,H,W) float32 (per-patch normalized) and
    `masks` (N,1,H,W) float32 in {0,1}.

    By default all shards for the split are preloaded into RAM (about 2.5 GB for
    a training split). Set GAN_SEG_PRELOAD_SHARDS=0 to read shards on demand.
    """

    def __init__(
        self,
        processed_root: str,
        split: str = "train",
        preload: bool | None = None,
    ):
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError("split must be 'train', 'val', or 'test'")
        self.root = Path(processed_root).resolve()
        man_path = self.root / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {man_path}")
        with open(man_path, "r", encoding="utf-8") as f:
            self.manifest: Dict = json.load(f)
        sp = self.manifest["splits"][split]
        self.shard_relpaths: List[str] = sp["shards"]
        self.shard_counts: List[int] = sp["counts"]
        if len(self.shard_relpaths) != len(self.shard_counts):
            raise ValueError("manifest shards/counts mismatch")
        self._cum: List[int] = [0]
        for c in self.shard_counts:
            self._cum.append(self._cum[-1] + c)
        self._total = self._cum[-1]
        self._cache_path: str | None = None
        self._cache_x: np.ndarray | None = None
        self._cache_y: np.ndarray | None = None
        self._images: np.ndarray | None = None
        self._masks: np.ndarray | None = None

        if preload is None:
            env = os.environ.get("GAN_SEG_PRELOAD_SHARDS", "1").strip().lower()
            preload = env not in ("0", "false", "no", "off")
        self._preloaded = bool(preload)
        if self._preloaded:
            xs: List[np.ndarray] = []
            ys: List[np.ndarray] = []
            for rel in self.shard_relpaths:
                x, y = self._load_shard(rel)
                xs.append(np.asarray(x))
                ys.append(np.asarray(y))
            self._images = np.concatenate(xs, axis=0) if xs else np.zeros((0,), dtype=np.float32)
            self._masks = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=np.float32)
            if int(self._images.shape[0]) != self._total:
                raise ValueError(
                    f"preloaded length {self._images.shape[0]} != manifest total {self._total}"
                )

    def __len__(self) -> int:
        return self._total

    def _load_shard(self, relpath: str) -> Tuple[np.ndarray, np.ndarray]:
        path = self.root / relpath
        if not path.is_file():
            raise FileNotFoundError(path)
        z = np.load(path)
        return z["images"], z["masks"]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self._total:
            raise IndexError(idx)
        if self._preloaded:
            assert self._images is not None and self._masks is not None
            # One-patch copy is cheap; avoids shared-memory write hazards with workers.
            return (
                torch.from_numpy(np.ascontiguousarray(self._images[idx])),
                torch.from_numpy(np.ascontiguousarray(self._masks[idx])),
            )

        shard_i = bisect.bisect_right(self._cum, idx) - 1
        offset = idx - self._cum[shard_i]
        rel = self.shard_relpaths[shard_i]
        if rel != self._cache_path:
            self._cache_x, self._cache_y = self._load_shard(rel)
            self._cache_path = rel
        assert self._cache_x is not None and self._cache_y is not None
        x = self._cache_x[offset]
        y = self._cache_y[offset]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
