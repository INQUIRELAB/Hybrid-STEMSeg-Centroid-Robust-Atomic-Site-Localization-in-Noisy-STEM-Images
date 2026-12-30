"""Centroid extraction from binary masks."""

from __future__ import annotations

import numpy as np
from skimage.measure import label, regionprops


def centroids_from_mask(mask_2d: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    lbl = label(mask_2d > threshold)
    props = regionprops(lbl)
    if not props:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array([p.centroid for p in props], dtype=np.float32)
