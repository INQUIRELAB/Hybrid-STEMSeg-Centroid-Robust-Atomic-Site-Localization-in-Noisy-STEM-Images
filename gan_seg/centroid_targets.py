"""Conversion of full-image site coordinates to patch coordinates."""

from __future__ import annotations

import numpy as np


def centers_from_patch_com(
    xy_com: np.ndarray,
    top: int,
    left: int,
    patch_h: int,
    patch_w: int,
) -> np.ndarray:
    """Full-image (y,x) COM/atms -> patch pixel coordinates (N, 2)."""
    if xy_com is None or len(xy_com) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    y_all, x_all = xy_com[:, 0], xy_com[:, 1]
    inside = (
        (y_all >= top)
        & (y_all < top + patch_h)
        & (x_all >= left)
        & (x_all < left + patch_w)
    )
    if not np.any(inside):
        return np.zeros((0, 2), dtype=np.float32)
    yp = y_all[inside] - top
    xp = x_all[inside] - left
    return np.stack([yp, xp], axis=1).astype(np.float32)
