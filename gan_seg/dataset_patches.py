"""Binary target masks from site coordinates."""

from __future__ import annotations

import numpy as np


def build_atom_mask_from_com(
    patch_h: int,
    patch_w: int,
    xy_com: np.ndarray,
    top: int,
    left: int,
    sigma: float = 3.0,
) -> np.ndarray:
    """
    Binary mask (1 = foreground) from sites inside the crop.

    xy_com: (N, >=2) with rows (y, x, ...) in full-image pixel coordinates.
    The maximum of Gaussians at each site is thresholded at 0.25.
    """
    mask = np.zeros((patch_h, patch_w), dtype=np.float32)
    if xy_com is None or len(xy_com) == 0:
        return mask
    y_all, x_all = xy_com[:, 0], xy_com[:, 1]
    inside = (
        (y_all >= top)
        & (y_all < top + patch_h)
        & (x_all >= left)
        & (x_all < left + patch_w)
    )
    yy, xx = np.ogrid[:patch_h, :patch_w]
    sig2 = 2.0 * (sigma ** 2)
    for y0, x0 in zip(y_all[inside], x_all[inside]):
        cy, cx = float(y0 - top), float(x0 - left)
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / sig2)
        mask = np.maximum(mask, g)
    return (mask >= 0.25).astype(np.float32)
