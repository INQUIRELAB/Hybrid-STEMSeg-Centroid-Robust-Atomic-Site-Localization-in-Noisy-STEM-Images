"""Mask-derived centroid detection metrics and mask IoU."""

from __future__ import annotations

import numpy as np


def centroid_metrics(pred_np: np.ndarray, gt_np: np.ndarray, distance_threshold: float):
    """Per-patch (precision, recall, F1) from greedy centroid matching.

    Two empty masks score 1.0; exactly one empty mask scores 0.0.
    """
    from scipy.spatial.distance import cdist
    from skimage.measure import label, regionprops

    def cents(m):
        lbl = label(m > 0.5)
        return np.array([p.centroid for p in regionprops(lbl)])

    pred_c, gt_c = cents(pred_np), cents(gt_np)
    if len(pred_c) == 0 and len(gt_c) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_c) == 0 or len(gt_c) == 0:
        return 0.0, 0.0, 0.0
    dists = cdist(pred_c, gt_c)
    matched_gt = set()
    matched_pred = set()
    tp = 0
    for p_idx in range(len(pred_c)):
        g_idx = int(np.argmin(dists[p_idx]))
        if dists[p_idx, g_idx] <= distance_threshold and g_idx not in matched_gt:
            matched_gt.add(g_idx)
            matched_pred.add(p_idx)
            tp += 1
    fp = len(pred_c) - len(matched_pred)
    fn = len(gt_c) - len(matched_gt)
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-6)
    return pr, rc, f1


def iou_np(pred_np: np.ndarray, gt_np: np.ndarray) -> float:
    inter = np.logical_and(pred_np > 0.5, gt_np > 0.5).sum()
    union = np.logical_or(pred_np > 0.5, gt_np > 0.5).sum()
    return float(inter / union) if union > 0 else 1.0
