"""Greedy matching and spacing descriptors for site point sets."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def greedy_match_distances(
    pred_yx: np.ndarray,
    gt_yx: np.ndarray,
    distance_threshold: float,
) -> tuple[np.ndarray, int, int, int]:
    """
    Greedy one-to-one matching (same policy as centroid_match_counts).
    Returns (matched_distances, tp, fp, fn).
    """
    if len(pred_yx) == 0 and len(gt_yx) == 0:
        return np.zeros(0, dtype=np.float64), 0, 0, 0
    if len(pred_yx) == 0:
        return np.zeros(0, dtype=np.float64), 0, 0, len(gt_yx)
    if len(gt_yx) == 0:
        return np.zeros(0, dtype=np.float64), 0, len(pred_yx), 0

    dists = cdist(pred_yx, gt_yx)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched_d: list[float] = []
    for p_idx in range(len(pred_yx)):
        g_idx = int(np.argmin(dists[p_idx]))
        d = float(dists[p_idx, g_idx])
        if d <= distance_threshold and g_idx not in matched_gt:
            matched_gt.add(g_idx)
            matched_pred.add(p_idx)
            matched_d.append(d)
    tp = len(matched_d)
    fp = len(pred_yx) - len(matched_pred)
    fn = len(gt_yx) - len(matched_gt)
    return np.asarray(matched_d, dtype=np.float64), tp, fp, fn


def greedy_match_indices(
    pred_yx: np.ndarray,
    gt_yx: np.ndarray,
    distance_threshold: float,
) -> list[tuple[int, int]]:
    """List of (pred_idx, gt_idx) for matched pairs."""
    if len(pred_yx) == 0 or len(gt_yx) == 0:
        return []
    dists = cdist(pred_yx, gt_yx)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for p_idx in range(len(pred_yx)):
        g_idx = int(np.argmin(dists[p_idx]))
        d = float(dists[p_idx, g_idx])
        if d <= distance_threshold and g_idx not in matched_gt:
            matched_gt.add(g_idx)
            matched_pred.add(p_idx)
            pairs.append((p_idx, g_idx))
    return pairs


def nearest_neighbor_distances(points_yx: np.ndarray) -> np.ndarray:
    """Per-point distance to closest other point; empty -> empty."""
    n = len(points_yx)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    d = cdist(points_yx, points_yx)
    np.fill_diagonal(d, np.inf)
    return np.min(d, axis=1).astype(np.float64)


def k_nearest_neighbor_distances(points_yx: np.ndarray, k: int = 4) -> np.ndarray:
    """
    (N, k) sorted ascending NN distances per point.
    If fewer than k+1 points exist, pads with nan for missing columns.
    """
    n = len(points_yx)
    out = np.full((n, k), np.nan, dtype=np.float64)
    if n <= 1:
        return out
    d = cdist(points_yx, points_yx)
    np.fill_diagonal(d, np.inf)
    for i in range(n):
        row = np.sort(d[i])
        take = min(k, len(row))
        out[i, :take] = row[:take]
    return out


def nn_spacing_errors_matched(
    pred_yx: np.ndarray,
    gt_yx: np.ndarray,
    distance_threshold: float,
) -> np.ndarray:
    """|NN_pred - NN_gt| for each greedy-matched pair."""
    pairs = greedy_match_indices(pred_yx, gt_yx, distance_threshold)
    if not pairs:
        return np.zeros(0, dtype=np.float64)
    nn_p = nearest_neighbor_distances(pred_yx)
    nn_g = nearest_neighbor_distances(gt_yx)
    return np.array([abs(nn_p[p] - nn_g[g]) for p, g in pairs], dtype=np.float64)


