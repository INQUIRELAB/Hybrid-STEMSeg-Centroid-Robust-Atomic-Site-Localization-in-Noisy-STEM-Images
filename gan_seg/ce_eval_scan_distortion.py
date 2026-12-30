"""Controlled scan-distortion sensitivity on independent parent-held-out tests.

STEM image formation is sequential. Scan shear, line jitter and nonuniform
drift can rearrange measured atomic columns even when the image remains
visually clear. This runner applies
three *controlled* scan-distortion models. They are stress tests, not
validated reproductions of a specific microscope.

Distortions (strengths expressed relative to the parent-frame median
nearest-neighbour spacing of archived `xy_COM`):

    1. Affine scan shear
    2. Scan-line jitter
    3. Nonlinear scan distortion (smooth nonuniform drift)

Methodological split, required to avoid conflating two different questions:

    A. Localization in the *observed* image.
       Reference coordinates are transformed with the same map that warps
       the image. Predictions are matched to those observed sites.

    B. Structural effect of the imposed distortion.
       Transformed coordinates are compared with the original lattice.
       This quantity does not depend on the network.

Scoring predictions against the *undistorted* lattice is written only as a
labelled diagnostic, because that mixes localization error with the physical
effect of the distortion.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/scan_distortion/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from gan_seg.ce_eval_parent_holdout_geometry import (
    MATCH_PX,
    MODELS,
    PATCH_SIZE,
    cache_file as geometry_cache_file,
    ckpt_path,
    load_or_build_split,
)
from gan_seg.ce_recalc_structural_errors import coverage_flag, load_nominal_scale
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import nearest_neighbor_distances
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "scan_distortion"
CACHE = OUT / "eval_cache"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]
REGIMES = ("hpo", "matched")
NOISE_SEED = 42
PAD = 48
CENTER = 0.5 * (PATCH_SIZE - 1)
HALF = 0.5 * PATCH_SIZE

# Strengths frozen a priori. Shear is a dimensionless dx/dy coefficient.
# Jitter and nonlinear amplitudes are fractions of parent d_NN.
CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "clean",
        "family": "clean",
        "level": "clean",
        "param": 0.0,
        "label": "Undistorted",
    },
    {
        "name": "shear_mild",
        "family": "shear",
        "level": "mild",
        "param": 0.04,
        "label": "Shear mild",
    },
    {
        "name": "shear_moderate",
        "family": "shear",
        "level": "moderate",
        "param": 0.10,
        "label": "Shear moderate",
    },
    {
        "name": "shear_severe",
        "family": "shear",
        "level": "severe",
        "param": 0.20,
        "label": "Shear severe",
    },
    {
        "name": "jitter_mild",
        "family": "jitter",
        "level": "mild",
        "param": 0.03,
        "label": "Jitter mild",
    },
    {
        "name": "jitter_moderate",
        "family": "jitter",
        "level": "moderate",
        "param": 0.08,
        "label": "Jitter moderate",
    },
    {
        "name": "jitter_severe",
        "family": "jitter",
        "level": "severe",
        "param": 0.15,
        "label": "Jitter severe",
    },
    {
        "name": "nonlinear_mild",
        "family": "nonlinear",
        "level": "mild",
        "param": 0.05,
        "label": "Nonlinear mild",
    },
    {
        "name": "nonlinear_moderate",
        "family": "nonlinear",
        "level": "moderate",
        "param": 0.12,
        "label": "Nonlinear moderate",
    },
    {
        "name": "nonlinear_severe",
        "family": "nonlinear",
        "level": "severe",
        "param": 0.25,
        "label": "Nonlinear severe",
    },
]


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[scan_dist {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _finite(vals: list[float]) -> list[float]:
    return [float(v) for v in vals if np.isfinite(v)]


def _nanmean(vals: list[float]) -> float:
    v = _finite(vals)
    return float(np.mean(v)) if v else float("nan")


def _nanstd(vals: list[float]) -> float:
    v = _finite(vals)
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def _nanmedian(a: np.ndarray) -> float:
    v = np.asarray(a, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def cond_by_name(name: str) -> dict[str, Any]:
    for c in CONDITIONS:
        if c["name"] == name:
            return c
    raise KeyError(name)


def cond_index(name: str) -> int:
    for i, c in enumerate(CONDITIONS):
        if c["name"] == name:
            return i
    raise KeyError(name)


def parent_median_nn(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return float("nan")
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


def load_parents(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, rec in raw.items():
        img, _ = clean_image(rec["main_image"])
        com = np.asarray(rec["xy_COM"], dtype=np.float64)[:, :2]
        out[str(key)] = {
            "img": img,
            "com": com,
            "d0": parent_median_nn(com),
            "h": int(img.shape[0]),
            "w": int(img.shape[1]),
        }
    return out


# ---------------------------------------------------------------------------
# Distortion maps. Coordinates are patch (y, x). Forward: observed = T(original).
# ---------------------------------------------------------------------------

def _as_yx(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return pts.reshape(-1, 2)


def shear_forward(pts: np.ndarray, alpha: float) -> np.ndarray:
    pts = _as_yx(pts)
    if len(pts) == 0:
        return pts
    y = pts[:, 0]
    x = pts[:, 1]
    yp = y
    xp = x + float(alpha) * (y - CENTER)
    return np.stack([yp, xp], axis=1)


def shear_inverse_grid(alpha: float) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float64)
    src_y = yy
    src_x = xx - float(alpha) * (yy - CENTER)
    return src_y, src_x


def make_jitter(n_rows: int, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    delta = rng.normal(0.0, float(sigma_px), size=int(n_rows)).astype(np.float64)
    delta -= float(delta.mean())
    return delta


def jitter_delta_at(y: np.ndarray, delta: np.ndarray, pad: int) -> np.ndarray:
    """Interpolate the row-jitter table. Table index 0 corresponds to y = -pad."""
    y = np.asarray(y, dtype=np.float64)
    idx = y + float(pad)
    grid = np.arange(len(delta), dtype=np.float64)
    return np.interp(idx, grid, delta, left=delta[0], right=delta[-1])


def jitter_forward(pts: np.ndarray, delta: np.ndarray, pad: int) -> np.ndarray:
    pts = _as_yx(pts)
    if len(pts) == 0:
        return pts
    y = pts[:, 0]
    x = pts[:, 1]
    return np.stack([y, x + jitter_delta_at(y, delta, pad)], axis=1)


def jitter_inverse_grid(delta: np.ndarray, pad: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float64)
    src_y = yy
    src_x = xx - jitter_delta_at(yy, delta, pad)
    return src_y, src_x


def nonlinear_displacement(y: np.ndarray, x: np.ndarray, amp: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth nonuniform scan drift. Peak |u| is order `amp` pixels."""
    uy = (np.asarray(y, dtype=np.float64) - CENTER) / HALF
    ux = (np.asarray(x, dtype=np.float64) - CENTER) / HALF
    dx = float(amp) * (uy + 0.35 * uy ** 3)
    dy = 0.45 * float(amp) * (ux * uy)
    return dy, dx


def nonlinear_forward(pts: np.ndarray, amp: float) -> np.ndarray:
    pts = _as_yx(pts)
    if len(pts) == 0:
        return pts
    dy, dx = nonlinear_displacement(pts[:, 0], pts[:, 1], amp)
    return np.stack([pts[:, 0] + dy, pts[:, 1] + dx], axis=1)


def nonlinear_inverse_points(pts_obs: np.ndarray, amp: float, n_iter: int = 8) -> np.ndarray:
    obs = _as_yx(pts_obs)
    if len(obs) == 0:
        return obs
    src = obs.copy()
    for _ in range(int(n_iter)):
        dy, dx = nonlinear_displacement(src[:, 0], src[:, 1], amp)
        src = np.stack([obs[:, 0] - dy, obs[:, 1] - dx], axis=1)
    return src


def nonlinear_inverse_grid(amp: float) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float64)
    src = nonlinear_inverse_points(np.stack([yy.ravel(), xx.ravel()], axis=1), amp)
    return src[:, 0].reshape(PATCH_SIZE, PATCH_SIZE), src[:, 1].reshape(PATCH_SIZE, PATCH_SIZE)


def identity_forward(pts: np.ndarray) -> np.ndarray:
    return _as_yx(pts)


def in_fov(pts: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    pts = _as_yx(pts)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    return (
        (pts[:, 0] >= 0.0)
        & (pts[:, 0] < float(size))
        & (pts[:, 1] >= 0.0)
        & (pts[:, 1] < float(size))
    )


def padded_zscored_crop(
    parent_img: np.ndarray,
    top: int,
    left: int,
    pad: int = PAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (stored-equivalent 256 z-scored patch, padded z-scored context)."""
    patch = parent_img[top : top + PATCH_SIZE, left : left + PATCH_SIZE].astype(np.float64)
    mu = float(patch.mean())
    sd = float(patch.std()) + 1e-6
    padded_parent = np.pad(parent_img.astype(np.float64), pad, mode="reflect")
    win = padded_parent[top : top + PATCH_SIZE + 2 * pad, left : left + PATCH_SIZE + 2 * pad]
    win_z = np.clip((win - mu) / sd, -6.0, 6.0).astype(np.float32)
    patch_z = np.clip((patch - mu) / sd, -6.0, 6.0).astype(np.float32)
    return patch_z, win_z


def com_in_padded_window(
    com: np.ndarray,
    top: int,
    left: int,
    pad: int = PAD,
) -> np.ndarray:
    """Parent COM mapped into patch coordinates; pad sites may lie outside [0, 256)."""
    y = com[:, 0]
    x = com[:, 1]
    inside = (
        (y >= top - pad)
        & (y < top + PATCH_SIZE + pad)
        & (x >= left - pad)
        & (x < left + PATCH_SIZE + pad)
    )
    if not np.any(inside):
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack([y[inside] - top, x[inside] - left], axis=1).astype(np.float64)


def warp_padded(
    win_z: np.ndarray,
    src_y: np.ndarray,
    src_x: np.ndarray,
    pad: int = PAD,
) -> np.ndarray:
    coords = np.stack([src_y + pad, src_x + pad], axis=0)
    out = map_coordinates(win_z, coords, order=1, mode="nearest")
    return np.clip(out, -6.0, 6.0).astype(np.float32)


def build_distortion(
    family: str,
    param: float,
    d0: float,
    patch_index: int,
    cond_name: str,
    pad: int = PAD,
) -> dict[str, Any]:
    """Return forward map, inverse sampling grid, and realized jitter table."""
    if family == "clean":
        yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float64)
        return {
            "forward": identity_forward,
            "src_y": yy,
            "src_x": xx,
            "amp_px": 0.0,
            "sigma_px": 0.0,
            "alpha": 0.0,
        }
    if family == "shear":
        alpha = float(param)
        src_y, src_x = shear_inverse_grid(alpha)
        return {
            "forward": lambda pts, a=alpha: shear_forward(pts, a),
            "src_y": src_y,
            "src_x": src_x,
            "amp_px": abs(alpha) * HALF,
            "sigma_px": 0.0,
            "alpha": alpha,
        }
    if family == "jitter":
        sigma_px = float(param) * float(d0)
        rng = np.random.default_rng(NOISE_SEED + 1000 * int(patch_index) + cond_index(cond_name))
        delta = make_jitter(PATCH_SIZE + 2 * pad, sigma_px, rng)
        src_y, src_x = jitter_inverse_grid(delta, pad)
        return {
            "forward": lambda pts, d=delta, p=pad: jitter_forward(pts, d, p),
            "src_y": src_y,
            "src_x": src_x,
            "amp_px": float(np.max(np.abs(delta))),
            "sigma_px": sigma_px,
            "alpha": 0.0,
            "delta": delta,
        }
    if family == "nonlinear":
        amp = float(param) * float(d0)
        src_y, src_x = nonlinear_inverse_grid(amp)
        return {
            "forward": lambda pts, a=amp: nonlinear_forward(pts, a),
            "src_y": src_y,
            "src_x": src_x,
            "amp_px": amp,
            "sigma_px": 0.0,
            "alpha": 0.0,
        }
    raise ValueError(family)


def transform_sites(
    pts_orig: np.ndarray,
    forward: Callable[[np.ndarray], np.ndarray],
) -> dict[str, np.ndarray]:
    orig = _as_yx(pts_orig)
    trans = forward(orig) if len(orig) else orig
    orig_in = in_fov(orig)
    trans_in = in_fov(trans)
    stay = orig_in & trans_in
    enter = (~orig_in) & trans_in
    leave = orig_in & (~trans_in)
    return {
        "orig": orig,
        "trans": trans,
        "observed": trans[trans_in],
        "stay_orig": orig[stay],
        "stay_trans": trans[stay],
        "n_orig_in_patch": int(orig_in.sum()),
        "n_observed": int(trans_in.sum()),
        "n_stay": int(stay.sum()),
        "n_enter": int(enter.sum()),
        "n_leave": int(leave.sum()),
    }


def roundtrip_error(pack: dict[str, Any], family: str, amp_or_param: float) -> float:
    yy, xx = np.mgrid[8:PATCH_SIZE:24, 8:PATCH_SIZE:24].astype(np.float64)
    pts = np.stack([yy.ravel(), xx.ravel()], axis=1)
    fwd = pack["forward"](pts)
    if family == "clean":
        back = fwd
    elif family == "shear":
        back = np.stack([fwd[:, 0], fwd[:, 1] - pack["alpha"] * (fwd[:, 0] - CENTER)], axis=1)
    elif family == "jitter":
        back = np.stack(
            [fwd[:, 0], fwd[:, 1] - jitter_delta_at(fwd[:, 0], pack["delta"], PAD)],
            axis=1,
        )
    elif family == "nonlinear":
        back = nonlinear_inverse_points(fwd, pack["amp_px"])
    else:
        raise ValueError(family)
    if len(pts) == 0:
        return 0.0
    return float(np.max(np.linalg.norm(back - pts, axis=1)))


def nn_change(orig: np.ndarray, trans: np.ndarray) -> dict[str, float]:
    orig = _as_yx(orig)
    trans = _as_yx(trans)
    if len(orig) < 2 or len(trans) < 2 or len(orig) != len(trans):
        return {
            "nn_orig_median_px": float("nan"),
            "nn_trans_median_px": float("nan"),
            "nn_delta_median_px": float("nan"),
            "nn_rel_median_pct": float("nan"),
            "disp_median_px": float("nan"),
            "disp_p95_px": float("nan"),
        }
    nn0 = nearest_neighbor_distances(orig)
    nn1 = nearest_neighbor_distances(trans)
    disp = np.linalg.norm(trans - orig, axis=1)
    rel = 100.0 * (nn1 - nn0) / np.clip(nn0, 1e-6, None)
    return {
        "nn_orig_median_px": float(np.median(nn0)),
        "nn_trans_median_px": float(np.median(nn1)),
        "nn_delta_median_px": float(np.median(np.abs(nn1 - nn0))),
        "nn_rel_median_pct": float(np.median(rel)),
        "disp_median_px": float(np.median(disp)),
        "disp_p95_px": float(np.quantile(disp, 0.95)),
    }


def geometry_from_points(pred: np.ndarray, gt: np.ndarray, match_px: float) -> dict[str, Any]:
    """Reuse patch-geometry scoring by rasterizing dummy masks only via centroids.

    `eval_patch_geometry` expects a binary mask. Here predictions are already
    centroids, so the same counts/errors are computed directly.
    """
    pred = _as_yx(pred)
    gt = _as_yx(gt)
    n_gt = len(gt)
    n_pred = len(pred)
    from gan_seg.geometry_metrics import greedy_match_indices, k_nearest_neighbor_distances

    pairs = greedy_match_indices(pred, gt, match_px)
    tp = len(pairs)
    fp = n_pred - tp
    fn = n_gt - tp
    empty = np.zeros(0, dtype=np.float64)
    if tp == 0:
        return {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "tp": 0,
            "fp": fp,
            "fn": fn,
            "loc": empty,
            "nn_err": empty,
            "rel_nn_pct": empty,
            "lat_err": empty,
            "loc_sum": 0.0,
        }
    p_idx = np.array([p for p, _ in pairs], dtype=np.int64)
    g_idx = np.array([g for _, g in pairs], dtype=np.int64)
    loc = np.linalg.norm(pred[p_idx] - gt[g_idx], axis=1).astype(np.float64)
    if n_pred >= 2 and n_gt >= 2:
        nn_p = nearest_neighbor_distances(pred)
        nn_g = nearest_neighbor_distances(gt)
        nn_err = np.abs(nn_p[p_idx] - nn_g[g_idx]).astype(np.float64)
        denom = nn_g[g_idx]
        valid_rel = denom > 1e-6
        rel_nn_pct = (100.0 * nn_err[valid_rel] / denom[valid_rel]).astype(np.float64)
        knn_p = k_nearest_neighbor_distances(pred, k=4)
        knn_g = k_nearest_neighbor_distances(gt, k=4)
        diff = np.abs(knn_p[p_idx] - knn_g[g_idx])
        ok = np.isfinite(diff).sum(axis=1) > 0
        lat_err = np.nanmean(diff[ok], axis=1).astype(np.float64) if np.any(ok) else empty
        lat_err = lat_err[np.isfinite(lat_err)] if lat_err.size else lat_err
        nn_err = nn_err[np.isfinite(nn_err)]
    else:
        nn_err = empty
        rel_nn_pct = empty
        lat_err = empty
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "loc": loc,
        "nn_err": nn_err,
        "rel_nn_pct": rel_nn_pct,
        "lat_err": lat_err,
        "loc_sum": float(loc.sum()) if loc.size else 0.0,
    }


def parent_metrics_from_patches(
    plist: list[dict[str, Any]],
    match_px: float,
    d0: float,
) -> dict[str, Any]:
    n_pt = len(plist)
    n_emp = sum(1 for r in plist if r["n_gt"] == 0)
    n_non = n_pt - n_emp
    n_wmatch = sum(1 for r in plist if r["tp"] > 0)
    tp = sum(r["tp"] for r in plist)
    fp = sum(r["fp"] for r in plist)
    fn = sum(r["fn"] for r in plist)
    n_gt = sum(r["n_gt"] for r in plist)
    n_pred = sum(r["n_pred"] for r in plist)
    atom_cov = tp / n_gt if n_gt > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    loc_all = (
        np.concatenate([r["loc"] for r in plist if r["loc"].size > 0])
        if tp > 0
        else np.zeros(0)
    )
    nn_all = (
        np.concatenate([r["nn_err"] for r in plist if r["nn_err"].size > 0])
        if any(r["nn_err"].size > 0 for r in plist)
        else np.zeros(0)
    )
    lat_all = (
        np.concatenate([r["lat_err"] for r in plist if r["lat_err"].size > 0])
        if any(r["lat_err"].size > 0 for r in plist)
        else np.zeros(0)
    )
    loc_imp = (
        (sum(r["loc_sum"] for r in plist) + fn * match_px) / n_gt if n_gt > 0 else float("nan")
    )
    loc_med = _nanmedian(loc_all)
    loc_p95 = float(np.quantile(loc_all, 0.95)) if loc_all.size else float("nan")
    nn_med = _nanmedian(nn_all)
    lat_med = _nanmedian(lat_all)
    return {
        "n_patches_total": n_pt,
        "n_patches_nonempty_gt": n_non,
        "n_patches_empty_gt": n_emp,
        "n_patches_with_match": n_wmatch,
        "n_gt_atoms": n_gt,
        "n_pred_atoms": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "coverage": atom_cov,
        "precision": prec,
        "f1_micro": f1,
        "coverage_flag": coverage_flag(atom_cov),
        "loc_median_px": loc_med,
        "loc_mean_px": float(np.mean(loc_all)) if loc_all.size else float("nan"),
        "loc_p95_px": loc_p95,
        "loc_imputed_6px": loc_imp,
        "nn_median_px": nn_med,
        "lat_median_px": lat_med,
        "loc_median_d_nn": loc_med / d0 if np.isfinite(loc_med) and d0 > 0 else float("nan"),
        "nn_median_d_nn": nn_med / d0 if np.isfinite(nn_med) and d0 > 0 else float("nan"),
    }


def prepare_condition_split(
    parents: dict[str, dict[str, Any]],
    split: dict[str, Any],
    cond: dict[str, Any],
    max_patches: int | None = None,
) -> dict[str, Any]:
    n = split["n"] if max_patches is None else min(split["n"], max_patches)
    imgs: list[np.ndarray] = []
    gt_obs: list[np.ndarray] = []
    gt_orig: list[np.ndarray] = []
    stay_orig: list[np.ndarray] = []
    stay_trans: list[np.ndarray] = []
    audits: list[dict[str, Any]] = []
    max_id = 0.0
    max_rt = 0.0
    for i in range(n):
        parent = split["parents"][i]
        top, left = split["origins"][i]
        rec = parents[parent]
        stored = split["imgs"][i][0].numpy().astype(np.float32)
        patch_z, win_z = padded_zscored_crop(rec["img"], top, left, PAD)
        max_id = max(max_id, float(np.max(np.abs(patch_z - stored))))
        pts = com_in_padded_window(rec["com"], top, left, PAD)
        pack = build_distortion(cond["family"], float(cond["param"]), rec["d0"], i, cond["name"])
        rt = roundtrip_error(pack, cond["family"], float(cond["param"]))
        max_rt = max(max_rt, rt)
        mapped = transform_sites(pts, pack["forward"])
        if cond["family"] == "clean":
            img = stored
        else:
            img = warp_padded(win_z, pack["src_y"], pack["src_x"], PAD)
        imgs.append(img)
        gt_obs.append(mapped["observed"])
        gt_orig.append(np.asarray(split["gt_raw"][i], dtype=np.float64))
        stay_orig.append(mapped["stay_orig"])
        stay_trans.append(mapped["stay_trans"])
        geom = nn_change(mapped["stay_orig"], mapped["stay_trans"])
        audits.append(
            {
                "split_seed": split["seed"],
                "patch_index": i,
                "parent": parent,
                "condition": cond["name"],
                "family": cond["family"],
                "level": cond["level"],
                "param": cond["param"],
                "d0_px": rec["d0"],
                "amp_px": pack["amp_px"],
                "sigma_px": pack["sigma_px"],
                "alpha": pack["alpha"],
                "n_orig_in_patch": mapped["n_orig_in_patch"],
                "n_observed": mapped["n_observed"],
                "n_stay": mapped["n_stay"],
                "n_enter": mapped["n_enter"],
                "n_leave": mapped["n_leave"],
                "roundtrip_max_px": rt,
                **geom,
            }
        )
    return {
        "imgs": imgs,
        "gt_obs": gt_obs,
        "gt_orig": gt_orig,
        "stay_orig": stay_orig,
        "stay_trans": stay_trans,
        "audits": audits,
        "identity_max_absdiff": max_id,
        "roundtrip_max_px": max_rt,
        "n": n,
    }


def infer_images(
    model: torch.nn.Module,
    imgs: list[np.ndarray],
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    preds: list[np.ndarray] = []
    n = len(imgs)
    for start in range(0, n, batch_size):
        batch = [
            torch.from_numpy(im[None, None, ...]).to(dtype=torch.float32)
            for im in imgs[start : start + batch_size]
        ]
        xb = torch.cat(batch, dim=0).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j in range(pb.shape[0]):
            preds.append(pb[j] > 0.5)
    return preds


def score_model_condition(
    split: dict[str, Any],
    prepared: dict[str, Any],
    pred_masks: list[np.ndarray],
    parents: dict[str, dict[str, Any]],
    regime: str,
    seed: int,
    display: str,
    slug: str,
    cond: dict[str, Any],
    match_px: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = prepared["n"]
    by_parent_obs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_parent_orig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    patch_rows: list[dict[str, Any]] = []
    for i in range(n):
        parent = split["parents"][i]
        pred = centroids_from_mask(pred_masks[i].astype(np.float32)).astype(np.float64)
        geom_obs = geometry_from_points(pred, prepared["gt_obs"][i], match_px)
        geom_orig = geometry_from_points(pred, prepared["gt_orig"][i], match_px)
        by_parent_obs[parent].append(geom_obs)
        by_parent_orig[parent].append(geom_orig)
        patch_rows.append(
            {
                "regime": regime,
                "split_seed": seed,
                "model": display,
                "slug": slug,
                "condition": cond["name"],
                "parent_frame": parent,
                "patch_index": i,
                "n_gt_observed": geom_obs["n_gt"],
                "n_pred": geom_obs["n_pred"],
                "tp_observed": geom_obs["tp"],
                "fp_observed": geom_obs["fp"],
                "fn_observed": geom_obs["fn"],
                "tp_undistorted_diagnostic": geom_orig["tp"],
                "n_gt_undistorted": geom_orig["n_gt"],
            }
        )

    parent_rows: list[dict[str, Any]] = []
    for parent in split["test_keys"]:
        d0 = float(parents[parent]["d0"])
        obs = parent_metrics_from_patches(by_parent_obs[parent], match_px, d0)
        orig = parent_metrics_from_patches(by_parent_orig[parent], match_px, d0)
        stay_audits = [
            a
            for a in prepared["audits"]
            if a["parent"] == parent
        ]
        row = {
            "regime": regime,
            "split_seed": seed,
            "model": display,
            "slug": slug,
            "condition": cond["name"],
            "family": cond["family"],
            "level": cond["level"],
            "param": cond["param"],
            "parent_frame": parent,
            "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
            "d0_px": d0,
            "gt_source_observed": "T(archived_xy_COM)",
            "match_px": match_px,
        }
        for k, v in obs.items():
            row[k] = v
        row["diagnostic_undistorted_coverage"] = orig["coverage"]
        row["diagnostic_undistorted_f1"] = orig["f1_micro"]
        row["diagnostic_undistorted_loc_median_px"] = orig["loc_median_px"]
        row["diagnostic_undistorted_loc_imputed_6px"] = orig["loc_imputed_6px"]
        row["distortion_disp_median_px"] = _nanmean([a["disp_median_px"] for a in stay_audits])
        row["distortion_nn_delta_median_px"] = _nanmean(
            [a["nn_delta_median_px"] for a in stay_audits]
        )
        row["distortion_nn_rel_median_pct"] = _nanmean(
            [a["nn_rel_median_pct"] for a in stay_audits]
        )
        row["n_enter_sum"] = int(sum(a["n_enter"] for a in stay_audits))
        row["n_leave_sum"] = int(sum(a["n_leave"] for a in stay_audits))
        parent_rows.append(row)
    return parent_rows, patch_rows


def aggregate_across(parent_rows: list[dict[str, Any]], subset: str) -> list[dict[str, Any]]:
    keys = [
        "coverage",
        "precision",
        "f1_micro",
        "loc_median_px",
        "loc_p95_px",
        "loc_imputed_6px",
        "nn_median_px",
        "lat_median_px",
        "loc_median_d_nn",
        "diagnostic_undistorted_coverage",
        "diagnostic_undistorted_loc_median_px",
        "distortion_disp_median_px",
        "distortion_nn_delta_median_px",
        "distortion_nn_rel_median_pct",
    ]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        if subset == "scale_matched_excl_Sm70" and row["parent_frame"] == ANOMALOUS_PARENT:
            continue
        grouped[(row["regime"], row["model"], row["condition"])].append(row)
    out: list[dict[str, Any]] = []
    for (regime, model, cond), rows in grouped.items():
        rec = {
            "regime": regime,
            "model": model,
            "condition": cond,
            "family": rows[0]["family"],
            "level": rows[0]["level"],
            "param": rows[0]["param"],
            "subset": subset,
            "n_parent_rows": len(rows),
            "n_splits": len({r["split_seed"] for r in rows}),
        }
        for k in keys:
            vals = [float(r[k]) for r in rows]
            rec[f"{k}_mean"] = _nanmean(vals)
            rec[f"{k}_sd"] = _nanstd(vals)
        rec["coverage_flag"] = coverage_flag(
            rec["coverage_mean"] if np.isfinite(rec["coverage_mean"]) else 0.0
        )
        out.append(rec)
    order = {c["name"]: i for i, c in enumerate(CONDITIONS)}
    out.sort(key=lambda r: (r["regime"], order.get(r["condition"], 99), r["model"]))
    return out


def write_protocol() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = """# Controlled scan-distortion sensitivity

## Purpose
STEM acquisition is sequential,
so scan shear, line jitter and nonuniform drift can change measured column
arrangement even when contrast remains visually clear.

These operators are **controlled scan-distortion models**. They are not
validated reproductions of a specific microscope, scan engine or drift trace.

## Distortion models
Coordinates are patch `(y, x)`. Forward map: observed site `p' = T(p)`.
The image is resampled with the inverse map so intensity peaks move with `T`.

| Model | Forward map | Mild | Moderate | Severe |
|---|---|---|---|---|
| Affine scan shear | `x' = x + α (y − y_c)`, `y' = y` | α=0.04 | α=0.10 | α=0.20 |
| Scan-line jitter | `x' = x + δ(y)`, `δ` zero-mean Gaussian | σ=0.03 d_NN | σ=0.08 d_NN | σ=0.15 d_NN |
| Nonlinear scan distortion | `x' = x + A (u + 0.35 u³)`, `y' = y + 0.45 A v u`, `u,v ∈ [-1,1]` | A=0.05 d_NN | A=0.12 d_NN | A=0.25 d_NN |

`d_NN` is the parent-frame median nearest-neighbour spacing of archived `xy_COM`.
`Sm_7_0` therefore receives lattice-relative strengths on its ~2× coarser pixel grid.

Each 256 px test FOV is distorted independently. A 48 px parent-frame context
is used so columns can enter or leave the observed crop. Parent-edge context
uses reflect padding of the cleaned image. Intensities are z-scored with the
original crop mean/std, matching the stored test patches.

## Two different measurements
**A. Localization in the observed image.** Predictions from the distorted patch
are matched to `T(xy_COM)` sites that lie inside the 256 px FOV. Coverage and
localization are reported together.

**B. Structural effect of the imposed distortion.** For columns that start in
the crop and remain inside it, `T(xy_COM)` is compared with the original
lattice (displacement and nearest-neighbour change). This does not use the
network.

Scoring predictions against the undistorted lattice is retained only as a
labelled diagnostic.

## Evaluation population
- Parent-disjoint test parents, seeds 42 / 101 / 202
- HPO winners (primary) and matched-LR baselines (secondary)
- Decode: logits > 0; greedy match at 6 px
- Empty-GT patches excluded from coverage denominators via atom-level counts
- Summaries written with and without `Sm_7_0`

## Artifacts
All outputs live under `scan_distortion/` and do not overwrite prior reports.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def _fmt(v: Any, nd: int = 3) -> str:
    try:
        fv = float(v)
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "NaN"
    except Exception:
        return "NaN"


def write_report(
    across: list[dict[str, Any]],
    audit_summary: dict[str, Any],
    elapsed: float,
    d_nn_val: float,
    scale_pm: float,
) -> None:
    lines = [
        "# Controlled Scan-Distortion Sensitivity",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
        f"elapsed {elapsed:.1f}s",
        "",
        "These results use **controlled scan-distortion models**. They are not "
        "validated reproductions of a specific microscope.",
        "",
        "Localization is scored against reference coordinates transformed with the "
        "same map that warps the image. The structural effect of the imposed "
        "distortion is reported separately by comparing transformed coordinates "
        "with the original lattice.",
        "",
        f"Nominal calibration: `d_NN = {d_nn_val:.4f} px` → **{scale_pm:.4f} pm/px** "
        "(pm values are nominal; raw px and `d_NN` fractions are exact).",
        "",
        "## Transform audit",
        f"- Identity padded-crop vs stored patch max |Δ|: `{audit_summary.get('identity_max_absdiff', float('nan')):.3e}`",
        f"- Coordinate round-trip max error: `{audit_summary.get('roundtrip_max_px', float('nan')):.3e}` px",
        f"- Conditions audited: `{audit_summary.get('n_audit_rows', 0)}` patch-condition rows",
        "",
        "## HPO winners, scale-matched parents (excl. Sm_7_0)",
        "",
        "Primary localization uses transformed `xy_COM`. Distortion-only `|Δ NN|` "
        "is independent of the network.",
        "",
        "| Model | Condition | Coverage | F1 | Loc med (px) | Loc p95 (px) | Imputed MAE | Obs. NN med (px) | Distortion |Δ NN| (px) | Diagnostic loc. vs undistorted (px) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for display, _ in MODELS:
        for cond in CONDITIONS:
            hit = [
                r
                for r in across
                if r["regime"] == "hpo"
                and r["subset"] == "scale_matched_excl_Sm70"
                and r["model"] == display
                and r["condition"] == cond["name"]
            ]
            if not hit:
                continue
            r = hit[0]
            lines.append(
                f"| {display} | `{cond['name']}` | {_fmt(r['coverage_mean'])} | "
                f"{_fmt(r['f1_micro_mean'])} | {_fmt(r['loc_median_px_mean'])} | "
                f"{_fmt(r['loc_p95_px_mean'])} | {_fmt(r['loc_imputed_6px_mean'])} | "
                f"{_fmt(r['nn_median_px_mean'])} | {_fmt(r['distortion_nn_delta_median_px_mean'])} | "
                f"{_fmt(r['diagnostic_undistorted_loc_median_px_mean'])} |"
            )

    lines += [
        "",
        "## How to read the diagnostic column",
        "The last column scores the same predictions against the **undistorted** "
        "lattice. Under shear or drift this number grows even if the network "
        "correctly finds the displaced columns. That growth is the structural "
        "effect of the imposed distortion, not a localization failure.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `transform_audit.csv`",
        "- `parent_level_metrics.csv`",
        "- `across_partition_summary.csv`",
        "- `across_partition_summary_excl_Sm70.csv`",
    ]
    (OUT / "SCAN_DISTORTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match-px", type=float, default=MATCH_PX)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--regimes", type=str, default="hpo,matched")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_protocol()

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    model_filter = {s.strip() for s in args.models.split(",") if s.strip()}
    models = [(d, s) for d, s in MODELS if not model_filter or s in model_filter or d in model_filter]
    conds = list(CONDITIONS)
    max_patches = None
    if args.smoke:
        seeds = seeds[:1]
        models = models[:1]
        regimes = regimes[:1]
        conds = [
            cond_by_name("clean"),
            cond_by_name("shear_moderate"),
            cond_by_name("jitter_moderate"),
            cond_by_name("nonlinear_moderate"),
        ]
        max_patches = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_nn_val, _, scale_pm = load_nominal_scale()
    log(
        f"start device={device} regimes={regimes} seeds={seeds} "
        f"models={[s for _, s in models]} conds={[c['name'] for c in conds]} smoke={args.smoke}"
    )

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    parents = load_parents(raw)
    parent_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    identity_max = 0.0
    roundtrip_max = 0.0

    for seed in seeds:
        split = load_or_build_split(raw, seed)
        prepared_by_cond: dict[str, dict[str, Any]] = {}
        for cond in conds:
            prepared = prepare_condition_split(parents, split, cond, max_patches=max_patches)
            prepared_by_cond[cond["name"]] = prepared
            identity_max = max(identity_max, float(prepared["identity_max_absdiff"]))
            roundtrip_max = max(roundtrip_max, float(prepared["roundtrip_max_px"]))
            for a in prepared["audits"]:
                audit_rows.append(a)
            log(
                f"prepared s{seed} {cond['name']:20s} n={prepared['n']} "
                f"idmax={prepared['identity_max_absdiff']:.3e} "
                f"rtmax={prepared['roundtrip_max_px']:.3e} "
                f"disp_med={_nanmean([a['disp_median_px'] for a in prepared['audits']]):.3f}px"
            )

        n_use = prepared_by_cond[conds[0]["name"]]["n"]
        for regime in regimes:
            for display, slug in models:
                ckpt = ckpt_path(regime, seed, slug)
                if not ckpt.is_file():
                    log(f"WARN missing checkpoint: {ckpt}")
                    continue
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
                log(f"Evaluating {regime} s{seed} {display}")
                for cond in conds:
                    prepared = prepared_by_cond[cond["name"]]
                    cpath = CACHE / f"{regime}_s{seed}_{slug}_{cond['name']}.npz"
                    if cpath.is_file() and not args.smoke:
                        z = np.load(cpath, allow_pickle=True)
                        preds = [np.asarray(p) for p in z["preds"]]
                        if len(preds) != n_use:
                            preds = []
                        else:
                            log(f"  resume cache {cpath.name}")
                    else:
                        preds = []
                    if not preds:
                        if cond["name"] == "clean":
                            gpath = geometry_cache_file(regime, seed, slug, "clean")
                            if gpath.is_file() and max_patches is None:
                                z = np.load(gpath, allow_pickle=True)
                                preds = [np.asarray(p) for p in z["preds"]]
                                log(f"  reuse clean geometry cache {gpath.name}")
                        if not preds:
                            preds = infer_images(model, prepared["imgs"], device, args.batch_size)
                        if not args.smoke:
                            np.savez_compressed(cpath, preds=np.array(preds, dtype=object))
                    pr, pa = score_model_condition(
                        split,
                        prepared,
                        preds,
                        parents,
                        regime,
                        seed,
                        display,
                        slug,
                        cond,
                        args.match_px,
                    )
                    parent_rows.extend(pr)
                    patch_rows.extend(pa)
                    cov = _nanmean([r["coverage"] for r in pr])
                    loc = _nanmean([r["loc_median_px"] for r in pr])
                    log(f"  {display:22s} {cond['name']:20s} cov={cov:.3f} loc={loc:.3f}")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()


    across = aggregate_across(parent_rows, "all_test_parents") + aggregate_across(
        parent_rows, "scale_matched_excl_Sm70"
    )
    write_csv(OUT / "transform_audit.csv", audit_rows)
    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    write_csv(OUT / "patch_level_counts.csv", patch_rows)
    write_csv(OUT / "across_partition_summary.csv", across)
    write_csv(
        OUT / "across_partition_summary_excl_Sm70.csv",
        [r for r in across if r["subset"] == "scale_matched_excl_Sm70"],
    )
    elapsed = time.time() - t0
    audit_summary = {
        "n_audit_rows": len(audit_rows),
        "identity_max_absdiff": identity_max,
        "roundtrip_max_px": roundtrip_max,
    }
    write_report(across, audit_summary, elapsed, d_nn_val, scale_pm)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "controlled_models_not_microscope_reproduction": True,
                "localization_gt": "T(archived_xy_COM) inside observed FOV",
                "structural_effect": "T(xy_COM) vs original lattice on sites that remain in FOV",
                "undistorted_scoring": "diagnostic_only",
                "match_px": args.match_px,
                "pad_px": PAD,
                "noise_seed": NOISE_SEED,
                "median_d_nn_val_px": d_nn_val,
                "nominal_pm_per_px": scale_pm,
                "seeds": seeds,
                "regimes": regimes,
                "conditions": [c["name"] for c in conds],
                "identity_max_absdiff": identity_max,
                "roundtrip_max_px": roundtrip_max,
                "n_parent_rows": len(parent_rows),
                "elapsed_sec": round(elapsed, 2),
                "smoke": bool(args.smoke),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Done in {elapsed:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
