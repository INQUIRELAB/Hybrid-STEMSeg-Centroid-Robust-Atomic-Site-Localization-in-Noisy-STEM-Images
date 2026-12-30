"""Compare neural unit-cell localization with conventional 2-D Gaussian fitting.

This runner builds a conventional workflow:

    STEM patch
      -> bright A-site detection
      -> lattice-guided B-site identification
      -> 2-D Gaussian refinement of both sublattices
      -> unit-cell centre  c = (4 p_A + p_B) / 5

and scores it against the same archived `xy_COM` reference sites, images, noise
draws, matching radius and geometry metrics used for the parent-held-out ML
evaluation. Localization is never reported without coverage.

Hyperparameters are fixed a priori from lattice geometry and are not
tuned on the independent test parents.

A ~1 px offset exists between archived column coordinates and Gaussian
intensity peaks on the stored images. Primary tables therefore use the paper
reference (`xy_COM`). A labelled diagnostic repeats the comparison after
shifting the reference by the parent-level intensity offset estimated from
clean full-frame A-site fits.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/conventional_gaussian/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any


import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

from gan_seg.ce_eval_parent_holdout_geometry import (
    CONDITIONS,
    MATCH_PX,
    MODELS,
    NOISE_SEED,
    PATCH_SIZE,
    cache_file as geometry_cache_file,
    load_or_build_split,
)
from gan_seg.ce_recalc_structural_errors import coverage_flag, load_nominal_scale
from gan_seg.centroid_targets import centers_from_patch_com
from gan_seg.geometry_metrics import (
    greedy_match_indices,
    k_nearest_neighbor_distances,
    nearest_neighbor_distances,
)
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image
from gan_seg.robustness_corruptions import apply_corruption

warnings.filterwarnings("ignore", category=OptimizeWarning)

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "conventional_gaussian"
CACHE = OUT / "eval_cache"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]
REGIME = "hpo"
EVAL_CONDITIONS = [c for c in CONDITIONS if c[0] != "gaussian_2.0"]
OFFSET_SAMPLE = 400


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[conv_gauss {ts}] {msg}", flush=True)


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


def gaussian_iso(
    xy: tuple[np.ndarray, np.ndarray],
    amp: float,
    y0: float,
    x0: float,
    sig: float,
    offset: float,
) -> np.ndarray:
    y, x = xy
    g = offset + amp * np.exp(-((y - y0) ** 2 + (x - x0) ** 2) / (2.0 * sig ** 2))
    return g.ravel()


def fit_gaussian_iso(
    image: np.ndarray,
    yx: np.ndarray,
    win: int,
) -> tuple[np.ndarray, bool]:
    """Local isotropic 2-D Gaussian refinement. Returns (yx, success)."""
    y, x = float(yx[0]), float(yx[1])
    yi, xi = int(round(y)), int(round(x))
    win = int(max(3, win))
    h, w = image.shape
    seed = np.array([y, x], dtype=np.float64)
    if yi - win < 0 or xi - win < 0 or yi + win + 1 > h or xi + win + 1 > w:
        return seed, False
    sub = np.asarray(image[yi - win : yi + win + 1, xi - win : xi + win + 1], dtype=np.float64)
    yy, xx = np.mgrid[yi - win : yi + win + 1, xi - win : xi + win + 1]
    p0 = (
        float(max(sub.max() - np.median(sub), 1e-3)),
        y,
        x,
        max(1.0, 0.30 * win),
        float(np.median(sub)),
    )
    try:
        popt, _ = curve_fit(gaussian_iso, (yy, xx), sub.ravel(), p0=p0, maxfev=220)
    except Exception:
        return seed, False
    fy, fx, sig = float(popt[1]), float(popt[2]), abs(float(popt[3]))
    if (
        popt[0] <= 0
        or np.hypot(fy - y, fx - x) > max(2.2, 0.45 * win)
        or not (0.45 <= sig <= max(6.5, win + 1.0))
    ):
        return seed, False
    return np.array([fy, fx], dtype=np.float64), True


def noise_sigma(image: np.ndarray) -> float:
    hp = image - gaussian_filter(image, 1.0)
    return float(1.4826 * np.median(np.abs(hp - np.median(hp))))


def acf_first_peak(image: np.ndarray) -> tuple[float, bool]:
    """First strong radial autocorrelation peak in the plausible A-A range."""
    x = np.asarray(image, dtype=np.float64)
    x = x - float(x.mean())
    spec = np.fft.rfft2(x)
    ac = np.fft.fftshift(np.fft.irfft2(spec * np.conj(spec), s=x.shape))
    cy, cx = np.array(ac.shape) // 2
    ac = ac.copy()
    ac[cy - 2 : cy + 3, cx - 2 : cx + 3] = 0.0
    yy, xx = np.mgrid[: ac.shape[0], : ac.shape[1]]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = int(min(cy, cx, 70))
    bins = np.arange(4, rmax)
    if bins.size == 0:
        return 25.0, False
    prof = np.array(
        [float(ac[(rr >= r - 0.5) & (rr < r + 0.5)].mean()) for r in bins],
        dtype=np.float64,
    )
    mx = float(np.max(prof)) if prof.size else 0.0
    for i in range(2, len(prof) - 2):
        if (
            prof[i] > prof[i - 1]
            and prof[i] >= prof[i + 1]
            and prof[i] > 0.18 * mx
            and 8.0 <= float(bins[i]) <= 36.0
        ):
            return float(bins[i]), True
    mask = (bins >= 8) & (bins <= 36)
    if np.any(mask):
        return float(bins[mask][int(np.argmax(prof[mask]))]), False
    return 25.0, False


def filter_lattice_a(points: np.ndarray, dnn: float) -> np.ndarray:
    if len(points) < 4:
        return points
    tree = cKDTree(points)
    k = min(5, len(points))
    dist, _ = tree.query(points, k=k)
    nn = dist[:, 1]
    n_nb = np.sum((dist[:, 1:] > 0.70 * dnn) & (dist[:, 1:] < 1.35 * dnn), axis=1)
    keep = (nn > 0.70 * dnn) & (nn < 1.35 * dnn) & (n_nb >= 2)
    return points[keep]


def lattice_b_candidates(a_pts: np.ndarray, dnn: float) -> np.ndarray:
    """Predict B-sites as centres of A-site squares."""
    if len(a_pts) < 4:
        return np.zeros((0, 2), dtype=np.float64)
    tree = cKDTree(a_pts)
    k = min(8, len(a_pts))
    dist, idx = tree.query(a_pts, k=k)
    cands: list[np.ndarray] = []
    for i, p in enumerate(a_pts):
        nbrs = [
            a_pts[idx[i, j]]
            for j in range(1, k)
            if 0.72 * dnn < float(dist[i, j]) < 1.32 * dnn
        ]
        if len(nbrs) < 2:
            continue
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                v1 = nbrs[a] - p
                v2 = nbrs[b] - p
                n1 = float(np.linalg.norm(v1))
                n2 = float(np.linalg.norm(v2))
                if abs(float(np.dot(v1, v2) / (n1 * n2 + 1e-9))) > 0.38:
                    continue
                fourth = p + v1 + v2
                df, jf = tree.query(fourth)
                if float(df) > 0.35 * dnn:
                    continue
                corners = np.vstack([p, nbrs[a], nbrs[b], a_pts[int(jf)]])
                cands.append(corners.mean(axis=0))
    if not cands:
        return np.zeros((0, 2), dtype=np.float64)
    cand = np.asarray(cands, dtype=np.float64)
    keep: list[np.ndarray] = []
    used = np.zeros(len(cand), dtype=bool)
    tree_c = cKDTree(cand)
    rad = max(2.0, 0.20 * dnn)
    for i, c in enumerate(cand):
        if used[i]:
            continue
        ix = tree_c.query_ball_point(c, rad)
        used[ix] = True
        keep.append(cand[ix].mean(axis=0))
    return np.asarray(keep, dtype=np.float64)


def reconstruct_com(a_pts: np.ndarray, b_pts: np.ndarray, dnn: float, shape: tuple[int, int]) -> np.ndarray:
    """c = (4 p_A + p_B) / 5, with p_A the mean of the 4 A-sites around each B."""
    if len(a_pts) < 4 or len(b_pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    tree = cKDTree(a_pts)
    coms: list[np.ndarray] = []
    h, w = shape
    for b in b_pts:
        dist, idx = tree.query(b, k=4)
        if float(np.max(dist)) > 0.95 * dnn:
            continue
        if float(np.linalg.norm((a_pts[idx] - b).mean(axis=0))) > 0.25 * dnn:
            continue
        p_a = a_pts[idx].mean(axis=0)
        c = (4.0 * p_a + b) / 5.0
        if 0.0 <= c[0] < h and 0.0 <= c[1] < w:
            coms.append(c)
    return np.asarray(coms, dtype=np.float64) if coms else np.zeros((0, 2), dtype=np.float64)


def detect_a_sites(
    image: np.ndarray,
    dnn: float,
    percentile: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    nsig = noise_sigma(image)
    smooth = 0.55 + 0.65 * max(0.0, nsig - 0.25)
    sm = gaussian_filter(image, smooth)
    min_dist = max(4, int(round(0.72 * dnn)))
    med = float(np.median(sm))
    mad = float(1.4826 * np.median(np.abs(sm - med)) + 1e-6)
    thr = max(float(np.percentile(sm, percentile)), med + 1.2 * mad)
    peaks = peak_local_max(
        sm,
        min_distance=min_dist,
        threshold_abs=thr,
        exclude_border=1,
    ).astype(np.float64)
    return peaks, sm, nsig


def conventional_localize(image: np.ndarray) -> dict[str, Any]:
    """Image-only conventional workflow. No archived coordinates are used."""
    dnn, acf_ok = acf_first_peak(image)
    a0, sm, nsig = detect_a_sites(image, dnn, percentile=78.0)
    if len(a0) >= 4:
        dnn_det = float(np.median(cKDTree(a0).query(a0, k=2)[0][:, 1]))
        if 8.0 <= dnn_det <= 40.0:
            dnn = dnn_det
    a0 = filter_lattice_a(a0, dnn)
    if len(a0) < 12:
        a1, sm, nsig = detect_a_sites(image, dnn, percentile=70.0)
        if len(a1) >= 4:
            dnn_det = float(np.median(cKDTree(a1).query(a1, k=2)[0][:, 1]))
            if 8.0 <= dnn_det <= 40.0:
                dnn = dnn_det
        a1 = filter_lattice_a(a1, dnn)
        if len(a1) > len(a0):
            a0 = a1

    win_a = max(3, int(round(0.22 * dnn)))
    win_b = max(3, int(round(0.18 * dnn)))
    a_ref: list[np.ndarray] = []
    n_fit_a = 0
    for p in a0:
        fit, ok = fit_gaussian_iso(image, p, win_a)
        a_ref.append(fit if ok else p)
        n_fit_a += int(ok)
    a_pts = np.asarray(a_ref, dtype=np.float64) if a_ref else np.zeros((0, 2), dtype=np.float64)
    if len(a_pts):
        a_pts = filter_lattice_a(a_pts, dnn)

    b_seeds = lattice_b_candidates(a_pts, dnn)
    b_ref: list[np.ndarray] = []
    n_fit_b = 0
    search_r = max(2, int(round(0.18 * dnn)))
    h, w = image.shape
    for p in b_seeds:
        seed = np.asarray(p, dtype=np.float64)
        yi, xi = int(round(seed[0])), int(round(seed[1]))
        if search_r <= yi < h - search_r and search_r <= xi < w - search_r:
            sub = sm[yi - search_r : yi + search_r + 1, xi - search_r : xi + search_r + 1]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            seed = np.array([yi - search_r + dy, xi - search_r + dx], dtype=np.float64)
        fit, ok = fit_gaussian_iso(image, seed, win_b)
        b_ref.append(fit if ok else seed)
        n_fit_b += int(ok)
    b_pts = np.asarray(b_ref, dtype=np.float64) if b_ref else np.zeros((0, 2), dtype=np.float64)
    com = reconstruct_com(a_pts, b_pts, dnn, image.shape)
    return {
        "A": a_pts,
        "B": b_pts,
        "COM": com,
        "dnn": float(dnn),
        "noise_sigma": float(nsig),
        "acf_ok": bool(acf_ok),
        "n_fit_a": int(n_fit_a),
        "n_fit_b": int(n_fit_b),
        "n_a_seed": int(len(a0)),
        "n_b_seed": int(len(b_seeds)),
    }


def oracle_gaussian_localize(
    image: np.ndarray,
    a_gt: np.ndarray,
    b_gt: np.ndarray,
    dnn: float,
) -> dict[str, Any]:
    """Diagnostic: refine archived in-patch columns, then reconstruct COM."""
    win_a = max(3, int(round(0.22 * dnn)))
    win_b = max(3, int(round(0.18 * dnn)))
    search_r = max(2, int(round(0.18 * dnn)))
    sm = gaussian_filter(image, 0.6)
    h, w = image.shape
    a_ref = []
    b_ref = []
    n_fit_a = 0
    n_fit_b = 0

    def _snap(seed: np.ndarray) -> np.ndarray:
        yi, xi = int(round(float(seed[0]))), int(round(float(seed[1])))
        if search_r <= yi < h - search_r and search_r <= xi < w - search_r:
            sub = sm[yi - search_r : yi + search_r + 1, xi - search_r : xi + search_r + 1]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            return np.array([yi - search_r + dy, xi - search_r + dx], dtype=np.float64)
        return np.asarray(seed, dtype=np.float64)

    for p in a_gt:
        seed = _snap(p)
        fit, ok = fit_gaussian_iso(image, seed, win_a)
        a_ref.append(fit if ok else seed)
        n_fit_a += int(ok)
    for p in b_gt:
        seed = _snap(p)
        fit, ok = fit_gaussian_iso(image, seed, win_b)
        b_ref.append(fit if ok else seed)
        n_fit_b += int(ok)
    a_pts = np.asarray(a_ref, dtype=np.float64) if a_ref else np.zeros((0, 2), dtype=np.float64)
    b_pts = np.asarray(b_ref, dtype=np.float64) if b_ref else np.zeros((0, 2), dtype=np.float64)
    com = reconstruct_com(a_pts, b_pts, dnn, image.shape)
    return {
        "A": a_pts,
        "B": b_pts,
        "COM": com,
        "n_fit_a": n_fit_a,
        "n_fit_b": n_fit_b,
    }


def eval_points_geometry(
    pred_yx: np.ndarray,
    gt_yx: np.ndarray,
    match_px: float = MATCH_PX,
) -> dict[str, Any]:
    pred_yx = np.asarray(pred_yx, dtype=np.float64).reshape(-1, 2)
    gt_yx = np.asarray(gt_yx, dtype=np.float64).reshape(-1, 2)
    n_gt = len(gt_yx)
    n_pred = len(pred_yx)
    pairs = greedy_match_indices(pred_yx, gt_yx, match_px)
    tp = len(pairs)
    fp = n_pred - tp
    fn = n_gt - tp
    if tp == 0:
        empty = np.zeros(0, dtype=np.float64)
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
    loc = np.linalg.norm(pred_yx[p_idx] - gt_yx[g_idx], axis=1).astype(np.float64)
    if n_pred >= 2 and n_gt >= 2:
        nn_p = nearest_neighbor_distances(pred_yx)
        nn_g = nearest_neighbor_distances(gt_yx)
        nn_err = np.abs(nn_p[p_idx] - nn_g[g_idx]).astype(np.float64)
        denom = nn_g[g_idx]
        valid_rel = denom > 1e-6
        rel_nn_pct = (100.0 * nn_err[valid_rel] / denom[valid_rel]).astype(np.float64)
        knn_p = k_nearest_neighbor_distances(pred_yx, k=4)
        knn_g = k_nearest_neighbor_distances(gt_yx, k=4)
        diff = np.abs(knn_p[p_idx] - knn_g[g_idx])
        ok = np.isfinite(diff).sum(axis=1) > 0
        lat_err = np.nanmean(diff[ok], axis=1).astype(np.float64) if np.any(ok) else np.zeros(0)
    else:
        nn_err = np.zeros(0, dtype=np.float64)
        rel_nn_pct = np.zeros(0, dtype=np.float64)
        lat_err = np.zeros(0, dtype=np.float64)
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
        "loc_sum": float(np.sum(loc)),
    }


def parent_metrics_from_patches(
    plist: list[dict[str, Any]],
    match_px: float,
) -> dict[str, Any]:
    n_gt = sum(r["n_gt"] for r in plist)
    n_pred = sum(r["n_pred"] for r in plist)
    tp = sum(r["tp"] for r in plist)
    fp = sum(r["fp"] for r in plist)
    fn = sum(r["fn"] for r in plist)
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
    rec = tp / n_gt if n_gt > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    loc_imp = (sum(r["loc_sum"] for r in plist) + fn * match_px) / n_gt if n_gt > 0 else float("nan")
    return {
        "n_patches": len(plist),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "coverage": rec,
        "f1_micro": f1,
        "coverage_flag": coverage_flag(rec if np.isfinite(rec) else 0.0),
        "loc_median_px": float(np.median(loc_all)) if loc_all.size else float("nan"),
        "loc_mean_px": float(np.mean(loc_all)) if loc_all.size else float("nan"),
        "loc_p95_px": float(np.quantile(loc_all, 0.95)) if loc_all.size else float("nan"),
        "nn_median_px": float(np.median(nn_all)) if nn_all.size else float("nan"),
        "nn_p95_px": float(np.quantile(nn_all, 0.95)) if nn_all.size else float("nan"),
        "loc_imputed_6px": loc_imp,
        "n_matched": int(loc_all.size),
    }


def apply_eval_noise(img_chw: torch.Tensor, patch_index: int, cond_name: str, corr: str, sev: float) -> np.ndarray:
    c_idx = next(i for i, (name, *_) in enumerate(CONDITIONS) if name == cond_name)
    x = img_chw.unsqueeze(0)
    if corr != "clean":
        t_rng = torch.Generator(device="cpu")
        t_rng.manual_seed(NOISE_SEED + 1000 * patch_index + c_idx)
        n_rng = np.random.default_rng(NOISE_SEED + 1000 * patch_index + c_idx)
        x = apply_corruption(x, corr, sev, t_rng, n_rng)
    return x[0, 0].detach().cpu().numpy().astype(np.float32)


def map_columns(raw: dict[str, Any], parent: str, top: int, left: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atm = np.asarray(raw[parent]["xy_atms"], dtype=np.float64)
    com = np.asarray(raw[parent]["xy_COM"], dtype=np.float64)[:, :2]
    a = centers_from_patch_com(atm[atm[:, 2] == 1, :2], top, left, PATCH_SIZE, PATCH_SIZE)
    b = centers_from_patch_com(atm[atm[:, 2] == 0, :2], top, left, PATCH_SIZE, PATCH_SIZE)
    c = centers_from_patch_com(com, top, left, PATCH_SIZE, PATCH_SIZE)
    return (
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(c, dtype=np.float64),
    )


def complete_neighborhood_mask(
    raw: dict[str, Any],
    parent: str,
    top: int,
    left: int,
    gt_com: np.ndarray,
) -> np.ndarray:
    """True when the archived 4 A + 1 B columns of a GT cell lie inside the patch."""
    if len(gt_com) == 0:
        return np.zeros(0, dtype=bool)
    rec = raw[parent]
    com_full = np.asarray(rec["xy_COM"], dtype=np.float64)[:, :2]
    atm = np.asarray(rec["xy_atms"], dtype=np.float64)
    a_full = atm[atm[:, 2] == 1, :2]
    b_full = atm[atm[:, 2] == 0, :2]
    tree_com = cKDTree(com_full)
    tree_a = cKDTree(a_full)
    tree_b = cKDTree(b_full)
    flags = np.zeros(len(gt_com), dtype=bool)
    for i, c in enumerate(gt_com):
        _, ic = tree_com.query(c + np.array([top, left], dtype=np.float64))
        cref = com_full[int(ic)]
        _, ib = tree_b.query(cref)
        _, ia = tree_a.query(cref, k=4)
        cols = np.vstack([b_full[int(ib)], a_full[np.atleast_1d(ia)]])
        inside = (
            (cols[:, 0] >= top)
            & (cols[:, 0] < top + PATCH_SIZE)
            & (cols[:, 1] >= left)
            & (cols[:, 1] < left + PATCH_SIZE)
        )
        flags[i] = bool(np.all(inside))
    return flags


def estimate_parent_offsets(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for key in sorted(raw.keys()):
        img, _ = clean_image(raw[key]["main_image"])
        img = np.asarray(img, dtype=np.float64)
        atm = np.asarray(raw[key]["xy_atms"], dtype=np.float64)
        a_pts = atm[atm[:, 2] == 1, :2]
        n = min(OFFSET_SAMPLE, len(a_pts))
        choose = rng.choice(len(a_pts), size=n, replace=False)
        deltas = []
        n_ok = 0
        dnn = float(np.median(cKDTree(a_pts).query(a_pts, k=2)[0][:, 1]))
        win = max(3, int(round(0.22 * dnn)))
        for idx in choose:
            fit, ok = fit_gaussian_iso(img, a_pts[idx], win)
            if ok:
                deltas.append(fit - a_pts[idx])
                n_ok += 1
        if deltas:
            delta = np.median(np.asarray(deltas, dtype=np.float64), axis=0)
            mad = float(np.median(np.linalg.norm(np.asarray(deltas) - delta, axis=1)))
        else:
            delta = np.array([np.nan, np.nan])
            mad = float("nan")
        rows.append(
            {
                "parent": key,
                "n_sampled": n,
                "n_fit_ok": n_ok,
                "offset_y_px": float(delta[0]),
                "offset_x_px": float(delta[1]),
                "offset_norm_px": float(np.linalg.norm(delta)) if np.all(np.isfinite(delta)) else float("nan"),
                "fit_residual_mad_px": mad,
                "a_nn_px": dnn,
                "is_anomalous_sm70": key == ANOMALOUS_PARENT,
            }
        )
        log(
            f"offset {key}: dy={delta[0]:.3f} dx={delta[1]:.3f} "
            f"|d|={np.linalg.norm(delta):.3f} n_ok={n_ok}/{n}"
        )
    return rows


def cache_path(seed: int, cond_name: str) -> Path:
    return CACHE / f"s{seed}_{cond_name}.npz"


def run_conventional_split(
    raw: dict[str, Any],
    split: dict[str, Any],
    cond_name: str,
    corr: str,
    sev: float,
    max_patches: int | None = None,
) -> dict[str, Any]:
    path = cache_path(split["seed"], cond_name)
    n = split["n"] if max_patches is None else min(split["n"], max_patches)
    if path.is_file() and max_patches is None:
        z = np.load(path, allow_pickle=True)
        log(f"resume cache {path.name}")
        return {k: z[k] for k in z.files}

    com_pred: list[np.ndarray] = []
    com_oracle: list[np.ndarray] = []
    a_pred: list[np.ndarray] = []
    b_pred: list[np.ndarray] = []
    meta_rows = []
    t0 = time.time()
    for i in range(n):
        image = apply_eval_noise(split["imgs"][i], i, cond_name, corr, sev)
        parent = split["parents"][i]
        top, left = split["origins"][i]
        a_gt, b_gt, _ = map_columns(raw, parent, top, left)
        conv = conventional_localize(image)
        dnn = float(conv["dnn"]) if np.isfinite(conv["dnn"]) else 25.0
        ora = oracle_gaussian_localize(image, a_gt, b_gt, dnn)
        com_pred.append(np.asarray(conv["COM"], dtype=np.float64))
        com_oracle.append(np.asarray(ora["COM"], dtype=np.float64))
        a_pred.append(np.asarray(conv["A"], dtype=np.float64))
        b_pred.append(np.asarray(conv["B"], dtype=np.float64))
        meta_rows.append(
            {
                "dnn": conv["dnn"],
                "n_a": len(conv["A"]),
                "n_b": len(conv["B"]),
                "n_com": len(conv["COM"]),
                "n_fit_a": conv["n_fit_a"],
                "n_fit_b": conv["n_fit_b"],
            }
        )
        if (i + 1) % 50 == 0 or i + 1 == n:
            log(
                f"  conventional s{split['seed']} {cond_name} {i+1}/{n} "
                f"({(time.time()-t0)/(i+1):.3f}s/patch)"
            )
    payload = {
        "com_pred": np.array(com_pred, dtype=object),
        "com_oracle": np.array(com_oracle, dtype=object),
        "a_pred": np.array(a_pred, dtype=object),
        "b_pred": np.array(b_pred, dtype=object),
        "dnn": np.asarray([r["dnn"] for r in meta_rows], dtype=np.float64),
        "n_a": np.asarray([r["n_a"] for r in meta_rows], dtype=np.int32),
        "n_b": np.asarray([r["n_b"] for r in meta_rows], dtype=np.int32),
        "n_com": np.asarray([r["n_com"] for r in meta_rows], dtype=np.int32),
    }
    if max_patches is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **payload)
    return payload


def score_method_on_split(
    raw: dict[str, Any],
    split: dict[str, Any],
    pred_list: list[np.ndarray],
    offsets: dict[str, np.ndarray],
    method: str,
    seed: int,
    cond_name: str,
    cond_label: str,
    sev: float,
    n_use: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_parent_complete: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_parent_int: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for i in range(n_use):
        parent = split["parents"][i]
        top, left = split["origins"][i]
        gt = np.asarray(split["gt_raw"][i], dtype=np.float64)
        pred = np.asarray(pred_list[i], dtype=np.float64).reshape(-1, 2)
        geom = eval_points_geometry(pred, gt, MATCH_PX)
        offset = offsets.get(parent, np.zeros(2, dtype=np.float64))
        gt_int = gt + offset if len(gt) else gt
        geom_int = eval_points_geometry(pred, gt_int, MATCH_PX)
        complete = complete_neighborhood_mask(raw, parent, top, left, gt)
        if len(gt) and np.any(complete):
            gt_c = gt[complete]
            geom_c = eval_points_geometry(pred, gt_c, MATCH_PX)
        else:
            geom_c = eval_points_geometry(pred, np.zeros((0, 2)), MATCH_PX)
            geom_c["n_gt"] = 0
            geom_c["fn"] = 0
        by_parent[parent].append(geom)
        by_parent_int[parent].append(geom_int)
        by_parent_complete[parent].append(geom_c)
        patch_rows.append(
            {
                "method": method,
                "split_seed": seed,
                "condition": cond_name,
                "parent_frame": parent,
                "patch_index": i,
                "n_gt": geom["n_gt"],
                "n_pred": geom["n_pred"],
                "tp": geom["tp"],
                "fp": geom["fp"],
                "fn": geom["fn"],
                "n_complete_gt": int(np.sum(complete)) if len(complete) else 0,
                "loc_median_px": float(np.median(geom["loc"])) if geom["loc"].size else float("nan"),
            }
        )

    for parent, plist in by_parent.items():
        metrics = parent_metrics_from_patches(plist, MATCH_PX)
        metrics_int = parent_metrics_from_patches(by_parent_int[parent], MATCH_PX)
        metrics_c = parent_metrics_from_patches(by_parent_complete[parent], MATCH_PX)
        row = {
            "method": method,
            "regime": REGIME if method not in {"conventional_gaussian", "oracle_gaussian"} else "conventional",
            "split_seed": seed,
            "condition": cond_name,
            "condition_label": cond_label,
            "severity": sev,
            "parent_frame": parent,
            "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
            "gt_source": "archived_xy_COM",
            "match_px": MATCH_PX,
        }
        row.update(metrics)
        row["intensity_coverage"] = metrics_int["coverage"]
        row["intensity_f1_micro"] = metrics_int["f1_micro"]
        row["intensity_loc_median_px"] = metrics_int["loc_median_px"]
        row["intensity_loc_p95_px"] = metrics_int["loc_p95_px"]
        row["intensity_loc_imputed_6px"] = metrics_int["loc_imputed_6px"]
        row["complete_n_gt"] = metrics_c["n_gt"]
        row["complete_coverage"] = metrics_c["coverage"]
        row["complete_f1_micro"] = metrics_c["f1_micro"]
        row["complete_loc_median_px"] = metrics_c["loc_median_px"]
        parent_rows.append(row)
    return parent_rows, patch_rows


def aggregate_across(parent_rows: list[dict[str, Any]], subset: str) -> list[dict[str, Any]]:
    keys = [
        "coverage",
        "precision",
        "f1_micro",
        "loc_median_px",
        "loc_p95_px",
        "nn_median_px",
        "loc_imputed_6px",
        "intensity_coverage",
        "intensity_loc_median_px",
        "intensity_loc_p95_px",
        "complete_coverage",
        "complete_loc_median_px",
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        if subset == "scale_matched_excl_Sm70" and row["parent_frame"] == ANOMALOUS_PARENT:
            continue
        grouped[(row["method"], row["condition"])].append(row)
    out = []
    for (method, cond), rows in grouped.items():
        rec = {
            "method": method,
            "condition": cond,
            "subset": subset,
            "n_parent_rows": len(rows),
            "n_splits": len({r["split_seed"] for r in rows}),
        }
        for k in keys:
            vals = [float(r[k]) for r in rows]
            rec[f"{k}_mean"] = _nanmean(vals)
            rec[f"{k}_sd"] = _nanstd(vals)
        rec["coverage_flag"] = coverage_flag(rec["coverage_mean"] if np.isfinite(rec["coverage_mean"]) else 0.0)
        out.append(rec)
    out.sort(key=lambda r: (r["condition"], r["method"]))
    return out


def write_protocol() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = """# Conventional Gaussian localization vs ML unit-cell centres

## Question
Why use a segmentation network instead of conventional atomic-column fitting?

## Workflows
ML:
STEM patch -> segmentation network -> connected-component centroids -> cell-centre coordinates

Conventional:
STEM patch -> A-site detection -> lattice-guided B-site identification ->
2-D Gaussian refinement -> `c = (4 p_A + p_B) / 5`

`p_A` is the mean of the four A-site columns around a B-site. This is the
verified identity `xy_COM = (4 PCOM + NCOM) / 5`.

## Conventional procedure
The implemented
procedure is the standard perovskite STEM sequence:

1. Estimate A-A spacing from the first strong radial autocorrelation peak.
2. Detect bright A-site peaks with a lattice-scaled minimum distance.
3. Keep lattice-consistent A-sites and refine each with a local isotropic
   2-D Gaussian (same local-window Gaussian family as AtomAI `peak_refinement`).
4. Predict B-sites at the centres of A-site squares.
5. Snap each B candidate to a nearby local maximum and refine with a 2-D Gaussian.
6. Reconstruct the unit-cell centre from the verified 5-atom definition.

No archived coordinates are used by the deployable conventional method.
Hyperparameters are fixed from lattice geometry and are not tuned on test parents.

## Fair comparison
- Same independent parent-held-out test patches, seeds 42 / 101 / 202
- Same z-scored images and Gaussian noise draws as the geometry evaluation
- Conditions: clean and Gaussian sigma = 0.3, 0.6, 1.0, 1.5
- Same archived `xy_COM` reference sites
- Same 6 px greedy matching
- Report coverage / recall together with localization error
- Cutoff-imputed MAE imputes each miss at 6 px
- `Sm_7_0` is reported included and excluded

## Diagnostics
- Oracle Gaussian: archived in-patch A/B seeds, then the same refinement and
  COM reconstruction. This isolates fitting error from detection error.
- Complete-neighbourhood subset: GT cells whose 4 A + 1 B columns all lie
  inside the crop. Conventional reconstruction cannot recover a cell whose
  supporting columns were cropped away.
- Intensity-offset reference: archived coordinates shifted by the parent
  median offset between clean-image Gaussian A-site peaks and archived A-sites.
  Primary reporting remains the paper reference.

## What this comparison does not claim
The experiment does not require ML to win in every regime. If conventional
fitting is preferable under clean or mild-noise conditions, that result is
retained and interpreted in the measurement-reliability framing.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def _fmt(v: Any, nd: int = 3) -> str:
    try:
        fv = float(v)
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "NA"
    except Exception:
        return "NA"


def write_report(
    across: list[dict[str, Any]],
    offset_rows: list[dict[str, Any]],
    elapsed: float,
) -> None:
    lines = [
        "# Conventional Gaussian fitting vs machine-learning unit-cell localization",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "This comparison asks whether conventional atomic-column fitting already",
        "recovers the unit-cell measurement, or whether the segmentation models",
        "change localization and coverage. Both workflows are scored on the same",
        "independent parent-held-out patches, noise draws, archived `xy_COM`",
        "sites and 6 px matching radius.",
        "",
        "The conventional cell centre is reconstructed with the verified identity",
        "`c = (4 p_A + p_B) / 5`. Coverage is reported with localization; missed",
        "sites are not dropped from the primary error summaries.",
        "",
        "## Archived coordinates vs Gaussian intensity peaks",
        "Clean-image 2-D Gaussian fits of A-site columns sit systematically away",
        "from the archived column coordinates. Primary tables keep the paper",
        "reference. Intensity-shifted diagnostics are labelled as such.",
        "",
        "| Parent | Offset dy (px) | Offset dx (px) | Offset norm (px) | Fit residual MAD (px) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in offset_rows:
        lines.append(
            f"| {r['parent']} | {_fmt(r['offset_y_px'])} | {_fmt(r['offset_x_px'])} | "
            f"{_fmt(r['offset_norm_px'])} | {_fmt(r['fit_residual_mad_px'])} |"
        )

    def table(subset: str, title: str, loc_key: str, cov_key: str, imp_key: str) -> None:
        lines.extend(["", f"## {title}", ""])
        lines.append(
            "| Method | Condition | Coverage | Precision | F1 | Loc median (px) | "
            "Loc p95 (px) | Imputed MAE (px) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        methods = ["conventional_gaussian", "oracle_gaussian"] + [d for d, _ in MODELS]
        for cond, *_rest, label in EVAL_CONDITIONS:
            for method in methods:
                hit = [
                    r
                    for r in across
                    if r["subset"] == subset and r["method"] == method and r["condition"] == cond
                ]
                if not hit:
                    continue
                r = hit[0]
                lines.append(
                    f"| {method} | {label} | {_fmt(r[cov_key])} | {_fmt(r['precision_mean'])} | "
                    f"{_fmt(r['f1_micro_mean'])} | {_fmt(r[loc_key])} | {_fmt(r['loc_p95_px_mean'])} | "
                    f"{_fmt(r[imp_key])} |"
                )

    table(
        "all_test_parents",
        "Primary comparison against archived `xy_COM`",
        "loc_median_px_mean",
        "coverage_mean",
        "loc_imputed_6px_mean",
    )
    table(
        "scale_matched_excl_Sm70",
        "Primary comparison excluding `Sm_7_0`",
        "loc_median_px_mean",
        "coverage_mean",
        "loc_imputed_6px_mean",
    )
    lines.extend(
        [
            "",
            "## Intensity-shifted diagnostic",
            "The same predictions are re-scored after adding the parent intensity",
            "offset to archived `xy_COM`. This diagnostic is not a replacement for",
            "the paper reference.",
            "",
            "| Method | Condition | Intensity coverage | Intensity loc median (px) | Intensity loc p95 (px) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    methods = ["conventional_gaussian", "oracle_gaussian"] + [d for d, _ in MODELS]
    for cond, *_rest, label in EVAL_CONDITIONS:
        for method in methods:
            hit = [
                r
                for r in across
                if r["subset"] == "all_test_parents" and r["method"] == method and r["condition"] == cond
            ]
            if not hit:
                continue
            r = hit[0]
            lines.append(
                f"| {method} | {label} | {_fmt(r['intensity_coverage_mean'])} | "
                f"{_fmt(r['intensity_loc_median_px_mean'])} | {_fmt(r['intensity_loc_p95_px_mean'])} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation notes",
            "- Conventional fitting can be more precise on successfully reconstructed",
            "  clean cells and still lose on coverage, especially near crop borders",
            "  where one or more supporting columns are missing.",
            "- Oracle Gaussian rows measure refinement error after perfect column",
            "  identities; they are not a deployable detector.",
            "- If a neural model wins on coverage while conventional fitting wins on",
            "  matched-site precision, both facts should be reported.",
            "",
            "## Artifacts",
            "- `protocol.md`",
            "- `parent_offset_audit.csv`",
            "- `parent_level_metrics.csv`",
            "- `across_partition_summary.csv`",
        ]
    )
    (OUT / "CONVENTIONAL_GAUSSIAN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_ml_predictions(seed: int, slug: str, cond_name: str, n_use: int) -> list[np.ndarray] | None:
    path = geometry_cache_file(REGIME, seed, slug, cond_name)
    if not path.is_file():
        log(f"WARN missing ML cache {path}")
        return None
    z = np.load(path, allow_pickle=True)
    preds = [centroids_from_mask(np.asarray(p)).astype(np.float64) for p in z["preds"][:n_use]]
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_protocol()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    conds = list(EVAL_CONDITIONS)
    max_patches = None
    models = list(MODELS)
    if args.smoke:
        seeds = seeds[:1]
        conds = [EVAL_CONDITIONS[0], EVAL_CONDITIONS[3]]
        max_patches = 16
        models = models[:1]

    log(f"start seeds={seeds} conds={[c[0] for c in conds]} smoke={args.smoke}")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    d_nn_val, scale_a, scale_pm = load_nominal_scale()

    offset_path = OUT / "parent_offset_audit.csv"
    if offset_path.is_file() and not args.smoke:
        offset_rows = list(csv.DictReader(offset_path.open(encoding="utf-8")))
        for r in offset_rows:
            for k in ("offset_y_px", "offset_x_px", "offset_norm_px", "fit_residual_mad_px", "a_nn_px"):
                r[k] = float(r[k])
        log(f"loaded existing offset audit ({len(offset_rows)} parents)")
    else:
        offset_rows = estimate_parent_offsets(raw)
        write_csv(offset_path, offset_rows)
    offsets = {
        r["parent"]: np.array([float(r["offset_y_px"]), float(r["offset_x_px"])], dtype=np.float64)
        for r in offset_rows
    }

    parent_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []

    for seed in seeds:
        split = load_or_build_split(raw, seed)
        n_use = split["n"] if max_patches is None else min(split["n"], max_patches)
        for cond_name, corr, sev, cond_label in conds:
            conv = run_conventional_split(raw, split, cond_name, corr, sev, max_patches=max_patches)
            pred_c = [np.asarray(p, dtype=np.float64) for p in conv["com_pred"][:n_use]]
            pred_o = [np.asarray(p, dtype=np.float64) for p in conv["com_oracle"][:n_use]]
            for method, preds in (
                ("conventional_gaussian", pred_c),
                ("oracle_gaussian", pred_o),
            ):
                pr, pa = score_method_on_split(
                    raw, split, preds, offsets, method, seed, cond_name, cond_label, sev, n_use
                )
                parent_rows.extend(pr)
                patch_rows.extend(pa)
                cov = _nanmean([r["coverage"] for r in pr])
                loc = _nanmean([r["loc_median_px"] for r in pr])
                log(f"  {method:24s} s{seed} {cond_name:13s} cov={cov:.3f} loc={loc:.3f}")

            for display, slug in models:
                ml = load_ml_predictions(seed, slug, cond_name, n_use)
                if ml is None:
                    continue
                pr, pa = score_method_on_split(
                    raw, split, ml, offsets, display, seed, cond_name, cond_label, sev, n_use
                )
                parent_rows.extend(pr)
                patch_rows.extend(pa)
                cov = _nanmean([r["coverage"] for r in pr])
                loc = _nanmean([r["loc_median_px"] for r in pr])
                log(f"  {display:24s} s{seed} {cond_name:13s} cov={cov:.3f} loc={loc:.3f}")

    across = aggregate_across(parent_rows, "all_test_parents") + aggregate_across(
        parent_rows, "scale_matched_excl_Sm70"
    )
    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    write_csv(OUT / "patch_level_counts.csv", patch_rows)
    write_csv(OUT / "across_partition_summary.csv", across)
    write_csv(
        OUT / "across_partition_summary_excl_Sm70.csv",
        [r for r in across if r["subset"] == "scale_matched_excl_Sm70"],
    )
    elapsed = time.time() - t0
    write_report(across, offset_rows, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seeds": seeds,
                "conditions": [c[0] for c in conds],
                "match_px": MATCH_PX,
                "gt_source_primary": "archived_xy_COM",
                "conventional_uses_archived_coordinates": False,
                "gaussian_model": "isotropic_2d_local_window",
                "com_definition": "(4*p_A + p_B)/5",
                "noise_seed": NOISE_SEED,
                "median_d_nn_val_px": d_nn_val,
                "nominal_angstrom_per_px": scale_a,
                "nominal_pm_per_px": scale_pm,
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
