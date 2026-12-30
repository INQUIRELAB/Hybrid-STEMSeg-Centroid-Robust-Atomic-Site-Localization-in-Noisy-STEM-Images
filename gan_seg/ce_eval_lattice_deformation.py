"""Relative lattice-deformation maps from predicted unit-cell centers.

Observables (pixels only; no independently calibrated pixel size is required):

    eps_i = (d_i - d_0) / d_0

where d_i is the local 4-neighbor cell spacing and d_0 is the parent-frame
median nearest-neighbor spacing of archived `xy_COM`. Because the lattice
reference is the parent-frame median, not a demonstrably unstrained crystal,
the maps are reported as *relative lattice deformation*, not absolute strain.

A local 2-D deformation gradient F is also estimated from the same neighbors
relative to the parent mean lattice vectors (A0, B0).

Protocol:
  - Neighborhoods are defined on the archived reference lattice (`xy_COM` plus
    the archived per-site vectors `a`, `b`).
  - Reference-derived and prediction-derived maps use the same d_0, A0, B0 and
    the same neighbor indices.
  - A site is measurable from a prediction only when that site and every
    required neighbor are detected. Missed sites are left as gaps.
  - Primary maps are never interpolated. An optional nearest-neighbor fill is
    written only as a labelled diagnostic, with the interpolated fraction.
  - Independent evaluation uses parent-disjoint test parents (seeds 42, 101, 202).
  - Full-frame maps are produced by tiled 256 px inference on held-out parents.
  - Patch-level independent-test metrics reuse the parent-holdout geometry
    caches when present.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/lattice_deformation/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


import numpy as np
import torch
from scipy.spatial import cKDTree

from gan_seg.ce_audit_reference_raster_floor import rasterize_disks
from gan_seg.ce_eval_parent_holdout_geometry import (
    CONDITIONS,
    MATCH_PX,
    MODELS,
    PATCH_SIZE,
    cache_file as geometry_cache_file,
    ckpt_path,
    infer_condition,
    load_or_build_split,
)
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "lattice_deformation"
CACHE = OUT / "eval_cache"
MAPS = OUT / "maps"

ANOMALOUS_PARENT = "Sm_7_0"
MASK_SIGMA = 3.0
NEIGHBOR_TOL_FRAC = 0.35
TILE_STRIDE = 128
TILE_MARGIN_PX = 6.0
MERGE_RADIUS_PX = 2.5
STRICT_MATCH_FRAC = 0.10
MIN_CORR_SITES = 8


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[lattice {ts}] {msg}", flush=True)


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


def _finite(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[np.isfinite(a)]


def _nanmean(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.mean(v)) if v.size else float("nan")


def _nanmedian(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.median(v)) if v.size else float("nan")


def _nanmae(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.mean(np.abs(v))) if v.size else float("nan")


def _nan_p95_abs(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.quantile(np.abs(v), 0.95)) if v.size else float("nan")


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < MIN_CORR_SITES:
        return float("nan")
    xx = x[m]
    yy = y[m]
    if float(np.std(xx)) < 1e-15 or float(np.std(yy)) < 1e-15:
        return float("nan")
    return float(np.corrcoef(xx, yy)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < MIN_CORR_SITES:
        return float("nan")
    rx = np.argsort(np.argsort(x[m])).astype(np.float64)
    ry = np.argsort(np.argsort(y[m])).astype(np.float64)
    return pearson_corr(rx, ry)


def parent_median_nn(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return float("nan")
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


def load_parent_lattice(raw: dict[str, Any], key: str) -> dict[str, Any]:
    rec = raw[key]
    img, _ = clean_image(rec["main_image"])
    com = np.asarray(rec["xy_COM"], dtype=np.float64)[:, :2]
    a = np.asarray(rec["a"], dtype=np.float64)[:, :2]
    b = np.asarray(rec["b"], dtype=np.float64)[:, :2]
    d0 = parent_median_nn(com)
    a0 = np.median(a, axis=0)
    b0 = np.median(b, axis=0)
    return {
        "key": key,
        "img": img,
        "com": com,
        "a": a,
        "b": b,
        "d0": d0,
        "A0": a0,
        "B0": b0,
        "h": int(img.shape[0]),
        "w": int(img.shape[1]),
    }


def define_reference_neighbors(
    pts: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    d0: float,
) -> dict[str, np.ndarray]:
    """Return neighbor index arrays of shape (N,) for +A, -A, +B, -B.

    Missing neighbors are stored as -1. Neighborhood identity comes from the
    archived reference lattice, not from the prediction.
    """
    n = len(pts)
    out = {
        "pA": np.full(n, -1, dtype=np.int32),
        "mA": np.full(n, -1, dtype=np.int32),
        "pB": np.full(n, -1, dtype=np.int32),
        "mB": np.full(n, -1, dtype=np.int32),
    }
    if n == 0 or not np.isfinite(d0) or d0 <= 0:
        return out
    tree = cKDTree(pts)
    tol = NEIGHBOR_TOL_FRAC * float(d0)
    targets = {
        "pA": pts + a_vec,
        "mA": pts - a_vec,
        "pB": pts + b_vec,
        "mB": pts - b_vec,
    }
    claimed: dict[str, set[int]] = {k: set() for k in out}
    # Greedy unique assignment: closest residual first.
    for name, tgt in targets.items():
        dist, idx = tree.query(tgt, k=1)
        order = np.argsort(dist)
        used_src: set[int] = set()
        used_dst: set[int] = set()
        for i in order:
            i = int(i)
            j = int(idx[i])
            if dist[i] > tol or j == i or i in used_src or j in used_dst:
                continue
            out[name][i] = j
            used_src.add(i)
            used_dst.add(j)
            claimed[name].add(i)
    return out


def eligible_mask(neighbors: dict[str, np.ndarray], min_neighbors: int = 4) -> np.ndarray:
    n = len(neighbors["pA"])
    counts = np.zeros(n, dtype=np.int32)
    for key in ("pA", "mA", "pB", "mB"):
        counts += (neighbors[key] >= 0).astype(np.int32)
    return counts >= int(min_neighbors)


def _site_vectors(
    coords: np.ndarray,
    i: int,
    neighbors: dict[str, np.ndarray],
) -> tuple[list[np.ndarray], list[str]]:
    vecs: list[np.ndarray] = []
    names: list[str] = []
    for name in ("pA", "mA", "pB", "mB"):
        j = int(neighbors[name][i])
        if j < 0:
            continue
        vecs.append(coords[j] - coords[i])
        names.append(name)
    return vecs, names


def local_spacing(coords: np.ndarray, neighbors: dict[str, np.ndarray]) -> np.ndarray:
    n = len(coords)
    d = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        vecs, _ = _site_vectors(coords, i, neighbors)
        if len(vecs) < 4:
            continue
        d[i] = float(np.mean([np.linalg.norm(v) for v in vecs]))
    return d


def deformation_gradient(
    coords: np.ndarray,
    neighbors: dict[str, np.ndarray],
    A0: np.ndarray,
    B0: np.ndarray,
) -> dict[str, np.ndarray]:
    """Least-squares F mapping parent-mean lattice vectors onto local neighbors."""
    n = len(coords)
    F = np.full((n, 2, 2), np.nan, dtype=np.float64)
    ideal = {
        "pA": np.asarray(A0, dtype=np.float64),
        "mA": -np.asarray(A0, dtype=np.float64),
        "pB": np.asarray(B0, dtype=np.float64),
        "mB": -np.asarray(B0, dtype=np.float64),
    }
    for i in range(n):
        obs, names = _site_vectors(coords, i, neighbors)
        if len(obs) < 3:
            continue
        X = np.stack([ideal[nm] for nm in names], axis=1)  # 2 x K
        Y = np.stack(obs, axis=1)
        if np.linalg.matrix_rank(X) < 2:
            continue
        try:
            F[i] = Y @ np.linalg.pinv(X)
        except np.linalg.LinAlgError:
            continue
    dil = 0.5 * (F[:, 0, 0] + F[:, 1, 1]) - 1.0
    shear = 0.5 * (F[:, 0, 1] + F[:, 1, 0])
    rot = 0.5 * (F[:, 1, 0] - F[:, 0, 1])
    frob = np.sqrt(np.nansum((F - np.eye(2)[None, :, :]) ** 2, axis=(1, 2)))
    frob[~np.isfinite(F[:, 0, 0])] = np.nan
    return {"F": F, "dilatation": dil, "shear": shear, "rotation": rot, "frob_I": frob}


def map_from_coords(
    coords: np.ndarray,
    neighbors: dict[str, np.ndarray],
    d0: float,
    A0: np.ndarray,
    B0: np.ndarray,
    measurable: np.ndarray,
) -> dict[str, np.ndarray]:
    d = local_spacing(coords, neighbors)
    d = np.where(measurable, d, np.nan)
    eps = (d - d0) / d0
    # Restrict F to sites whose required neighbors are present in `measurable`.
    Fpack = deformation_gradient(coords, neighbors, A0, B0)
    for key in ("dilatation", "shear", "rotation", "frob_I"):
        Fpack[key] = np.where(measurable, Fpack[key], np.nan)
    return {"d": d, "eps": eps, **Fpack}


def prediction_coords_on_reference(
    ref_pts: np.ndarray,
    pred_pts: np.ndarray,
    match_px: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Place matched predictions onto reference indices. Unmatched stay NaN."""
    n = len(ref_pts)
    coords = np.full((n, 2), np.nan, dtype=np.float64)
    detected = np.zeros(n, dtype=bool)
    pairs = greedy_match_indices(pred_pts, ref_pts, match_px)
    matched_pred = set()
    for p_i, g_i in pairs:
        coords[g_i] = pred_pts[p_i]
        detected[g_i] = True
        matched_pred.add(p_i)
    stats = {
        "n_ref": n,
        "n_pred": int(len(pred_pts)),
        "tp": int(detected.sum()),
        "fp": int(len(pred_pts) - len(matched_pred)),
        "fn": int(n - detected.sum()),
    }
    return coords, detected, stats


def measurable_from_detection(
    detected: np.ndarray,
    neighbors: dict[str, np.ndarray],
    require_four: bool = True,
) -> np.ndarray:
    n = len(detected)
    ok = detected.copy()
    need = ("pA", "mA", "pB", "mB")
    for i in range(n):
        if not ok[i]:
            continue
        present = 0
        for name in need:
            j = int(neighbors[name][i])
            if j < 0:
                continue
            if not detected[j]:
                if require_four:
                    ok[i] = False
                    break
            else:
                present += 1
        if require_four:
            if any(int(neighbors[name][i]) < 0 for name in need):
                ok[i] = False
        elif present < 3:
            ok[i] = False
    return ok


def compare_maps(
    ref_map: dict[str, np.ndarray],
    pred_map: dict[str, np.ndarray],
    eligible: np.ndarray,
    measurable: np.ndarray,
) -> dict[str, float]:
    both = eligible & measurable & np.isfinite(ref_map["eps"]) & np.isfinite(pred_map["eps"])
    n_elig = int(eligible.sum())
    n_meas = int((eligible & measurable).sum())
    de = pred_map["eps"][both] - ref_map["eps"][both]
    dd = pred_map["d"][both] - ref_map["d"][both]
    d_dil = pred_map["dilatation"][both] - ref_map["dilatation"][both]
    d_shear = pred_map["shear"][both] - ref_map["shear"][both]
    # Frobenius difference of F, only where both exist.
    Fr = ref_map["F"][both]
    Fp = pred_map["F"][both]
    if both.any():
        fdiff = np.sqrt(np.nansum((Fp - Fr) ** 2, axis=(1, 2)))
    else:
        fdiff = np.zeros(0, dtype=np.float64)
    return {
        "n_eligible": n_elig,
        "n_measurable": n_meas,
        "measurable_fraction": (n_meas / n_elig) if n_elig else float("nan"),
        "n_compared": int(both.sum()),
        "eps_corr_pearson": pearson_corr(ref_map["eps"], pred_map["eps"]),
        "eps_corr_spearman": spearman_corr(
            np.where(both, ref_map["eps"], np.nan),
            np.where(both, pred_map["eps"], np.nan),
        ),
        "eps_mae": _nanmae(de),
        "eps_p95_abs": _nan_p95_abs(de),
        "eps_median_abs": float(np.median(np.abs(de))) if de.size else float("nan"),
        "d_mae_px": _nanmae(dd),
        "d_p95_abs_px": _nan_p95_abs(dd),
        "dilatation_corr_pearson": pearson_corr(ref_map["dilatation"], pred_map["dilatation"]),
        "dilatation_mae": _nanmae(d_dil),
        "dilatation_p95_abs": _nan_p95_abs(d_dil),
        "shear_corr_pearson": pearson_corr(ref_map["shear"], pred_map["shear"]),
        "shear_mae": _nanmae(d_shear),
        "shear_p95_abs": _nan_p95_abs(d_shear),
        "F_mae_frobenius": _nanmean(fdiff) if fdiff.size else float("nan"),
        "F_p95_frobenius": float(np.quantile(fdiff, 0.95)) if fdiff.size else float("nan"),
        "ref_eps_median": _nanmedian(ref_map["eps"][eligible]),
        "pred_eps_median": _nanmedian(pred_map["eps"][eligible & measurable]),
        "interpolation_used": 0.0,
        "interpolated_fraction": 0.0,
    }


def nearest_fill(values: np.ndarray, pts: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, float]:
    """Diagnostic only. Fill missing eligible sites from the nearest measured site."""
    filled = values.copy()
    src = eligible & np.isfinite(values)
    dst = eligible & ~np.isfinite(values)
    n_elig = int(eligible.sum())
    if n_elig == 0 or not np.any(dst) or not np.any(src):
        return filled, 0.0
    tree = cKDTree(pts[src])
    _, idx = tree.query(pts[dst], k=1)
    filled[dst] = values[src][idx]
    return filled, float(dst.sum() / n_elig)


def raster_centroids_from_com(h: int, w: int, com: np.ndarray) -> np.ndarray:
    mask = rasterize_disks(h, w, com, sigma=MASK_SIGMA, thresh=0.25)
    return centroids_from_mask(mask).astype(np.float64)


def patch_lattice_view(
    parent: dict[str, Any],
    top: int,
    left: int,
) -> dict[str, Any] | None:
    com = parent["com"]
    y_all, x_all = com[:, 0], com[:, 1]
    inside = (
        (y_all >= top)
        & (y_all < top + PATCH_SIZE)
        & (x_all >= left)
        & (x_all < left + PATCH_SIZE)
    )
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return {
            "idx": idx,
            "pts": np.zeros((0, 2), dtype=np.float64),
            "neighbors": define_reference_neighbors(
                np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), parent["d0"]
            ),
            "eligible": np.zeros(0, dtype=bool),
        }
    pts = np.stack([y_all[idx] - top, x_all[idx] - left], axis=1)
    neighbors = define_reference_neighbors(pts, parent["a"][idx], parent["b"][idx], parent["d0"])
    return {
        "idx": idx,
        "pts": pts,
        "neighbors": neighbors,
        "eligible": eligible_mask(neighbors, min_neighbors=4),
    }


def evaluate_points(
    ref_pts: np.ndarray,
    pred_pts: np.ndarray,
    neighbors: dict[str, np.ndarray],
    eligible: np.ndarray,
    d0: float,
    A0: np.ndarray,
    B0: np.ndarray,
    match_px: float,
) -> dict[str, Any]:
    ref_meas = eligible.copy()
    ref_map = map_from_coords(ref_pts, neighbors, d0, A0, B0, ref_meas)
    pred_coords, detected, det = prediction_coords_on_reference(ref_pts, pred_pts, match_px)
    pred_meas = measurable_from_detection(detected, neighbors, require_four=True) & eligible
    # Coordinates for unmeasured sites stay NaN; local_spacing skips incomplete stencils.
    pred_map = map_from_coords(pred_coords, neighbors, d0, A0, B0, pred_meas)
    metrics = compare_maps(ref_map, pred_map, eligible, pred_meas)
    metrics.update(det)
    filled, frac = nearest_fill(pred_map["eps"], ref_pts, eligible)
    metrics["diagnostic_interpolated_fraction"] = frac
    return {
        "metrics": metrics,
        "ref_map": ref_map,
        "pred_map": pred_map,
        "detected": detected,
        "measurable": pred_meas,
        "eligible": eligible,
        "pred_coords": pred_coords,
        "eps_pred_interpolated_diagnostic": filled,
    }


def tile_origins(h: int, w: int, ps: int, stride: int) -> list[tuple[int, int]]:
    tops = list(range(0, max(h - ps, 0) + 1, stride))
    lefts = list(range(0, max(w - ps, 0) + 1, stride))
    if not tops:
        tops = [0]
    if not lefts:
        lefts = [0]
    if tops[-1] != h - ps:
        tops.append(h - ps)
    if lefts[-1] != w - ps:
        lefts.append(w - ps)
    return [(t, lf) for t in tops for lf in lefts]


def normalize_tile(patch: np.ndarray) -> np.ndarray:
    p = patch[np.newaxis, ...].astype(np.float32)
    mu, sd = float(p.mean()), float(p.std()) + 1e-6
    p = np.clip(((p - mu) / sd).astype(np.float32), -6.0, 6.0)
    return p


def merge_centroids(pts: np.ndarray, radius: float) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    tree = cKDTree(pts)
    used = np.zeros(len(pts), dtype=bool)
    out: list[np.ndarray] = []
    for i in range(len(pts)):
        if used[i]:
            continue
        idx = [j for j in tree.query_ball_point(pts[i], radius) if not used[j]]
        used[idx] = True
        out.append(pts[idx].mean(axis=0))
    return np.asarray(out, dtype=np.float64)


def infer_full_frame(
    model: torch.nn.Module,
    img: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    h, w = img.shape
    origins = tile_origins(h, w, PATCH_SIZE, TILE_STRIDE)
    collected: list[np.ndarray] = []
    for start in range(0, len(origins), batch_size):
        batch_origins = origins[start : start + batch_size]
        tiles = []
        for top, left in batch_origins:
            patch = img[top : top + PATCH_SIZE, left : left + PATCH_SIZE]
            tiles.append(normalize_tile(patch))
        xb = torch.from_numpy(np.stack(tiles, axis=0)).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j, (top, left) in enumerate(batch_origins):
            cents = centroids_from_mask(pb[j] > 0.5).astype(np.float64)
            if len(cents) == 0:
                continue
            keep = (
                (cents[:, 0] >= TILE_MARGIN_PX)
                & (cents[:, 0] < PATCH_SIZE - TILE_MARGIN_PX)
                & (cents[:, 1] >= TILE_MARGIN_PX)
                & (cents[:, 1] < PATCH_SIZE - TILE_MARGIN_PX)
            )
            cents = cents[keep]
            if len(cents) == 0:
                continue
            cents[:, 0] += top
            cents[:, 1] += left
            collected.append(cents)
    if not collected:
        return np.zeros((0, 2), dtype=np.float64)
    return merge_centroids(np.concatenate(collected, axis=0), MERGE_RADIUS_PX)


def cache_fullframe(regime: str, seed: int, slug: str, parent: str) -> Path:
    return CACHE / f"fullframe_{regime}_s{seed}_{slug}_{parent}.npz"


def audit_reference_and_raster(raw: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    for key in keys:
        parent = load_parent_lattice(raw, key)
        neighbors = define_reference_neighbors(parent["com"], parent["a"], parent["b"], parent["d0"])
        eligible = eligible_mask(neighbors, 4)
        raw_eval = evaluate_points(
            parent["com"],
            parent["com"],
            neighbors,
            eligible,
            parent["d0"],
            parent["A0"],
            parent["B0"],
            match_px=1.0,
        )
        log(f"raster-floor lattice {key}: rasterizing {parent['h']}x{parent['w']}")
        raster_pts = raster_centroids_from_com(parent["h"], parent["w"], parent["com"])
        rast_eval = evaluate_points(
            parent["com"],
            raster_pts,
            neighbors,
            eligible,
            parent["d0"],
            parent["A0"],
            parent["B0"],
            match_px=MATCH_PX,
        )
        rec = {
            "parent": key,
            "n_ref": int(len(parent["com"])),
            "d0_px": parent["d0"],
            "A0_norm_px": float(np.linalg.norm(parent["A0"])),
            "B0_norm_px": float(np.linalg.norm(parent["B0"])),
            "n_eligible": int(eligible.sum()),
            "eligible_fraction": float(eligible.mean()) if len(eligible) else float("nan"),
            "identity_eps_mae": raw_eval["metrics"]["eps_mae"],
            "raster_n_centroids": int(len(raster_pts)),
            "raster_measurable_fraction": rast_eval["metrics"]["measurable_fraction"],
            "raster_eps_corr": rast_eval["metrics"]["eps_corr_pearson"],
            "raster_eps_mae": rast_eval["metrics"]["eps_mae"],
            "raster_eps_p95_abs": rast_eval["metrics"]["eps_p95_abs"],
            "raster_d_mae_px": rast_eval["metrics"]["d_mae_px"],
            "raster_F_mae_frobenius": rast_eval["metrics"]["F_mae_frobenius"],
            "is_anomalous_sm70": key == ANOMALOUS_PARENT,
        }
        rows.append(rec)
        np.savez_compressed(
            MAPS / f"reference_{key}.npz",
            com=parent["com"],
            eligible=eligible,
            eps_ref=raw_eval["ref_map"]["eps"],
            d_ref=raw_eval["ref_map"]["d"],
            dilatation_ref=raw_eval["ref_map"]["dilatation"],
            shear_ref=raw_eval["ref_map"]["shear"],
            d0=np.asarray(parent["d0"]),
        )
        log(
            f"  {key}: eligible={rec['eligible_fraction']:.3f} "
            f"raster eps MAE={rec['raster_eps_mae']:.5f} "
            f"meas={rec['raster_measurable_fraction']:.3f}"
        )
    return rows


def summarize_across(rows: list[dict[str, Any]], metric_keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            r.get("scope"),
            r.get("regime"),
            r.get("model"),
            r.get("slug"),
            r.get("condition"),
            r.get("match_label"),
            r.get("subset"),
        )
        groups[key].append(r)
    out = []
    for key, grp in groups.items():
        rec = {
            "scope": key[0],
            "regime": key[1],
            "model": key[2],
            "slug": key[3],
            "condition": key[4],
            "match_label": key[5],
            "subset": key[6],
            "n_rows": len(grp),
        }
        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in grp:
            by_seed[int(r["split_seed"])].append(r)
        for metric in metric_keys:
            part = []
            for _seed, srows in by_seed.items():
                vals = [float(x[metric]) for x in srows if np.isfinite(float(x[metric]))]
                if vals:
                    part.append(float(np.mean(vals)))
            rec[f"{metric}_mean"] = float(np.mean(part)) if part else float("nan")
            rec[f"{metric}_sd"] = float(np.std(part, ddof=1)) if len(part) > 1 else float("nan")
            rec[f"{metric}_min"] = float(np.min(part)) if part else float("nan")
            rec[f"{metric}_max"] = float(np.max(part)) if part else float("nan")
        out.append(rec)
    return out


def write_protocol() -> None:
    lines = [
        "# Relative lattice-deformation measurement from unit-cell centers",
        "",
        "## Observable",
        "Primary scalar map:",
        "",
        "    ε_i = (d_i − d_0) / d_0",
        "",
        "- `d_i`: mean distance from site i to its four archived lattice neighbors (±a, ±b)",
        "- `d_0`: parent-frame median nearest-neighbor spacing of archived `xy_COM`",
        "- Maps are **relative lattice deformation**, not absolute strain, because `d_0`",
        "  is a parent-frame lattice reference and is not claimed to be unstrained.",
        "",
        "Secondary tensor: local 2-D deformation gradient F from the same neighbors,",
        "solved by least squares against the parent mean lattice vectors A0, B0.",
        "Reported derived fields: dilatation, shear, rotation, and ||F_pred − F_ref||_F.",
        "",
        "## Neighborhood and missing data",
        "- Neighbors are defined on the reference lattice with a 0.35 d_0 residual gate.",
        "- Reference and prediction maps use identical neighbor indices and the same d_0.",
        "- A prediction-derived measurement is possible only if the site and all four",
        "  neighbors are matched. Missed sites remain gaps.",
        "- Primary metrics do **not** interpolate. A nearest-neighbor fill is stored only",
        "  as a diagnostic and is labelled with `diagnostic_interpolated_fraction`.",
        "",
        "## Evaluation",
        "- Independent parent-held-out test parents, seeds 42 / 101 / 202",
        "- Full-frame tiled inference (256 px tiles, stride 128, 6 px interior margin)",
        "- Patch-level independent-test metrics on the official 100 crops / parent",
        "- Matching: 6.0 px primary; parent-normalized 10% d_NN as a stricter gate",
        "- `Sm_7_0` is reported separately because its pixel spacing is ~2× smaller",
        "- Raster-floor control: the same maps rebuilt from mask centroids of archived",
        "  `xy_COM`, with no network involved",
        "",
        "## Reported quantities",
        "- Spatial-map Pearson / Spearman correlation of ε",
        "- MAE and 95th-percentile absolute error of ε, d, dilatation, shear and F",
        "- Fraction of eligible lattice sites for which the measurement remains possible",
    ]
    (OUT / "protocol.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(
    raster_rows: list[dict[str, Any]],
    across_rows: list[dict[str, Any]],
    elapsed: float,
) -> None:
    def fmt(x: Any, nd: int = 4) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "NA"
        if not np.isfinite(v):
            return "NA"
        return f"{v:.{nd}f}"

    lines = [
        "# Relative lattice-deformation maps from predicted unit-cell centers",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## What was measured",
        "Local relative lattice spacing `ε_i = (d_i − d_0) / d_0` and a local 2-D",
        "deformation gradient were reconstructed independently from archived",
        "`xy_COM` centers and from predicted unit-cell centers. The same parent",
        "reference spacing, mean lattice vectors and neighbor graph were used for",
        "both maps. Missed sites were left unmeasured.",
        "",
        "These are relative lattice-deformation maps. They are not claimed as",
        "absolute strain, and they do not use an independently calibrated pixel size.",
        "",
        "## Raster-floor control (no network)",
        "",
        "| Parent | d0 (px) | eligible | raster ε MAE | raster ε p95 | raster meas. frac |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in raster_rows:
        lines.append(
            f"| {r['parent']} | {fmt(r['d0_px'], 3)} | {fmt(r['eligible_fraction'], 3)} | "
            f"{fmt(r['raster_eps_mae'], 5)} | {fmt(r['raster_eps_p95_abs'], 5)} | "
            f"{fmt(r['raster_measurable_fraction'], 3)} |"
        )

    lines += [
        "",
        "## Held-out full-frame maps, clean HPO, 6 px match",
        "",
        "| Subset | Model | ε corr | ε MAE | ε p95 | F MAE | measurable frac |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset in ("scale_matched_excl_Sm70", "Sm_7_0_only", "all_test_parents"):
        for display, _ in MODELS:
            hit = [
                r
                for r in across_rows
                if r["scope"] == "fullframe"
                and r["regime"] == "hpo"
                and r["model"] == display
                and r["condition"] == "clean"
                and r["match_label"] == "6px"
                and r["subset"] == subset
            ]
            if not hit:
                continue
            r = hit[0]
            lines.append(
                f"| {subset} | {display} | {fmt(r['eps_corr_pearson_mean'])} | "
                f"{fmt(r['eps_mae_mean'], 5)} | {fmt(r['eps_p95_abs_mean'], 5)} | "
                f"{fmt(r['F_mae_frobenius_mean'], 5)} | {fmt(r['measurable_fraction_mean'], 3)} |"
            )

    lines += [
        "",
        "## How to read the maps",
        "- High spatial correlation with low MAE means the predicted centers recover",
        "  the reference deformation field.",
        "- A drop in measurable fraction is a structural failure: missed neighbors",
        "  remove the scientific measurement even if remaining sites localize well.",
        "- Grey / empty sites on the error maps are gaps, not interpolated values.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `raster_floor_lattice.csv`",
        "- `fullframe_parent_metrics.csv`",
        "- `patch_parent_metrics.csv`",
        "- `across_partition_summary.csv`",
        "- `maps/`",
        "",
    ]
    (OUT / "LATTICE_DEFORMATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


METRIC_EXPORT = [
    "n_eligible",
    "n_measurable",
    "measurable_fraction",
    "n_compared",
    "eps_corr_pearson",
    "eps_corr_spearman",
    "eps_mae",
    "eps_p95_abs",
    "eps_median_abs",
    "d_mae_px",
    "d_p95_abs_px",
    "dilatation_corr_pearson",
    "dilatation_mae",
    "dilatation_p95_abs",
    "shear_corr_pearson",
    "shear_mae",
    "shear_p95_abs",
    "F_mae_frobenius",
    "F_p95_frobenius",
    "tp",
    "fp",
    "fn",
    "n_pred",
    "interpolation_used",
    "interpolated_fraction",
    "diagnostic_interpolated_fraction",
]


def expand_subsets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        rr = dict(r)
        rr["subset"] = "all_test_parents"
        out.append(rr)
        if r["parent"] != ANOMALOUS_PARENT:
            s = dict(r)
            s["subset"] = "scale_matched_excl_Sm70"
            out.append(s)
        else:
            s = dict(r)
            s["subset"] = "Sm_7_0_only"
            out.append(s)
    return out


def run_smoke(raw: dict[str, Any], device: torch.device) -> None:
    parent = load_parent_lattice(raw, "Sm_13_1")
    # Use a 512 px crop so the smoke test stays cheap.
    top, left = 800, 800
    crop = 512
    y, x = parent["com"][:, 0], parent["com"][:, 1]
    inside = (y >= top) & (y < top + crop) & (x >= left) & (x < left + crop)
    idx = np.flatnonzero(inside)
    pts = np.stack([y[idx] - top, x[idx] - left], axis=1)
    neighbors = define_reference_neighbors(pts, parent["a"][idx], parent["b"][idx], parent["d0"])
    eligible = eligible_mask(neighbors, 4)
    ident = evaluate_points(pts, pts, neighbors, eligible, parent["d0"], parent["A0"], parent["B0"], 1.0)
    assert ident["metrics"]["eps_mae"] < 1e-12, ident["metrics"]["eps_mae"]
    assert ident["metrics"]["measurable_fraction"] > 0.99
    # Drop 20% of sites: measurability must fall and interpolation stays off.
    rng = np.random.default_rng(0)
    keep = rng.random(len(pts)) > 0.20
    dropped = evaluate_points(
        pts, pts[keep], neighbors, eligible, parent["d0"], parent["A0"], parent["B0"], 1.0
    )
    assert dropped["metrics"]["measurable_fraction"] < ident["metrics"]["measurable_fraction"]
    assert dropped["metrics"]["interpolation_used"] == 0.0
    assert dropped["metrics"]["interpolated_fraction"] == 0.0
    # Jitter must increase spacing MAE.
    jitter = pts + rng.normal(0.0, 0.6, size=pts.shape)
    jit = evaluate_points(pts, jitter, neighbors, eligible, parent["d0"], parent["A0"], parent["B0"], 6.0)
    assert jit["metrics"]["eps_mae"] > ident["metrics"]["eps_mae"]

    # Raster-floor control on the same crop, still without a network.
    raster_pts = raster_centroids_from_com(crop, crop, pts)
    rast = evaluate_points(
        pts, raster_pts, neighbors, eligible, parent["d0"], parent["A0"], parent["B0"], MATCH_PX
    )
    log(
        f"smoke raster crop: n={len(raster_pts)} meas={rast['metrics']['measurable_fraction']:.3f} "
        f"eps_mae={rast['metrics']['eps_mae']:.5f}"
    )
    write_protocol()
    (OUT / "smoke_ok.json").write_text(
        json.dumps(
            {
                "identity_eps_mae": ident["metrics"]["eps_mae"],
                "dropped_measurable_fraction": dropped["metrics"]["measurable_fraction"],
                "jitter_eps_mae": jit["metrics"]["eps_mae"],
                "raster_eps_mae": rast["metrics"]["eps_mae"],
                "eligible_fraction": float(eligible.mean()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log("Smoke tests passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--regimes", type=str, default="hpo,matched")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-fullframe", action="store_true")
    ap.add_argument("--skip-patches", action="store_true")
    ap.add_argument("--fullframe-clean-only", action="store_true", default=True)
    ap.add_argument("--fullframe-all-conditions", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    write_protocol()

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        run_smoke(raw, device)
        return

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    model_filter = {s.strip() for s in args.models.split(",") if s.strip()}
    models = [(d, s) for d, s in MODELS if not model_filter or s in model_filter or d in model_filter]
    full_conds = list(CONDITIONS) if args.fullframe_all_conditions else [CONDITIONS[0]]
    patch_conds = list(CONDITIONS)

    log(f"start device={device} regimes={regimes} seeds={seeds} models={[s for _, s in models]}")

    all_keys = sorted(raw.keys())
    raster_rows = audit_reference_and_raster(raw, all_keys)
    write_csv(OUT / "raster_floor_lattice.csv", raster_rows)

    parent_cache = {k: load_parent_lattice(raw, k) for k in all_keys}
    neighbor_cache = {}
    for k, parent in parent_cache.items():
        neigh = define_reference_neighbors(parent["com"], parent["a"], parent["b"], parent["d0"])
        neighbor_cache[k] = {"neighbors": neigh, "eligible": eligible_mask(neigh, 4)}

    full_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []

    splits = {}
    if not args.skip_patches:
        splits = {seed: load_or_build_split(raw, seed) for seed in seeds}

    match_specs_for = lambda d0: [
        ("6px", MATCH_PX),
        ("10pct", STRICT_MATCH_FRAC * float(d0)),
    ]

    for regime in regimes:
        for seed in seeds:
            man = json.loads(
                (
                    ROOT
                    / "results_communications_engineering"
                    / "reviewer_resolution"
                    / "data_parent_holdout"
                    / f"split_s{seed}"
                    / "manifest.json"
                ).read_text(encoding="utf-8")
            )
            test_keys = list(man["test_keys"])
            for display, slug in models:
                ckpt = ckpt_path(regime, seed, slug)
                if not ckpt.is_file():
                    log(f"WARN missing {ckpt}")
                    continue
                model = None

                if not args.skip_fullframe:
                    for cond_name, corr, sev, cond_label in full_conds:
                        if cond_name != "clean":
                            # Full-frame noise maps are optional; skip unless requested.
                            continue
                        for pk in test_keys:
                            parent = parent_cache[pk]
                            cpath = cache_fullframe(regime, seed, slug, pk)
                            if cpath.is_file():
                                z = np.load(cpath)
                                pred = np.asarray(z["pred_yx"], dtype=np.float64)
                                log(f"  resume {cpath.name}")
                            else:
                                if model is None:
                                    model = load_benchmark_model(slug, str(ckpt), device)
                                    model.eval()
                                log(f"full-frame {regime} s{seed} {display} {pk} {cond_name}")
                                pred = infer_full_frame(model, parent["img"], device, args.batch_size)
                                np.savez_compressed(cpath, pred_yx=pred)
                            neigh = neighbor_cache[pk]
                            for match_label, match_px in match_specs_for(parent["d0"]):
                                pack = evaluate_points(
                                    parent["com"],
                                    pred,
                                    neigh["neighbors"],
                                    neigh["eligible"],
                                    parent["d0"],
                                    parent["A0"],
                                    parent["B0"],
                                    match_px,
                                )
                                row = {
                                    "scope": "fullframe",
                                    "regime": regime,
                                    "split_seed": seed,
                                    "model": display,
                                    "slug": slug,
                                    "condition": cond_name,
                                    "condition_label": cond_label,
                                    "parent": pk,
                                    "is_anomalous_sm70": pk == ANOMALOUS_PARENT,
                                    "d0_px": parent["d0"],
                                    "match_label": match_label,
                                    "match_px": match_px,
                                    "n_ref": int(len(parent["com"])),
                                }
                                row.update({k: pack["metrics"][k] for k in METRIC_EXPORT})
                                full_rows.append(row)
                                np.savez_compressed(
                                    MAPS
                                    / f"fullframe_{regime}_s{seed}_{slug}_{pk}_{cond_name}_{match_label}.npz",
                                    com=parent["com"],
                                    eligible=pack["eligible"],
                                    measurable=pack["measurable"],
                                    detected=pack["detected"],
                                    eps_ref=pack["ref_map"]["eps"],
                                    eps_pred=pack["pred_map"]["eps"],
                                    d_ref=pack["ref_map"]["d"],
                                    d_pred=pack["pred_map"]["d"],
                                    dilatation_ref=pack["ref_map"]["dilatation"],
                                    dilatation_pred=pack["pred_map"]["dilatation"],
                                    shear_ref=pack["ref_map"]["shear"],
                                    shear_pred=pack["pred_map"]["shear"],
                                    pred_yx=pred,
                                )
                            log(
                                f"    {pk} n_pred={len(pred)} "
                                f"meas={full_rows[-2]['measurable_fraction']:.3f} "
                                f"eps_mae={full_rows[-2]['eps_mae']:.5f}"
                            )

                if not args.skip_patches:
                    split = splits[seed]
                    for cond_name, corr, sev, cond_label in patch_conds:
                        gpath = geometry_cache_file(regime, seed, slug, cond_name)
                        local_cache = CACHE / f"patch_{regime}_s{seed}_{slug}_{cond_name}.npz"
                        if local_cache.is_file():
                            z = np.load(local_cache, allow_pickle=True)
                            preds = [np.asarray(p) for p in z["preds"]]
                        elif gpath.is_file():
                            z = np.load(gpath, allow_pickle=True)
                            preds = [np.asarray(p) for p in z["preds"]]
                            log(f"  reuse geometry cache {gpath.name}")
                        else:
                            if model is None:
                                model = load_benchmark_model(slug, str(ckpt), device)
                                model.eval()
                            log(f"patch infer {regime} s{seed} {display} {cond_name}")
                            preds = infer_condition(
                                model, split, cond_name, corr, sev, device, args.batch_size
                            )
                            np.savez_compressed(local_cache, preds=np.array(preds, dtype=object))

                        by_parent: dict[str, list[dict[str, Any]]] = {pk: [] for pk in test_keys}
                        for i in range(split["n"]):
                            pk = split["parents"][i]
                            top, left = split["origins"][i]
                            view = patch_lattice_view(parent_cache[pk], top, left)
                            pred_yx = centroids_from_mask(np.asarray(preds[i]) > 0.5).astype(np.float64)
                            parent = parent_cache[pk]
                            for match_label, match_px in match_specs_for(parent["d0"]):
                                pack = evaluate_points(
                                    view["pts"],
                                    pred_yx,
                                    view["neighbors"],
                                    view["eligible"],
                                    parent["d0"],
                                    parent["A0"],
                                    parent["B0"],
                                    match_px,
                                )
                                rec = dict(pack["metrics"])
                                rec["match_label"] = match_label
                                rec["match_px"] = match_px
                                rec["n_gt"] = int(len(view["pts"]))
                                by_parent[pk].append(rec)

                        for pk in test_keys:
                            parent = parent_cache[pk]
                            for match_label, match_px in match_specs_for(parent["d0"]):
                                plist = [r for r in by_parent[pk] if r["match_label"] == match_label]
                                populated = [r for r in plist if r["n_gt"] > 0]
                                row = {
                                    "scope": "patch",
                                    "regime": regime,
                                    "split_seed": seed,
                                    "model": display,
                                    "slug": slug,
                                    "condition": cond_name,
                                    "condition_label": cond_label,
                                    "parent": pk,
                                    "is_anomalous_sm70": pk == ANOMALOUS_PARENT,
                                    "d0_px": parent["d0"],
                                    "match_label": match_label,
                                    "match_px": match_px,
                                    "n_patches": len(plist),
                                    "n_populated_patches": len(populated),
                                }
                                src = populated if populated else plist
                                for metric in METRIC_EXPORT:
                                    vals = [float(r[metric]) for r in src if np.isfinite(float(r[metric]))]
                                    row[metric] = float(np.mean(vals)) if vals else float("nan")
                                # Counts should be summed, not averaged.
                                for metric in ("n_eligible", "n_measurable", "n_compared", "tp", "fp", "fn", "n_pred"):
                                    row[metric] = int(sum(int(r[metric]) for r in plist))
                                if row["n_eligible"]:
                                    row["measurable_fraction"] = row["n_measurable"] / row["n_eligible"]
                                patch_rows.append(row)
                        log(f"  patches {regime} s{seed} {display:20s} {cond_name}")

                if model is not None:
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    write_csv(OUT / "fullframe_parent_metrics.csv", full_rows)
    write_csv(OUT / "patch_parent_metrics.csv", patch_rows)
    metric_keys = [
        "measurable_fraction",
        "eps_corr_pearson",
        "eps_corr_spearman",
        "eps_mae",
        "eps_p95_abs",
        "d_mae_px",
        "d_p95_abs_px",
        "dilatation_mae",
        "dilatation_p95_abs",
        "shear_mae",
        "F_mae_frobenius",
        "F_p95_frobenius",
    ]
    across = summarize_across(expand_subsets(full_rows) + expand_subsets(patch_rows), metric_keys)
    write_csv(OUT / "across_partition_summary.csv", across)
    elapsed = time.time() - t0
    write_report(raster_rows, across, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "d0_definition": "parent median NN spacing of archived xy_COM",
                "observable": "relative lattice deformation eps=(d-d0)/d0",
                "absolute_strain_claimed": False,
                "pixel_size_calibrated": False,
                "interpolation_in_primary_maps": False,
                "tile_stride": TILE_STRIDE,
                "match_px_primary": MATCH_PX,
                "n_raster_rows": len(raster_rows),
                "n_fullframe_rows": len(full_rows),
                "n_patch_rows": len(patch_rows),
                "elapsed_sec": round(elapsed, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Done in {elapsed:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
