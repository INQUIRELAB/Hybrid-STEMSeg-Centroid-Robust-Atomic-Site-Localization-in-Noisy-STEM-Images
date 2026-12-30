"""Quantify the reference-coordinate error floor of binary-mask rasterization.

Localization errors reported against connected-component centroids can be
smaller than one pixel. Those numbers mix two effects:

  1. disagreement between the network prediction and the reference representation
  2. displacement introduced when archived subpixel coordinates are converted
     into binary Gaussian disks and then recovered as connected-component
     centroids

This audit isolates (2):

    e_raster = || r_raw - r_mask ||_2

independently of any network. Both target conventions are audited:

  * unit-cell centers (`xy_COM`)
  * individual cation columns (`xy_atms[:, :2]`, A- and B-sites merged)

The production rasterizer (`build_atom_mask_from_com`, sigma=3.0, threshold
0.25, disk radius 4.995 px) and the production centroid extractor
(`centroids_from_mask`) are used unchanged.

Reported quantities: median / mean / 95th-percentile / maximum raster error,
merged sites, lost sites, split components, and patch-boundary effects.
`Sm_7_0` is highlighted because its ~2x smaller pixel spacing increases the
risk of disk overlap and connected-component merging.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/reference_raster_floor/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops

from gan_seg.centroid_targets import centers_from_patch_com
from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
COM_MANIFEST = ROOT / "data" / "processed" / "sm_bfo_com" / "manifest.json"
DATA_HOLDOUT = (
    ROOT / "results_communications_engineering" / "reviewer_resolution" / "data_parent_holdout"
)
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "reference_raster_floor"

PATCH_SIZE = 256
MASK_SIGMA = 3.0
MASK_THRESH = 0.25
DISK_RADIUS = math.sqrt(-2.0 * MASK_SIGMA**2 * math.log(MASK_THRESH))
PARENT_SEEDS = [42, 101, 202]
ANOMALOUS_PARENT = "Sm_7_0"
TARGETS = (
    ("unit_cell_xy_COM", "xy_COM"),
    ("individual_column_xy_atms", "xy_atms"),
)
BOUNDARY_BAND_PX = DISK_RADIUS  # disk can be truncated if closer than this to an edge


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[raster_floor {ts}] {msg}", flush=True)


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


def _fmt(x: Any, nd: int = 4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return f"{v:.{nd}f}"


def coords_for_target(entry: dict[str, Any], key: str) -> np.ndarray:
    arr = np.asarray(entry[key], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"{key} has unexpected shape {arr.shape}")
    return arr[:, :2]


def median_nn_spacing(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return float("nan")
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    return float(np.median(nn)) if nn.size else float("nan")


def rasterize_disks(
    h: int,
    w: int,
    pts_yx: np.ndarray,
    sigma: float = MASK_SIGMA,
    thresh: float = MASK_THRESH,
) -> np.ndarray:
    """Exact local equivalent of `build_atom_mask_from_com` (max of Gaussians)."""
    mask = np.zeros((h, w), dtype=np.float32)
    if pts_yx is None or len(pts_yx) == 0:
        return mask
    r = math.sqrt(-2.0 * sigma**2 * math.log(thresh))
    rad = int(math.ceil(r)) + 1
    sig2 = 2.0 * sigma**2
    for y, x in np.asarray(pts_yx, dtype=np.float64):
        y0 = max(0, int(math.floor(float(y) - rad)))
        y1 = min(h, int(math.ceil(float(y) + rad)) + 1)
        x0 = max(0, int(math.floor(float(x) - rad)))
        x1 = min(w, int(math.ceil(float(x) + rad)) + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        yy = np.arange(y0, y1, dtype=np.float64)[:, None]
        xx = np.arange(x0, x1, dtype=np.float64)[None, :]
        g = np.exp(-((yy - float(y)) ** 2 + (xx - float(x)) ** 2) / sig2).astype(np.float32)
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], g)
    return (mask >= thresh).astype(np.float32)


def verify_rasterizer_against_pipeline(n_checks: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    max_abs = 0.0
    n_mis = 0
    for i in range(n_checks):
        pts = rng.uniform(-2.0, 258.0, size=(90, 2))
        a = build_atom_mask_from_com(PATCH_SIZE, PATCH_SIZE, pts, 0, 0, MASK_SIGMA)
        inside = (
            (pts[:, 0] >= 0)
            & (pts[:, 0] < PATCH_SIZE)
            & (pts[:, 1] >= 0)
            & (pts[:, 1] < PATCH_SIZE)
        )
        b = rasterize_disks(PATCH_SIZE, PATCH_SIZE, pts[inside])
        diff = float(np.max(np.abs(a - b)))
        max_abs = max(max_abs, diff)
        n_mis += int(np.sum(a != b))
    return {"n_checks": n_checks, "max_absdiff": max_abs, "n_pixel_mismatch": n_mis, "ok": n_mis == 0}


def dist_to_border(pts: np.ndarray, h: int, w: int) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    y, x = pts[:, 0], pts[:, 1]
    return np.minimum(np.minimum(y, x), np.minimum((h - 1) - y, (w - 1) - x))


def assign_sites_to_components(
    lbl: np.ndarray,
    pts: np.ndarray,
    search_r: int,
) -> np.ndarray:
    """Return component label for each raw site (0 = lost / no nearby foreground)."""
    h, w = lbl.shape
    out = np.zeros(len(pts), dtype=np.int32)
    if len(pts) == 0:
        return out
    for i, (y, x) in enumerate(pts):
        yi = int(np.clip(round(float(y)), 0, h - 1))
        xi = int(np.clip(round(float(x)), 0, w - 1))
        lab = int(lbl[yi, xi])
        if lab > 0:
            out[i] = lab
            continue
        y0, y1 = max(0, yi - search_r), min(h, yi + search_r + 1)
        x0, x1 = max(0, xi - search_r), min(w, xi + search_r + 1)
        window = lbl[y0:y1, x0:x1]
        ys, xs = np.nonzero(window)
        if ys.size == 0:
            continue
        dy = (ys + y0) - float(y)
        dx = (xs + x0) - float(x)
        j = int(np.argmin(dy * dy + dx * dx))
        out[i] = int(window[ys[j], xs[j]])
    return out


def audit_mask(
    mask: np.ndarray,
    raw_pts: np.ndarray,
    d_nn: float,
) -> dict[str, Any]:
    """Compare archived coordinates with connected-component centroids of `mask`."""
    h, w = mask.shape
    binary = mask > 0.5
    lbl = label(binary)
    props = regionprops(lbl)
    cc_centroids = (
        np.array([p.centroid for p in props], dtype=np.float64)
        if props
        else np.zeros((0, 2), dtype=np.float64)
    )
    cc_labels = np.array([p.label for p in props], dtype=np.int32) if props else np.zeros(0, np.int32)
    centroid_by_label = {int(lb): cc_centroids[i] for i, lb in enumerate(cc_labels)}

    search_r = max(2, int(math.ceil(DISK_RADIUS)))
    site_labels = assign_sites_to_components(lbl, raw_pts, search_r)
    n_raw = int(len(raw_pts))
    n_cc = int(len(cc_centroids))

    members: dict[int, list[int]] = defaultdict(list)
    lost_idx: list[int] = []
    for i, lab in enumerate(site_labels):
        if lab <= 0:
            lost_idx.append(i)
        else:
            members[int(lab)].append(i)

    unique_err: list[float] = []
    merged_err: list[float] = []
    unique_err_interior: list[float] = []
    unique_err_boundary: list[float] = []
    n_merged_sites = 0
    n_merged_components = 0
    n_split_or_orphan_cc = 0
    border = dist_to_border(raw_pts, h, w)
    boundary_flag = border < BOUNDARY_BAND_PX

    for lab, idxs in members.items():
        cen = centroid_by_label.get(lab)
        if cen is None:
            lost_idx.extend(idxs)
            continue
        errs = [float(np.linalg.norm(raw_pts[i] - cen)) for i in idxs]
        if len(idxs) == 1:
            unique_err.append(errs[0])
            if boundary_flag[idxs[0]]:
                unique_err_boundary.append(errs[0])
            else:
                unique_err_interior.append(errs[0])
        else:
            n_merged_components += 1
            n_merged_sites += len(idxs)
            merged_err.extend(errs)

    assigned_labels = set(members)
    for lab in cc_labels:
        if int(lab) not in assigned_labels:
            n_split_or_orphan_cc += 1

    n_lost = int(len(set(lost_idx)))
    n_boundary_sites = int(np.sum(boundary_flag)) if n_raw else 0
    n_boundary_lost = int(sum(1 for i in set(lost_idx) if boundary_flag[i]))
    n_boundary_merged = int(
        sum(1 for lab, idxs in members.items() if len(idxs) > 1 for i in idxs if boundary_flag[i])
    )

    # One-to-one greedy match of CC centroids to raw sites, used as a
    # correspondence cross-check. Radius is half the local spacing, capped
    # below the disk diameter so merged blobs are not silently accepted.
    if np.isfinite(d_nn) and d_nn > 0:
        match_r = float(min(0.45 * d_nn, DISK_RADIUS + 1.0))
    else:
        match_r = float(DISK_RADIUS)
    match_err = []
    n_unmatched_raw = n_raw
    n_unmatched_cc = n_cc
    if n_raw and n_cc:
        tree = cKDTree(raw_pts)
        dist_nn, idx_nn = tree.query(cc_centroids, k=1)
        matched_gt: set[int] = set()
        matched_cc: set[int] = set()
        for p_idx in range(n_cc):
            g_idx = int(idx_nn[p_idx])
            dist = float(dist_nn[p_idx])
            if dist <= match_r and g_idx not in matched_gt:
                matched_gt.add(g_idx)
                matched_cc.add(p_idx)
                match_err.append(dist)
        n_unmatched_raw = n_raw - len(matched_gt)
        n_unmatched_cc = n_cc - len(matched_cc)

    def _pack(vals: list[float], prefix: str) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        if a.size == 0:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_median": float("nan"),
                f"{prefix}_mean": float("nan"),
                f"{prefix}_p95": float("nan"),
                f"{prefix}_max": float("nan"),
            }
        return {
            f"{prefix}_n": int(a.size),
            f"{prefix}_median": float(np.median(a)),
            f"{prefix}_mean": float(np.mean(a)),
            f"{prefix}_p95": float(np.quantile(a, 0.95)),
            f"{prefix}_max": float(np.max(a)),
        }

    rec: dict[str, Any] = {
        "n_raw": n_raw,
        "n_cc": n_cc,
        "n_lost_sites": n_lost,
        "n_merged_sites": int(n_merged_sites),
        "n_merged_components": int(n_merged_components),
        "n_orphan_or_split_cc": int(n_split_or_orphan_cc),
        "n_boundary_sites": n_boundary_sites,
        "n_boundary_lost": n_boundary_lost,
        "n_boundary_merged": n_boundary_merged,
        "frac_lost": (n_lost / n_raw) if n_raw else float("nan"),
        "frac_merged": (n_merged_sites / n_raw) if n_raw else float("nan"),
        "count_deficit_cc_minus_raw": n_cc - n_raw,
        "match_radius_px": match_r,
        "n_unmatched_raw_greedy": int(n_unmatched_raw),
        "n_unmatched_cc_greedy": int(n_unmatched_cc),
        "unique_err": np.asarray(unique_err, dtype=np.float64),
        "merged_err": np.asarray(merged_err, dtype=np.float64),
        "interior_err": np.asarray(unique_err_interior, dtype=np.float64),
        "boundary_err": np.asarray(unique_err_boundary, dtype=np.float64),
        "match_err": np.asarray(match_err, dtype=np.float64),
        "all_recovered_err": np.asarray(unique_err + merged_err, dtype=np.float64),
    }
    rec.update(_pack(unique_err, "unique"))
    rec.update(_pack(merged_err, "merged_disp"))
    rec.update(_pack(unique_err_interior, "interior"))
    rec.update(_pack(unique_err_boundary, "boundary"))
    rec.update(_pack(match_err, "greedy"))
    rec.update(_pack(unique_err + merged_err, "recovered"))
    return rec


def summarize_error_arrays(arrays: list[np.ndarray]) -> dict[str, float]:
    nonempty = [a for a in arrays if a.size > 0]
    if not nonempty:
        return {
            "n": 0,
            "median": float("nan"),
            "mean": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
        }
    cat = np.concatenate(nonempty)
    return {
        "n": int(cat.size),
        "median": float(np.median(cat)),
        "mean": float(np.mean(cat)),
        "p95": float(np.quantile(cat, 0.95)),
        "max": float(np.max(cat)),
    }


def replay_crops(
    raw: dict[str, Any],
    keys: list[str],
    rng_seed: int,
    n_per: int,
    target_key: str,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(rng_seed)
    rows: list[dict[str, Any]] = []
    for key in keys:
        img, _ = clean_image(raw[key]["main_image"])
        com_for_crop = np.asarray(raw[key]["xy_COM"], dtype=np.float64)
        tgt = coords_for_target(raw[key], target_key)
        h, w = img.shape
        for local_i in range(n_per):
            chosen = None
            last = (0, 0)
            for _ in range(10):
                top = int(rng.integers(0, h - PATCH_SIZE + 1))
                left = int(rng.integers(0, w - PATCH_SIZE + 1))
                patch = img[top : top + PATCH_SIZE, left : left + PATCH_SIZE]
                last = (top, left)
                if float(patch.std()) >= 1e-3:
                    chosen = (top, left)
                    break
            if chosen is None:
                chosen = last
            top, left = chosen
            # Crop RNG depends only on image std, not on the target convention.
            # `com_for_crop` is unused except to keep the replay signature explicit.
            _ = com_for_crop
            gt = centers_from_patch_com(tgt, top, left, PATCH_SIZE, PATCH_SIZE)
            rows.append(
                {
                    "parent": key,
                    "local_index": local_i,
                    "top": top,
                    "left": left,
                    "gt_raw": np.asarray(gt, dtype=np.float64),
                    "tgt_full": tgt,
                }
            )
    return rows


def parent_spacing_table(raw: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, entry in raw.items():
        com = coords_for_target(entry, "xy_COM")
        atms = coords_for_target(entry, "xy_atms")
        d_com = median_nn_spacing(com)
        d_atms = median_nn_spacing(atms)
        out[key] = {
            "d_nn_COM_px": d_com,
            "d_nn_atms_px": d_atms,
            "disk_gap_COM_px": d_com - 2.0 * DISK_RADIUS,
            "disk_gap_atms_px": d_atms - 2.0 * DISK_RADIUS,
            "n_COM": int(len(com)),
            "n_atms": int(len(atms)),
        }
    return out


def flatten_audit(prefix: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    skip = {"unique_err", "merged_err", "interior_err", "boundary_err", "match_err", "all_recovered_err"}
    row = dict(prefix)
    for k, v in rec.items():
        if k in skip:
            continue
        row[k] = v
    return row


def audit_full_frames(
    raw: dict[str, Any],
    spacing: dict[str, dict[str, float]],
    keys: list[str],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    rows = []
    payloads: dict[tuple[str, str], dict[str, Any]] = {}
    for target_name, target_key in TARGETS:
        dkey = "d_nn_COM_px" if target_key == "xy_COM" else "d_nn_atms_px"
        for key in keys:
            img, _ = clean_image(raw[key]["main_image"])
            h, w = img.shape
            pts = coords_for_target(raw[key], target_key)
            log(f"full-frame {target_name} {key}: {h}x{w}, n={len(pts)}")
            mask = rasterize_disks(h, w, pts)
            rec = audit_mask(mask, pts, spacing[key][dkey])
            payloads[(target_name, key)] = rec
            rows.append(
                flatten_audit(
                    {
                        "scope": "full_frame",
                        "target": target_name,
                        "parent": key,
                        "split_seed": "",
                        "d_nn_px": spacing[key][dkey],
                        "disk_gap_px": spacing[key][
                            "disk_gap_COM_px" if target_key == "xy_COM" else "disk_gap_atms_px"
                        ],
                        "image_h": h,
                        "image_w": w,
                    },
                    rec,
                )
            )
            log(
                f"  unique med={_fmt(rec['unique_median'])} p95={_fmt(rec['unique_p95'])} "
                f"max={_fmt(rec['unique_max'])} lost={rec['n_lost_sites']} "
                f"merged={rec['n_merged_sites']} cc={rec['n_cc']}/{rec['n_raw']}"
            )
    return rows, payloads


def audit_patch_collection(
    scope: str,
    split_seed: int | str,
    origin_rows: list[dict[str, Any]],
    spacing: dict[str, dict[str, float]],
    target_name: str,
    target_key: str,
    max_patches: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dkey = "d_nn_COM_px" if target_key == "xy_COM" else "d_nn_atms_px"
    parent_acc: dict[str, dict[str, Any]] = {}
    patch_rows: list[dict[str, Any]] = []
    n = len(origin_rows) if max_patches is None else min(len(origin_rows), max_patches)
    for i in range(n):
        rec_o = origin_rows[i]
        parent = rec_o["parent"]
        top, left = rec_o["top"], rec_o["left"]
        raw_pts = rec_o["gt_raw"]
        mask = rasterize_disks(PATCH_SIZE, PATCH_SIZE, raw_pts)
        rec = audit_mask(mask, raw_pts, spacing[parent][dkey])
        if parent not in parent_acc:
            parent_acc[parent] = {
                "unique": [],
                "merged": [],
                "interior": [],
                "boundary": [],
                "greedy": [],
                "n_raw": 0,
                "n_cc": 0,
                "n_lost": 0,
                "n_merged_sites": 0,
                "n_merged_components": 0,
                "n_orphan": 0,
                "n_boundary_sites": 0,
                "n_boundary_lost": 0,
                "n_boundary_merged": 0,
                "n_patches": 0,
                "n_empty": 0,
                "n_count_mismatch": 0,
            }
        acc = parent_acc[parent]
        acc["unique"].append(rec["unique_err"])
        acc["merged"].append(rec["merged_err"])
        acc["interior"].append(rec["interior_err"])
        acc["boundary"].append(rec["boundary_err"])
        acc["greedy"].append(rec["match_err"])
        acc["n_raw"] += rec["n_raw"]
        acc["n_cc"] += rec["n_cc"]
        acc["n_lost"] += rec["n_lost_sites"]
        acc["n_merged_sites"] += rec["n_merged_sites"]
        acc["n_merged_components"] += rec["n_merged_components"]
        acc["n_orphan"] += rec["n_orphan_or_split_cc"]
        acc["n_boundary_sites"] += rec["n_boundary_sites"]
        acc["n_boundary_lost"] += rec["n_boundary_lost"]
        acc["n_boundary_merged"] += rec["n_boundary_merged"]
        acc["n_patches"] += 1
        acc["n_empty"] += int(rec["n_raw"] == 0)
        acc["n_count_mismatch"] += int(rec["n_cc"] != rec["n_raw"])
        patch_rows.append(
            flatten_audit(
                {
                    "scope": scope,
                    "target": target_name,
                    "split_seed": split_seed,
                    "parent": parent,
                    "patch_index": i,
                    "top": top,
                    "left": left,
                },
                rec,
            )
        )
    parent_rows = []
    for parent, acc in parent_acc.items():
        u = summarize_error_arrays(acc["unique"])
        m = summarize_error_arrays(acc["merged"])
        inn = summarize_error_arrays(acc["interior"])
        bnd = summarize_error_arrays(acc["boundary"])
        g = summarize_error_arrays(acc["greedy"])
        parent_rows.append(
            {
                "scope": scope,
                "target": target_name,
                "split_seed": split_seed,
                "parent": parent,
                "d_nn_px": spacing[parent][dkey],
                "n_patches": acc["n_patches"],
                "n_empty_patches": acc["n_empty"],
                "n_raw": acc["n_raw"],
                "n_cc": acc["n_cc"],
                "n_lost_sites": acc["n_lost"],
                "n_merged_sites": acc["n_merged_sites"],
                "n_merged_components": acc["n_merged_components"],
                "n_orphan_or_split_cc": acc["n_orphan"],
                "n_boundary_sites": acc["n_boundary_sites"],
                "n_boundary_lost": acc["n_boundary_lost"],
                "n_boundary_merged": acc["n_boundary_merged"],
                "n_patches_count_mismatch": acc["n_count_mismatch"],
                "frac_lost": acc["n_lost"] / acc["n_raw"] if acc["n_raw"] else float("nan"),
                "frac_merged": acc["n_merged_sites"] / acc["n_raw"] if acc["n_raw"] else float("nan"),
                "unique_n": u["n"],
                "unique_median": u["median"],
                "unique_mean": u["mean"],
                "unique_p95": u["p95"],
                "unique_max": u["max"],
                "merged_disp_n": m["n"],
                "merged_disp_median": m["median"],
                "merged_disp_mean": m["mean"],
                "interior_n": inn["n"],
                "interior_median": inn["median"],
                "interior_mean": inn["mean"],
                "interior_p95": inn["p95"],
                "interior_max": inn["max"],
                "boundary_n": bnd["n"],
                "boundary_median": bnd["median"],
                "boundary_mean": bnd["mean"],
                "boundary_p95": bnd["p95"],
                "boundary_max": bnd["max"],
                "greedy_n": g["n"],
                "greedy_median": g["median"],
                "greedy_mean": g["mean"],
                "greedy_p95": g["p95"],
                "greedy_max": g["max"],
            }
        )
    return parent_rows, patch_rows


def write_protocol() -> None:
    text = f"""# Reference-coordinate error floor

## Purpose
Reported localization errors can be substantially smaller than one pixel.
Those values mix network agreement with the displacement introduced when
archived subpixel coordinates are converted into binary masks and then
extracted as connected-component centroids.

This audit measures

    e_raster = || r_raw - r_mask ||_2

independently of network prediction.

## Rasterizer under test
- Production function: `gan_seg.dataset_patches.build_atom_mask_from_com`
- Gaussian sigma = {MASK_SIGMA:.1f}, threshold = {MASK_THRESH:.2f}
- Disk radius = {DISK_RADIUS:.3f} px (diameter {2 * DISK_RADIUS:.2f} px)
- Centroid extractor: `centroids_from_mask` (`skimage.measure.label` + `regionprops`)

A local-window rasterizer used for full-frame audits is verified to be
pixel-identical to the production function on cropped patches.

## Targets
- Unit-cell centers: archived `xy_COM`
- Individual columns: archived `xy_atms[:, :2]` (A- and B-sites merged, as in
  `sm_bfo_centroid`)

## Scopes
1. Full parent frames (all 14 Sm-BFO compositions) — isolates crowding / merging
   from patch cropping
2. Independent parent-holdout test patches, seeds 42 / 101 / 202
3. Development-validation patches from the 11/3/0 `sm_bfo_com` split — the
   population behind several previously reported ~0.25 px localization numbers

## Site accounting
- Unique recovery: one raw site ↔ one connected component
- Merged site: two or more raw sites assigned to the same component
- Lost site: no foreground component near the archived coordinate
- Boundary site: Euclidean distance to the nearest image/patch edge
  < disk radius ({DISK_RADIUS:.3f} px)

## `Sm_7_0`
`Sm_7_0` has ~2× native pixel spacing. Disk overlap is therefore more likely,
especially for `xy_atms`. Full-frame and patch-level tables report this parent
separately.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def _row_lookup(rows: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any] | None:
    for r in rows:
        if all(str(r.get(k, "")) == str(v) for k, v in kwargs.items()):
            return r
    return None


def write_report(
    frame_rows: list[dict[str, Any]],
    patch_parent_rows: list[dict[str, Any]],
    spacing: dict[str, dict[str, float]],
    raster_check: dict[str, Any],
    elapsed: float,
) -> None:
    def pool(rows: list[dict[str, Any]], field_n: str, field_med: str) -> str:
        return ""

    lines = [
        "# Reference-coordinate error floor",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## What was measured",
        "The production mask pipeline stamps a Gaussian disk (`sigma=3.0`, threshold",
        f"`0.25`, radius `{DISK_RADIUS:.3f}` px) at every archived coordinate, then",
        "recovers sites as connected-component centroids. This audit compares those",
        "recovered centroids with the archived subpixel coordinates **without using",
        "any network prediction**.",
        "",
        f"Local rasterizer vs production `build_atom_mask_from_com`: "
        f"max abs diff `{raster_check['max_absdiff']}`, pixel mismatches "
        f"`{raster_check['n_pixel_mismatch']}` (ok=`{raster_check['ok']}`).",
        "",
        "## How to read a 0.25 px localization error",
        "A reported model error of ~0.25 px is interpretable as localization",
        "agreement only if the raster floor is substantially smaller than 0.25 px",
        "**and** the site is uniquely recovered (not merged or lost). If the raster",
        "floor is comparable to 0.25 px, the reported number is limited by the",
        "reference representation.",
        "",
        "## Full-frame audit (all 14 parents)",
        "",
        "| Target | Parent | d_NN (px) | disk gap (px) | unique n | median | mean | p95 | max | lost | merged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in frame_rows:
        lines.append(
            f"| {r['target']} | {r['parent']} | {_fmt(r['d_nn_px'], 3)} | {_fmt(r['disk_gap_px'], 3)} | "
            f"{r['unique_n']} | {_fmt(r['unique_median'])} | {_fmt(r['unique_mean'])} | "
            f"{_fmt(r['unique_p95'])} | {_fmt(r['unique_max'])} | {r['n_lost_sites']} | {r['n_merged_sites']} |"
        )

    lines += ["", "## Sm_7_0 specifically", ""]
    for target, _ in TARGETS:
        fr = _row_lookup(frame_rows, target=target, parent=ANOMALOUS_PARENT)
        if not fr:
            continue
        gap_key = "disk_gap_COM_px" if "COM" in target else "disk_gap_atms_px"
        lines.append(
            f"- **{target} / {ANOMALOUS_PARENT} full frame:** unique median "
            f"`{_fmt(fr['unique_median'])}` px, p95 `{_fmt(fr['unique_p95'])}` px, "
            f"max `{_fmt(fr['unique_max'])}` px; lost `{fr['n_lost_sites']}` / `{fr['n_raw']}`; "
            f"merged `{fr['n_merged_sites']}`; disk gap `{_fmt(spacing[ANOMALOUS_PARENT][gap_key], 3)}` px."
        )

    lines += [
        "",
        "## Independent parent-holdout test patches",
        "",
        "| Scope | Target | Seed | Parent | unique median | unique p95 | unique max | interior med | boundary med | lost | merged | empty patches |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in patch_parent_rows:
        if r["scope"] != "parent_holdout_test":
            continue
        lines.append(
            f"| test | {r['target']} | {r['split_seed']} | {r['parent']} | "
            f"{_fmt(r['unique_median'])} | {_fmt(r['unique_p95'])} | {_fmt(r['unique_max'])} | "
            f"{_fmt(r['interior_median'])} | {_fmt(r['boundary_median'])} | "
            f"{r['n_lost_sites']} | {r['n_merged_sites']} | {r['n_empty_patches']} |"
        )

    lines += [
        "",
        "## Development validation patches (11/3/0)",
        "",
        "| Target | Parent | unique median | unique p95 | unique max | interior med | boundary med | lost | merged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in patch_parent_rows:
        if r["scope"] != "dev_val_11_3":
            continue
        lines.append(
            f"| {r['target']} | {r['parent']} | {_fmt(r['unique_median'])} | {_fmt(r['unique_p95'])} | "
            f"{_fmt(r['unique_max'])} | {_fmt(r['interior_median'])} | {_fmt(r['boundary_median'])} | "
            f"{r['n_lost_sites']} | {r['n_merged_sites']} |"
        )

    # Headline pooled numbers for unique COM sites on independent test, scale-matched
    com_test = [
        r
        for r in patch_parent_rows
        if r["scope"] == "parent_holdout_test"
        and r["target"] == "unit_cell_xy_COM"
        and r["parent"] != ANOMALOUS_PARENT
    ]
    if com_test:
        meds = [float(r["unique_median"]) for r in com_test if np.isfinite(float(r["unique_median"]))]
        lines += [
            "",
            "## Headline numbers for interpreting subpixel COM localization",
            f"- Scale-matched independent-test parent median unique raster error: "
            f"median-of-parents `{_fmt(float(np.median(meds)) if meds else float('nan'))}` px, "
            f"max-of-parents `{_fmt(float(np.max(meds)) if meds else float('nan'))}` px.",
        ]
        fr = _row_lookup(frame_rows, target="unit_cell_xy_COM", parent="Sm_7_1")
        # typical standard frame: take median of non-Sm70 unique medians
        std = [
            float(r["unique_median"])
            for r in frame_rows
            if r["target"] == "unit_cell_xy_COM" and r["parent"] != ANOMALOUS_PARENT
        ]
        lines.append(
            f"- Standard-magnification full-frame `xy_COM` unique median: "
            f"`{_fmt(float(np.median(std)) if std else float('nan'))}` px "
            f"(max parent `{_fmt(float(np.max(std)) if std else float('nan'))}` px)."
        )

    lines += [
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `full_frame_metrics.csv`",
        "- `patch_parent_metrics.csv`",
        "- `spacing_by_parent.csv`",
        "- `rasterizer_equivalence.json`",
        "",
    ]
    (OUT / "REFERENCE_RASTER_FLOOR_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    _ = pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    write_protocol()

    raster_check = verify_rasterizer_against_pipeline()
    (OUT / "rasterizer_equivalence.json").write_text(json.dumps(raster_check, indent=2), encoding="utf-8")
    if not raster_check["ok"]:
        raise RuntimeError(f"local rasterizer is not equivalent to production masks: {raster_check}")
    log(f"rasterizer equivalence ok {raster_check}")

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    keys = sorted(raw.keys())
    if args.smoke:
        keys = [ANOMALOUS_PARENT, "Sm_7_1"]
    spacing = parent_spacing_table(raw)
    write_csv(
        OUT / "spacing_by_parent.csv",
        [{"parent": k, **spacing[k]} for k in sorted(spacing)],
    )

    frame_keys = keys
    frame_rows, _ = audit_full_frames(raw, spacing, frame_keys)
    write_csv(OUT / "full_frame_metrics.csv", frame_rows)

    patch_parent_rows: list[dict[str, Any]] = []
    max_patches = 20 if args.smoke else None
    seeds = PARENT_SEEDS[:1] if args.smoke else PARENT_SEEDS

    for seed in seeds:
        man = json.loads((DATA_HOLDOUT / f"split_s{seed}" / "manifest.json").read_text(encoding="utf-8"))
        test_keys = list(man["test_keys"])
        n_per = int(man["patches_per_key_test"])
        if args.smoke:
            test_keys = test_keys[:1]
        for target_name, target_key in TARGETS:
            log(f"replaying parent-holdout test origins seed={seed} target={target_name}")
            origins = replay_crops(raw, test_keys, seed + 3, n_per, target_key)
            parent_rows, _patch_rows = audit_patch_collection(
                "parent_holdout_test",
                seed,
                origins,
                spacing,
                target_name,
                target_key,
                max_patches=max_patches,
            )
            patch_parent_rows.extend(parent_rows)
            log(f"  audited {len(parent_rows)} parents, {0 if max_patches is None else max_patches} patch-cap")

    # 11/3/0 development validation population used by earlier localization tables
    if COM_MANIFEST.is_file() and not args.smoke:
        man = json.loads(COM_MANIFEST.read_text(encoding="utf-8"))
        val_keys = list(man["val_keys"])
        n_per = int(man.get("patches_per_key_val", 100))
        seed = int(man.get("seed", 42))
        for target_name, target_key in TARGETS:
            log(f"replaying 11/3 val origins target={target_name}")
            origins = replay_crops(raw, val_keys, seed + 2, n_per, target_key)
            parent_rows, _ = audit_patch_collection(
                "dev_val_11_3",
                seed,
                origins,
                spacing,
                target_name,
                target_key,
            )
            patch_parent_rows.extend(parent_rows)

    write_csv(OUT / "patch_parent_metrics.csv", patch_parent_rows)
    elapsed = time.time() - t0
    write_report(frame_rows, patch_parent_rows, spacing, raster_check, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "disk_radius_px": DISK_RADIUS,
                "sigma": MASK_SIGMA,
                "threshold": MASK_THRESH,
                "rasterizer_equivalence": raster_check,
                "n_full_frame_rows": len(frame_rows),
                "n_patch_parent_rows": len(patch_parent_rows),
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
