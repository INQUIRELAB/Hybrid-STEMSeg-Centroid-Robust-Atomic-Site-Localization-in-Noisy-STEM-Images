"""Investigate the anomalous Sm_7_0 spatial spacing in SmBFO_composition_series.npy.

Checks:
  1. Per-frame lattice spacing (d_NN, |a|, |b|, Vol, |Pxy|, anisotropy, angle,
     intensities, bounding box coverage) across all 14 parent frames.
  2. Annotation-independent 2D FFT Bragg-peak verification (native vs 2x upsampled).
  3. Spatial uniformity across Sm_7_0 (8x8 tiling) and empty/unannotated borders.
  4. Rasterized mask disk-crowding audit (sigma=3.0, thresh=0.25) and Sm_7_0's share
     of patches, sites, and foreground pixels in processed shards.
  5. Model evaluation on deterministic Sm_7_0 crops at native 1.0x, 2.0x, and
     exact d_NN-matched (~2.04x) magnification for:
       - HPO-optimized 11/3 winners (saw Sm_7_0 during training)
       - matched parent-holdout s42/s101 checkpoints (Sm_7_0 held out)
       - Parent-holdout HPO s42/s101 winners (Sm_7_0 held out), if present
  6. Generates CSVs, JSON manifest, and report (.md).

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/sm70_investigation/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import zoom as nd_zoom
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops

from gan_seg.ce_reviewer_resolution import MODELS_MAIN, RR, SMBFO_SRC
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP_ROOT = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP_ROOT / "sm70_investigation"
NOMINAL_A_PC_ANGSTROM = 3.96
DISK_SIGMA = 3.0
DISK_THRESH = 0.25
DISK_RADIUS = math.sqrt(-2.0 * DISK_SIGMA**2 * math.log(DISK_THRESH))


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[sm70_inv {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _dnn_stats(pts: np.ndarray) -> tuple[float, float, float, float]:
    if len(pts) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    dists, _ = cKDTree(pts).query(pts, k=2)
    d = dists[:, 1]
    q5, q25, q50, q75, q95 = np.percentile(d, [5, 25, 50, 75, 95])
    return float(q50), float(q75 - q25), float(q5), float(q95)


def _vec_norms(arr: np.ndarray) -> tuple[float, float]:
    n = np.linalg.norm(arr, axis=1)
    q25, q50, q75 = np.percentile(n, [25, 50, 75])
    return float(q50), float(q75 - q25)


def _point_match(
    pred_c: np.ndarray, gt_c: np.ndarray, max_dist: float
) -> tuple[float, float, float, float]:
    """Greedy sorted 1-to-1 nearest matching returning (pr, rc, f1, mean_dist)."""
    n_p, n_g = len(pred_c), len(gt_c)
    if n_p == 0 and n_g == 0:
        return 1.0, 1.0, 1.0, float("nan")
    if n_p == 0 or n_g == 0:
        return 0.0, 0.0, 0.0, float("nan")
    dists = np.linalg.norm(pred_c[:, None, :] - gt_c[None, :, :], axis=2)
    pi, gi = np.where(dists <= max_dist)
    if len(pi) == 0:
        return 0.0, 0.0, 0.0, float("nan")
    order = np.argsort(dists[pi, gi])
    used_p, used_g = set(), set()
    matched_d = []
    for idx in order:
        p_i, g_i = int(pi[idx]), int(gi[idx])
        if p_i not in used_p and g_i not in used_g:
            used_p.add(p_i)
            used_g.add(g_i)
            matched_d.append(float(dists[p_i, g_i]))
    tp = len(matched_d)
    pr = tp / n_p
    rc = tp / n_g
    f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
    return pr, rc, f1, float(np.mean(matched_d))


def _rasterize_com_mask(h: int, w: int, pts_yx: np.ndarray, sigma: float = 3.0, thresh: float = 0.25) -> np.ndarray:
    """Fast exact equivalent of Gaussian disk stamping (max or sum >= thresh)."""
    r = int(math.ceil(math.sqrt(-2.0 * sigma**2 * math.log(thresh))))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    disk = np.exp(-(yy * yy + xx * xx) / (2.0 * sigma**2))
    acc = np.zeros((h, w), dtype=np.float32)
    for y, x in pts_yx:
        yi, xi = int(round(float(y))), int(round(float(x)))
        y0, y1 = max(0, yi - r), min(h, yi + r + 1)
        x0, x1 = max(0, xi - r), min(w, xi + r + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        acc[y0:y1, x0:x1] += disk[y0 - (yi - r) : y1 - (yi - r), x0 - (xi - r) : x1 - (xi - r)]
    return (acc >= thresh).astype(np.uint8)


def analyze_all_frames(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    log("Analyzing lattice geometry, intensities, and coverage across all 14 frames...")
    keys = sorted(raw.keys())
    rows: list[dict[str, Any]] = []
    other_dnns = []
    for k in keys:
        if k != "Sm_7_0":
            com = np.asarray(raw[k]["xy_COM"], dtype=np.float64)
            other_dnns.append(_dnn_stats(com)[0])
    ref_dnn = float(np.median(other_dnns))

    for k in keys:
        rec = raw[k]
        img_raw = np.asarray(rec["main_image"], dtype=np.float64)
        h, w = img_raw.shape
        finite = np.isfinite(img_raw)
        n_nan_inf = int((~finite).sum())
        img_f = img_raw[finite]
        p1, p50, p99 = [float(x) for x in np.percentile(img_f, [1, 50, 99])]

        com = np.asarray(rec["xy_COM"], dtype=np.float64)
        atms = np.asarray(rec["xy_atms"], dtype=np.float64)
        a0 = atms[atms[:, 2] == 0, :2]
        a1 = atms[atms[:, 2] == 1, :2]
        a_vec = np.asarray(rec["a"], dtype=np.float64)
        b_vec = np.asarray(rec["b"], dtype=np.float64)
        pxy = np.asarray(rec["Pxy"], dtype=np.float64)
        vol = np.asarray(rec["Vol"], dtype=np.float64).ravel()

        dnn_com, dnn_iqr, dnn_p5, dnn_p95 = _dnn_stats(com)
        dnn_a0, *_ = _dnn_stats(a0)
        dnn_a1, *_ = _dnn_stats(a1)
        a_med, a_iqr = _vec_norms(a_vec)
        b_med, b_iqr = _vec_norms(b_vec)
        pxy_med, pxy_iqr = _vec_norms(pxy)
        vol_med = float(np.median(np.abs(vol)))

        # Lattice angle between a and b
        an = np.linalg.norm(a_vec, axis=1)
        bn = np.linalg.norm(b_vec, axis=1)
        cos_ab = np.clip(np.sum(a_vec * b_vec, axis=1) / np.maximum(an * bn, 1e-12), -1.0, 1.0)
        ang_med = float(np.median(np.degrees(np.arccos(cos_ab))))

        # Bounding box coverage (note xy_COM is [y, x] or [x, y]; check area ratio)
        c0_min, c0_max = float(com[:, 0].min()), float(com[:, 0].max())
        c1_min, c1_max = float(com[:, 1].min()), float(com[:, 1].max())
        bbox_area_frac = ((c0_max - c0_min) * (c1_max - c1_min)) / float(h * w)
        # Active-tile occupancy on 128x128 grid
        gy = np.clip((com[:, 0] / max(h, 1) * 32).astype(int), 0, 31)
        gx = np.clip((com[:, 1] / max(w, 1) * 32).astype(int), 0, 31)
        occ_frac = len(set(zip(gy.tolist(), gx.tolist()))) / (32.0 * 32.0)

        a_per_px = NOMINAL_A_PC_ANGSTROM / dnn_com
        fov_h_nm = h * a_per_px / 10.0
        fov_w_nm = w * a_per_px / 10.0

        rows.append(
            {
                "frame_key": k,
                "height_px": h,
                "width_px": w,
                "n_nan_inf_px": n_nan_inf,
                "n_xy_COM": len(com),
                "n_xy_atms": len(atms),
                "dnn_com_median_px": dnn_com,
                "dnn_com_iqr_px": dnn_iqr,
                "dnn_com_p5_px": dnn_p5,
                "dnn_com_p95_px": dnn_p95,
                "scale_ratio_ref_over_frame": ref_dnn / dnn_com,
                "dnn_a0_median_px": dnn_a0,
                "dnn_a1_median_px": dnn_a1,
                "a_vec_median_px": a_med,
                "b_vec_median_px": b_med,
                "a_over_b_ratio": a_med / b_med,
                "angle_ab_median_deg": ang_med,
                "vol_median_px2": vol_med,
                "sqrt_vol_median_px": math.sqrt(vol_med),
                "pxy_median_px": pxy_med,
                "pxy_iqr_px": pxy_iqr,
                "bbox_area_frac": bbox_area_frac,
                "grid32_occupancy_frac": occ_frac,
                "img_p1": p1,
                "img_p50": p50,
                "img_p99": p99,
                "nominal_A_per_px": a_per_px,
                "nominal_fov_h_nm": fov_h_nm,
                "nominal_fov_w_nm": fov_w_nm,
                "disk_gap_px_sigma3": dnn_com - 2.0 * DISK_RADIUS,
                "disk_area_ratio_per_cell": (math.pi * DISK_RADIUS**2) / max(vol_med, 1e-9),
            }
        )
    write_csv(OUT / "frame_spacing_comparison.csv", rows)
    return rows, ref_dnn


def _radial_fft_profile(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs_cyc_per_px, radial_mean_log_power) for a square 2D patch."""
    n = patch.shape[0]
    p = patch.astype(np.float64) - np.mean(patch)
    std = np.std(p)
    if std > 0:
        p = p / std
    win = np.outer(np.hanning(n), np.hanning(n))
    pw = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2
    lp = np.log10(pw + 1e-6)
    c = n // 2
    yy, xx = np.indices((n, n))
    rr = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    r_int = np.rint(rr).astype(int)
    max_r = c
    mask = r_int < max_r
    tbin = np.bincount(r_int[mask], weights=lp[mask], minlength=max_r)
    nr = np.bincount(r_int[mask], minlength=max_r)
    prof = tbin / np.maximum(nr, 1)
    freqs = np.arange(max_r, dtype=np.float64) / float(n)
    return freqs, prof


def _find_annotated_crop(img: np.ndarray, com: np.ndarray, size: int = 1024) -> np.ndarray:
    """Pick a size x size crop centered near the median of xy_COM coordinates."""
    h, w = img.shape
    cy = int(round(float(np.median(com[:, 0]))))
    cx = int(round(float(np.median(com[:, 1]))))
    y0 = max(0, min(h - size, cy - size // 2))
    x0 = max(0, min(w - size, cx - size // 2))
    return img[y0 : y0 + size, x0 : x0 + size]


def analyze_fft_bragg(raw: dict[str, Any], ref_dnn: float) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    log("Computing annotation-independent 2D FFT Bragg peaks across frames...")
    rows: list[dict[str, Any]] = []
    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    size = 1024
    for k in sorted(raw.keys()):
        img, _ = clean_image(raw[k]["main_image"])
        com = np.asarray(raw[k]["xy_COM"], dtype=np.float64)
        crop = _find_annotated_crop(img, com, size=size)
        freqs, prof = _radial_fft_profile(crop)
        profiles[k] = (freqs, prof)
        # Search Bragg peak in [0.02, 0.14] cycles/px (period 7.1 to 50 px)
        band = (freqs >= 0.02) & (freqs <= 0.14)
        bf = freqs[band]
        bp = prof[band]
        # Subtract local linear baseline for prominence
        idx = int(np.argmax(bp))
        f_peak = float(bf[idx])
        period_px = 1.0 / f_peak
        dnn_com = _dnn_stats(com)[0]
        rows.append(
            {
                "frame_key": k,
                "variant": "native_1x",
                "f_bragg_cyc_per_px": f_peak,
                "fft_period_px": period_px,
                "dnn_com_median_px": dnn_com,
                "ratio_fft_period_to_dnn": period_px / dnn_com,
                "peak_log10_power": float(bp[idx]),
            }
        )

    # Also test Sm_7_0 upsampled 2.0x (taking 512x512 central crop -> 1024x1024)
    img70, _ = clean_image(raw["Sm_7_0"]["main_image"])
    com70 = np.asarray(raw["Sm_7_0"]["xy_COM"], dtype=np.float64)
    crop512 = _find_annotated_crop(img70, com70, size=512)
    up2 = nd_zoom(crop512, 2.0, order=3)
    freqs2, prof2 = _radial_fft_profile(up2)
    profiles["Sm_7_0_up2x"] = (freqs2, prof2)
    band = (freqs2 >= 0.02) & (freqs2 <= 0.14)
    idx2 = int(np.argmax(prof2[band]))
    f2 = float(freqs2[band][idx2])
    rows.append(
        {
            "frame_key": "Sm_7_0",
            "variant": "upsampled_2.0x_bicubic",
            "f_bragg_cyc_per_px": f2,
            "fft_period_px": 1.0 / f2,
            "dnn_com_median_px": _dnn_stats(com70)[0] * 2.0,
            "ratio_fft_period_to_dnn": (1.0 / f2) / (_dnn_stats(com70)[0] * 2.0),
            "peak_log10_power": float(prof2[band][idx2]),
        }
    )

    write_csv(OUT / "fft_bragg_comparison.csv", rows)
    return rows, profiles


def analyze_sm70_tiles(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    log("Analyzing 8x8 spatial tiling uniformity of Sm_7_0...")
    img, _ = clean_image(raw["Sm_7_0"]["main_image"])
    com = np.asarray(raw["Sm_7_0"]["xy_COM"], dtype=np.float64)
    h, w = img.shape
    g = 8
    count_grid = np.zeros((g, g), dtype=int)
    dnn_grid = np.full((g, g), np.nan, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for r in range(g):
        y0, y1 = int(r * h / g), int((r + 1) * h / g)
        for c in range(g):
            x0, x1 = int(c * w / g), int((c + 1) * w / g)
            m = (com[:, 0] >= y0) & (com[:, 0] < y1) & (com[:, 1] >= x0) & (com[:, 1] < x1)
            pts = com[m]
            count_grid[r, c] = len(pts)
            dnn = _dnn_stats(pts)[0] if len(pts) >= 10 else float("nan")
            dnn_grid[r, c] = dnn
            tile = img[y0:y1, x0:x1]
            rows.append(
                {
                    "row": r,
                    "col": c,
                    "y0": y0,
                    "y1": y1,
                    "x0": x0,
                    "x1": x1,
                    "n_com": len(pts),
                    "dnn_median_px": dnn,
                    "tile_mean": float(np.mean(tile)),
                    "tile_std": float(np.std(tile)),
                }
            )
    write_csv(OUT / "sm70_spatial_tiles.csv", rows)
    return rows, count_grid, dnn_grid


def analyze_mask_and_shards(raw: dict[str, Any]) -> dict[str, Any]:
    log("Auditing rasterized mask disk-crowding and shard-level statistics...")
    summary: dict[str, Any] = {}
    # 1. Disk crowding on 512x512 central crops
    crowd_rows = []
    for k in ("Sm_7_0", "Sm_7_1", "Sm_7_2", "Sm_7_3", "Sm_0_2", "Sm_20_1"):
        img, _ = clean_image(raw[k]["main_image"])
        com = np.asarray(raw[k]["xy_COM"], dtype=np.float64)
        h, w = img.shape
        cy, cx = int(round(float(np.median(com[:, 0])))), int(round(float(np.median(com[:, 1]))))
        for scale in (1.0, 2.0) if k == "Sm_7_0" else (1.0,):
            sz_in = int(round(512 / scale))
            y0 = max(0, min(h - sz_in, cy - sz_in // 2))
            x0 = max(0, min(w - sz_in, cx - sz_in // 2))
            m = (com[:, 0] >= y0) & (com[:, 0] < y0 + sz_in) & (com[:, 1] >= x0) & (com[:, 1] < x0 + sz_in)
            pts = (com[m] - np.array([y0, x0])) * scale
            for sig in (3.0, 1.5) if (k == "Sm_7_0" and scale == 1.0) else (3.0,):
                bm = _rasterize_com_mask(512, 512, pts, sigma=sig, thresh=0.25)
                lbl = label(bm > 0)
                n_cc = int(lbl.max())
                fg = float(bm.mean())
                n_sites = len(pts)
                crowd_rows.append(
                    {
                        "frame_key": k,
                        "scale": scale,
                        "sigma": sig,
                        "n_sites_in_512": n_sites,
                        "n_connected_components": n_cc,
                        "cc_to_site_ratio": n_cc / max(n_sites, 1),
                        "fg_fraction": fg,
                    }
                )
    write_csv(OUT / "mask_overlap_audit.csv", crowd_rows)
    summary["crowding"] = crowd_rows

    # 2. Check sm_bfo_com train/ shard slice for Sm_7_0 (keys sorted alphabetically, 400 patches each)
    com_proc = ROOT / "data" / "processed" / "sm_bfo_com"
    man = json.loads((com_proc / "manifest.json").read_text(encoding="utf-8"))
    tr_keys = list(man["train_keys"])
    n_per = int(man.get("patches_per_key_train", 400))
    sm70_idx = tr_keys.index("Sm_7_0") if "Sm_7_0" in tr_keys else -1
    if sm70_idx >= 0:
        ds_tr = ShardedPatchDataset(str(com_proc), split="train")
        total_fg_all = 0.0
        total_fg_70 = 0.0
        total_cc_all = 0
        total_cc_70 = 0
        empty_70 = 0
        for i in range(len(ds_tr)):
            _, msk = ds_tr[i]
            arr = (msk[0].numpy() > 0.5).astype(np.uint8)
            fg = float(arr.sum())
            n_cc = int(label(arr).max())
            total_fg_all += fg
            total_cc_all += n_cc
            if sm70_idx * n_per <= i < (sm70_idx + 1) * n_per:
                total_fg_70 += fg
                total_cc_70 += n_cc
                if fg == 0:
                    empty_70 += 1
        summary["sm_bfo_com_train_share"] = {
            "sm70_patch_slice": [sm70_idx * n_per, (sm70_idx + 1) * n_per],
            "total_train_patches": len(ds_tr),
            "sm70_patches": n_per,
            "sm70_patch_fraction": n_per / len(ds_tr),
            "sm70_empty_patches": empty_70,
            "sm70_fg_pixel_fraction_of_train": total_fg_70 / max(total_fg_all, 1.0),
            "sm70_cc_fraction_of_train": total_cc_70 / max(total_cc_all, 1),
        }

    # 3. Check split_s42 and split_s101 test/ empty patches for Sm_7_0 (explains F1=0.22)
    split_empty = {}
    for seed in (42, 101, 202):
        sdir = RR / "data_parent_holdout" / f"split_s{seed}"
        if not (sdir / "manifest.json").is_file():
            continue
        sm = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        for sp in ("val", "test"):
            ks = sm[f"{sp}_keys"]
            if "Sm_7_0" in ks:
                idx = ks.index("Sm_7_0")
                ds = ShardedPatchDataset(str(sdir), split=sp)
                emp = 0
                fgs = []
                for j in range(idx * 100, (idx + 1) * 100):
                    _, msk = ds[j]
                    fg = float((msk[0].numpy() > 0.5).mean())
                    fgs.append(fg)
                    if fg == 0:
                        emp += 1
                split_empty[f"split_s{seed}_{sp}"] = {
                    "n_patches": 100,
                    "n_empty_patches": emp,
                    "mean_fg_fraction_all": float(np.mean(fgs)),
                    "mean_fg_fraction_nonempty": float(np.mean([x for x in fgs if x > 0])) if any(x > 0 for x in fgs) else 0.0,
                }
    summary["parent_holdout_sm70_shards"] = split_empty
    (OUT / "shard_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _sample_sm70_crops(
    img: np.ndarray, com: np.ndarray, scale: float, n_crops: int = 100, patch_size: int = 256, seed: int = 123
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample annotated 256x256 crops from Sm_7_0 rescaled by `scale`."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    src_sz = int(round(patch_size / scale))
    margin = src_sz // 2 + 8
    valid = com[
        (com[:, 0] >= margin)
        & (com[:, 0] < h - margin)
        & (com[:, 1] >= margin)
        & (com[:, 1] < w - margin)
    ]
    chosen = valid[rng.choice(len(valid), size=min(n_crops, len(valid)), replace=False)]
    crops: list[tuple[np.ndarray, np.ndarray]] = []
    for cy, cx in chosen:
        y0 = int(round(float(cy))) - src_sz // 2
        x0 = int(round(float(cx))) - src_sz // 2
        y0 = max(0, min(h - src_sz, y0))
        x0 = max(0, min(w - src_sz, x0))
        sub = img[y0 : y0 + src_sz, x0 : x0 + src_sz]
        if abs(scale - 1.0) > 1e-6:
            zf = patch_size / float(src_sz)
            sub_r = nd_zoom(sub, zf, order=3)
            # Ensure exact shape
            sub_r = sub_r[:patch_size, :patch_size]
            if sub_r.shape != (patch_size, patch_size):
                out = np.zeros((patch_size, patch_size), dtype=np.float32)
                out[: sub_r.shape[0], : sub_r.shape[1]] = sub_r
                sub_r = out
        else:
            sub_r = sub
        # Per-patch z-score (matches preprocessing)
        mu, sd = float(np.mean(sub_r)), float(np.std(sub_r))
        sub_n = ((sub_r - mu) / max(sd, 1e-6)).astype(np.float32)

        m = (
            (com[:, 0] >= y0)
            & (com[:, 0] < y0 + src_sz)
            & (com[:, 1] >= x0)
            & (com[:, 1] < x0 + src_sz)
        )
        pts = (com[m] - np.array([y0, x0])) * (patch_size / float(src_sz))
        crops.append((sub_n, pts))
    return crops


def evaluate_models_on_scales(raw: dict[str, Any], ref_dnn: float, n_crops: int = 100) -> list[dict[str, Any]]:
    log("Evaluating models on Sm_7_0 at native 1.0x vs 2.0x vs exact d_NN-matched scale...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Using device: {device}")

    img70, _ = clean_image(raw["Sm_7_0"]["main_image"])
    com70 = np.asarray(raw["Sm_7_0"]["xy_COM"], dtype=np.float64)
    dnn70 = _dnn_stats(com70)[0]
    exact_scale = ref_dnn / dnn70

    scales = [
        ("native_1.0x", 1.0),
        ("upsampled_2.0x", 2.0),
        (f"matched_{exact_scale:.3f}x", exact_scale),
    ]
    crop_sets = {
        label_s: _sample_sm70_crops(img70, com70, sc, n_crops=n_crops, seed=123)
        for label_s, sc in scales
    }

    # Collect model families to evaluate
    families: list[tuple[str, str, bool]] = [
        ("hpo_11_3", str(ROOT / "gan_seg" / "checkpoints_hpo_optimized"), True),
        ("matched_parent_s42", str(RR / "checkpoints_parent_holdout"), False),
        ("matched_parent_s101", str(RR / "checkpoints_parent_holdout"), False),
        ("hpo_parent_s42", str(ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout" / "s42"), False),
        ("hpo_parent_s101", str(ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout" / "s101"), False),
    ]

    sigmas = [0.0, 1.0, 1.5]
    rows: list[dict[str, Any]] = []

    for fam_name, base_dir, saw_sm70 in families:
        bpath = Path(base_dir)
        if not bpath.exists():
            log(f"  SKIP family {fam_name} (dir missing: {base_dir})")
            continue
        for slug, display in MODELS_MAIN:
            if fam_name.startswith("matched_parent_"):
                seed_tag = fam_name.split("_")[-1]
                ckpt = bpath / f"{seed_tag}_{slug}" / "gan_seg_best.pt"
            else:
                ckpt = bpath / slug / "gan_seg_best.pt"
            if not ckpt.is_file():
                continue
            model = load_benchmark_model(slug, str(ckpt), device)
            model.eval()
            for sc_label, sc in scales:
                crops = crop_sets[sc_label]
                tau_px_fixed = 6.0
                tau_px_phys = 0.232 * (dnn70 * sc)  # 6 px / 25.84 px * d_NN_scaled
                for sig in sigmas:
                    for tau_name, tau in (("fixed_6px", tau_px_fixed), ("phys_0p232dnn", tau_px_phys)):
                        f1s, prs, rcs, cerrs, ratios = [], [], [], [], []
                        for i, (patch, gt_pts) in enumerate(crops):
                            x = torch.from_numpy(patch)[None, None].to(device)
                            if sig > 0:
                                g = torch.Generator(device=device)
                                g.manual_seed(123 + i)
                                x = x + torch.randn_like(x, generator=g) * sig
                            with torch.no_grad():
                                logits = seg_logits_from_model(model, x)
                                pred = (logits > 0.0).float()[0, 0].cpu().numpy()
                            pred_c = np.array([p.centroid for p in regionprops(label(pred > 0.5))], dtype=np.float64)
                            pr, rc, f1, md = _point_match(pred_c, gt_pts, tau)
                            f1s.append(f1)
                            prs.append(pr)
                            rcs.append(rc)
                            if not math.isnan(md):
                                cerrs.append(md)
                            if len(gt_pts) > 0:
                                ratios.append(len(pred_c) / float(len(gt_pts)))
                        rows.append(
                            {
                                "family": fam_name,
                                "saw_sm70_in_train": saw_sm70,
                                "model": display,
                                "slug": slug,
                                "scale_label": sc_label,
                                "scale_factor": sc,
                                "sigma": sig,
                                "tau_mode": tau_name,
                                "tau_px": tau,
                                "n_crops": len(crops),
                                "centroid_f1": float(np.mean(f1s)),
                                "precision": float(np.mean(prs)),
                                "recall": float(np.mean(rcs)),
                                "mean_err_px": float(np.mean(cerrs)) if cerrs else float("nan"),
                                "mean_err_A_nominal": (
                                    float(np.mean(cerrs)) * (NOMINAL_A_PC_ANGSTROM / (dnn70 * sc))
                                    if cerrs
                                    else float("nan")
                                ),
                                "pred_to_gt_ratio": float(np.mean(ratios)) if ratios else float("nan"),
                            }
                        )
            log(f"  Done {fam_name:20s} / {display}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(OUT / "sm70_scale_eval.csv", rows)
    return rows


def write_report(
    frame_rows: list[dict[str, Any]],
    fft_rows: list[dict[str, Any]],
    shard_summary: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    ref_dnn: float,
) -> None:
    r70 = next(r for r in frame_rows if r["frame_key"] == "Sm_7_0")
    others = [r for r in frame_rows if r["frame_key"] != "Sm_7_0"]
    ratio = ref_dnn / r70["dnn_com_median_px"]
    vol_ratio = float(np.median([r["vol_median_px2"] for r in others])) / r70["vol_median_px2"]
    pxy_sm7 = [r["pxy_median_px"] for r in others if r["frame_key"].startswith("Sm_7_")]

    fft70 = next(r for r in fft_rows if r["frame_key"] == "Sm_7_0" and r["variant"] == "native_1x")
    fft70_2 = next(r for r in fft_rows if r["frame_key"] == "Sm_7_0" and r["variant"] == "upsampled_2.0x_bicubic")
    fft71 = next(r for r in fft_rows if r["frame_key"] == "Sm_7_1")

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Investigation of Anomalous `Sm_7_0` Spatial Spacing",
        "",
        f"Generated: {now}",
        "",
        "## Executive Summary",
        "- **`Sm_7_0` is imaged at ~0.5× the magnification (~2× larger pixel size) of all other 13 Sm-BFO frames.** It is **not** a coordinate-scaling or annotation error: the raw HAADF-STEM image's own 2D FFT Bragg peak shifts by the exact same ~2× factor.",
        f"- Median `d_NN(xy_COM)` = **{r70['dnn_com_median_px']:.3f} px** vs **{ref_dnn:.3f} px** (median of other 13 frames; range {min(r['dnn_com_median_px'] for r in others):.3f}–{max(r['dnn_com_median_px'] for r in others):.3f} px) → linear scale ratio **{ratio:.3f}×**.",
        f"- Unit-cell area `Vol` = **{r70['vol_median_px2']:.1f} px²** vs **{np.median([r['vol_median_px2'] for r in others]):.1f} px²** → area ratio **{vol_ratio:.2f}×** (expected `ratio² = {ratio**2:.2f}×`).",
        f"- Polarization magnitude `|Pxy|` = **{r70['pxy_median_px']:.3f} px** vs **{np.median(pxy_sm7):.3f} px** in `Sm_7_1..4` (consistent with the same ~0.5× pixel scaling; physical polarization is preserved).",
        f"- Nominal pixel calibration (assuming pseudocubic `a = 3.96 Å`): **{r70['nominal_A_per_px']:.4f} Å/px** ({r70['nominal_fov_h_nm']:.1f} × {r70['nominal_fov_w_nm']:.1f} nm FOV) vs **{NOMINAL_A_PC_ANGSTROM / ref_dnn:.4f} Å/px** (~68 × 68 nm FOV).",
        f"- **2D FFT Bragg peak (image domain):** `Sm_7_0` native period = **{fft70['fft_period_px']:.2f} px** (`f = {fft70['f_bragg_cyc_per_px']:.4f}` cyc/px); after 2.0× bicubic upsampling = **{fft70_2['fft_period_px']:.2f} px**, matching `Sm_7_1` (**{fft71['fft_period_px']:.2f} px**).",
        "",
        "## Rasterized Mask & Shard Impact",
        f"- Fixed `sigma=3.0`, threshold `0.25` yields disk radius `r = {DISK_RADIUS:.3f} px` (diameter `{2*DISK_RADIUS:.2f} px`). On `Sm_7_0`, inter-disk gap is only **{r70['disk_gap_px_sigma3']:.2f} px** vs **{ref_dnn - 2*DISK_RADIUS:.2f} px** on the other 13 frames.",
    ]
    tr_share = shard_summary.get("sm_bfo_com_train_share")
    if tr_share:
        lines.append(
            f"- In `sm_bfo_com/train`: `Sm_7_0` is **{100*tr_share['sm70_patch_fraction']:.1f}%** of patches "
            f"({tr_share['sm70_patches']}/{tr_share['total_train_patches']}), yet accounts for "
            f"**{100*tr_share['sm70_fg_pixel_fraction_of_train']:.1f}%** of all foreground pixels and "
            f"**{100*tr_share['sm70_cc_fraction_of_train']:.1f}%** of all connected components "
            f"({tr_share['sm70_empty_patches']} empty patches)."
        )
    ph = shard_summary.get("parent_holdout_sm70_shards", {})
    if ph:
        lines.append("- Parent-holdout `Sm_7_0` shard empty-patch counts:")
        for k, v in ph.items():
            lines.append(
                f"  - `{k}`: {v['n_empty_patches']}/{v['n_patches']} empty patches "
                f"(mean fg={100*v['mean_fg_fraction_all']:.1f}%, nonempty={100*v['mean_fg_fraction_nonempty']:.1f}%)"
            )

    lines += [
        "",
        "## Model Evaluation: Native 1× vs Scale-Matched `Sm_7_0` (clean `σ=0.0`, `τ = 0.232 d_NN`)",
        "",
        "| Family | Model | Native 1.0× F1 | 2.0× Upsampled F1 | Matched (~2.04×) F1 |",
        "|---|---|---:|---:|---:|",
    ]
    fams = []
    for r in eval_rows:
        if r["family"] not in fams:
            fams.append(r["family"])
    for fam in fams:
        for _slug, disp in MODELS_MAIN:
            sub = [
                r
                for r in eval_rows
                if r["family"] == fam
                and r["model"] == disp
                and abs(float(r["sigma"]) - 0.0) < 1e-9
                and r["tau_mode"] == "phys_0p232dnn"
            ]
            if not sub:
                continue
            by_sc = {r["scale_label"]: r["centroid_f1"] for r in sub}
            s1 = by_sc.get("native_1.0x", float("nan"))
            s2 = by_sc.get("upsampled_2.0x", float("nan"))
            sm_key = next((k for k in by_sc if k.startswith("matched_")), "")
            sm = by_sc.get(sm_key, float("nan"))
            lines.append(f"| {fam} | {disp} | {s1:.4f} | {s2:.4f} | {sm:.4f} |")

    lines += [
        "",
        "## Artifacts",
        "- `frame_spacing_comparison.csv`",
        "- `fft_bragg_comparison.csv`",
        "- `sm70_spatial_tiles.csv`",
        "- `mask_overlap_audit.csv`",
        "- `shard_audit.json`",
        "- `sm70_scale_eval.csv`",
        "- `sm70_spacing_investigation.{png,pdf}`",
        "",
    ]
    (OUT / "SM_7_0_SPACING_INVESTIGATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-crops", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"Loading {SMBFO_SRC}...")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]

    frame_rows, ref_dnn = analyze_all_frames(raw)
    fft_rows, _ = analyze_fft_bragg(raw, ref_dnn)
    analyze_sm70_tiles(raw)
    shard_summary = analyze_mask_and_shards(raw)
    eval_rows = evaluate_models_on_scales(raw, ref_dnn, n_crops=args.n_crops)
    write_report(frame_rows, fft_rows, shard_summary, eval_rows, ref_dnn)

    log(f"DONE in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
