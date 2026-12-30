"""Resolve the Gaussian-peak vs archived-coordinate alignment discrepancy.

A systematic ~1 px displacement exists between 2-D Gaussian intensity peaks
and the archived column / unit-cell coordinates. This runner tests whether
that displacement is a coordinate-convention artefact:

  * zero-based vs one-based indexing
  * (y, x) vs (x, y) ordering
  * crop-origin offsets
  * pixel-centre vs pixel-corner conventions
  * fixed one-pixel shifts
  * a dataset-wide offset estimated from training images only
  * a parent-specific intensity offset used only as a diagnostic control

Held-out images are used for intensity-peak agreement after any training-only
estimate. Rejected Gaussian fits and crop-boundary failures are counted
separately so the conventional-method coverage deficit can be decomposed.

The available data can test internal consistency. They cannot independently
validate physical column positions. Reports therefore do not claim physical
accuracy.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/coordinate_alignment/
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
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.spatial import cKDTree

from gan_seg.ce_eval_conventional_gaussian import (
    complete_neighborhood_mask,
    gaussian_iso,
    load_ml_predictions,
    map_columns,
    oracle_gaussian_localize,
)
from gan_seg.ce_eval_parent_holdout_geometry import (
    MATCH_PX,
    MODELS,
    load_or_build_split,
)
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.preprocess_dataset import clean_image

import warnings

warnings.filterwarnings("ignore", category=OptimizeWarning)

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "coordinate_alignment"
CACHE = OUT / "eval_cache"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]
FIT_SAMPLE = 1200
BOUNDARY_BAND_PX = 8.0
ALIGN_TOL_PX = 0.35
CONV_CACHE = FOLLOWUP / "conventional_gaussian" / "eval_cache"


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[coord_align {ts}] {msg}", flush=True)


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


_BOOL_TRUE = {"true", "1", "yes"}
_BOOL_FALSE = {"false", "0", "no"}


def _coerce_csv_value(value: str) -> Any:
    if value is None:
        return value
    text = str(value).strip()
    if text == "":
        return text
    low = text.lower()
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False
    if low in {"nan", "+nan", "-nan"}:
        return float("nan")
    try:
        if any(ch in text for ch in ".eE"):
            return float(text)
        return int(text)
    except ValueError:
        return text


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: _coerce_csv_value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _finite(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[np.isfinite(a)]


def _nanmedian(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.median(v)) if v.size else float("nan")


def _nanmean(a: np.ndarray) -> float:
    v = _finite(a)
    return float(np.mean(v)) if v.size else float("nan")


def _nanmad(a: np.ndarray) -> float:
    v = _finite(a)
    if v.size == 0:
        return float("nan")
    med = float(np.median(v))
    return float(np.median(np.abs(v - med)))


def detection_scores(pred: np.ndarray, gt: np.ndarray, match_px: float) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    n_gt = int(len(gt))
    n_pred = int(len(pred))
    pairs = greedy_match_indices(pred, gt, match_px)
    tp = len(pairs)
    fp = n_pred - tp
    fn = n_gt - tp
    rec = (tp / n_gt) if n_gt else float("nan")
    if n_gt:
        prec = (tp / n_pred) if n_pred else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    else:
        prec = float("nan")
        f1 = float("nan")
    if pairs:
        p_idx = np.array([p for p, _ in pairs], dtype=np.int64)
        g_idx = np.array([g for _, g in pairs], dtype=np.int64)
        loc = np.linalg.norm(pred[p_idx] - gt[g_idx], axis=1)
        loc_med = float(np.median(loc))
        loc_mae = float(np.mean(loc))
    else:
        loc_med = float("nan")
        loc_mae = float("nan")
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "loc_median_px": loc_med,
        "loc_mae_px": loc_mae,
        "coverage": rec,
    }


def fit_gaussian_diag(image: np.ndarray, yx: np.ndarray, win: int) -> dict[str, Any]:
    """Same acceptance rules as the conventional fitter, with a rejection reason."""
    y, x = float(yx[0]), float(yx[1])
    yi, xi = int(round(y)), int(round(x))
    win = int(max(3, win))
    h, w = image.shape
    seed = np.array([y, x], dtype=np.float64)
    out = {
        "ok": False,
        "reason": "ok",
        "fit_yx": seed,
        "amp": float("nan"),
        "sigma": float("nan"),
        "shift_px": float("nan"),
        "near_boundary": bool(
            y < BOUNDARY_BAND_PX
            or x < BOUNDARY_BAND_PX
            or y >= h - BOUNDARY_BAND_PX
            or x >= w - BOUNDARY_BAND_PX
        ),
    }
    if yi - win < 0 or xi - win < 0 or yi + win + 1 > h or xi + win + 1 > w:
        out["reason"] = "window_oob"
        return out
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
        out["reason"] = "optimizer_failed"
        return out
    fy, fx, sig = float(popt[1]), float(popt[2]), abs(float(popt[3]))
    shift = float(np.hypot(fy - y, fx - x))
    out["amp"] = float(popt[0])
    out["sigma"] = sig
    out["shift_px"] = shift
    if popt[0] <= 0:
        out["reason"] = "nonpositive_amplitude"
        return out
    if shift > max(2.2, 0.45 * win):
        out["reason"] = "excessive_shift"
        return out
    if not (0.45 <= sig <= max(6.5, win + 1.0)):
        out["reason"] = "sigma_out_of_range"
        return out
    out["ok"] = True
    out["fit_yx"] = np.array([fy, fx], dtype=np.float64)
    return out


def local_intensity(image: np.ndarray, pts: np.ndarray) -> float:
    h, w = image.shape
    vals = []
    for y, x in pts:
        yi, xi = int(round(float(y))), int(round(float(x)))
        if 1 <= yi < h - 1 and 1 <= xi < w - 1:
            vals.append(float(image[yi - 1 : yi + 2, xi - 1 : xi + 2].mean()))
    return float(np.mean(vals)) if vals else float("nan")


def parent_nn(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return float("nan")
    return float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))


def convention_audit(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(raw):
        img, _ = clean_image(raw[key]["main_image"])
        img = np.asarray(img, dtype=np.float64)
        h, w = img.shape
        atm = np.asarray(raw[key]["xy_atms"], dtype=np.float64)
        com = np.asarray(raw[key]["xy_COM"], dtype=np.float64)[:, :2]
        a = atm[atm[:, 2] == 1, :2]
        b = atm[atm[:, 2] == 0, :2]
        sample = a[:: max(1, len(a) // 400)]
        rows.append(
            {
                "parent": key,
                "image_h": h,
                "image_w": w,
                "n_a": int(len(a)),
                "n_b": int(len(b)),
                "n_com": int(len(com)),
                "a_y_min": float(a[:, 0].min()),
                "a_y_max": float(a[:, 0].max()),
                "a_x_min": float(a[:, 1].min()),
                "a_x_max": float(a[:, 1].max()),
                "com_y_min": float(com[:, 0].min()),
                "com_x_min": float(com[:, 1].min()),
                "coords_inside_0_based": bool(
                    a[:, 0].min() >= 0
                    and a[:, 1].min() >= 0
                    and a[:, 0].max() < h
                    and a[:, 1].max() < w
                ),
                "coords_compatible_with_1_based": bool(
                    a[:, 0].min() >= 1.0
                    and a[:, 1].min() >= 1.0
                    and a[:, 0].max() <= h
                    and a[:, 1].max() <= w
                ),
                "median_frac_y": float(np.median(np.abs(a[:, 0] - np.round(a[:, 0])))),
                "median_frac_x": float(np.median(np.abs(a[:, 1] - np.round(a[:, 1])))),
                "I_archived_yx": local_intensity(img, sample),
                "I_swapped_xy": local_intensity(img, sample[:, ::-1]),
                "I_minus_1": local_intensity(img, sample - 1.0),
                "I_plus_1": local_intensity(img, sample + 1.0),
                "I_minus_0p5": local_intensity(img, sample - 0.5),
                "I_plus_0p5": local_intensity(img, sample + 0.5),
                "image_mean": float(img.mean()),
                "is_anomalous_sm70": key == ANOMALOUS_PARENT,
            }
        )
        log(
            f"convention {key}: I_yx={rows[-1]['I_archived_yx']:.2f} "
            f"I_swap={rows[-1]['I_swapped_xy']:.2f} I-1={rows[-1]['I_minus_1']:.2f}"
        )
    return rows


def fit_parent_residuals(
    raw: dict[str, Any],
    key: str,
    rng: np.random.Generator,
    n_sample: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    img, _ = clean_image(raw[key]["main_image"])
    img = np.asarray(img, dtype=np.float64)
    atm = np.asarray(raw[key]["xy_atms"], dtype=np.float64)
    a_pts = atm[atm[:, 2] == 1, :2]
    b_pts = atm[atm[:, 2] == 0, :2]
    dnn = parent_nn(a_pts)
    win_a = max(3, int(round(0.22 * dnn)))
    win_b = max(3, int(round(0.18 * dnn)))
    n = min(n_sample, len(a_pts))
    choose = rng.choice(len(a_pts), size=n, replace=False)
    site_rows: list[dict[str, Any]] = []
    residuals = []
    fail_counts: dict[str, int] = defaultdict(int)
    n_ok = 0
    n_boundary = 0
    n_boundary_fail = 0
    for idx in choose:
        seed = a_pts[int(idx)]
        fit = fit_gaussian_diag(img, seed, win_a)
        fail_counts[fit["reason"] if not fit["ok"] else "ok"] += 1
        if fit["near_boundary"]:
            n_boundary += 1
            if not fit["ok"]:
                n_boundary_fail += 1
        dy = dx = float("nan")
        if fit["ok"]:
            delta = np.asarray(fit["fit_yx"], dtype=np.float64) - seed
            dy, dx = float(delta[0]), float(delta[1])
            residuals.append(delta)
            n_ok += 1
        site_rows.append(
            {
                "parent": key,
                "site": "A",
                "y_archived": float(seed[0]),
                "x_archived": float(seed[1]),
                "fit_ok": bool(fit["ok"]),
                "reason": fit["reason"],
                "dy_px": dy,
                "dx_px": dx,
                "shift_px": fit["shift_px"],
                "near_boundary": bool(fit["near_boundary"]),
            }
        )
    # Smaller B-site sample for completeness
    n_b = min(max(200, n_sample // 4), len(b_pts))
    choose_b = rng.choice(len(b_pts), size=n_b, replace=False) if len(b_pts) else []
    b_ok = 0
    b_res = []
    for idx in choose_b:
        seed = b_pts[int(idx)]
        fit = fit_gaussian_diag(img, seed, win_b)
        fail_counts[f"B_{fit['reason'] if not fit['ok'] else 'ok'}"] += 1
        if fit["ok"]:
            b_ok += 1
            b_res.append(np.asarray(fit["fit_yx"], dtype=np.float64) - seed)
    res = np.asarray(residuals, dtype=np.float64) if residuals else np.zeros((0, 2))
    bres = np.asarray(b_res, dtype=np.float64) if b_res else np.zeros((0, 2))
    summary = {
        "parent": key,
        "n_sampled_a": n,
        "n_fit_ok_a": n_ok,
        "fit_ok_fraction_a": (n_ok / n) if n else float("nan"),
        "n_sampled_b": int(n_b),
        "n_fit_ok_b": b_ok,
        "offset_y_px": _nanmedian(res[:, 0]) if len(res) else float("nan"),
        "offset_x_px": _nanmedian(res[:, 1]) if len(res) else float("nan"),
        "mean_dy_px": _nanmean(res[:, 0]) if len(res) else float("nan"),
        "mean_dx_px": _nanmean(res[:, 1]) if len(res) else float("nan"),
        "mad_dy_px": _nanmad(res[:, 0]) if len(res) else float("nan"),
        "mad_dx_px": _nanmad(res[:, 1]) if len(res) else float("nan"),
        "offset_norm_px": float(
            np.hypot(
                _nanmedian(res[:, 0]) if len(res) else np.nan,
                _nanmedian(res[:, 1]) if len(res) else np.nan,
            )
        ),
        "b_offset_y_px": _nanmedian(bres[:, 0]) if len(bres) else float("nan"),
        "b_offset_x_px": _nanmedian(bres[:, 1]) if len(bres) else float("nan"),
        "n_boundary_sampled": n_boundary,
        "n_boundary_fail": n_boundary_fail,
        "a_nn_px": dnn,
        "is_anomalous_sm70": key == ANOMALOUS_PARENT,
    }
    for reason, count in fail_counts.items():
        summary[f"count_{reason}"] = int(count)
    return summary, site_rows, res


def transform_points(pts: np.ndarray, name: str, offset: np.ndarray | None = None) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if name == "unmodified":
        return pts.copy()
    if name == "swap_xy":
        return pts[:, ::-1].copy()
    if name == "minus_one_both":
        return pts - 1.0
    if name == "plus_one_both":
        return pts + 1.0
    if name == "minus_half_both":
        return pts - 0.5
    if name == "plus_half_both":
        return pts + 0.5
    if name == "one_based_to_zero_based":
        return pts - 1.0
    if name in {"train_wide_offset", "parent_specific_offset"}:
        if offset is None:
            raise ValueError(name)
        return pts + np.asarray(offset, dtype=np.float64)
    raise KeyError(name)


def residual_after(res_yx: np.ndarray, applied_shift: np.ndarray) -> dict[str, float]:
    """Residuals after adding `applied_shift` to archived coords: (fit - archived')."""
    if len(res_yx) == 0:
        return {
            "median_dy": float("nan"),
            "median_dx": float("nan"),
            "median_norm": float("nan"),
            "mae_norm": float("nan"),
            "p95_norm": float("nan"),
        }
    shifted = res_yx - np.asarray(applied_shift, dtype=np.float64)
    norms = np.linalg.norm(shifted, axis=1)
    return {
        "median_dy": float(np.median(shifted[:, 0])),
        "median_dx": float(np.median(shifted[:, 1])),
        "median_norm": float(np.median(norms)),
        "mae_norm": float(np.mean(norms)),
        "p95_norm": float(np.quantile(norms, 0.95)),
    }


def load_split_manifest(seed: int) -> dict[str, Any]:
    path = (
        ROOT
        / "results_communications_engineering"
        / "reviewer_resolution"
        / "data_parent_holdout"
        / f"split_s{seed}"
        / "manifest.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def train_wide_offset(parent_summaries: dict[str, dict[str, Any]], train_keys: list[str]) -> np.ndarray:
    dys = [float(parent_summaries[k]["offset_y_px"]) for k in train_keys if k in parent_summaries]
    dxs = [float(parent_summaries[k]["offset_x_px"]) for k in train_keys if k in parent_summaries]
    return np.array([_nanmedian(np.asarray(dys)), _nanmedian(np.asarray(dxs))], dtype=np.float64)


def crop_boundary_audit(
    raw: dict[str, Any],
    seed: int,
    split: dict[str, Any],
    max_patches: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = split["n"] if max_patches is None else min(split["n"], max_patches)
    fail_rows = []
    patch_rows = []
    cache_path = CONV_CACHE / f"s{seed}_clean.npz"
    oracle = None
    if cache_path.is_file() and max_patches is None:
        z = np.load(cache_path, allow_pickle=True)
        oracle = [np.asarray(p, dtype=np.float64) for p in z["com_oracle"]]
    for i in range(n):
        parent = split["parents"][i]
        top, left = split["origins"][i]
        img = split["imgs"][i][0].numpy()
        a_gt, b_gt, c_gt = map_columns(raw, parent, top, left)
        complete = complete_neighborhood_mask(raw, parent, top, left, c_gt)
        dnn = parent_nn(a_gt) if len(a_gt) >= 2 else 25.0
        win_a = max(3, int(round(0.22 * dnn)))
        win_b = max(3, int(round(0.18 * dnn)))
        reasons = defaultdict(int)
        n_a_fail = n_b_fail = 0
        n_a_bound = n_b_bound = 0
        for p in a_gt:
            fit = fit_gaussian_diag(img, p, win_a)
            if not fit["ok"]:
                n_a_fail += 1
                reasons[f"A_{fit['reason']}"] += 1
            if fit["near_boundary"]:
                n_a_bound += 1
        for p in b_gt:
            fit = fit_gaussian_diag(img, p, win_b)
            if not fit["ok"]:
                n_b_fail += 1
                reasons[f"B_{fit['reason']}"] += 1
            if fit["near_boundary"]:
                n_b_bound += 1
        ora = oracle_gaussian_localize(img, a_gt, b_gt, dnn if np.isfinite(dnn) else 25.0)
        n_com = int(len(c_gt))
        n_complete = int(np.sum(complete)) if len(complete) else 0
        n_oracle = int(len(ora["COM"]))
        if oracle is not None:
            n_oracle_cached = int(len(oracle[i]))
        else:
            n_oracle_cached = n_oracle
        rec = {
            "split_seed": seed,
            "parent": parent,
            "patch_index": i,
            "n_gt_com": n_com,
            "n_complete_neighborhood": n_complete,
            "n_incomplete_neighborhood": n_com - n_complete,
            "n_a": int(len(a_gt)),
            "n_b": int(len(b_gt)),
            "n_a_fit_fail": n_a_fail,
            "n_b_fit_fail": n_b_fail,
            "n_a_near_boundary": n_a_bound,
            "n_b_near_boundary": n_b_bound,
            "n_oracle_com": n_oracle,
            "n_oracle_com_cached": n_oracle_cached,
            "oracle_coverage": (n_oracle / n_com) if n_com else float("nan"),
            "complete_fraction": (n_complete / n_com) if n_com else float("nan"),
        }
        rec.update({k: int(v) for k, v in reasons.items()})
        patch_rows.append(rec)
        fail_rows.append(rec)
        if (i + 1) % 50 == 0 or i + 1 == n:
            log(f"  crop/fit audit s{seed} {i+1}/{n}")
    return fail_rows, patch_rows


def score_localization(
    raw: dict[str, Any],
    seed: int,
    split: dict[str, Any],
    transforms: dict[str, np.ndarray | None],
    max_patches: int | None,
) -> list[dict[str, Any]]:
    n = split["n"] if max_patches is None else min(split["n"], max_patches)
    conv_path = CONV_CACHE / f"s{seed}_clean.npz"
    if not conv_path.is_file():
        log(f"WARN missing conventional cache {conv_path}")
        return []
    z = np.load(conv_path, allow_pickle=True)
    methods: dict[str, list[np.ndarray]] = {
        "conventional_gaussian": [np.asarray(p, dtype=np.float64) for p in z["com_pred"][:n]],
        "oracle_gaussian": [np.asarray(p, dtype=np.float64) for p in z["com_oracle"][:n]],
    }
    for display, slug in MODELS:
        ml = load_ml_predictions(seed, slug, "clean", n)
        if ml is not None:
            methods[display] = ml
    rows = []
    for method, preds in methods.items():
        for tname, offset in transforms.items():
            if tname.startswith("_"):
                continue
            pooled = []
            parent_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
            for i in range(n):
                parent = split["parents"][i]
                gt = np.asarray(split["gt_raw"][i], dtype=np.float64)
                if tname == "parent_specific_offset":
                    shift = transforms["_parent_offsets"][parent]  # type: ignore[index]
                    gt_t = transform_points(gt, "parent_specific_offset", shift)
                elif tname == "train_wide_offset":
                    gt_t = transform_points(gt, "train_wide_offset", offset)
                else:
                    gt_t = transform_points(gt, tname, offset)
                sc = detection_scores(preds[i], gt_t, MATCH_PX)
                parent_metrics[parent].append(sc)
                pooled.append(sc)
            for parent, plist in parent_metrics.items():
                tp = sum(r["tp"] for r in plist)
                fp = sum(r["fp"] for r in plist)
                fn = sum(r["fn"] for r in plist)
                n_gt = sum(r["n_gt"] for r in plist)
                n_pred = sum(r["n_pred"] for r in plist)
                rec = (tp / n_gt) if n_gt else float("nan")
                if n_gt:
                    prec = (tp / n_pred) if n_pred else 0.0
                    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                else:
                    prec = f1 = float("nan")
                loc_vals = [r["loc_median_px"] for r in plist if np.isfinite(r["loc_median_px"])]
                rows.append(
                    {
                        "split_seed": seed,
                        "method": method,
                        "reference_transform": tname,
                        "parent": parent,
                        "n_gt": n_gt,
                        "n_pred": n_pred,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": prec,
                        "recall": rec,
                        "f1_micro": f1,
                        "loc_median_px": float(np.median(loc_vals)) if loc_vals else float("nan"),
                        "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
                    }
                )
            log(f"  scored {method} s{seed} transform={tname}")
    return rows


def write_protocol() -> None:
    text = """# Coordinate-alignment discrepancy

## Question
Do Gaussian intensity peaks and archived column coordinates disagree because of
indexing, axis order, crop offsets or pixel-centre conventions, or does a
residual disagreement remain after those conventions are tested?

## Procedure
1. Audit archived coordinates against image shape, axis order and local intensity.
2. Fit isotropic 2-D Gaussians at archived A-sites and record signed `(dy, dx)`.
3. Compare unmodified coordinates with:
   - swapped axes
   - a fixed one-pixel shift on both axes (equivalently 1-based → 0-based)
   - half-pixel pixel-centre shifts
   - a dataset-wide offset estimated from **training parents only**
   - a parent-specific intensity offset as a diagnostic control
4. Score intensity-peak agreement on held-out parents.
5. Re-score conventional and neural localization under each reference transform.
6. Break down rejected Gaussian fits and incomplete crop neighbourhoods.

## What this experiment can and cannot claim
Internal consistency between intensity peaks and archived coordinates can be
tested. Independently validated physical column positions cannot be established
from these files alone.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def write_report(
    convention_rows: list[dict[str, Any]],
    parent_rows: list[dict[str, Any]],
    transform_rows: list[dict[str, Any]],
    loc_rows: list[dict[str, Any]],
    fail_summary: list[dict[str, Any]],
    verdict: dict[str, Any],
    elapsed: float,
) -> None:
    def fmt(x: Any, nd: int = 3) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "NA"
        return f"{v:.{nd}f}" if np.isfinite(v) else "NA"

    lines = [
        "# Coordinate-alignment discrepancy",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## Verdict",
        f"- Axis order consistent with `(y, x)`: **{verdict['axis_order_ok']}**",
        f"- One-pixel / one-based conversion removes the bulk of the offset: **{verdict['one_pixel_explains']}**",
        f"- Training-only offset applied to held-out parents, median residual: **{fmt(verdict['heldout_train_wide_median_norm'])} px**",
        f"- Unmodified held-out median residual: **{fmt(verdict['heldout_unmodified_median_norm'])} px**",
        f"- Fixed −1 px held-out median residual: **{fmt(verdict['heldout_minus_one_median_norm'])} px**",
        f"- Residual after training-only alignment still above {ALIGN_TOL_PX} px: **{verdict['residual_unresolved']}**",
        "",
        verdict["statement"],
        "",
        "These files do not independently validate physical column positions.",
        "",
        "## Per-parent signed residuals (Gaussian − archived A-sites)",
        "",
        "| Parent | dy (px) | dx (px) | |d| (px) | Fit OK | MAD dy | MAD dx |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in parent_rows:
        lines.append(
            f"| {r['parent']} | {fmt(r['offset_y_px'])} | {fmt(r['offset_x_px'])} | "
            f"{fmt(r['offset_norm_px'])} | {fmt(r['fit_ok_fraction_a'])} | "
            f"{fmt(r['mad_dy_px'])} | {fmt(r['mad_dx_px'])} |"
        )
    lines += [
        "",
        "## Held-out intensity-peak agreement",
        "",
        "| Split | Transform | Held-out median |d| (px) | Held-out MAE (px) |",
        "|---|---|---:|---:|",
    ]
    for r in transform_rows:
        lines.append(
            f"| s{r['split_seed']} | `{r['reference_transform']}` | "
            f"{fmt(r['heldout_median_norm_px'])} | {fmt(r['heldout_mae_norm_px'])} |"
        )
    lines += [
        "",
        "## Localization sensitivity to reference choice (clean, parent-mean)",
        "",
        "| Method | Transform | F1 | Loc median (px) |",
        "|---|---|---:|---:|",
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in loc_rows:
        grouped[(r["method"], r["reference_transform"])].append(r)
    for (method, tname), rows in sorted(grouped.items()):
        f1 = _nanmean(np.array([r["f1_micro"] for r in rows], dtype=np.float64))
        loc = _nanmean(np.array([r["loc_median_px"] for r in rows], dtype=np.float64))
        lines.append(f"| {method} | `{tname}` | {fmt(f1)} | {fmt(loc)} |")
    lines += [
        "",
        "## Gaussian fitting / crop-boundary breakdown",
        "",
        "| Split | Incomplete-neighbourhood fraction | Oracle coverage | A-site fit fail / site | Boundary A-sites / site |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in fail_summary:
        lines.append(
            f"| s{r['split_seed']} | {fmt(r['incomplete_fraction'])} | {fmt(r['oracle_coverage'])} | "
            f"{fmt(r['a_fit_fail_per_site'])} | {fmt(r['a_boundary_per_site'])} |"
        )
    lines += [
        "",
        "## Convention audit notes",
        f"- Median archived-site local intensity vs swapped axes: "
        f"{fmt(_nanmean(np.array([r['I_archived_yx'] for r in convention_rows])))} vs "
        f"{fmt(_nanmean(np.array([r['I_swapped_xy'] for r in convention_rows])))}.",
        "- Crop mapping uses `coord - (top, left)` with integer origins replayed from the parent-holdout RNG.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `convention_audit.csv`",
        "- `parent_signed_residuals.csv`",
        "- `site_residuals.csv`",
        "- `heldout_alignment_summary.csv`",
        "- `localization_by_reference.csv`",
        "- `gaussian_failure_patch.csv`",
    ]
    (OUT / "COORDINATE_ALIGNMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_protocol()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    n_sample = 80 if args.smoke else FIT_SAMPLE
    max_patches = 12 if args.smoke else None
    if args.smoke:
        seeds = seeds[:1]

    log(f"start smoke={args.smoke} seeds={seeds} n_sample={n_sample}")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    rng = np.random.default_rng(42)

    convention_rows = convention_audit(raw)
    write_csv(OUT / "convention_audit.csv", convention_rows)

    parent_rows = []
    site_rows: list[dict[str, Any]] = []
    residual_bank: dict[str, np.ndarray] = {}
    parent_summaries: dict[str, dict[str, Any]] = {}
    for key in sorted(raw):
        summary, sites, res = fit_parent_residuals(raw, key, rng, n_sample)
        parent_rows.append(summary)
        parent_summaries[key] = summary
        residual_bank[key] = res
        site_rows.extend(sites)
        log(
            f"residuals {key}: dy={summary['offset_y_px']:.3f} dx={summary['offset_x_px']:.3f} "
            f"ok={summary['n_fit_ok_a']}/{summary['n_sampled_a']}"
        )
    write_csv(OUT / "parent_signed_residuals.csv", parent_rows)
    write_csv(OUT / "site_residuals.csv", site_rows)

    transform_rows = []
    loc_rows: list[dict[str, Any]] = []
    fail_patch_rows: list[dict[str, Any]] = []
    for seed in seeds:
        man = load_split_manifest(seed)
        train_keys = list(man["train_keys"])
        test_keys = list(man["test_keys"])
        train_off = train_wide_offset(parent_summaries, train_keys)
        log(f"s{seed} train-wide offset dy={train_off[0]:.3f} dx={train_off[1]:.3f}")
        candidates = [
            ("unmodified", np.zeros(2)),
            ("swap_xy", None),
            ("minus_one_both", np.array([-1.0, -1.0])),
            ("plus_one_both", np.array([1.0, 1.0])),
            ("minus_half_both", np.array([-0.5, -0.5])),
            ("plus_half_both", np.array([0.5, 0.5])),
            ("one_based_to_zero_based", np.array([-1.0, -1.0])),
            ("train_wide_offset", train_off),
            ("parent_specific_offset", None),
        ]
        for tname, shift in candidates:
            held_metrics = []
            for pk in test_keys:
                res = residual_bank[pk]
                if tname == "swap_xy":
                    # Residuals after swapping archived axes cannot reuse (fit - archived)
                    # without refitting; score via intensity instead.
                    continue
                if tname == "parent_specific_offset":
                    applied = np.array(
                        [parent_summaries[pk]["offset_y_px"], parent_summaries[pk]["offset_x_px"]],
                        dtype=np.float64,
                    )
                else:
                    applied = np.asarray(shift, dtype=np.float64)
                held_metrics.append(residual_after(res, applied))
            if tname == "swap_xy":
                # Intensity check: swapped coordinates should leave atomic columns.
                inten = []
                for pk in test_keys:
                    img, _ = clean_image(raw[pk]["main_image"])
                    atm = np.asarray(raw[pk]["xy_atms"], dtype=np.float64)
                    a = atm[atm[:, 2] == 1, :2]
                    sample = a[:: max(1, len(a) // 300)]
                    inten.append(local_intensity(np.asarray(img, dtype=np.float64), sample[:, ::-1]))
                transform_rows.append(
                    {
                        "split_seed": seed,
                        "reference_transform": tname,
                        "train_offset_y_px": float(train_off[0]),
                        "train_offset_x_px": float(train_off[1]),
                        "heldout_median_norm_px": float("nan"),
                        "heldout_mae_norm_px": float("nan"),
                        "heldout_median_dy_px": float("nan"),
                        "heldout_median_dx_px": float("nan"),
                        "heldout_swapped_intensity": float(np.mean(inten)) if inten else float("nan"),
                        "uses_heldout_parent_offset": False,
                    }
                )
                continue
            transform_rows.append(
                {
                    "split_seed": seed,
                    "reference_transform": tname,
                    "train_offset_y_px": float(train_off[0]),
                    "train_offset_x_px": float(train_off[1]),
                    "heldout_median_norm_px": _nanmean(np.array([m["median_norm"] for m in held_metrics])),
                    "heldout_mae_norm_px": _nanmean(np.array([m["mae_norm"] for m in held_metrics])),
                    "heldout_median_dy_px": _nanmean(np.array([m["median_dy"] for m in held_metrics])),
                    "heldout_median_dx_px": _nanmean(np.array([m["median_dx"] for m in held_metrics])),
                    "heldout_swapped_intensity": float("nan"),
                    "uses_heldout_parent_offset": tname == "parent_specific_offset",
                }
            )

        split = load_or_build_split(raw, seed)
        parent_offsets = {
            pk: np.array(
                [parent_summaries[pk]["offset_y_px"], parent_summaries[pk]["offset_x_px"]],
                dtype=np.float64,
            )
            for pk in split["test_keys"]
        }
        transforms = {
            "unmodified": np.zeros(2),
            "minus_one_both": np.array([-1.0, -1.0]),
            "minus_half_both": np.array([-0.5, -0.5]),
            "train_wide_offset": train_off,
            "parent_specific_offset": np.zeros(2),
            "_parent_offsets": parent_offsets,  # type: ignore[dict-item]
        }
        loc_rows.extend(score_localization(raw, seed, split, transforms, max_patches))
        _, patch_fail = crop_boundary_audit(raw, seed, split, max_patches)
        fail_patch_rows.extend(patch_fail)

    write_csv(OUT / "heldout_alignment_summary.csv", transform_rows)
    write_csv(OUT / "localization_by_reference.csv", loc_rows)
    write_csv(OUT / "gaussian_failure_patch.csv", fail_patch_rows)

    fail_summary = []
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in fail_patch_rows:
        by_seed[int(r["split_seed"])].append(r)
    for seed, rows in sorted(by_seed.items()):
        n_gt = sum(int(r["n_gt_com"]) for r in rows)
        n_inc = sum(int(r["n_incomplete_neighborhood"]) for r in rows)
        n_ora = sum(int(r["n_oracle_com"]) for r in rows)
        n_a = sum(int(r["n_a"]) for r in rows)
        n_a_fail = sum(int(r["n_a_fit_fail"]) for r in rows)
        n_a_b = sum(int(r["n_a_near_boundary"]) for r in rows)
        fail_summary.append(
            {
                "split_seed": seed,
                "incomplete_fraction": (n_inc / n_gt) if n_gt else float("nan"),
                "oracle_coverage": (n_ora / n_gt) if n_gt else float("nan"),
                "a_fit_fail_per_site": (n_a_fail / n_a) if n_a else float("nan"),
                "a_boundary_per_site": (n_a_b / n_a) if n_a else float("nan"),
            }
        )
    write_csv(OUT / "gaussian_failure_summary.csv", fail_summary)

    axis_ok = all(r["I_archived_yx"] > r["I_swapped_xy"] + 5.0 for r in convention_rows)
    held_unmod = [
        r["heldout_median_norm_px"]
        for r in transform_rows
        if r["reference_transform"] == "unmodified"
    ]
    held_m1 = [
        r["heldout_median_norm_px"]
        for r in transform_rows
        if r["reference_transform"] == "minus_one_both"
    ]
    held_tr = [
        r["heldout_median_norm_px"]
        for r in transform_rows
        if r["reference_transform"] == "train_wide_offset"
    ]
    unmod_m = _nanmean(np.asarray(held_unmod, dtype=np.float64))
    m1_m = _nanmean(np.asarray(held_m1, dtype=np.float64))
    tr_m = _nanmean(np.asarray(held_tr, dtype=np.float64))
    one_pixel = bool(np.isfinite(m1_m) and np.isfinite(unmod_m) and m1_m < 0.45 * unmod_m)
    unresolved = bool(np.isfinite(tr_m) and tr_m > ALIGN_TOL_PX)
    if one_pixel and not unresolved:
        statement = (
            "The systematic displacement is consistent with a one-pixel / indexing "
            "convention. After a training-only offset, held-out intensity peaks and "
            "archived coordinates agree within the stated tolerance. This is an "
            "internal consistency result, not an independent physical calibration."
        )
    elif one_pixel and unresolved:
        statement = (
            "A one-pixel shift removes most of the displacement, which is consistent "
            "with an indexing or pixel-centre convention. A residual disagreement "
            "between intensity peaks and annotations remains after alignment and is "
            "reported as unresolved. Physical accuracy is not claimed."
        )
    else:
        statement = (
            "The displacement is not explained by the tested coordinate conventions "
            "alone. The remaining disagreement between intensity peaks and archived "
            "annotations is unresolved. Physical accuracy is not claimed."
        )
    verdict = {
        "axis_order_ok": axis_ok,
        "one_pixel_explains": one_pixel,
        "heldout_unmodified_median_norm": unmod_m,
        "heldout_minus_one_median_norm": m1_m,
        "heldout_train_wide_median_norm": tr_m,
        "residual_unresolved": unresolved,
        "statement": statement,
        "physical_accuracy_claimed": False,
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    write_report(
        convention_rows, parent_rows, transform_rows, loc_rows, fail_summary, verdict, elapsed
    )
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seeds": seeds,
                "fit_sample_per_parent": n_sample,
                "match_px": MATCH_PX,
                "physical_accuracy_claimed": False,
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
