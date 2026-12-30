"""Blind image-only spatial-scale estimation and scale-corrected independent inference.

The Sm_7_0 analysis in ce_investigate_sm70_spacing uses an annotation-derived
resampling factor of ~2.037x (median nearest-neighbour spacing of `xy_COM`).
This runner provides:

  1. Image-only characteristic lattice spacing from
       * directional 2-D Fourier reciprocal-lattice peaks
       * 2-D spatial autocorrelation
     Radial Fourier averages are not used.
  2. Comparison of the image-only scale ratio with the annotation-derived
     ratio. Annotations are used only after estimation, as a reference.
  3. Scale-corrected independent inference: parent-held-out models that
     never saw `Sm_7_0` during training, evaluated after resampling by the
     image-only factor.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/blind_spatial_scale/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any


import numpy as np
import torch
from numpy.fft import fft2, fftshift, ifft2
from scipy.ndimage import gaussian_filter, zoom as nd_zoom
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops

from gan_seg.ce_eval_parent_holdout_geometry import (
    ANOMALOUS_PARENT,
    MATCH_PX,
    MODELS,
    PATCH_SIZE,
    ckpt_path,
    load_or_build_split,
)
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "blind_spatial_scale"
CACHE = OUT / "eval_cache"

FFT_SIZE = 2048
TILE_SIZE = 1024
PERIOD_LO = 8.0
PERIOD_HI = 40.0
CONSENSUS_REL_TOL = 0.05
INDEPENDENT_SEEDS = (42, 101)  # Sm_7_0 is a held-out *test* parent
SCALE_EVAL_SIGMAS = (0.0, 1.0, 1.5)
NOISE_SEED = 42


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[blind_scale {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def dnn_median(pts: np.ndarray) -> float:
    if pts is None or len(pts) < 2:
        return float("nan")
    d = cKDTree(pts).query(pts, k=2)[0][:, 1]
    return float(np.median(d))


def prepare_image(img: np.ndarray) -> np.ndarray:
    """Clean, fill invalid/zero borders, z-score. Annotation-free."""
    x, _ = clean_image(img)
    x = np.asarray(x, dtype=np.float64)
    positive = x[x > 0]
    fill = float(np.median(positive)) if positive.size else 0.0
    x = np.where(np.isfinite(x) & (x > 0), x, fill)
    sd = float(x.std())
    return (x - float(x.mean())) / (sd + 1e-9)


def central_square(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape
    n = int(min(size, h, w))
    y0 = (h - n) // 2
    x0 = (w - n) // 2
    return img[y0 : y0 + n, x0 : x0 + n]


def hann2(n: int) -> np.ndarray:
    w = np.hanning(n)
    return np.outer(w, w)


def quad_offset(v_m: float, v_0: float, v_p: float) -> float:
    denom = v_m - 2.0 * v_0 + v_p
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (v_m - v_p) / denom, -0.75, 0.75))


def refine_peak(arr: np.ndarray, y: int, x: int) -> tuple[float, float, float]:
    h, w = arr.shape
    y = int(np.clip(y, 1, h - 2))
    x = int(np.clip(x, 1, w - 2))
    dy = quad_offset(float(arr[y - 1, x]), float(arr[y, x]), float(arr[y + 1, x]))
    dx = quad_offset(float(arr[y, x - 1]), float(arr[y, x]), float(arr[y, x + 1]))
    return float(y) + dy, float(x) + dx, float(arr[y, x])


def log_power_spectrum(patch: np.ndarray) -> np.ndarray:
    n = patch.shape[0]
    windowed = (patch - patch.mean()) * hann2(n)
    spec = fftshift(fft2(windowed))
    return np.log10(np.abs(spec) ** 2 + 1e-12)


def autocorrelation_map(patch: np.ndarray) -> np.ndarray:
    n = patch.shape[0]
    windowed = (patch - patch.mean()) * hann2(n)
    spec = fft2(windowed)
    ac = np.real(ifft2(np.abs(spec) ** 2))
    ac = fftshift(ac)
    peak = float(np.max(ac))
    return ac / peak if peak > 0 else ac


def detect_peaks(
    arr: np.ndarray,
    min_distance: int,
    exclude_center: float,
    min_rel: float,
) -> list[tuple[float, float, float, float]]:
    """Return (radius, value, y, x) local maxima outside the origin."""
    sm = gaussian_filter(arr, 0.8)
    c = arr.shape[0] / 2.0
    coords = peak_local_max(
        sm,
        min_distance=max(2, int(min_distance)),
        threshold_rel=float(min_rel),
        exclude_border=3,
    )
    out: list[tuple[float, float, float, float]] = []
    for y, x in coords:
        y_f, x_f, val = refine_peak(sm, int(y), int(x))
        r = math.hypot(y_f - c, x_f - c)
        if r < exclude_center:
            continue
        out.append((r, val, y_f, x_f))
    out.sort(key=lambda t: -t[1])
    return out


def cluster_by_radius(
    peaks: list[tuple[float, float, float, float]], rel_tol: float = 0.06
) -> list[list[tuple[float, float, float, float]]]:
    families: list[list[tuple[float, float, float, float]]] = []
    for rec in sorted(peaks, key=lambda t: t[0]):
        placed = False
        for fam in families:
            r0 = float(np.median([p[0] for p in fam]))
            if abs(rec[0] - r0) <= rel_tol * max(r0, 1e-6):
                fam.append(rec)
                placed = True
                break
        if not placed:
            families.append([rec])
    return families


def friedel_pair_count(fam: list[tuple[float, float, float, float]], n: int) -> int:
    c = n / 2.0
    used = set()
    n_pairs = 0
    pts = [(p[2] - c, p[3] - c) for p in fam]
    for i, (y, x) in enumerate(pts):
        if i in used:
            continue
        best_j = None
        best_d = 1e9
        for j, (y2, x2) in enumerate(pts):
            if j <= i or j in used:
                continue
            d = math.hypot(y + y2, x + x2)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None and best_d <= 0.12 * max(math.hypot(y, x), 1.0):
            used.add(i)
            used.add(best_j)
            n_pairs += 1
    return n_pairs


def directional_fft_spacing(patch: np.ndarray) -> dict[str, Any]:
    """First-order reciprocal-lattice spacing from directional 2-D FFT peaks.

    Corresponding peaks are identified as the strongest Friedel-paired family
    with the *largest* real-space period among prominent families. For a
    near-square cation lattice this selects {10} rather than {11} or a
    higher harmonic, so the same family can be compared across images.
    """
    n = int(patch.shape[0])
    lp = log_power_spectrum(patch)
    r_lo = n / PERIOD_HI
    r_hi = n / PERIOD_LO
    peaks = detect_peaks(lp, min_distance=max(4, int(0.15 * r_lo)), exclude_center=0.6 * r_lo, min_rel=0.72)
    band = [p for p in peaks if r_lo <= p[0] <= r_hi]
    if len(band) < 4:
        return {
            "ok": False,
            "fft_period_px": float("nan"),
            "n_peaks": len(band),
            "n_pairs": 0,
            "family_period_px": float("nan"),
            "reason": "too_few_directional_peaks",
        }
    families = cluster_by_radius(band)
    scored: list[dict[str, Any]] = []
    for fam in families:
        if len(fam) < 4:
            continue
        n_pairs = friedel_pair_count(fam, n)
        if n_pairs < 2:
            continue
        r_med = float(np.median([p[0] for p in fam]))
        scored.append(
            {
                "period_px": n / r_med,
                "r_med": r_med,
                "n_peaks": len(fam),
                "n_pairs": n_pairs,
                "score": float(np.median([p[1] for p in fam])),
            }
        )
    if not scored:
        return {
            "ok": False,
            "fft_period_px": float("nan"),
            "n_peaks": len(band),
            "n_pairs": 0,
            "family_period_px": float("nan"),
            "reason": "no_friedel_family",
        }
    max_score = max(s["score"] for s in scored)
    strong = [s for s in scored if s["score"] >= max_score - 0.35]
    # First-order {10} has a larger real-space period than {11} (~period/sqrt(2)).
    chosen = max(strong, key=lambda s: s["period_px"])
    return {
        "ok": True,
        "fft_period_px": float(chosen["period_px"]),
        "n_peaks": int(chosen["n_peaks"]),
        "n_pairs": int(chosen["n_pairs"]),
        "family_period_px": float(chosen["period_px"]),
        "n_candidate_families": len(scored),
        "reason": "ok",
        "spectrum": lp,
    }


def acf_rings(patch: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Off-origin autocorrelation rings in the period search band."""
    ac = autocorrelation_map(patch)
    peaks = detect_peaks(
        ac,
        min_distance=max(3, int(0.35 * PERIOD_LO)),
        exclude_center=0.55 * PERIOD_LO,
        min_rel=0.25,
    )
    band = [p for p in peaks if PERIOD_LO <= p[0] <= min(PERIOD_HI, 0.5 * patch.shape[0])]
    if not band:
        return [], ac
    vmax = max(p[1] for p in band)
    strong = [p for p in band if p[1] >= 0.40 * vmax]
    if len(strong) < 2:
        strong = band
    rings: list[dict[str, Any]] = []
    for fam in cluster_by_radius(strong, rel_tol=0.08):
        if len(fam) < 2:
            continue
        rings.append(
            {
                "lag_px": float(np.median([p[0] for p in fam])),
                "n_peaks": len(fam),
                "score": float(np.median([p[1] for p in fam])),
            }
        )
    rings.sort(key=lambda r: r["lag_px"])
    return rings, ac


def acf_spacing(patch: np.ndarray, fft_period_px: float | None = None) -> dict[str, Any]:
    """Characteristic lag from 2-D autocorrelation.

    The unconstrained first ring can lock onto the A-B column spacing on some
    frames. When a directional FFT period is available, the confirmatory ACF
    lag is the ring closest to that first-order period, still estimated only
    from the image.
    """
    rings, ac = acf_rings(patch)
    if not rings:
        return {
            "ok": False,
            "acf_nn_px": float("nan"),
            "acf_first_ring_px": float("nan"),
            "n_ring": 0,
            "reason": "no_acf_peaks",
            "acf": ac,
        }
    first = rings[0]
    chosen = first
    reason = "first_ring"
    if fft_period_px is not None and np.isfinite(fft_period_px) and fft_period_px > 0:
        nearest = min(rings, key=lambda r: abs(r["lag_px"] - float(fft_period_px)))
        if abs(nearest["lag_px"] - float(fft_period_px)) / float(fft_period_px) <= 0.08:
            chosen = nearest
            reason = "fft_confirmed_ring"
        else:
            reason = "first_ring_unconfirmed"
    return {
        "ok": True,
        "acf_nn_px": float(chosen["lag_px"]),
        "acf_first_ring_px": float(first["lag_px"]),
        "n_ring": int(chosen["n_peaks"]),
        "n_rings": len(rings),
        "reason": reason,
        "acf": ac,
    }


def tile_origins(h: int, w: int, tile: int) -> list[tuple[int, int]]:
    ys = sorted({0, max(0, (h - tile) // 2), max(0, h - tile)})
    xs = sorted({0, max(0, (w - tile) // 2), max(0, w - tile)})
    out = []
    for y0 in ys:
        for x0 in xs:
            if y0 + tile <= h and x0 + tile <= w:
                out.append((y0, x0))
    return out


def estimate_frame(img_raw: np.ndarray) -> dict[str, Any]:
    img = prepare_image(img_raw)
    h, w = img.shape
    estimates_fft: list[float] = []
    estimates_acf: list[float] = []
    tile_rows: list[dict[str, Any]] = []

    central = central_square(img, FFT_SIZE)
    fft_c = directional_fft_spacing(central)
    acf_c = acf_spacing(central, fft_c["fft_period_px"] if fft_c["ok"] else None)
    if fft_c["ok"]:
        estimates_fft.append(float(fft_c["fft_period_px"]))
    if acf_c["ok"]:
        estimates_acf.append(float(acf_c["acf_nn_px"]))
    first_rings: list[float] = []
    if np.isfinite(acf_c.get("acf_first_ring_px", float("nan"))):
        first_rings.append(float(acf_c["acf_first_ring_px"]))

    tile = min(TILE_SIZE, h, w)
    for i, (y0, x0) in enumerate(tile_origins(h, w, tile)):
        patch = img[y0 : y0 + tile, x0 : x0 + tile]
        if float(patch.std()) < 1e-3:
            continue
        fft_t = directional_fft_spacing(patch)
        acf_t = acf_spacing(patch, fft_t["fft_period_px"] if fft_t["ok"] else None)
        if fft_t["ok"]:
            estimates_fft.append(float(fft_t["fft_period_px"]))
        if acf_t["ok"]:
            estimates_acf.append(float(acf_t["acf_nn_px"]))
        if np.isfinite(acf_t.get("acf_first_ring_px", float("nan"))):
            first_rings.append(float(acf_t["acf_first_ring_px"]))
        tile_rows.append(
            {
                "tile_index": i,
                "y0": y0,
                "x0": x0,
                "fft_ok": bool(fft_t["ok"]),
                "fft_period_px": float(fft_t["fft_period_px"]),
                "acf_ok": bool(acf_t["ok"]),
                "acf_nn_px": float(acf_t["acf_nn_px"]),
                "acf_first_ring_px": float(acf_t.get("acf_first_ring_px", float("nan"))),
                "acf_reason": acf_t.get("reason", ""),
            }
        )

    fft_med = float(np.median(estimates_fft)) if estimates_fft else float("nan")
    acf_med = float(np.median(estimates_acf)) if estimates_acf else float("nan")
    first_med = float(np.median(first_rings)) if first_rings else float("nan")
    # Primary image-only spacing is the directional first-order FFT period.
    # ACF is confirmatory; disagreeing first-ring lags are not averaged in.
    if np.isfinite(fft_med):
        consensus = fft_med
    elif np.isfinite(acf_med):
        consensus = acf_med
    else:
        consensus = float("nan")
    rel_disagree = (
        abs(fft_med - acf_med) / max(consensus, 1e-9)
        if np.isfinite(fft_med) and np.isfinite(acf_med)
        else float("nan")
    )
    agree = bool(np.isfinite(rel_disagree) and rel_disagree <= CONSENSUS_REL_TOL)
    return {
        "fft_period_px": fft_med,
        "acf_nn_px": acf_med,
        "acf_first_ring_px": first_med,
        "consensus_spacing_px": consensus,
        "fft_acf_rel_disagree": rel_disagree,
        "estimators_agree": agree,
        "n_fft_ok": len(estimates_fft),
        "n_acf_ok": len(estimates_acf),
        "central_fft": fft_c,
        "central_acf": acf_c,
        "tiles": tile_rows,
        "central_patch": central,
    }


def annotation_scale_ratio(raw: dict[str, Any]) -> tuple[float, float, float]:
    other = []
    for k, rec in raw.items():
        if k == ANOMALOUS_PARENT:
            continue
        other.append(dnn_median(np.asarray(rec["xy_COM"], dtype=np.float64)))
    d_ref = float(np.median(other))
    d_70 = dnn_median(np.asarray(raw[ANOMALOUS_PARENT]["xy_COM"], dtype=np.float64))
    return d_ref / d_70, d_ref, d_70


def write_protocol() -> None:
    text = """# Blind spatial-scale estimation

## Goal
Estimate the `Sm_7_0` resampling factor from the image alone, then run
scale-corrected inference on independent parent-held-out models.

## Image-only estimators (no annotations)
1. Directional 2-D Fourier peaks. Local maxima in the log-power spectrum are
   clustered into Friedel-paired radial families. The first-order family is
   the prominent family with the largest real-space period, which selects
   `{10}` rather than `{11}` or a higher harmonic.
2. 2-D spatial autocorrelation. The first off-origin ring is recorded as a
   diagnostic. The confirmatory ACF lag is the ring closest to the
   directional FFT period, which keeps the same first-order family when a
   shorter A-B column lag is also present.

Radial Fourier averages are not used.

Each frame is estimated from a central 2048 px square plus a 3x3 grid of
1024 px tiles. The frame value is the median of successful tiles.

## Scale ratio
Primary image-only spacing is the directional FFT `{10}` period.
`s_image = median(d_FFT of the 13 non-Sm_7_0 frames) / d_FFT(Sm_7_0)`

The annotation-derived ratio `d_NN(xy_COM)` is computed only as a comparison.

## Scale-corrected independent inference
- Models: parent-holdout HPO winners, seeds 42 and 101 (`Sm_7_0` is a test parent)
- Crops: the existing independent test origins of `Sm_7_0`
- For scale `s`, a native crop of size `256/s` centred on the same field of
  view is bicubically resampled to 256 px; reference coordinates are scaled
  by the same factor
- Methods compared: native 1.0x, fixed 2.0x, annotation-informed ~2.037x,
  image-only consensus scale
- Decode: logits > 0, greedy match at 6 px on the resampled patch
- Headline F1 is pooled micro-F1 over all test sites. Patch-mean F1 is also
  reported on populated patches only (`n_gt > 0`). Empty-GT patches with no
  prediction are not scored as F1 = 1 in the headline numbers, because that
  convention creates an artificial floor equal to the empty-patch fraction.

These are controlled resampling tests, not a validated microscope calibration.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def estimate_all_frames(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cache: dict[str, Any] = {}
    for key in sorted(raw):
        log(f"Estimating image-only spacing for {key}")
        est = estimate_frame(raw[key]["main_image"])
        com = np.asarray(raw[key]["xy_COM"], dtype=np.float64)
        d_ann = dnn_median(com)
        rec = {
            "frame_key": key,
            "fft_period_px": est["fft_period_px"],
            "acf_nn_px": est["acf_nn_px"],
            "acf_first_ring_px": est["acf_first_ring_px"],
            "consensus_spacing_px": est["consensus_spacing_px"],
            "fft_acf_rel_disagree": est["fft_acf_rel_disagree"],
            "estimators_agree": int(est["estimators_agree"]),
            "n_fft_ok": est["n_fft_ok"],
            "n_acf_ok": est["n_acf_ok"],
            "annotation_dnn_com_px": d_ann,
            "fft_over_annotation": (
                est["fft_period_px"] / d_ann if np.isfinite(est["fft_period_px"]) else float("nan")
            ),
            "acf_over_annotation": (
                est["acf_nn_px"] / d_ann if np.isfinite(est["acf_nn_px"]) else float("nan")
            ),
            "consensus_over_annotation": (
                est["consensus_spacing_px"] / d_ann
                if np.isfinite(est["consensus_spacing_px"])
                else float("nan")
            ),
        }
        rows.append(rec)
        cache[key] = est
        log(
            f"  {key}: FFT={est['fft_period_px']:.3f} ACF={est['acf_nn_px']:.3f} "
            f"ACFfirst={est['acf_first_ring_px']:.3f} consensus={est['consensus_spacing_px']:.3f} "
            f"ann={d_ann:.3f} agree={est['estimators_agree']}"
        )
        write_csv(OUT / "tiles" / f"{key}_tiles.csv", est["tiles"])
    write_csv(OUT / "frame_image_spacing.csv", rows)
    return rows, cache


def scale_summary(frame_rows: list[dict[str, Any]], raw: dict[str, Any]) -> dict[str, Any]:
    by = {r["frame_key"]: r for r in frame_rows}
    others = [r for r in frame_rows if r["frame_key"] != ANOMALOUS_PARENT]
    d_fft_ref = float(np.median([r["fft_period_px"] for r in others if np.isfinite(r["fft_period_px"])]))
    d_acf_ref = float(np.median([r["acf_nn_px"] for r in others if np.isfinite(r["acf_nn_px"])]))
    d_con_ref = float(
        np.median([r["consensus_spacing_px"] for r in others if np.isfinite(r["consensus_spacing_px"])])
    )
    sm = by[ANOMALOUS_PARENT]
    s_ann, d_ann_ref, d_ann_70 = annotation_scale_ratio(raw)
    s_fft = d_fft_ref / sm["fft_period_px"] if np.isfinite(sm["fft_period_px"]) else float("nan")
    s_acf = d_acf_ref / sm["acf_nn_px"] if np.isfinite(sm["acf_nn_px"]) else float("nan")
    s_con = d_con_ref / sm["consensus_spacing_px"] if np.isfinite(sm["consensus_spacing_px"]) else float("nan")
    summary = {
        "annotation_scale_ratio": s_ann,
        "annotation_d_ref_px": d_ann_ref,
        "annotation_d_sm70_px": d_ann_70,
        "fft_scale_ratio": s_fft,
        "acf_scale_ratio": s_acf,
        "consensus_scale_ratio": s_con,
        "fft_d_ref_px": d_fft_ref,
        "acf_d_ref_px": d_acf_ref,
        "consensus_d_ref_px": d_con_ref,
        "fft_d_sm70_px": sm["fft_period_px"],
        "acf_d_sm70_px": sm["acf_nn_px"],
        "consensus_d_sm70_px": sm["consensus_spacing_px"],
        "sm70_estimators_agree": bool(sm["estimators_agree"]),
        "consensus_minus_annotation": s_con - s_ann if np.isfinite(s_con) else float("nan"),
        "consensus_rel_error_vs_annotation": (
            abs(s_con - s_ann) / s_ann if np.isfinite(s_con) else float("nan")
        ),
        "n_other_frames": len(others),
        "n_other_estimators_agree": int(sum(int(r["estimators_agree"]) for r in others)),
    }
    (OUT / "scale_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(OUT / "scale_comparison.csv", [summary])
    return summary


def point_metrics(pred: np.ndarray, gt: np.ndarray, tau: float) -> dict[str, float]:
    n_p, n_g = len(pred), len(gt)
    if n_g == 0 and n_p == 0:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "loc_median_px": float("nan"),
            "n_gt": 0,
            "n_pred": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    if n_g == 0 or n_p == 0:
        return {
            "precision": 0.0 if n_p else 1.0,
            "recall": 0.0 if n_g else 1.0,
            "f1": 0.0,
            "loc_median_px": float("nan"),
            "n_gt": n_g,
            "n_pred": n_p,
            "tp": 0,
            "fp": n_p,
            "fn": n_g,
        }
    pairs = greedy_match_indices(pred, gt, tau)
    tp = len(pairs)
    fp = n_p - tp
    fn = n_g - tp
    pr = tp / n_p
    rc = tp / n_g
    f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0
    if pairs:
        loc = [
            float(np.linalg.norm(pred[p] - gt[g]))
            for p, g in pairs
        ]
        loc_med = float(np.median(loc))
    else:
        loc_med = float("nan")
    return {
        "precision": pr,
        "recall": rc,
        "f1": f1,
        "loc_median_px": loc_med,
        "n_gt": n_g,
        "n_pred": n_p,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def aggregate_patch_metrics(mets: list[dict[str, float]]) -> dict[str, float]:
    """Separate empty-patch floor from detection performance on populated patches."""
    n_all = len(mets)
    populated = [m for m in mets if int(m["n_gt"]) > 0]
    n_empty = n_all - len(populated)
    tp = int(sum(int(m["tp"]) for m in mets))
    fp = int(sum(int(m["fp"]) for m in mets))
    fn = int(sum(int(m["fn"]) for m in mets))
    n_gt = int(sum(int(m["n_gt"]) for m in mets))
    n_pred = int(sum(int(m["n_pred"]) for m in mets))
    f1_all = float(np.mean([m["f1"] for m in mets])) if mets else float("nan")
    rec_all = float(np.mean([m["recall"] for m in mets])) if mets else float("nan")
    prec_all = float(np.mean([m["precision"] for m in mets])) if mets else float("nan")
    f1_pop = float(np.mean([m["f1"] for m in populated])) if populated else float("nan")
    rec_pop = float(np.mean([m["recall"] for m in populated])) if populated else float("nan")
    prec_pop = float(np.mean([m["precision"] for m in populated])) if populated else float("nan")
    locs = [m["loc_median_px"] for m in populated if np.isfinite(m["loc_median_px"])]
    micro = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
    return {
        "n_patches": n_all,
        "n_patches_empty_gt": n_empty,
        "n_patches_populated": len(populated),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "centroid_f1": micro,
        "f1_micro": micro,
        "f1_patch_populated": f1_pop,
        "f1_patch_all": f1_all,
        "precision": (tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": (tp / n_gt) if n_gt else float("nan"),
        "precision_patch_populated": prec_pop,
        "recall_patch_populated": rec_pop,
        "precision_patch_all": prec_all,
        "recall_patch_all": rec_all,
        "loc_median_px": float(np.median(locs)) if locs else float("nan"),
        "empty_patch_fraction": (n_empty / n_all) if n_all else float("nan"),
    }


def scale_cache_file(seed: int, slug: str, method: str, sigma: float) -> Path:
    safe = method.replace("/", "_")
    return CACHE / f"s{seed}_{slug}_{safe}_sig{sigma:.1f}.npz"


def resample_crop(
    img: np.ndarray,
    com: np.ndarray,
    top: int,
    left: int,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-correct a native test FOV: crop 256/s centred on the same patch, upsample to 256."""
    h, w = img.shape
    cy = top + PATCH_SIZE / 2.0
    cx = left + PATCH_SIZE / 2.0
    src = PATCH_SIZE / float(scale)
    y0 = int(round(cy - src / 2.0))
    x0 = int(round(cx - src / 2.0))
    src_i = int(round(src))
    y0 = max(0, min(h - src_i, y0))
    x0 = max(0, min(w - src_i, x0))
    sub = img[y0 : y0 + src_i, x0 : x0 + src_i]
    if sub.shape != (src_i, src_i):
        pad = np.zeros((src_i, src_i), dtype=np.float32)
        pad[: sub.shape[0], : sub.shape[1]] = sub
        sub = pad
    if abs(scale - 1.0) > 1e-8:
        zf = PATCH_SIZE / float(src_i)
        up = nd_zoom(sub, zf, order=3)
        up = up[:PATCH_SIZE, :PATCH_SIZE]
        if up.shape != (PATCH_SIZE, PATCH_SIZE):
            tmp = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
            tmp[: up.shape[0], : up.shape[1]] = up
            up = tmp
    else:
        up = sub.astype(np.float32)
        if up.shape != (PATCH_SIZE, PATCH_SIZE):
            tmp = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
            tmp[: up.shape[0], : up.shape[1]] = up
            up = tmp
    mu, sd = float(up.mean()), float(up.std()) + 1e-6
    patch = np.clip(((up - mu) / sd).astype(np.float32), -6.0, 6.0)
    zf = PATCH_SIZE / float(src_i)
    inside = (
        (com[:, 0] >= y0)
        & (com[:, 0] < y0 + src_i)
        & (com[:, 1] >= x0)
        & (com[:, 1] < x0 + src_i)
    )
    pts = (com[inside] - np.array([y0, x0], dtype=np.float64)) * zf
    return patch, pts


def infer_patch(model: torch.nn.Module, patch: np.ndarray, sigma: float, seed: int, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(patch)[None, None].to(device)
    if sigma > 0:
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        x = x + torch.randn_like(x, generator=g) * float(sigma)
    with torch.no_grad():
        logits = seg_logits_from_model(model, x)
        pred = (logits > 0.0).float()[0, 0].cpu().numpy()
    cents = np.array([p.centroid for p in regionprops(label(pred > 0.5))], dtype=np.float64)
    if cents.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return cents


def independent_scale_eval(
    raw: dict[str, Any],
    summary: dict[str, Any],
    smoke: bool = False,
    batch_note: str = "",
) -> list[dict[str, Any]]:
    del batch_note
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img70, _ = clean_image(raw[ANOMALOUS_PARENT]["main_image"])
    com70 = np.asarray(raw[ANOMALOUS_PARENT]["xy_COM"], dtype=np.float64)
    s_img = float(summary["consensus_scale_ratio"])
    s_ann = float(summary["annotation_scale_ratio"])
    methods = [
        ("native_1.0x", 1.0),
        ("fixed_2.0x", 2.0),
        (f"annotation_{s_ann:.3f}x", s_ann),
        (f"image_only_{s_img:.3f}x", s_img),
    ]
    models = MODELS[:1] if smoke else list(MODELS)
    seeds = INDEPENDENT_SEEDS[:1] if smoke else INDEPENDENT_SEEDS
    sigmas = SCALE_EVAL_SIGMAS[:1] if smoke else SCALE_EVAL_SIGMAS
    n_limit = 8 if smoke else None

    rows: list[dict[str, Any]] = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        split = load_or_build_split(raw, seed)
        idx70 = [i for i, p in enumerate(split["parents"]) if p == ANOMALOUS_PARENT]
        if n_limit is not None:
            idx70 = idx70[:n_limit]
        origins = [split["origins"][i] for i in idx70]
        log(f"Independent Sm_7_0 test patches seed={seed}: n={len(origins)}")
        for display, slug in models:
            ckpt = ckpt_path("hpo", seed, slug)
            if not ckpt.is_file():
                log(f"WARN missing {ckpt}")
                continue
            methods_ready = (not smoke) and all(
                scale_cache_file(seed, slug, method, sigma).is_file()
                for method, _scale in methods
                for sigma in sigmas
            )
            model = None
            if not methods_ready:
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
            for method, scale in methods:
                crops = [
                    resample_crop(img70, com70, top, left, scale) for top, left in origins
                ]
                for sigma in sigmas:
                    mets = []
                    cpath = scale_cache_file(seed, slug, method, sigma)
                    cached_preds = None
                    if cpath.is_file() and not smoke:
                        z = np.load(cpath, allow_pickle=True)
                        cached_preds = [np.asarray(p, dtype=np.float64) for p in z["preds"]]
                        if len(cached_preds) != len(crops):
                            cached_preds = None
                    preds_store: list[np.ndarray] = []
                    for j, (patch, gt) in enumerate(crops):
                        if cached_preds is not None:
                            pred = cached_preds[j]
                        else:
                            pred = infer_patch(
                                model,
                                patch,
                                sigma,
                                NOISE_SEED + 1000 * idx70[j] + int(10 * sigma),
                                device,
                            )
                        preds_store.append(np.asarray(pred, dtype=np.float64))
                        mets.append(point_metrics(pred, gt, MATCH_PX))
                    if cached_preds is None and not smoke:
                        np.savez_compressed(cpath, preds=np.array(preds_store, dtype=object))
                    agg = aggregate_patch_metrics(mets)
                    rows.append(
                        {
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "method": method,
                            "scale_factor": scale,
                            "sigma": sigma,
                            **agg,
                            "independent_sm70_test": True,
                        }
                    )
                    log(
                        f"  s{seed} {display:20s} {method:22s} sigma={sigma:.1f} "
                        f"F1_micro={agg['f1_micro']:.4f} F1_pop={agg['f1_patch_populated']:.4f} "
                        f"recall={agg['recall']:.4f}"
                    )
            if model is not None:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_csv(OUT / "independent_scale_corrected_eval.csv", rows)
    return rows


def write_report(
    frame_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    eval_rows: list[dict[str, Any]],
) -> None:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Blind spatial-scale estimation",
        "",
        f"Generated: {now}",
        "",
        "## Executive summary",
        f"- Annotation-derived scale ratio (comparison only): **{summary['annotation_scale_ratio']:.4f}×** "
        f"(`d_NN` {summary['annotation_d_ref_px']:.3f} / {summary['annotation_d_sm70_px']:.3f} px).",
        f"- Directional FFT scale ratio: **{summary['fft_scale_ratio']:.4f}×** "
        f"({summary['fft_d_ref_px']:.3f} / {summary['fft_d_sm70_px']:.3f} px).",
        f"- Autocorrelation scale ratio: **{summary['acf_scale_ratio']:.4f}×** "
        f"({summary['acf_d_ref_px']:.3f} / {summary['acf_d_sm70_px']:.3f} px).",
        f"- Image-only consensus scale ratio: **{summary['consensus_scale_ratio']:.4f}×** "
        f"(relative difference vs annotation: {100 * summary['consensus_rel_error_vs_annotation']:.2f}%).",
        f"- `Sm_7_0` FFT/ACF agreement within {100 * CONSENSUS_REL_TOL:.0f}%: "
        f"**{summary['sm70_estimators_agree']}**.",
        f"- Other frames with FFT/ACF agreement: "
        f"**{summary['n_other_estimators_agree']}/{summary['n_other_frames']}**.",
        "",
        "The image-only factor is estimated without reference coordinates. "
        "Annotations are used only afterwards to compare with the diagnostic 2.037× value.",
        "",
        "## Per-frame image-only spacing",
        "",
        "| Frame | FFT period | ACF confirmed | ACF first ring | Consensus | Annotation d_NN | Consensus / annotation | Agree |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in frame_rows:
        lines.append(
            f"| {r['frame_key']} | {r['fft_period_px']:.3f} | {r['acf_nn_px']:.3f} | "
            f"{r['acf_first_ring_px']:.3f} | {r['consensus_spacing_px']:.3f} | "
            f"{r['annotation_dnn_com_px']:.3f} | {r['consensus_over_annotation']:.3f} | "
            f"{bool(r['estimators_agree'])} |"
        )
    lines += ["", "## Independent scale-corrected inference", ""]
    if eval_rows:
        lines += [
            "Parent-holdout HPO models, `Sm_7_0` held out as a test parent (seeds 42 and 101). "
            "Clean pooled micro-F1, mean across the two independent splits:",
            "",
            "| Model | Native 1.0× | Fixed 2.0× | Annotation scale | Image-only scale |",
            "|---|---:|---:|---:|---:|",
        ]
        clean = [r for r in eval_rows if float(r["sigma"]) == 0.0]
        models = []
        for r in clean:
            if r["model"] not in models:
                models.append(r["model"])
        methods = []
        for r in clean:
            if r["method"] not in methods:
                methods.append(r["method"])

        def _mean_metric(model: str, method: str, key: str) -> str:
            sel = [float(r[key]) for r in clean if r["model"] == model and r["method"] == method]
            return f"{float(np.mean(sel)):.4f}" if sel else "NA"

        for model in models:
            vals = [_mean_metric(model, method, "f1_micro") for method in methods]
            while len(vals) < 4:
                vals.append("NA")
            lines.append(f"| {model} | " + " | ".join(vals[:4]) + " |")
        lines += [
            "",
            "Populated-patch mean F1 (`n_gt > 0`), same clean splits:",
            "",
            "| Model | Native 1.0× | Fixed 2.0× | Annotation scale | Image-only scale |",
            "|---|---:|---:|---:|---:|",
        ]
        for model in models:
            vals = [_mean_metric(model, method, "f1_patch_populated") for method in methods]
            while len(vals) < 4:
                vals.append("NA")
            lines.append(f"| {model} | " + " | ".join(vals[:4]) + " |")
        native_empty = [
            float(r["empty_patch_fraction"])
            for r in clean
            if r["method"] == "native_1.0x"
            and "empty_patch_fraction" in r
            and np.isfinite(float(r["empty_patch_fraction"]))
        ]
        if native_empty:
            lines += [
                "",
                f"Empty-GT patch fraction on native independent `Sm_7_0` test crops: "
                f"**{float(np.mean(native_empty)):.3f}**. "
                "The previous all-patch mean treated empty/empty patches as F1 = 1, "
                "so native scores sat on that floor even when populated patches had no matches.",
            ]
    else:
        lines.append("Scale-corrected inference was skipped.")
    lines += [
        "",
        "## Method notes",
        "- Radial Fourier averages were not repeated.",
        "- Corresponding reciprocal-lattice peaks are identified as the first-order `{10}` family.",
        "- Scale-corrected crops keep the independent test field-of-view centre and resample a `256/s` native window to 256 px.",
        "- Headline detection F1 is pooled micro-F1. Populated-patch F1 excludes empty-GT crops.",
        "- These are controlled resampling tests, not a validated microscope calibration.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `frame_image_spacing.csv`",
        "- `scale_comparison.csv` / `scale_comparison.json`",
        "- `independent_scale_corrected_eval.csv`",
        "",
    ]
    (OUT / "BLIND_SPATIAL_SCALE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--estimate-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_protocol()
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    frame_rows, cache = estimate_all_frames(raw)
    summary = scale_summary(frame_rows, raw)
    log(
        f"Scale ratios: annotation={summary['annotation_scale_ratio']:.4f} "
        f"FFT={summary['fft_scale_ratio']:.4f} ACF={summary['acf_scale_ratio']:.4f} "
        f"consensus={summary['consensus_scale_ratio']:.4f}"
    )
    eval_rows: list[dict[str, Any]] = []
    if not args.skip_eval and not args.estimate_only:
        if not np.isfinite(summary["consensus_scale_ratio"]):
            raise RuntimeError("Image-only consensus scale is not finite; refusing inference.")
        eval_rows = independent_scale_eval(raw, summary, smoke=args.smoke)
    write_report(frame_rows, summary, eval_rows)
    man = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "smoke": bool(args.smoke),
        "summary": summary,
        "n_eval_rows": len(eval_rows),
    }
    (OUT / "run_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    log(f"Wrote {OUT / 'BLIND_SPATIAL_SCALE_REPORT.md'}")


if __name__ == "__main__":
    main()
