"""Structural errors with match coverage and frame-level uncertainty on sm_bfo_com/val.

- Empty-GT patches are separated from populated patches.
- Match coverage and a coverage flag (ok >= 0.80, moderate >= 0.50, low >= 0.10,
  collapsed < 0.10) expose survivorship bias under severe corruptions.
- Nearest-neighbor errors require at least two predicted and two reference sites.
- Median, mean and p90 are computed over pooled sites inside each parent frame.
- A cutoff-imputed MAE charges each missed site the matching tolerance.
- Uncertainty uses the N = 3 parent frames: exact enumeration of all 27 frame
  bootstrap resamples and a two-stage cluster bootstrap.
- Distances are reported in px, d_NN fractions and nominal pm (a_pc = 3.96 A).

Output: results_communications_engineering/hpo_optimized/reviewer_followup/structural_errors_v2/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import (
    greedy_match_indices,
    k_nearest_neighbor_distances,
    nearest_neighbor_distances,
)
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP_ROOT = ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
WIN_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_optimized"
COM_PROC = ROOT / "data" / "processed" / "sm_bfo_com"
CAL_JSON = FOLLOWUP_ROOT / "audits" / "physical_calibration_summary.json"
OUT = FOLLOWUP_ROOT / "structural_errors_v2"

MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan"),
    ("Hybrid-NoTransformer", "hybrid-notransformer"),
    ("UNet", "unet"),
    ("DeepLabV3+", "deeplabv3plus"),
    ("SegFormer", "segformer"),
]

# Full 21-condition matrix: 7 core conditions + remaining full corruption suite
# Tuple: (condition_name, corruption_key, severity, is_core_7)
CONDITIONS = [
    ("clean", "clean", 0.0, True),
    ("gaussian_0.3", "gaussian", 0.3, True),
    ("gaussian_0.6", "gaussian", 0.6, True),
    ("gaussian_1.0", "gaussian", 1.0, True),
    ("gaussian_1.5", "gaussian", 1.5, False),
    ("gaussian_2.0", "gaussian", 2.0, False),
    ("poisson_2", "poisson", 2.0, False),
    ("poisson_5", "poisson", 5.0, False),
    ("poisson_10", "poisson", 10.0, True),
    ("poisson_20", "poisson", 20.0, False),
    ("poisson_50", "poisson", 50.0, False),
    ("blur_0.5", "blur", 0.5, False),
    ("blur_1.0", "blur", 1.0, True),
    ("blur_1.5", "blur", 1.5, False),
    ("blur_2.0", "blur", 2.0, False),
    ("contrast_0.3", "contrast", 0.3, False),
    ("contrast_0.5", "contrast", 0.5, False),
    ("contrast_0.7", "contrast", 0.7, False),
    ("mixed_0.3", "mixed", 0.3, False),
    ("mixed_0.6", "mixed", 0.6, False),
    ("mixed_1.0", "mixed", 1.0, True),
]


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[struct_v2 {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_nominal_scale() -> tuple[float, float, float]:
    """Return (median_d_nn_val_px, nominal_A_per_px, nominal_pm_per_px)."""
    if CAL_JSON.is_file():
        d = json.loads(CAL_JSON.read_text(encoding="utf-8"))
        d_nn = float(d["median_d_nn_val_frames_px"])
        scale_a = float(d["nominal_angstrom_per_px_val"])
        return d_nn, scale_a, scale_a * 100.0
    d_nn = 25.837879730021985
    scale_a = 3.96 / d_nn
    return d_nn, scale_a, scale_a * 100.0


def coverage_flag(cov: float) -> str:
    if not np.isfinite(cov) or cov < 0.10:
        return "collapsed"
    if cov < 0.50:
        return "low"
    if cov < 0.80:
        return "moderate"
    return "ok"


def exact_frame_bootstrap(vals: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Exact discrete bootstrap mean & quantile CI over all N^N resamples (N <= 6)."""
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if n == 1:
        return float(v[0]), float(v[0]), float(v[0])
    if n <= 6:
        means = np.array([np.mean(tup) for tup in itertools.product(v, repeat=n)], dtype=np.float64)
    else:
        rng = np.random.default_rng(42)
        idx = rng.integers(0, n, size=(10000, n))
        means = v[idx].mean(axis=1)
    return (
        float(np.mean(v)),
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def cluster_bootstrap_metric(
    frame_patch_arrays: list[list[np.ndarray]],
    stat: str,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Two-stage hierarchical cluster bootstrap: resample frames, then patches within frame.

    Returns (point_est, ci_lo, ci_hi) where point_est is the mean of frame-level `stat`
    (over frames with >= 1 finite element), and CI reflects both between-frame and
    within-frame patch sampling variability.
    """
    # Filter to frames with at least one non-empty array
    valid_frames = [
        [a for a in plist if a.size > 0] for plist in frame_patch_arrays
    ]
    n_frames = len(frame_patch_arrays)
    if n_frames == 0:
        return float("nan"), float("nan"), float("nan")

    def _agg(arrs: list[np.ndarray]) -> float:
        if not arrs:
            return float("nan")
        cat = np.concatenate(arrs)
        if cat.size == 0:
            return float("nan")
        if stat == "mean":
            return float(np.mean(cat))
        if stat == "median":
            return float(np.median(cat))
        if stat == "p90":
            return float(np.quantile(cat, 0.90))
        raise ValueError(stat)

    frame_stats = [_agg(vf) for vf in valid_frames]
    finite_fs = [x for x in frame_stats if np.isfinite(x)]
    if not finite_fs:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(finite_fs))

    rng = np.random.default_rng(seed)
    boot_vals = []
    # Resample ALL patches (including empty-match patches) within each resampled frame
    for _ in range(n_boot):
        chosen_f = rng.integers(0, n_frames, size=n_frames)
        f_ests = []
        for fi in chosen_f:
            plist = frame_patch_arrays[fi]
            if not plist:
                continue
            p_idx = rng.integers(0, len(plist), size=len(plist))
            sampled = [plist[pi] for pi in p_idx if plist[pi].size > 0]
            if sampled:
                f_ests.append(_agg(sampled))
        if f_ests:
            boot_vals.append(float(np.mean(f_ests)))
    if not boot_vals:
        return point, float("nan"), float("nan")
    bv = np.asarray(boot_vals, dtype=np.float64)
    return point, float(np.quantile(bv, alpha / 2.0)), float(np.quantile(bv, 1.0 - alpha / 2.0))


def cluster_bootstrap_ratio(
    frame_num_den: list[list[tuple[float, float]]],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Two-stage cluster bootstrap for frame-level ratios (e.g., TP/GT, imputed MAE, F1)."""
    n_frames = len(frame_num_den)
    if n_frames == 0:
        return float("nan"), float("nan"), float("nan")
    f_vals = []
    for plist in frame_num_den:
        num = sum(a for a, _ in plist)
        den = sum(b for _, b in plist)
        if den > 0:
            f_vals.append(num / den)
    if not f_vals:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(f_vals))
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        chosen_f = rng.integers(0, n_frames, size=n_frames)
        fe = []
        for fi in chosen_f:
            plist = frame_num_den[fi]
            if not plist:
                continue
            p_idx = rng.integers(0, len(plist), size=len(plist))
            num = sum(plist[pi][0] for pi in p_idx)
            den = sum(plist[pi][1] for pi in p_idx)
            if den > 0:
                fe.append(num / den)
        if fe:
            boot_vals.append(float(np.mean(fe)))
    if not boot_vals:
        return point, float("nan"), float("nan")
    bv = np.asarray(boot_vals, dtype=np.float64)
    return point, float(np.quantile(bv, alpha / 2.0)), float(np.quantile(bv, 1.0 - alpha / 2.0))


def eval_patch_geometry(
    pred_bin: np.ndarray,
    gt_yx: np.ndarray,
    match_px: float = 6.0,
) -> dict[str, Any]:
    """Compute exact per-patch detection counts and matched structural error arrays."""
    pred_yx = centroids_from_mask(pred_bin)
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

    # Strict NN error: require >= 2 points in BOTH pred and gt (avoids fake 0.0 NN for 1 point)
    if n_pred >= 2 and n_gt >= 2:
        nn_p = nearest_neighbor_distances(pred_yx)
        nn_g = nearest_neighbor_distances(gt_yx)
        nn_err = np.abs(nn_p[p_idx] - nn_g[g_idx]).astype(np.float64)
        denom = nn_g[g_idx]
        valid_rel = denom > 1e-6
        rel_nn_pct = (100.0 * nn_err[valid_rel] / denom[valid_rel]).astype(np.float64)
    else:
        nn_err = np.zeros(0, dtype=np.float64)
        rel_nn_pct = np.zeros(0, dtype=np.float64)

    # Local k=4 lattice descriptor error (require >= 2 points in both)
    if n_pred >= 2 and n_gt >= 2:
        knn_p = k_nearest_neighbor_distances(pred_yx, k=4)
        knn_g = k_nearest_neighbor_distances(gt_yx, k=4)
        diff = np.abs(knn_p[p_idx] - knn_g[g_idx])
        valid_counts = np.isfinite(diff).sum(axis=1)
        ok = valid_counts > 0
        if np.any(ok):
            lat_err = np.nanmean(diff[ok], axis=1).astype(np.float64)
        else:
            lat_err = np.zeros(0, dtype=np.float64)
    else:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--match-px", type=float, default=6.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--core-only", action="store_true", help="Only run the 7 core conditions")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_nn_val, scale_a, scale_pm = load_nominal_scale()
    log(
        f"Starting structural_errors_v2 on device={device} "
        f"(d_NN={d_nn_val:.4f} px, nominal={scale_pm:.4f} pm/px, match_px={args.match_px})"
    )

    man = json.loads((COM_PROC / "manifest.json").read_text(encoding="utf-8"))
    val_keys = list(man["val_keys"])
    ppk = int(man["patches_per_key_val"])
    ds = ShardedPatchDataset(str(COM_PROC), split="val")
    n = len(ds)
    log(f"Loaded sm_bfo_com val: n={n} patches, val_keys={val_keys}, patches_per_key={ppk}")

    # Preload images, GT centroids, and parent frame IDs once
    imgs: list[torch.Tensor] = []
    gt_yxs: list[np.ndarray] = []
    parents: list[str] = []
    for i in range(n):
        img, mask = ds[i]
        imgs.append(img.contiguous())  # (1, H, W) CPU float32
        gt_yxs.append(centroids_from_mask(mask[0].numpy()))
        block = i // ppk
        parents.append(val_keys[block] if block < len(val_keys) else f"unknown_{block}")

    n_empty_total = sum(1 for g in gt_yxs if len(g) == 0)
    empty_by_frame = {
        pk: sum(1 for i, g in enumerate(gt_yxs) if parents[i] == pk and len(g) == 0)
        for pk in val_keys
    }
    log(f"Empty GT patches: {n_empty_total}/{n} (by frame: {empty_by_frame})")

    conds = [c for c in CONDITIONS if c[3]] if args.core_only else list(CONDITIONS)
    frame_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for display, slug in MODELS:
        ckpt = WIN_ROOT / slug / "gan_seg_best.pt"
        if not ckpt.is_file():
            log(f"WARN missing checkpoint: {ckpt}")
            continue
        model = load_benchmark_model(slug, str(ckpt), device)
        model.eval()
        log(f"Evaluating {display} ({slug}) across {len(conds)} conditions")

        for c_idx, (cond_name, corr, sev, is_core) in enumerate(conds):
            # Build corrupted patches on CPU deterministically per (i, c_idx)
            preds_bin: list[np.ndarray] = []
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
                batch_list = []
                for i in range(start, end):
                    x = imgs[i].unsqueeze(0)  # (1, 1, H, W) CPU
                    if corr != "clean":
                        t_rng = torch.Generator(device="cpu")
                        t_rng.manual_seed(args.seed + 1000 * i + c_idx)
                        n_rng = np.random.default_rng(args.seed + 1000 * i + c_idx)
                        x = apply_corruption(x, corr, sev, t_rng, n_rng)
                    batch_list.append(x)
                xb = torch.cat(batch_list, dim=0).to(device)
                with torch.no_grad():
                    logits = seg_logits_from_model(model, xb)
                    pb = (logits > 0.0)[:, 0].cpu().numpy()
                for j in range(pb.shape[0]):
                    preds_bin.append(pb[j])

            # Group patch results by parent frame
            by_frame: dict[str, list[dict[str, Any]]] = {pk: [] for pk in val_keys}
            for i in range(n):
                r = eval_patch_geometry(preds_bin[i], gt_yxs[i], match_px=args.match_px)
                by_frame.setdefault(parents[i], []).append(r)

            cur_frame_rows: list[dict[str, Any]] = []
            for pk in val_keys:
                plist = by_frame[pk]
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
                patch_cov = n_wmatch / n_non if n_non > 0 else float("nan")
                prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
                f1_micro = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
                f1_non = [
                    (2.0 * r["tp"] / (2.0 * r["tp"] + r["fp"] + r["fn"]))
                    for r in plist
                    if r["n_gt"] > 0 and (2 * r["tp"] + r["fp"] + r["fn"]) > 0
                ]
                loc_all = np.concatenate([r["loc"] for r in plist if r["loc"].size > 0]) if tp > 0 else np.zeros(0)
                nn_all = np.concatenate([r["nn_err"] for r in plist if r["nn_err"].size > 0]) if any(r["nn_err"].size > 0 for r in plist) else np.zeros(0)
                rel_all = np.concatenate([r["rel_nn_pct"] for r in plist if r["rel_nn_pct"].size > 0]) if any(r["rel_nn_pct"].size > 0 for r in plist) else np.zeros(0)
                lat_all = np.concatenate([r["lat_err"] for r in plist if r["lat_err"].size > 0]) if any(r["lat_err"].size > 0 for r in plist) else np.zeros(0)

                loc_imp = (sum(r["loc_sum"] for r in plist) + fn * args.match_px) / n_gt if n_gt > 0 else float("nan")

                def _stats(a: np.ndarray) -> tuple[float, float, float]:
                    if a.size == 0:
                        return float("nan"), float("nan"), float("nan")
                    return float(np.median(a)), float(np.mean(a)), float(np.quantile(a, 0.90))

                lm, la, lp90 = _stats(loc_all)
                nm, na, np90 = _stats(nn_all)
                rm, ra, rp90 = _stats(rel_all)
                tm, ta, tp90 = _stats(lat_all)

                frow = {
                    "model": display,
                    "slug": slug,
                    "condition": cond_name,
                    "corruption": corr,
                    "severity": sev,
                    "is_core_7": is_core,
                    "parent_frame": pk,
                    "n_patches_total": n_pt,
                    "n_patches_nonempty_gt": n_non,
                    "n_patches_empty_gt": n_emp,
                    "n_patches_with_match": n_wmatch,
                    "patch_match_coverage": patch_cov,
                    "n_gt_atoms": n_gt,
                    "n_pred_atoms": n_pred,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "atom_match_coverage": atom_cov,
                    "coverage_flag": coverage_flag(atom_cov),
                    "precision": prec,
                    "f1_micro": f1_micro,
                    "f1_patch_mean_nonempty": float(np.mean(f1_non)) if f1_non else float("nan"),
                    "n_valid_nn_pairs": int(nn_all.size),
                    "nn_pair_coverage": (nn_all.size / n_gt) if n_gt > 0 else float("nan"),
                    "n_valid_lat_pairs": int(lat_all.size),
                    "loc_median_px": lm,
                    "loc_mean_px": la,
                    "loc_p90_px": lp90,
                    "loc_imputed_6px": loc_imp,
                    "nn_median_px": nm,
                    "nn_mean_px": na,
                    "nn_p90_px": np90,
                    "rel_nn_median_pct": rm,
                    "rel_nn_mean_pct": ra,
                    "lat_median_px": tm,
                    "lat_mean_px": ta,
                    "lat_p90_px": tp90,
                    "loc_median_d_nn": lm / d_nn_val if np.isfinite(lm) else float("nan"),
                    "loc_median_nominal_pm": lm * scale_pm if np.isfinite(lm) else float("nan"),
                    "loc_imputed_nominal_pm": loc_imp * scale_pm if np.isfinite(loc_imp) else float("nan"),
                    "nn_median_d_nn": nm / d_nn_val if np.isfinite(nm) else float("nan"),
                    "nn_median_nominal_pm": nm * scale_pm if np.isfinite(nm) else float("nan"),
                    "lat_median_d_nn": tm / d_nn_val if np.isfinite(tm) else float("nan"),
                    "lat_median_nominal_pm": tm * scale_pm if np.isfinite(tm) else float("nan"),
                }
                frame_rows.append(frow)
                cur_frame_rows.append(frow)

            # Frame-level aggregation & exact + hierarchical bootstrap
            def _fvals(key: str) -> list[float]:
                return [float(r[key]) for r in cur_frame_rows if np.isfinite(float(r[key]))]

            def _fstat_dict(key: str, prefix: str) -> dict[str, Any]:
                vs = _fvals(key)
                if not vs:
                    return {
                        f"{prefix}_n_frames": 0,
                        f"{prefix}_frame_mean": float("nan"),
                        f"{prefix}_frame_median": float("nan"),
                        f"{prefix}_frame_sd": float("nan"),
                        f"{prefix}_frame_min": float("nan"),
                        f"{prefix}_frame_max": float("nan"),
                        f"{prefix}_exact_ci95_lo": float("nan"),
                        f"{prefix}_exact_ci95_hi": float("nan"),
                    }
                mu, lo, hi = exact_frame_bootstrap(vs)
                return {
                    f"{prefix}_n_frames": len(vs),
                    f"{prefix}_frame_mean": mu,
                    f"{prefix}_frame_median": float(np.median(vs)),
                    f"{prefix}_frame_sd": float(np.std(vs, ddof=1)) if len(vs) > 1 else float("nan"),
                    f"{prefix}_frame_min": float(np.min(vs)),
                    f"{prefix}_frame_max": float(np.max(vs)),
                    f"{prefix}_exact_ci95_lo": lo,
                    f"{prefix}_exact_ci95_hi": hi,
                }

            tp_sum = sum(r["tp"] for r in cur_frame_rows)
            fp_sum = sum(r["fp"] for r in cur_frame_rows)
            fn_sum = sum(r["fn"] for r in cur_frame_rows)
            gt_sum = sum(r["n_gt_atoms"] for r in cur_frame_rows)
            pred_sum = sum(r["n_pred_atoms"] for r in cur_frame_rows)
            nn_sum = sum(r["n_valid_nn_pairs"] for r in cur_frame_rows)
            lat_sum = sum(r["n_valid_lat_pairs"] for r in cur_frame_rows)
            non_sum = sum(r["n_patches_nonempty_gt"] for r in cur_frame_rows)
            wmatch_sum = sum(r["n_patches_with_match"] for r in cur_frame_rows)
            pooled_cov = tp_sum / gt_sum if gt_sum > 0 else float("nan")

            srow: dict[str, Any] = {
                "model": display,
                "slug": slug,
                "condition": cond_name,
                "corruption": corr,
                "severity": sev,
                "is_core_7": is_core,
                "n_frames_total": len(val_keys),
                "n_frames_with_match": sum(1 for r in cur_frame_rows if r["tp"] > 0),
                "n_patches_total": n,
                "n_patches_nonempty_gt": non_sum,
                "n_patches_with_match": wmatch_sum,
                "patch_match_coverage_pooled": (wmatch_sum / non_sum) if non_sum > 0 else float("nan"),
                "n_gt_atoms_sum": gt_sum,
                "n_pred_atoms_sum": pred_sum,
                "tp_sum": tp_sum,
                "fp_sum": fp_sum,
                "fn_sum": fn_sum,
                "atom_coverage_pooled": pooled_cov,
                "coverage_flag": coverage_flag(pooled_cov),
                "n_valid_nn_pairs_sum": nn_sum,
                "nn_pair_coverage_pooled": (nn_sum / gt_sum) if gt_sum > 0 else float("nan"),
                "n_valid_lat_pairs_sum": lat_sum,
                "f1_micro_pooled": (2.0 * tp_sum / (2.0 * tp_sum + fp_sum + fn_sum)) if (2 * tp_sum + fp_sum + fn_sum) > 0 else float("nan"),
            }
            for key, pref in (
                ("atom_match_coverage", "atom_coverage"),
                ("f1_micro", "f1_micro"),
                ("loc_median_px", "loc_median_px"),
                ("loc_mean_px", "loc_mean_px"),
                ("loc_imputed_6px", "loc_imputed_6px"),
                ("nn_median_px", "nn_median_px"),
                ("nn_mean_px", "nn_mean_px"),
                ("rel_nn_median_pct", "rel_nn_median_pct"),
                ("lat_median_px", "lat_median_px"),
                ("lat_mean_px", "lat_mean_px"),
            ):
                srow.update(_fstat_dict(key, pref))

            # Add exact d_NN and nominal pm conversions for key means
            for base in ("loc_median_px", "loc_mean_px", "loc_imputed_6px", "nn_median_px", "lat_median_px"):
                v = float(srow[f"{base}_frame_mean"])
                srow[f"{base}_frame_mean_d_nn"] = v / d_nn_val if np.isfinite(v) else float("nan")
                srow[f"{base}_frame_mean_nominal_pm"] = v * scale_pm if np.isfinite(v) else float("nan")

            summary_rows.append(srow)

            # Two-stage hierarchical cluster bootstrap for core metrics (always computed for all conditions)
            f_loc_arrs = [[r["loc"] for r in by_frame[pk]] for pk in val_keys]
            f_nn_arrs = [[r["nn_err"] for r in by_frame[pk]] for pk in val_keys]
            f_lat_arrs = [[r["lat_err"] for r in by_frame[pk]] for pk in val_keys]
            f_rel_arrs = [[r["rel_nn_pct"] for r in by_frame[pk]] for pk in val_keys]
            f_cov_nd = [[(float(r["tp"]), float(r["n_gt"])) for r in by_frame[pk]] for pk in val_keys]
            f_imp_nd = [
                [(float(r["loc_sum"] + r["fn"] * args.match_px), float(r["n_gt"])) for r in by_frame[pk]]
                for pk in val_keys
            ]

            for m_name, kind, payload in (
                ("loc_median_px", "median", f_loc_arrs),
                ("loc_mean_px", "mean", f_loc_arrs),
                ("nn_median_px", "median", f_nn_arrs),
                ("lat_median_px", "median", f_lat_arrs),
                ("rel_nn_median_pct", "median", f_rel_arrs),
            ):
                pt, lo, hi = cluster_bootstrap_metric(payload, kind, n_boot=args.n_boot, seed=args.seed)
                ex_mu, ex_lo, ex_hi = exact_frame_bootstrap(_fvals(m_name))
                boot_rows.append(
                    {
                        "model": display,
                        "condition": cond_name,
                        "is_core_7": is_core,
                        "metric": m_name,
                        "atom_coverage_pooled": pooled_cov,
                        "coverage_flag": coverage_flag(pooled_cov),
                        "n_frames_finite": len(_fvals(m_name)),
                        "frame_mean": ex_mu,
                        "exact_27_ci95_lo": ex_lo,
                        "exact_27_ci95_hi": ex_hi,
                        "cluster_boot_ci95_lo": lo,
                        "cluster_boot_ci95_hi": hi,
                        "frame_min": float(np.min(_fvals(m_name))) if _fvals(m_name) else float("nan"),
                        "frame_max": float(np.max(_fvals(m_name))) if _fvals(m_name) else float("nan"),
                    }
                )
            for m_name, nd_payload in (
                ("atom_match_coverage", f_cov_nd),
                ("loc_imputed_6px", f_imp_nd),
            ):
                pt, lo, hi = cluster_bootstrap_ratio(nd_payload, n_boot=args.n_boot, seed=args.seed)
                ex_mu, ex_lo, ex_hi = exact_frame_bootstrap(_fvals(m_name))
                boot_rows.append(
                    {
                        "model": display,
                        "condition": cond_name,
                        "is_core_7": is_core,
                        "metric": m_name,
                        "atom_coverage_pooled": pooled_cov,
                        "coverage_flag": coverage_flag(pooled_cov),
                        "n_frames_finite": len(_fvals(m_name)),
                        "frame_mean": ex_mu,
                        "exact_27_ci95_lo": ex_lo,
                        "exact_27_ci95_hi": ex_hi,
                        "cluster_boot_ci95_lo": lo,
                        "cluster_boot_ci95_hi": hi,
                        "frame_min": float(np.min(_fvals(m_name))) if _fvals(m_name) else float("nan"),
                        "frame_max": float(np.max(_fvals(m_name))) if _fvals(m_name) else float("nan"),
                    }
                )

            log(
                f"  {display:20s} {cond_name:13s} cov={pooled_cov:.4f} ({coverage_flag(pooled_cov):9s}) "
                f"loc_med={srow['loc_median_px_frame_mean']:.3f} px "
                f"nn_med={srow['nn_median_px_frame_mean']:.3f} px "
                f"imp6={srow['loc_imputed_6px_frame_mean']:.3f} px"
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(OUT / "frame_level_metrics.csv", frame_rows)
    write_csv(OUT / "downstream_metrics_v2.csv", [r for r in summary_rows if r["is_core_7"]])
    write_csv(OUT / "corruption_structural_errors_v2.csv", summary_rows)
    write_csv(OUT / "bootstrap_summary_v2.csv", boot_rows)

    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "seed": args.seed,
                "match_px": args.match_px,
                "batch_size": args.batch_size,
                "n_boot": args.n_boot,
                "val_keys": val_keys,
                "patches_per_key_val": ppk,
                "n_patches_total": n,
                "n_empty_gt_patches_total": n_empty_total,
                "n_empty_gt_patches_by_frame": empty_by_frame,
                "median_d_nn_val_px": d_nn_val,
                "nominal_angstrom_per_px": scale_a,
                "nominal_pm_per_px": scale_pm,
                "models": [{"display": d, "slug": s, "ckpt": str((WIN_ROOT / s / "gan_seg_best.pt").relative_to(ROOT))} for d, s in MODELS],
                "n_conditions": len(conds),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


    # Write concise markdown report
    def _fmt(v: Any, nd: int = 3) -> str:
        try:
            fv = float(v)
            return f"{fv:.{nd}f}" if np.isfinite(fv) else "NaN"
        except Exception:
            return "NaN"

    lines = [
        "# Updated Structural Errors with Match Coverage & Frame-Level Uncertainty",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
        f"Checkpoints: `gan_seg/checkpoints_hpo_optimized/` | "
        f"Split: `sm_bfo_com/val` (`N = {len(val_keys)}` parent frames: {', '.join(val_keys)}; {n} patches, {n_empty_total} empty-GT).",
        "",
        f"Nominal calibration (from `physical_calibration_summary.json`): `d_NN = {d_nn_val:.4f} px` → **{scale_pm:.4f} pm/px** "
        "(anchored to pseudocubic `BiFeO3 a_pc = 3.96 Å`; raw `px` and `d_NN` fractions are exact, `pm` is nominal).",
        "",
        "## Method",
        f"1. Empty-GT patches ({n_empty_total}/{n}) are excluded from populated-patch metrics.",
        "2. Explicit match coverage (`atom_coverage_pooled = TP / GT`, `nn_pair_coverage`, and `coverage_flag`: `ok` ≥ 0.80, `moderate` ≥ 0.50, `low` ≥ 0.10, `collapsed` < 0.10) exposes survivorship bias.",
        "3. `nn_err` / `rel_nn_err_pct` require `len(pred) >= 2` and `len(gt) >= 2`.",
        "4. Site-pooled frame-level median, mean, and p90 are computed separately.",
        f"5. Cutoff-imputed centroid MAE (`FN = {args.match_px:.0f} px`) reported alongside conditional-on-match metrics.",
        f"6. Frame-level uncertainty for `N = 3` frames: per-frame values, frame min–max, SD (ddof=1), exact enumeration of all `3^3 = 27` frame bootstrap resamples, and two-stage cluster bootstrap (`n_boot = {args.n_boot}`).",
        "",
        "## Core 7 Conditions Summary (Frame Mean [min, max])",
        "| Model | Cond | Atom Cov (flag) | Loc Med (px) [min, max] | Loc Med (pm*) | NN Med (px) [min, max] | Lat k=4 Med (px) | Imputed MAE (px) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        if not r["is_core_7"]:
            continue
        lines.append(
            f"| {r['model']} | `{r['condition']}` | "
            f"{_fmt(r['atom_coverage_pooled'], 4)} ({r['coverage_flag']}) | "
            f"{_fmt(r['loc_median_px_frame_mean'])} [{_fmt(r['loc_median_px_frame_min'])}, {_fmt(r['loc_median_px_frame_max'])}] | "
            f"{_fmt(r['loc_median_px_frame_mean_nominal_pm'], 2)} | "
            f"{_fmt(r['nn_median_px_frame_mean'])} [{_fmt(r['nn_median_px_frame_min'])}, {_fmt(r['nn_median_px_frame_max'])}] | "
            f"{_fmt(r['lat_median_px_frame_mean'])} | "
            f"{_fmt(r['loc_imputed_6px_frame_mean'])} |"
        )
    lines += [
        "",
        "\\*Nominal `pm` assumes `a_pc = 3.96 Å` (no embedded instrument scale metadata).",
        "",
        "## Artifacts",
        "- `downstream_metrics_v2.csv` — 7 core conditions (frame-level mean/median/SD/min/max + exact 27-resample CI + coverage + px/d_NN/nominal pm)",
        "- `corruption_structural_errors_v2.csv` — full 21-condition matrix (same schema)",
        "- `frame_level_metrics.csv` — per-parent-frame metrics (`Sm_0_2`, `Sm_20_1`, `Sm_7_3`)",
        "- `bootstrap_summary_v2.csv` — exact 27-resample + 2,000-draw two-stage cluster bootstrap 95% CIs",
        "- `run_manifest.json` — full run metadata and parameters",
        "",
    ]
    (OUT / "STRUCTURAL_ERRORS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Done in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
