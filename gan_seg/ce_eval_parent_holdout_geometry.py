"""Independent geometry-aware evaluation on parent-disjoint Sm-BFO test partitions.

Protocol (strictly leak-free):
  - Splits: seeds 42, 101, 202; 9 train / 2 val / 3 test parents
  - Data: `results_communications_engineering/reviewer_resolution/data_parent_holdout/split_s<seed>`
  - Checkpoints (never selected on test parents):
      * `hpo`     — architecture-specific HPO winners
                    `gan_seg/checkpoints_hpo_parent_holdout/s<seed>/<slug>/`
      * `matched` — matched-LR parent-holdout baselines
                    `reviewer_resolution/checkpoints_parent_holdout/s<seed>_<slug>/`
  - Five architectures: Hybrid-STEMSeg, Hybrid-NoTransformer, UNet, DeepLabV3+, SegFormer
  - Conditions: clean, Gaussian σ ∈ {0.3, 0.6, 1.0, 1.5, 2.0}
  - Decode: logits > 0, greedy match at 6 px
  - GT: archived raw `xy_COM` coordinates mapped into each test patch by
        replaying the deterministic parent-holdout crop RNG (verified against
        the stored shard masks). Mask centroids are retained only as a
        provenance cross-check.

Reported metrics (parent-level, then partition-level; atoms are never treated
as independent samples):
  Detection F1, precision, recall/coverage, median localization error,
  95th-percentile localization error, nearest-neighbor spacing error,
  cutoff-imputed centroid MAE (FN imputed at 6 px).

`Sm_7_0` has ~2× native pixel spacing and is a test parent for seeds 42 and 101.
All summaries are therefore written both including and excluding `Sm_7_0`.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/parent_holdout_geometry/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gan_seg.centroid_targets import centers_from_patch_com
from gan_seg.ce_recalc_structural_errors import (
    cluster_bootstrap_metric,
    cluster_bootstrap_ratio,
    coverage_flag,
    eval_patch_geometry,
    exact_frame_bootstrap,
    load_nominal_scale,
    write_csv,
)
from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "results_communications_engineering" / "reviewer_resolution"
DATA_ROOT = RR / "data_parent_holdout"
MATCHED_ROOT = RR / "checkpoints_parent_holdout"
HPO_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout"
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP_ROOT = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP_ROOT / "parent_holdout_geometry"
CACHE = OUT / "eval_cache"
ORIGIN_CACHE = OUT / "patch_origins"

MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan"),
    ("Hybrid-NoTransformer", "hybrid-notransformer"),
    ("UNet", "unet"),
    ("DeepLabV3+", "deeplabv3plus"),
    ("SegFormer", "segformer"),
]
PARENT_SEEDS = [42, 101, 202]
REGIMES = ("hpo", "matched")
CONDITIONS = [
    ("clean", "clean", 0.0, "Clean"),
    ("gaussian_0.3", "gaussian", 0.3, "Mild"),
    ("gaussian_0.6", "gaussian", 0.6, "Moderate"),
    ("gaussian_1.0", "gaussian", 1.0, "High"),
    ("gaussian_1.5", "gaussian", 1.5, "Severe"),
    ("gaussian_2.0", "gaussian", 2.0, "Extreme"),
]
ANOMALOUS_PARENT = "Sm_7_0"
MATCH_PX = 6.0
PATCH_SIZE = 256
MASK_SIGMA = 3.0
NOISE_SEED = 42


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ph_geom {ts}] {msg}", flush=True)


def ckpt_path(regime: str, seed: int, slug: str) -> Path:
    if regime == "hpo":
        return HPO_ROOT / f"s{seed}" / slug / "gan_seg_best.pt"
    if regime == "matched":
        return MATCHED_ROOT / f"s{seed}_{slug}" / "gan_seg_best.pt"
    raise ValueError(regime)


def cond_index(cond_name: str) -> int:
    for i, (name, *_) in enumerate(CONDITIONS):
        if name == cond_name:
            return i
    raise KeyError(cond_name)


def _finite(vals: list[float]) -> list[float]:
    return [float(v) for v in vals if np.isfinite(v)]


def _stats(a: np.ndarray) -> dict[str, float]:
    if a.size == 0:
        return {
            "median": float("nan"),
            "mean": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
        }
    return {
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p90": float(np.quantile(a, 0.90)),
        "p95": float(np.quantile(a, 0.95)),
    }


def cluster_bootstrap_p95(
    frame_patch_arrays: list[list[np.ndarray]],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Two-stage cluster bootstrap for the 95th percentile of concatenated arrays."""
    n_frames = len(frame_patch_arrays)
    if n_frames == 0:
        return float("nan"), float("nan"), float("nan")

    def _p95(arrs: list[np.ndarray]) -> float:
        nonempty = [a for a in arrs if a.size > 0]
        if not nonempty:
            return float("nan")
        cat = np.concatenate(nonempty)
        return float(np.quantile(cat, 0.95)) if cat.size else float("nan")

    frame_stats = [_p95(plist) for plist in frame_patch_arrays]
    finite_fs = [x for x in frame_stats if np.isfinite(x)]
    if not finite_fs:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(finite_fs))
    rng = np.random.default_rng(seed)
    boot_vals = []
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
                f_ests.append(_p95(sampled))
        if f_ests:
            boot_vals.append(float(np.mean(f_ests)))
    if not boot_vals:
        return point, float("nan"), float("nan")
    bv = np.asarray(boot_vals, dtype=np.float64)
    return point, float(np.quantile(bv, alpha / 2.0)), float(np.quantile(bv, 1.0 - alpha / 2.0))


def replay_test_origins(
    raw: dict[str, Any],
    test_keys: list[str],
    seed: int,
    n_per: int = 100,
) -> list[dict[str, Any]]:
    """Replay `_preprocess_tvt` test-crop RNG and return per-patch origins + raw COM."""
    rng = np.random.default_rng(seed + 3)
    rows: list[dict[str, Any]] = []
    for key in test_keys:
        img, _ = clean_image(raw[key]["main_image"])
        com = np.asarray(raw[key]["xy_COM"], dtype=np.float64)
        h, w = img.shape
        for local_i in range(n_per):
            chosen: tuple[int, int] | None = None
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
            gt_raw = centers_from_patch_com(com, top, left, PATCH_SIZE, PATCH_SIZE)
            rows.append(
                {
                    "parent": key,
                    "local_index": local_i,
                    "top": top,
                    "left": left,
                    "gt_raw": np.asarray(gt_raw, dtype=np.float64),
                    "com_full": com,
                    "img": img,
                }
            )
    return rows


def verify_origins_against_shards(
    ds: ShardedPatchDataset,
    origin_rows: list[dict[str, Any]],
    max_check: int | None = None,
) -> dict[str, Any]:
    """Confirm replayed crops regenerate the stored test images and masks."""
    n = len(ds) if max_check is None else min(len(ds), max_check)
    n_img_mismatch = 0
    n_mask_mismatch = 0
    n_count_mismatch = 0
    max_img = 0.0
    max_mask = 0.0
    mask_vs_raw = []
    for i in range(n):
        rec = origin_rows[i]
        img = rec["img"]
        top, left = rec["top"], rec["left"]
        patch = img[top : top + PATCH_SIZE, left : left + PATCH_SIZE].copy()
        p = patch[np.newaxis, ...]
        mu, sd = float(p.mean()), float(p.std()) + 1e-6
        p = np.clip(((p - mu) / sd).astype(np.float32), -6.0, 6.0)
        mask = build_atom_mask_from_com(
            PATCH_SIZE, PATCH_SIZE, rec["com_full"], top, left, MASK_SIGMA
        )
        x, y = ds[i]
        di = float(np.max(np.abs(x.numpy()[0] - p[0])))
        dm = float(np.max(np.abs(y.numpy()[0] - mask)))
        max_img = max(max_img, di)
        max_mask = max(max_mask, dm)
        if di > 1e-5:
            n_img_mismatch += 1
        if dm > 1e-5:
            n_mask_mismatch += 1
        gt_mask = centroids_from_mask(y.numpy()[0])
        gt_raw = rec["gt_raw"]
        if len(gt_mask) != len(gt_raw):
            n_count_mismatch += 1
        if len(gt_mask) and len(gt_raw):
            pairs = greedy_match_indices(gt_mask, gt_raw, MATCH_PX)
            if pairs:
                d = [
                    float(np.linalg.norm(gt_mask[p_i] - gt_raw[g_i]))
                    for p_i, g_i in pairs
                ]
                mask_vs_raw.append(float(np.median(d)))
    return {
        "n_checked": n,
        "n_image_mismatch": n_img_mismatch,
        "n_mask_mismatch": n_mask_mismatch,
        "n_count_mismatch_mask_vs_raw": n_count_mismatch,
        "max_image_absdiff": max_img,
        "max_mask_absdiff": max_mask,
        "median_mask_centroid_to_raw_com_px": (
            float(np.median(mask_vs_raw)) if mask_vs_raw else float("nan")
        ),
        "ok": n_img_mismatch == 0 and n_mask_mismatch == 0,
    }


def load_or_build_split(
    raw: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    data_root = DATA_ROOT / f"split_s{seed}"
    man = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    test_keys = list(man["test_keys"])
    ppk = int(man["patches_per_key_test"])
    ds = ShardedPatchDataset(str(data_root), split="test")
    origin_rows = replay_test_origins(raw, test_keys, seed, n_per=ppk)
    if len(origin_rows) != len(ds):
        raise RuntimeError(
            f"split s{seed}: reconstructed {len(origin_rows)} patches != dataset {len(ds)}"
        )
    audit = verify_origins_against_shards(ds, origin_rows)
    if not audit["ok"]:
        raise RuntimeError(f"split s{seed}: origin reconstruction failed audit: {audit}")

    imgs: list[torch.Tensor] = []
    masks: list[np.ndarray] = []
    gt_raw: list[np.ndarray] = []
    gt_mask: list[np.ndarray] = []
    parents: list[str] = []
    origins: list[tuple[int, int]] = []
    for i in range(len(ds)):
        img, mask = ds[i]
        imgs.append(img.contiguous())
        m = mask[0].numpy()
        masks.append(m)
        gt_mask.append(centroids_from_mask(m).astype(np.float64))
        gt_raw.append(origin_rows[i]["gt_raw"])
        parents.append(origin_rows[i]["parent"])
        origins.append((origin_rows[i]["top"], origin_rows[i]["left"]))

    ORIGIN_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ORIGIN_CACHE / f"split_s{seed}_test_origins.npz",
        parent=np.asarray(parents),
        top=np.asarray([t for t, _ in origins], dtype=np.int32),
        left=np.asarray([lf for _, lf in origins], dtype=np.int32),
        n_gt_raw=np.asarray([len(g) for g in gt_raw], dtype=np.int32),
        n_gt_mask=np.asarray([len(g) for g in gt_mask], dtype=np.int32),
    )
    empty_raw = {
        pk: sum(1 for i, g in enumerate(gt_raw) if parents[i] == pk and len(g) == 0)
        for pk in test_keys
    }
    log(
        f"split s{seed}: n={len(ds)} test_keys={test_keys} "
        f"origin_audit_ok max_img={audit['max_image_absdiff']:.3e} "
        f"max_mask={audit['max_mask_absdiff']:.3e} "
        f"median_mask_to_raw={audit['median_mask_centroid_to_raw_com_px']:.4f}px "
        f"empty_raw={empty_raw}"
    )
    return {
        "seed": seed,
        "data_root": data_root,
        "manifest": man,
        "test_keys": test_keys,
        "ppk": ppk,
        "n": len(ds),
        "imgs": imgs,
        "masks": masks,
        "gt_raw": gt_raw,
        "gt_mask": gt_mask,
        "parents": parents,
        "origins": origins,
        "audit": audit,
        "empty_raw": empty_raw,
    }


def cache_file(regime: str, seed: int, slug: str, cond_name: str) -> Path:
    return CACHE / f"{regime}_s{seed}_{slug}_{cond_name}.npz"


def infer_condition(
    model: torch.nn.Module,
    split: dict[str, Any],
    cond_name: str,
    corr: str,
    sev: float,
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    n = split["n"]
    c_idx = cond_index(cond_name)
    preds: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_list = []
        for i in range(start, end):
            x = split["imgs"][i].unsqueeze(0)
            if corr != "clean":
                t_rng = torch.Generator(device="cpu")
                t_rng.manual_seed(NOISE_SEED + 1000 * i + c_idx)
                n_rng = np.random.default_rng(NOISE_SEED + 1000 * i + c_idx)
                x = apply_corruption(x, corr, sev, t_rng, n_rng)
            batch_list.append(x)
        xb = torch.cat(batch_list, dim=0).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j in range(pb.shape[0]):
            preds.append(pb[j] > 0.5)
    return preds


def parent_metrics_from_patches(
    plist: list[dict[str, Any]],
    match_px: float,
    d_nn_val: float,
    scale_pm: float,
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
    patch_cov = n_wmatch / n_non if n_non > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = atom_cov
    f1_micro = (
        (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    )
    f1_non = []
    f1_all = []
    for r in plist:
        if r["n_gt"] == 0 and r["n_pred"] == 0:
            f1_all.append(1.0)
        elif r["n_gt"] == 0 or r["n_pred"] == 0:
            f1_all.append(0.0)
        else:
            pr_i = r["tp"] / max(r["tp"] + r["fp"], 1)
            rc_i = r["tp"] / max(r["tp"] + r["fn"], 1)
            f1_i = 2.0 * pr_i * rc_i / max(pr_i + rc_i, 1e-6)
            f1_all.append(float(f1_i))
            if r["n_gt"] > 0:
                f1_non.append(float(f1_i))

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
    rel_all = (
        np.concatenate([r["rel_nn_pct"] for r in plist if r["rel_nn_pct"].size > 0])
        if any(r["rel_nn_pct"].size > 0 for r in plist)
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
    loc_s = _stats(loc_all)
    nn_s = _stats(nn_all)
    rel_s = _stats(rel_all)
    lat_s = _stats(lat_all)
    return {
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
        "recall": rec,
        "coverage_flag": coverage_flag(atom_cov),
        "precision": prec,
        "f1_micro": f1_micro,
        "f1_patch_mean_nonempty": float(np.mean(f1_non)) if f1_non else float("nan"),
        "f1_patch_mean_all": float(np.mean(f1_all)) if f1_all else float("nan"),
        "n_valid_nn_pairs": int(nn_all.size),
        "nn_pair_coverage": (nn_all.size / n_gt) if n_gt > 0 else float("nan"),
        "n_valid_lat_pairs": int(lat_all.size),
        "loc_median_px": loc_s["median"],
        "loc_mean_px": loc_s["mean"],
        "loc_p90_px": loc_s["p90"],
        "loc_p95_px": loc_s["p95"],
        "loc_imputed_6px": loc_imp,
        "nn_median_px": nn_s["median"],
        "nn_mean_px": nn_s["mean"],
        "nn_p90_px": nn_s["p90"],
        "nn_p95_px": nn_s["p95"],
        "rel_nn_median_pct": rel_s["median"],
        "rel_nn_mean_pct": rel_s["mean"],
        "lat_median_px": lat_s["median"],
        "lat_mean_px": lat_s["mean"],
        "lat_p90_px": lat_s["p90"],
        "loc_median_d_nn": loc_s["median"] / d_nn_val if np.isfinite(loc_s["median"]) else float("nan"),
        "loc_median_nominal_pm": loc_s["median"] * scale_pm if np.isfinite(loc_s["median"]) else float("nan"),
        "loc_p95_nominal_pm": loc_s["p95"] * scale_pm if np.isfinite(loc_s["p95"]) else float("nan"),
        "loc_imputed_nominal_pm": loc_imp * scale_pm if np.isfinite(loc_imp) else float("nan"),
        "nn_median_d_nn": nn_s["median"] / d_nn_val if np.isfinite(nn_s["median"]) else float("nan"),
        "nn_median_nominal_pm": nn_s["median"] * scale_pm if np.isfinite(nn_s["median"]) else float("nan"),
        "_loc_arrays": [r["loc"] for r in plist],
        "_nn_arrays": [r["nn_err"] for r in plist],
        "_lat_arrays": [r["lat_err"] for r in plist],
        "_cov_nd": [(float(r["tp"]), float(r["n_gt"])) for r in plist],
        "_imp_nd": [
            (float(r["loc_sum"] + r["fn"] * match_px), float(r["n_gt"])) for r in plist
        ],
        "_f1_nd": [
            (float(2.0 * r["tp"]), float(2.0 * r["tp"] + r["fp"] + r["fn"]))
            for r in plist
        ],
        "_prec_nd": [(float(r["tp"]), float(r["tp"] + r["fp"])) for r in plist],
        "_rec_nd": [(float(r["tp"]), float(r["n_gt"])) for r in plist],
    }


def frame_stat_block(vals: list[float], prefix: str) -> dict[str, Any]:
    vs = _finite(vals)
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


PARTITION_METRICS = [
    ("f1_micro", "f1_micro"),
    ("f1_patch_mean_nonempty", "f1_patch_mean_nonempty"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("atom_match_coverage", "atom_coverage"),
    ("loc_median_px", "loc_median_px"),
    ("loc_p95_px", "loc_p95_px"),
    ("loc_mean_px", "loc_mean_px"),
    ("loc_imputed_6px", "loc_imputed_6px"),
    ("nn_median_px", "nn_median_px"),
    ("nn_mean_px", "nn_mean_px"),
    ("lat_median_px", "lat_median_px"),
]


def aggregate_partition(
    parent_rows: list[dict[str, Any]],
    parent_payloads: dict[str, dict[str, Any]],
    parents: list[str],
    n_boot: int,
    seed: int,
    subset: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [r for r in parent_rows if r["parent_frame"] in parents]
    srow: dict[str, Any] = {
        "subset": subset,
        "n_frames_total": len(parents),
        "parents": ",".join(parents),
        "n_patches_total": sum(r["n_patches_total"] for r in rows),
        "n_patches_nonempty_gt": sum(r["n_patches_nonempty_gt"] for r in rows),
        "n_gt_atoms_sum": sum(r["n_gt_atoms"] for r in rows),
        "n_pred_atoms_sum": sum(r["n_pred_atoms"] for r in rows),
        "tp_sum": sum(r["tp"] for r in rows),
        "fp_sum": sum(r["fp"] for r in rows),
        "fn_sum": sum(r["fn"] for r in rows),
    }
    tp_sum, fp_sum, fn_sum = srow["tp_sum"], srow["fp_sum"], srow["fn_sum"]
    gt_sum = srow["n_gt_atoms_sum"]
    pooled_cov = tp_sum / gt_sum if gt_sum > 0 else float("nan")
    srow["atom_coverage_pooled"] = pooled_cov
    srow["coverage_flag"] = coverage_flag(pooled_cov)
    srow["f1_micro_pooled"] = (
        (2.0 * tp_sum / (2.0 * tp_sum + fp_sum + fn_sum))
        if (2 * tp_sum + fp_sum + fn_sum) > 0
        else float("nan")
    )
    srow["precision_pooled"] = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else float("nan")
    srow["recall_pooled"] = pooled_cov
    for key, pref in PARTITION_METRICS:
        srow.update(frame_stat_block([float(r[key]) for r in rows], pref))

    boot_rows: list[dict[str, Any]] = []
    f_loc = [parent_payloads[pk]["_loc_arrays"] for pk in parents]
    f_nn = [parent_payloads[pk]["_nn_arrays"] for pk in parents]
    f_lat = [parent_payloads[pk]["_lat_arrays"] for pk in parents]
    f_cov = [parent_payloads[pk]["_cov_nd"] for pk in parents]
    f_imp = [parent_payloads[pk]["_imp_nd"] for pk in parents]
    f_f1 = [parent_payloads[pk]["_f1_nd"] for pk in parents]
    f_prec = [parent_payloads[pk]["_prec_nd"] for pk in parents]
    f_rec = [parent_payloads[pk]["_rec_nd"] for pk in parents]

    def _fvals(key: str) -> list[float]:
        return _finite([float(r[key]) for r in rows])

    for m_name, kind, payload in (
        ("loc_median_px", "median", f_loc),
        ("loc_mean_px", "mean", f_loc),
        ("nn_median_px", "median", f_nn),
        ("lat_median_px", "median", f_lat),
    ):
        _, lo, hi = cluster_bootstrap_metric(payload, kind, n_boot=n_boot, seed=seed)
        ex_mu, ex_lo, ex_hi = exact_frame_bootstrap(_fvals(m_name))
        boot_rows.append(
            {
                "subset": subset,
                "metric": m_name,
                "atom_coverage_pooled": pooled_cov,
                "coverage_flag": coverage_flag(pooled_cov),
                "n_frames_finite": len(_fvals(m_name)),
                "frame_mean": ex_mu,
                "exact_frame_ci95_lo": ex_lo,
                "exact_frame_ci95_hi": ex_hi,
                "cluster_boot_ci95_lo": lo,
                "cluster_boot_ci95_hi": hi,
                "frame_min": float(np.min(_fvals(m_name))) if _fvals(m_name) else float("nan"),
                "frame_max": float(np.max(_fvals(m_name))) if _fvals(m_name) else float("nan"),
            }
        )
    p95_mu, p95_lo, p95_hi = cluster_bootstrap_p95(f_loc, n_boot=n_boot, seed=seed)
    ex_mu, ex_lo, ex_hi = exact_frame_bootstrap(_fvals("loc_p95_px"))
    boot_rows.append(
        {
            "subset": subset,
            "metric": "loc_p95_px",
            "atom_coverage_pooled": pooled_cov,
            "coverage_flag": coverage_flag(pooled_cov),
            "n_frames_finite": len(_fvals("loc_p95_px")),
            "frame_mean": ex_mu,
            "exact_frame_ci95_lo": ex_lo,
            "exact_frame_ci95_hi": ex_hi,
            "cluster_boot_ci95_lo": p95_lo,
            "cluster_boot_ci95_hi": p95_hi,
            "frame_min": float(np.min(_fvals("loc_p95_px"))) if _fvals("loc_p95_px") else float("nan"),
            "frame_max": float(np.max(_fvals("loc_p95_px"))) if _fvals("loc_p95_px") else float("nan"),
        }
    )
    for m_name, nd_payload, frame_key in (
        ("atom_match_coverage", f_cov, "atom_match_coverage"),
        ("recall", f_rec, "recall"),
        ("precision", f_prec, "precision"),
        ("f1_micro", f_f1, "f1_micro"),
        ("loc_imputed_6px", f_imp, "loc_imputed_6px"),
    ):
        _, lo, hi = cluster_bootstrap_ratio(nd_payload, n_boot=n_boot, seed=seed)
        ex_mu, ex_lo, ex_hi = exact_frame_bootstrap(_fvals(frame_key))
        boot_rows.append(
            {
                "subset": subset,
                "metric": m_name,
                "atom_coverage_pooled": pooled_cov,
                "coverage_flag": coverage_flag(pooled_cov),
                "n_frames_finite": len(_fvals(frame_key)),
                "frame_mean": ex_mu,
                "exact_frame_ci95_lo": ex_lo,
                "exact_frame_ci95_hi": ex_hi,
                "cluster_boot_ci95_lo": lo,
                "cluster_boot_ci95_hi": hi,
                "frame_min": float(np.min(_fvals(frame_key))) if _fvals(frame_key) else float("nan"),
                "frame_max": float(np.max(_fvals(frame_key))) if _fvals(frame_key) else float("nan"),
            }
        )
    return srow, boot_rows


def across_partition_rows(part_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in part_rows:
        key = (r["regime"], r["model"], r["slug"], r["condition"], r["severity"], r["subset"])
        groups[key].append(r)
    out = []
    metric_keys = [
        "f1_micro_frame_mean",
        "f1_patch_mean_nonempty_frame_mean",
        "precision_frame_mean",
        "recall_frame_mean",
        "atom_coverage_frame_mean",
        "loc_median_px_frame_mean",
        "loc_p95_px_frame_mean",
        "nn_median_px_frame_mean",
        "loc_imputed_6px_frame_mean",
        "lat_median_px_frame_mean",
    ]
    for key, rows in groups.items():
        regime, model, slug, cond, sev, subset = key
        rec: dict[str, Any] = {
            "regime": regime,
            "model": model,
            "slug": slug,
            "condition": cond,
            "severity": sev,
            "subset": subset,
            "n_partitions": len(rows),
            "partition_seeds": ",".join(str(r["split_seed"]) for r in sorted(rows, key=lambda x: x["split_seed"])),
        }
        for mk in metric_keys:
            vs = _finite([float(r[mk]) for r in rows])
            rec[f"{mk}_across_partition_mean"] = float(np.mean(vs)) if vs else float("nan")
            rec[f"{mk}_across_partition_sd"] = (
                float(np.std(vs, ddof=1)) if len(vs) > 1 else float("nan")
            )
            rec[f"{mk}_across_partition_min"] = float(np.min(vs)) if vs else float("nan")
            rec[f"{mk}_across_partition_max"] = float(np.max(vs)) if vs else float("nan")
            rec[f"{mk}_n_partitions_finite"] = len(vs)
        out.append(rec)
    out.sort(key=lambda r: (r["regime"], r["model"], r["severity"], r["subset"]))
    return out


def write_protocol() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = """# Independent geometry-aware evaluation (parent-disjoint test)

## Purpose
Independent parent-held-out testing already exists for centroid-F1, but the
detailed structural-geometry evaluation (`structural_errors_v2`) used the
separate 11/3/0 validation population. Measurement reliability is the central
claim, so geometry metrics must be recomputed on untouched test parents.

## Splits and checkpoints
- Parent-disjoint partitions: seeds 42, 101, 202 (9 train / 2 val / 3 test)
- Data: `results_communications_engineering/reviewer_resolution/data_parent_holdout/split_s<seed>`
- Primary checkpoints (`hpo`): architecture-specific HPO winners under the same
  nested protocol, selected only by clean validation loss on the 2 val parents
- Secondary checkpoints (`matched`): original matched-LR parent-holdout models
  used for the primary independent centroid-F1 tables
- Test parents are never used for training, early stopping, or hyperparameter choice

## Ground-truth coordinates
Archived raw `xy_COM` from `data/SmBFO_composition_series.npy` are mapped into
each test patch by replaying the deterministic crop RNG used by
`ce_reviewer_resolution._preprocess_tvt` (`seed+3`). Reconstruction is verified
against the stored shard images and masks before any model is scored.
Mask-derived centroids are recorded only as a provenance cross-check.

## Conditions
| Condition | Normalized Gaussian noise |
|---|---|
| Clean | 0 |
| Mild | 0.3 |
| Moderate | 0.6 |
| High | 1.0 |
| Severe | 1.5 |
| Extreme | 2.0 |

Decode: segmentation logits > 0; greedy one-to-one match at 6 px.

## Metrics
| Metric | Scientific meaning |
|---|---|
| Detection F1 | Overall detection success |
| Precision | Reliability of predicted sites |
| Recall / coverage | Completeness of recovered structure |
| Median localization error | Typical coordinate deviation |
| 95th-percentile localization error | Large positional errors |
| Nearest-neighbor spacing error | Preservation of lattice geometry |
| Cutoff-imputed error | Combined effect of missed sites and positional errors |

Cutoff-imputed centroid MAE = `(sum matched loc + FN × 6 px) / N_GT`.

## Statistical reporting
- Individual parent-frame results (`parent_level_metrics.csv`)
- Partition-level frame mean / SD / min / max and exact discrete frame bootstrap
- Across-partition mean ± SD over the three independent seeds
- Two-stage cluster bootstrap (resample parents, then patches)
- Thousands of correlated sites are **not** treated as independent samples
- Empty-GT patches are excluded from patch-mean F1 and reported separately
- `Sm_7_0` (~2× pixel spacing) is reported both included and excluded

## Artifacts
All outputs live under `parent_holdout_geometry/` and do not overwrite prior reports.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def _fmt(v: Any, nd: int = 3) -> str:
    try:
        fv = float(v)
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "NaN"
    except Exception:
        return "NaN"


def write_report(
    across_rows: list[dict[str, Any]],
    parent_rows: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    elapsed: float,
    d_nn_val: float,
    scale_pm: float,
) -> None:
    lines = [
        "# Independent Geometry-Aware Evaluation on Parent-Disjoint Test Partitions",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
        f"elapsed {elapsed:.1f}s",
        "",
        "This report evaluates structural measurement reliability on the **untouched "
        "parent-held-out test parents**, not the validation population used during "
        "model development. Ground truth is archived raw `xy_COM`. Uncertainty is "
        "reported at parent and partition level.",
        "",
        f"Nominal calibration: `d_NN = {d_nn_val:.4f} px` → **{scale_pm:.4f} pm/px** "
        "(anchored to pseudocubic `BiFeO3 a_pc = 3.96 Å`; raw px and `d_NN` fractions "
        "are exact, `pm` is nominal).",
        "",
        "## Origin / GT reconstruction audit",
        "| Split | Checked | Image mismatches | Mask mismatches | Median mask-centroid → raw COM (px) |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in audits:
        lines.append(
            f"| s{a['seed']} | {a['n_checked']} | {a['n_image_mismatch']} | "
            f"{a['n_mask_mismatch']} | {_fmt(a['median_mask_centroid_to_raw_com_px'], 4)} |"
        )

    def _table(regime: str, subset: str, title: str) -> None:
        lines.extend(["", f"## {title}", ""])
        lines.append(
            "| Model | Cond | F1 | Precision | Recall/cov | Loc med (px) | Loc p95 (px) | "
            "NN med (px) | Imputed MAE (px) | Partition F1 SD |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for display, _ in MODELS:
            for cond, *_ in CONDITIONS:
                hit = [
                    r
                    for r in across_rows
                    if r["regime"] == regime
                    and r["subset"] == subset
                    and r["model"] == display
                    and r["condition"] == cond
                ]
                if not hit:
                    continue
                r = hit[0]
                lines.append(
                    f"| {display} | `{cond}` | "
                    f"{_fmt(r['f1_micro_frame_mean_across_partition_mean'], 3)} | "
                    f"{_fmt(r['precision_frame_mean_across_partition_mean'], 3)} | "
                    f"{_fmt(r['recall_frame_mean_across_partition_mean'], 3)} | "
                    f"{_fmt(r['loc_median_px_frame_mean_across_partition_mean'])} | "
                    f"{_fmt(r['loc_p95_px_frame_mean_across_partition_mean'])} | "
                    f"{_fmt(r['nn_median_px_frame_mean_across_partition_mean'])} | "
                    f"{_fmt(r['loc_imputed_6px_frame_mean_across_partition_mean'])} | "
                    f"{_fmt(r['f1_micro_frame_mean_across_partition_sd'], 3)} |"
                )

    _table("hpo", "scale_matched_excl_Sm70", "HPO winners, scale-matched test parents (excl. Sm_7_0)")
    _table("hpo", "all_test_parents", "HPO winners, all test parents (incl. Sm_7_0)")
    _table("matched", "scale_matched_excl_Sm70", "Matched-LR baselines, scale-matched test parents (excl. Sm_7_0)")

    lines += [
        "",
        "## Individual parent results (HPO, clean, median localization / F1)",
        "| Split | Parent | Model | F1 | Precision | Recall | Loc med (px) | Loc p95 (px) | NN med (px) | Imputed MAE | Coverage flag |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    clean_hpo = [
        r
        for r in parent_rows
        if r["regime"] == "hpo" and r["condition"] == "clean"
    ]
    clean_hpo.sort(key=lambda r: (r["split_seed"], r["parent_frame"], r["model"]))
    for r in clean_hpo:
        lines.append(
            f"| s{r['split_seed']} | `{r['parent_frame']}` | {r['model']} | "
            f"{_fmt(r['f1_micro'], 3)} | {_fmt(r['precision'], 3)} | {_fmt(r['recall'], 3)} | "
            f"{_fmt(r['loc_median_px'])} | {_fmt(r['loc_p95_px'])} | {_fmt(r['nn_median_px'])} | "
            f"{_fmt(r['loc_imputed_6px'])} | {r['coverage_flag']} |"
        )

    lines += [
        "",
        "## Statistical notes",
        "- Primary summaries are **parent-frame means**, then **across-partition** mean ± SD over seeds 42/101/202.",
        "- Exact discrete frame bootstrap CIs and two-stage cluster bootstrap CIs are in `bootstrap_summary.csv`.",
        "- Site-level pooling is reported only as a secondary count (`tp/fp/fn`) and is not used as the inferential unit.",
        "- Conditional localization / NN errors can look optimistic under collapse; interpret them with coverage and cutoff-imputed MAE.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `gt_reconstruction_audit.csv`",
        "- `parent_level_metrics.csv` — individual parent results",
        "- `partition_level_metrics.csv` — per-split frame-level summaries",
        "- `across_partition_summary.csv` — mean/SD/min/max across the 3 partitions",
        "- `bootstrap_summary.csv`",
        "- `run_manifest.json`",
        "",
    ]
    (OUT / "PARENT_HOLDOUT_GEOMETRY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match-px", type=float, default=MATCH_PX)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--regimes", type=str, default="hpo,matched")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--smoke", action="store_true", help="1 split, 1 model, 2 conditions")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_protocol()

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    model_filter = {s.strip() for s in args.models.split(",") if s.strip()}
    models = [(d, s) for d, s in MODELS if not model_filter or s in model_filter or d in model_filter]
    conds = CONDITIONS[:2] if args.smoke else list(CONDITIONS)
    if args.smoke:
        seeds = seeds[:1]
        models = models[:1]
        regimes = regimes[:1]
        args.n_boot = min(args.n_boot, 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_nn_val, scale_a, scale_pm = load_nominal_scale()
    log(
        f"Starting independent geometry eval device={device} regimes={regimes} "
        f"seeds={seeds} models={[s for _, s in models]} n_boot={args.n_boot} smoke={args.smoke}"
    )

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    splits = {seed: load_or_build_split(raw, seed) for seed in seeds}
    audits = [{"seed": seed, **splits[seed]["audit"]} for seed in seeds]
    write_csv(OUT / "gt_reconstruction_audit.csv", audits)

    parent_rows: list[dict[str, Any]] = []
    part_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for regime in regimes:
        for seed in seeds:
            split = splits[seed]
            test_keys = split["test_keys"]
            scale_keys = [k for k in test_keys if k != ANOMALOUS_PARENT]
            for display, slug in models:
                ckpt = ckpt_path(regime, seed, slug)
                if not ckpt.is_file():
                    log(f"WARN missing checkpoint: {ckpt}")
                    continue
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
                log(f"Evaluating {regime} s{seed} {display} ({ckpt.relative_to(ROOT)})")
                for cond_name, corr, sev, cond_label in conds:
                    cpath = cache_file(regime, seed, slug, cond_name)
                    if cpath.is_file():
                        z = np.load(cpath, allow_pickle=True)
                        preds = [np.asarray(p) for p in z["preds"]]
                        log(f"  resume cache {cpath.name}")
                    else:
                        preds = infer_condition(
                            model, split, cond_name, corr, sev, device, args.batch_size
                        )
                        np.savez_compressed(
                            cpath,
                            preds=np.array(preds, dtype=object),
                        )

                    by_parent: dict[str, list[dict[str, Any]]] = {pk: [] for pk in test_keys}
                    for i in range(split["n"]):
                        geom = eval_patch_geometry(
                            preds[i].astype(np.float32),
                            split["gt_raw"][i],
                            match_px=args.match_px,
                        )
                        # k-NN helper can emit inf when a patch has < k+1 sites.
                        if geom["lat_err"].size:
                            geom["lat_err"] = geom["lat_err"][np.isfinite(geom["lat_err"])]
                        if geom["nn_err"].size:
                            geom["nn_err"] = geom["nn_err"][np.isfinite(geom["nn_err"])]
                        by_parent[split["parents"][i]].append(geom)

                    cur_parent_rows: list[dict[str, Any]] = []
                    payloads: dict[str, dict[str, Any]] = {}
                    for pk in test_keys:
                        metrics = parent_metrics_from_patches(
                            by_parent[pk], args.match_px, d_nn_val, scale_pm
                        )
                        payloads[pk] = metrics
                        prow = {
                            "regime": regime,
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "condition": cond_name,
                            "condition_label": cond_label,
                            "corruption": corr,
                            "severity": sev,
                            "parent_frame": pk,
                            "is_anomalous_sm70": pk == ANOMALOUS_PARENT,
                            "gt_source": "archived_xy_COM",
                            "ckpt": str(ckpt.relative_to(ROOT)),
                        }
                        for k, v in metrics.items():
                            if not k.startswith("_"):
                                prow[k] = v
                        parent_rows.append(prow)
                        cur_parent_rows.append(prow)

                    for subset, keys in (
                        ("all_test_parents", test_keys),
                        ("scale_matched_excl_Sm70", scale_keys),
                    ):
                        if not keys:
                            continue
                        srow, brows = aggregate_partition(
                            cur_parent_rows,
                            payloads,
                            keys,
                            n_boot=args.n_boot,
                            seed=NOISE_SEED + seed,
                            subset=subset,
                        )
                        srow.update(
                            {
                                "regime": regime,
                                "split_seed": seed,
                                "model": display,
                                "slug": slug,
                                "condition": cond_name,
                                "condition_label": cond_label,
                                "corruption": corr,
                                "severity": sev,
                                "contains_sm70": ANOMALOUS_PARENT in keys,
                            }
                        )
                        part_rows.append(srow)
                        for b in brows:
                            b.update(
                                {
                                    "regime": regime,
                                    "split_seed": seed,
                                    "model": display,
                                    "slug": slug,
                                    "condition": cond_name,
                                    "severity": sev,
                                }
                            )
                            boot_rows.append(b)

                    cov = next(
                        r["atom_coverage_pooled"]
                        for r in part_rows
                        if r["regime"] == regime
                        and r["split_seed"] == seed
                        and r["model"] == display
                        and r["condition"] == cond_name
                        and r["subset"] == "all_test_parents"
                    )
                    log(
                        f"  {regime} s{seed} {display:20s} {cond_name:13s} "
                        f"cov={float(cov):.4f} ({coverage_flag(float(cov))})"
                    )

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    across_rows = across_partition_rows(part_rows)
    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    write_csv(OUT / "partition_level_metrics.csv", part_rows)
    write_csv(OUT / "across_partition_summary.csv", across_rows)
    write_csv(OUT / "bootstrap_summary.csv", boot_rows)
    write_csv(
        OUT / "across_partition_summary_excl_Sm70.csv",
        [r for r in across_rows if r["subset"] == "scale_matched_excl_Sm70"],
    )


    elapsed = time.time() - t0
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "regimes": regimes,
                "seeds": seeds,
                "models": [{"display": d, "slug": s} for d, s in models],
                "conditions": [c[0] for c in conds],
                "match_px": args.match_px,
                "gt_source": "archived_xy_COM",
                "noise_seed": NOISE_SEED,
                "n_boot": args.n_boot,
                "median_d_nn_val_px": d_nn_val,
                "nominal_angstrom_per_px": scale_a,
                "nominal_pm_per_px": scale_pm,
                "gt_audits": audits,
                "n_parent_rows": len(parent_rows),
                "n_partition_rows": len(part_rows),
                "elapsed_sec": round(elapsed, 2),
                "smoke": bool(args.smoke),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(across_rows, parent_rows, audits, elapsed, d_nn_val, scale_pm)
    log(f"Done in {elapsed:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
