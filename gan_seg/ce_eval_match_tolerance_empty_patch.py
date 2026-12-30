"""Matching-tolerance and empty-patch sensitivity on independent parent-held-out tests.

The primary 6 px matching tolerance is approximately 23.2% of the typical
unit-cell spacing (25.77 px). That radius can be reasonable for deciding
whether a site was detected, but it does not by itself establish high-precision
localization.

This runner:
  1. Re-evaluates independent parent-disjoint test performance at matching
     radii normalized to reference site spacing (2%, 5%, 10%, 15%, 23.2%),
     plus the original absolute 6 px convention.
  2. Recalculates F1 with populated-patch F1, pooled micro-F1, and the
     false-positive rate on empty patches, so empty-GT / empty-pred patches
     scored as F1=1.0 cannot create a favourable floor.

Ground truth is archived raw `xy_COM`. Mask-centroid GT is retained as a
secondary column so the original independent-test tables remain comparable.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/match_tolerance_empty_patch/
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

from gan_seg.centroid_targets import centers_from_patch_com
from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "results_communications_engineering" / "reviewer_resolution"
DATA_ROOT = RR / "data_parent_holdout"
MATCHED_ROOT = RR / "checkpoints_parent_holdout"
HPO_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout"
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "match_tolerance_empty_patch"
CACHE = OUT / "eval_cache"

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
    ("clean", 0.0, "Clean"),
    ("gaussian_0.3", 0.3, "Mild"),
    ("gaussian_0.6", 0.6, "Moderate"),
    ("gaussian_1.0", 1.0, "High"),
    ("gaussian_1.5", 1.5, "Severe"),
    ("gaussian_2.0", 2.0, "Extreme"),
]
ANOMALOUS_PARENT = "Sm_7_0"
PATCH_SIZE = 256
MASK_SIGMA = 3.0
REF_SPACING_PX = 25.77
ORIGINAL_MATCH_PX = 6.0
REL_TOLERANCES = [
    (0.02, "2%", 0.52),
    (0.05, "5%", 1.29),
    (0.10, "10%", 2.58),
    (0.15, "15%", 3.87),
    (0.232, "23.2%", 5.98),
]
# Original independent-test Gaussian draws used eval_seed=123.
EVAL_SEED = 123


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[match_tol {ts}] {msg}", flush=True)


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


def ckpt_path(regime: str, seed: int, slug: str) -> Path:
    if regime == "hpo":
        return HPO_ROOT / f"s{seed}" / slug / "gan_seg_best.pt"
    if regime == "matched":
        return MATCHED_ROOT / f"s{seed}_{slug}" / "gan_seg_best.pt"
    raise ValueError(regime)


def replay_test_origins(raw: dict[str, Any], test_keys: list[str], seed: int, n_per: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 3)
    rows = []
    for key in test_keys:
        img, _ = clean_image(raw[key]["main_image"])
        com = np.asarray(raw[key]["xy_COM"], dtype=np.float64)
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
            gt_raw = np.asarray(
                centers_from_patch_com(com, top, left, PATCH_SIZE, PATCH_SIZE),
                dtype=np.float64,
            )
            rows.append({"parent": key, "local_index": local_i, "top": top, "left": left, "gt_raw": gt_raw})
    return rows


def parent_spacing(raw: dict[str, Any], keys: list[str]) -> dict[str, float]:
    out = {}
    for key in keys:
        com = np.asarray(raw[key]["xy_COM"], dtype=np.float64)[:, :2]
        if len(com) < 2:
            out[key] = float("nan")
            continue
        tree = cKDTree(com)
        d, _ = tree.query(com, k=2)
        out[key] = float(np.median(d[:, 1]))
    return out


def load_split(raw: dict[str, Any], seed: int) -> dict[str, Any]:
    data_root = DATA_ROOT / f"split_s{seed}"
    man = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    test_keys = list(man["test_keys"])
    ppk = int(man["patches_per_key_test"])
    ds = ShardedPatchDataset(str(data_root), split="test")
    origins = replay_test_origins(raw, test_keys, seed, ppk)
    if len(origins) != len(ds):
        raise RuntimeError(f"s{seed}: origin count {len(origins)} != dataset {len(ds)}")
    imgs = []
    masks = []
    gt_raw = []
    gt_mask = []
    parents = []
    n_img_mis = 0
    n_mask_mis = 0
    for i in range(len(ds)):
        img, mask = ds[i]
        imgs.append(img.contiguous())
        m = mask[0].numpy()
        masks.append(m)
        rebuilt = build_atom_mask_from_com(
            PATCH_SIZE, PATCH_SIZE, np.asarray(raw[origins[i]["parent"]]["xy_COM"], dtype=np.float64),
            origins[i]["top"], origins[i]["left"], MASK_SIGMA,
        )
        if float(np.max(np.abs(m - rebuilt))) > 1e-5:
            n_mask_mis += 1
        gt_mask.append(centroids_from_mask(m).astype(np.float64))
        gt_raw.append(origins[i]["gt_raw"])
        parents.append(origins[i]["parent"])
        # image identity is checked via mask rebuild; shard images were already
        # audited by the geometry runner. Count mask mismatches only.
        _ = n_img_mis
    if n_mask_mis:
        raise RuntimeError(f"s{seed}: {n_mask_mis} mask mismatches vs replayed origins")
    empty_raw = {
        pk: sum(1 for i, g in enumerate(gt_raw) if parents[i] == pk and len(g) == 0)
        for pk in test_keys
    }
    log(f"split s{seed}: n={len(ds)} test_keys={test_keys} empty_raw={empty_raw}")
    return {
        "seed": seed,
        "n": len(ds),
        "imgs": imgs,
        "masks": masks,
        "gt_raw": gt_raw,
        "gt_mask": gt_mask,
        "parents": parents,
        "test_keys": test_keys,
        "empty_raw": empty_raw,
        "spacing": parent_spacing(raw, test_keys),
    }


def cache_file(regime: str, seed: int, slug: str, cond_name: str) -> Path:
    return CACHE / f"{regime}_s{seed}_{slug}_{cond_name}.npz"


def infer_condition(
    model: torch.nn.Module,
    split: dict[str, Any],
    sev: float,
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    n = split["n"]
    preds: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = []
        for i in range(start, end):
            x = split["imgs"][i].unsqueeze(0).to(device)
            if sev > 0:
                g = torch.Generator(device=device)
                g.manual_seed(EVAL_SEED + i)
                x = x + torch.randn_like(x, generator=g) * sev
            batch.append(x)
        xb = torch.cat(batch, dim=0)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j in range(pb.shape[0]):
            preds.append(pb[j] > 0.5)
    return preds


def patch_counts(pred_yx: np.ndarray, gt_yx: np.ndarray, match_px: float) -> dict[str, Any]:
    pairs = greedy_match_indices(pred_yx, gt_yx, match_px)
    tp = len(pairs)
    n_pred = len(pred_yx)
    n_gt = len(gt_yx)
    loc = (
        np.asarray([float(np.linalg.norm(pred_yx[p] - gt_yx[g])) for p, g in pairs], dtype=np.float64)
        if pairs
        else np.zeros(0, dtype=np.float64)
    )
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": n_pred - tp,
        "fn": n_gt - tp,
        "loc": loc,
    }


def patch_f1_original(n_gt: int, n_pred: int, tp: int, fp: int, fn: int) -> float:
    """Original independent-test convention: empty/empty -> 1.0."""
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return float(2.0 * pr * rc / max(pr + rc, 1e-6))


def aggregate_parent(plist: list[dict[str, Any]]) -> dict[str, Any]:
    n_pt = len(plist)
    n_emp = sum(1 for r in plist if r["n_gt"] == 0)
    n_non = n_pt - n_emp
    tp = sum(r["tp"] for r in plist)
    fp = sum(r["fp"] for r in plist)
    fn = sum(r["fn"] for r in plist)
    n_gt = sum(r["n_gt"] for r in plist)
    n_pred = sum(r["n_pred"] for r in plist)
    f1_orig = [patch_f1_original(r["n_gt"], r["n_pred"], r["tp"], r["fp"], r["fn"]) for r in plist]
    f1_non = []
    for r in plist:
        if r["n_gt"] <= 0:
            continue
        if r["n_pred"] == 0:
            f1_non.append(0.0)
        else:
            pr = r["tp"] / max(r["tp"] + r["fp"], 1)
            rc = r["tp"] / max(r["tp"] + r["fn"], 1)
            f1_non.append(float(2.0 * pr * rc / max(pr + rc, 1e-6)))
    empty_with_fp = sum(1 for r in plist if r["n_gt"] == 0 and r["n_pred"] > 0)
    empty_fp_sites = sum(r["n_pred"] for r in plist if r["n_gt"] == 0)
    loc = (
        np.concatenate([r["loc"] for r in plist if r["loc"].size > 0])
        if tp > 0
        else np.zeros(0)
    )
    micro = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    return {
        "n_patches": n_pt,
        "n_patches_empty_gt": n_emp,
        "n_patches_populated": n_non,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / n_gt if n_gt else float("nan"),
        "f1_micro": micro,
        "f1_patch_all_original": float(np.mean(f1_orig)) if f1_orig else float("nan"),
        "f1_patch_populated": float(np.mean(f1_non)) if f1_non else float("nan"),
        "empty_fp_patch_rate": (empty_with_fp / n_emp) if n_emp else float("nan"),
        "empty_fp_sites": empty_fp_sites,
        "empty_mean_pred_sites": (empty_fp_sites / n_emp) if n_emp else float("nan"),
        "n_empty_with_fp": empty_with_fp,
        "loc_median": float(np.median(loc)) if loc.size else float("nan"),
        "loc_mean": float(np.mean(loc)) if loc.size else float("nan"),
        "loc_p95": float(np.quantile(loc, 0.95)) if loc.size else float("nan"),
        "n_matched": int(loc.size),
    }


def tolerance_specs(parent: str, spacing: dict[str, float]) -> list[dict[str, Any]]:
    specs = [
        {
            "tol_family": "original_absolute",
            "rel_frac": ORIGINAL_MATCH_PX / REF_SPACING_PX,
            "rel_label": "6.0px_original",
            "match_px": ORIGINAL_MATCH_PX,
            "norm": "absolute",
        }
    ]
    d_nn = spacing.get(parent, float("nan"))
    for frac, label, abs_table in REL_TOLERANCES:
        specs.append(
            {
                "tol_family": "table_absolute_25p77",
                "rel_frac": frac,
                "rel_label": label,
                "match_px": float(abs_table),
                "norm": "absolute_25.77",
            }
        )
        specs.append(
            {
                "tol_family": "parent_normalized",
                "rel_frac": frac,
                "rel_label": label,
                "match_px": float(frac * d_nn) if np.isfinite(d_nn) else float("nan"),
                "norm": "parent_d_nn",
            }
        )
    return specs


def write_protocol() -> None:
    lines = [
        "# Matching-tolerance and empty-patch sensitivity",
        "",
        "## Purpose",
        "The primary 6 px matching tolerance is approximately 23.2% of the typical",
        f"unit-cell spacing ({REF_SPACING_PX:.2f} px). That radius can support a",
        "detection claim, but it does not establish high-precision localization.",
        "Independently, empty-GT patches scored as F1=1.0 when the prediction is",
        "also empty can create a favourable floor, as seen on `Sm_7_0` where",
        "collapsed models report F1≈0.22 with 17–22 empty patches / 100.",
        "",
        "## Independent test protocol",
        "- Parent-disjoint splits: seeds 42, 101, 202 (3 test parents each)",
        "- Checkpoints: HPO parent-holdout winners and matched-LR parent-holdout models",
        "- Decode: logits > 0, connected-component centroids",
        "- Gaussian noise seed: 123 (same as the original independent-test evaluator)",
        "- Primary GT: archived raw `xy_COM`",
        "- Secondary GT: mask-derived centroids (original table convention)",
        "",
        "## Matching tolerances",
        "| Relative radius | Absolute radius at 25.77 px |",
        "|---|---:|",
        "| 2% | 0.52 px |",
        "| 5% | 1.29 px |",
        "| 10% | 2.58 px |",
        "| 15% | 3.87 px |",
        "| 23.2% | 5.98 px |",
        "| original convention | 6.00 px |",
        "",
        "Two normalizations are reported:",
        "1. **Table absolute**: the radii above, identical for every parent",
        "2. **Parent-normalized**: `rel_frac × median d_NN(parent)`, so `Sm_7_0`",
        "   (~12.65 px spacing) is not scored with a radius equal to ~47% of its spacing",
        "",
        "## Empty-patch correction",
        "- `f1_patch_all_original`: mean patch F1 including empty/empty = 1.0",
        "- `f1_patch_populated`: mean patch F1 over patches with ≥1 GT site",
        "- `f1_micro`: pooled 2TP / (2TP + FP + FN)",
        "- `empty_fp_patch_rate`: fraction of empty-GT patches with ≥1 predicted site",
        "",
        "Site-level pooling is reported as counts; inferential summaries remain",
        "parent-level and across-partition.",
    ]
    (OUT / "protocol.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def across_partition(parent_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in parent_rows:
        key = (
            r["regime"], r["model"], r["slug"], r["condition"], r["gt_source"],
            r["tol_family"], r["rel_label"], r["subset"],
        )
        groups[key].append(r)
    out = []
    metrics = [
        "f1_patch_all_original", "f1_patch_populated", "f1_micro",
        "precision", "recall", "empty_fp_patch_rate", "loc_median", "loc_p95",
    ]
    for key, rows in groups.items():
        rec = {
            "regime": key[0],
            "model": key[1],
            "slug": key[2],
            "condition": key[3],
            "gt_source": key[4],
            "tol_family": key[5],
            "rel_label": key[6],
            "subset": key[7],
            "n_parent_rows": len(rows),
            "match_px_mean": float(np.mean([float(r["match_px"]) for r in rows])),
        }
        # Average first within partition, then across partitions.
        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_seed[int(r["split_seed"])].append(r)
        for metric in metrics:
            part_vals = []
            for seed, srows in by_seed.items():
                vals = [float(x[metric]) for x in srows if np.isfinite(float(x[metric]))]
                if vals:
                    part_vals.append(float(np.mean(vals)))
            rec[f"{metric}_mean"] = float(np.mean(part_vals)) if part_vals else float("nan")
            rec[f"{metric}_sd"] = float(np.std(part_vals, ddof=1)) if len(part_vals) > 1 else float("nan")
        out.append(rec)
    return out


def write_report(across_rows: list[dict[str, Any]], parent_rows: list[dict[str, Any]], elapsed: float) -> None:
    lines = [
        "# Matching-tolerance and empty-patch sensitivity",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## Original convention versus corrected metrics",
        "The published independent-test centroid-F1 is the mean of per-patch F1",
        "values in which an empty-GT / empty-pred patch scores 1.0. On `Sm_7_0`",
        "that convention can report F1≈0.22 for a collapsed detector simply",
        "because ~22% of patches contain no unit-cell sites.",
        "",
        "The tables below keep that original number for traceability and add",
        "populated-patch F1, pooled micro-F1, and the empty-patch false-positive rate.",
        "",
        "## Clean HPO independent test, original 6 px, raw `xy_COM`",
        "",
        "| Subset | Model | original all-patch F1 | populated F1 | micro F1 | empty FP patch rate | loc median (px) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset in ("all_test_parents", "scale_matched_excl_Sm70"):
        for display, _slug in MODELS:
            sub = [
                r for r in across_rows
                if r["regime"] == "hpo"
                and r["model"] == display
                and r["condition"] == "clean"
                and r["gt_source"] == "raw_xy_COM"
                and r["tol_family"] == "original_absolute"
                and r["subset"] == subset
            ]
            if not sub:
                continue
            r = sub[0]
            lines.append(
                f"| {subset} | {display} | {_fmt(r['f1_patch_all_original_mean'])} | "
                f"{_fmt(r['f1_patch_populated_mean'])} | {_fmt(r['f1_micro_mean'])} | "
                f"{_fmt(r['empty_fp_patch_rate_mean'])} | {_fmt(r['loc_median_mean'])} |"
            )

    lines += [
        "",
        "## Parent-normalized tolerance, clean HPO, populated-patch F1, scale-matched",
        "",
        "| Model | 2% | 5% | 10% | 15% | 23.2% | 6 px original |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for display, _slug in MODELS:
        vals = []
        for _frac, label, _abs in REL_TOLERANCES:
            sub = [
                r for r in across_rows
                if r["regime"] == "hpo" and r["model"] == display and r["condition"] == "clean"
                and r["gt_source"] == "raw_xy_COM" and r["tol_family"] == "parent_normalized"
                and r["rel_label"] == label and r["subset"] == "scale_matched_excl_Sm70"
            ]
            vals.append(_fmt(sub[0]["f1_patch_populated_mean"]) if sub else "NA")
        sub6 = [
            r for r in across_rows
            if r["regime"] == "hpo" and r["model"] == display and r["condition"] == "clean"
            and r["gt_source"] == "raw_xy_COM" and r["tol_family"] == "original_absolute"
            and r["subset"] == "scale_matched_excl_Sm70"
        ]
        vals.append(_fmt(sub6[0]["f1_patch_populated_mean"]) if sub6 else "NA")
        lines.append(f"| {display} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## Interpretation",
        "- Detection F1 at 23.2% / 6 px can remain high while 2–5% radii drop,",
        "  which would mean the 6 px score is a detection metric rather than a",
        "  high-precision localization metric.",
        "- If populated-patch F1 and micro-F1 diverge from original all-patch F1,",
        "  empty patches were affecting the published convention.",
        "- Parent-normalized radii prevent `Sm_7_0` from being scored with a",
        "  matching ball that covers nearly half a unit cell.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `parent_level_metrics.csv`",
        "- `across_partition_summary.csv`",
        "",
    ]
    (OUT / "MATCH_TOLERANCE_EMPTY_PATCH_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=8)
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
    conds = CONDITIONS[:1] if args.smoke else list(CONDITIONS)
    if args.smoke:
        seeds = seeds[:1]
        models = models[:1]
        regimes = regimes[:1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"start device={device} regimes={regimes} seeds={seeds} models={[s for _, s in models]} smoke={args.smoke}")

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    splits = {seed: load_split(raw, seed) for seed in seeds}

    parent_rows: list[dict[str, Any]] = []

    for regime in regimes:
        for seed in seeds:
            split = splits[seed]
            for display, slug in models:
                ckpt = ckpt_path(regime, seed, slug)
                if not ckpt.is_file():
                    log(f"WARN missing {ckpt}")
                    continue
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
                log(f"Evaluating {regime} s{seed} {display}")
                for cond_name, sev, _lab in conds:
                    cpath = cache_file(regime, seed, slug, cond_name)
                    if cpath.is_file():
                        z = np.load(cpath, allow_pickle=True)
                        preds = [np.asarray(p) for p in z["preds"]]
                        log(f"  resume {cpath.name}")
                    else:
                        preds = infer_condition(model, split, sev, device, args.batch_size)
                        np.savez_compressed(cpath, preds=np.array(preds, dtype=object))
                    pred_yx = [centroids_from_mask(p).astype(np.float64) for p in preds]

                    for gt_source, gt_list in (("raw_xy_COM", split["gt_raw"]), ("mask_centroids", split["gt_mask"])):
                        by_parent_cache: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
                        for i in range(split["n"]):
                            parent = split["parents"][i]
                            for spec in tolerance_specs(parent, split["spacing"]):
                                if not np.isfinite(spec["match_px"]):
                                    continue
                                counts = patch_counts(pred_yx[i], gt_list[i], spec["match_px"])
                                by_parent_cache[(parent, spec["tol_family"], spec["rel_label"])].append(counts)
                        for parent in split["test_keys"]:
                            for spec in tolerance_specs(parent, split["spacing"]):
                                plist = by_parent_cache[(parent, spec["tol_family"], spec["rel_label"])]
                                if not plist:
                                    continue
                                agg = aggregate_parent(plist)
                                parent_rows.append(
                                    {
                                        "regime": regime,
                                        "split_seed": seed,
                                        "model": display,
                                        "slug": slug,
                                        "condition": cond_name,
                                        "severity": sev,
                                        "parent": parent,
                                        "gt_source": gt_source,
                                        "d_nn_px": split["spacing"][parent],
                                        "tol_family": spec["tol_family"],
                                        "rel_frac": spec["rel_frac"],
                                        "rel_label": spec["rel_label"],
                                        "match_px": spec["match_px"],
                                        "norm": spec["norm"],
                                        "subset": "all_test_parents",
                                        **agg,
                                    }
                                )
                    cov = next(
                        r["recall"]
                        for r in parent_rows
                        if r["regime"] == regime and r["split_seed"] == seed and r["model"] == display
                        and r["condition"] == cond_name and r["gt_source"] == "raw_xy_COM"
                        and r["tol_family"] == "original_absolute"
                    )
                    log(f"  {regime} s{seed} {display:20s} {cond_name:13s} recall@6px={float(cov):.4f}")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Duplicate rows with subset labels for across-partition summaries
    expanded = []
    for r in parent_rows:
        expanded.append(r)
        if r["parent"] != ANOMALOUS_PARENT:
            rr = dict(r)
            rr["subset"] = "scale_matched_excl_Sm70"
            expanded.append(rr)
        else:
            rr = dict(r)
            rr["subset"] = "Sm_7_0_only"
            expanded.append(rr)

    across_rows = across_partition(expanded)
    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    write_csv(OUT / "across_partition_summary.csv", across_rows)
    if not args.smoke:
        write_report(across_rows, parent_rows, time.time() - t0)
    elapsed = time.time() - t0
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "eval_seed": EVAL_SEED,
                "ref_spacing_px": REF_SPACING_PX,
                "relative_tolerances": [list(t) for t in REL_TOLERANCES],
                "original_match_px": ORIGINAL_MATCH_PX,
                "n_parent_rows": len(parent_rows),
                "n_across_rows": len(across_rows),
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
