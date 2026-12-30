"""Fair conventional vs neural localization under two matching protocols.

The complete-neighbourhood analysis in ce_eval_conventional_gaussian restricts reference sites without
equivalently restricting predictions. Predictions that belonged to deliberately
excluded incomplete cells are counted as false positives.

This runner re-evaluates existing caches under:
  1. All-site evaluation: every eligible reference site and every prediction.
  2. Common-neighbourhood evaluation: predictions and references inside the
     same eligible region. A prediction associated with an excluded reference
     site is ignored rather than scored as a false positive.

Reported metrics: F1, precision, recall, median localization error,
measurement coverage, false positives per empty-reference crop, and Gaussian
fitting rejection / convergence statistics.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/fair_conventional/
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
from scipy.spatial.distance import cdist

from gan_seg.ce_eval_conventional_gaussian import (
    EVAL_CONDITIONS,
    complete_neighborhood_mask,
    load_ml_predictions,
    map_columns,
)
from gan_seg.ce_eval_lattice_deformation import write_csv
from gan_seg.ce_eval_parent_holdout_geometry import MATCH_PX, MODELS, load_or_build_split
from gan_seg.geometry_metrics import greedy_match_indices

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "fair_conventional"
CONV_CACHE = FOLLOWUP / "conventional_gaussian" / "eval_cache"
ALIGN_FAIL = FOLLOWUP / "coordinate_alignment" / "gaussian_failure_summary.csv"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[fair_conv {ts}] {msg}", flush=True)


def _nanmean(vals: list[float]) -> float:
    v = [float(x) for x in vals if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def score_all_sites(pred: np.ndarray, gt: np.ndarray, match_px: float) -> dict[str, Any]:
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
    elif n_pred == 0:
        prec = float("nan")
        f1 = float("nan")
    else:
        prec = 0.0
        f1 = 0.0
    if pairs:
        p_idx = np.array([p for p, _ in pairs], dtype=np.int64)
        g_idx = np.array([g for _, g in pairs], dtype=np.int64)
        loc = np.linalg.norm(pred[p_idx] - gt[g_idx], axis=1)
        loc_med = float(np.median(loc))
    else:
        loc = np.zeros(0, dtype=np.float64)
        loc_med = float("nan")
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "coverage": rec,
        "loc_median_px": loc_med,
        "loc": loc,
        "empty_gt": n_gt == 0,
        "fp_if_empty": fp if n_gt == 0 else 0,
    }


def score_common_neighborhood(
    pred: np.ndarray,
    gt: np.ndarray,
    complete: np.ndarray,
    match_px: float,
) -> dict[str, Any]:
    """Restrict GT to complete cells; ignore preds associated with excluded refs."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    complete = np.asarray(complete, dtype=bool)
    if len(gt) == 0:
        return score_all_sites(pred, gt, match_px)
    gt_keep = gt[complete] if len(complete) else gt
    gt_excl = gt[~complete] if len(complete) else np.zeros((0, 2))
    # First associate predictions with the full reference set.
    associated_excl = np.zeros(len(pred), dtype=bool)
    if len(pred) and len(gt):
        dist = cdist(pred, gt)
        nearest = np.argmin(dist, axis=1)
        nearest_d = dist[np.arange(len(pred)), nearest]
        associated_excl = (nearest_d <= match_px) & (~complete[nearest])
        # Also ignore a prediction whose nearest excluded site is within the gate,
        # even if a complete site is slightly closer but still unmatched later.
        if len(gt_excl):
            d_ex = cdist(pred, gt_excl).min(axis=1)
            associated_excl = associated_excl | (d_ex <= match_px)
    pred_keep = pred[~associated_excl] if len(pred) else pred
    scored = score_all_sites(pred_keep, gt_keep, match_px)
    scored["n_pred_ignored"] = int(np.sum(associated_excl)) if len(pred) else 0
    scored["n_gt_excluded"] = int(len(gt_excl))
    scored["n_gt_complete"] = int(len(gt_keep))
    return scored


def parent_pool(patch_scores: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["tp"]) for r in patch_scores)
    fp = sum(int(r["fp"]) for r in patch_scores)
    fn = sum(int(r["fn"]) for r in patch_scores)
    n_gt = sum(int(r["n_gt"]) for r in patch_scores)
    n_pred = sum(int(r["n_pred"]) for r in patch_scores)
    rec = (tp / n_gt) if n_gt else float("nan")
    if n_gt:
        prec = (tp / n_pred) if n_pred else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    else:
        prec = 0.0 if n_pred else float("nan")
        f1 = 0.0 if n_pred else float("nan")
    loc = (
        np.concatenate([r["loc"] for r in patch_scores if r["loc"].size])
        if any(r["loc"].size for r in patch_scores)
        else np.zeros(0)
    )
    empty = [r for r in patch_scores if r.get("empty_gt")]
    fp_empty = [int(r["fp"]) for r in empty]
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1_micro": f1,
        "coverage": rec,
        "loc_median_px": float(np.median(loc)) if loc.size else float("nan"),
        "n_empty_crops": len(empty),
        "fp_per_empty_crop": float(np.mean(fp_empty)) if fp_empty else float("nan"),
        "n_pred_ignored": int(sum(int(r.get("n_pred_ignored", 0)) for r in patch_scores)),
    }


def load_conventional(seed: int, cond: str, n: int) -> dict[str, list[np.ndarray]] | None:
    path = CONV_CACHE / f"s{seed}_{cond}.npz"
    if not path.is_file():
        log(f"WARN missing {path}")
        return None
    z = np.load(path, allow_pickle=True)
    return {
        "conventional_gaussian": [np.asarray(p, dtype=np.float64) for p in z["com_pred"][:n]],
        "oracle_gaussian": [np.asarray(p, dtype=np.float64) for p in z["com_oracle"][:n]],
        "n_fit_a": z["n_a"][:n] if "n_a" in z.files else None,
        "n_com": z["n_com"][:n] if "n_com" in z.files else None,
    }


def write_protocol() -> None:
    text = """# Fair conventional localization comparison

## Protocols
1. All-site: every in-patch archived `xy_COM` site and every prediction.
2. Common-neighbourhood: ground-truth cells whose 4 A-sites and 1 B-site lie
   inside the crop. Predictions associated with excluded incomplete cells
   (within the matching gate) are ignored, not counted as false positives.

## Metrics
Detection F1, precision, recall, median localization error, measurement
coverage, false positives per empty-reference crop, and Gaussian fitting
statistics reused from the coordinate-alignment audit when available.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def write_report(across: list[dict[str, Any]], elapsed: float) -> None:
    def fmt(x: Any, nd: int = 3) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "NA"
        return f"{v:.{nd}f}" if np.isfinite(v) else "NA"

    lines = [
        "# Fair conventional localization comparison",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "Complete-neighbourhood matching now restricts predictions and references",
        "to the same eligible region. Predictions associated with excluded sites",
        "are ignored rather than scored as false positives.",
        "",
    ]
    for protocol, title in (
        ("all_sites", "All-site evaluation, scale-matched parents excl. Sm_7_0"),
        ("common_neighborhood", "Common-neighbourhood evaluation, scale-matched parents excl. Sm_7_0"),
    ):
        lines += [
            f"## {title}",
            "",
            "| Method | Cond | F1 | Precision | Recall | Loc median (px) | FP / empty crop |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        methods = ["conventional_gaussian", "oracle_gaussian"] + [d for d, _ in MODELS]
        for method in methods:
            for cond, _c, _s, label in EVAL_CONDITIONS:
                sel = [
                    r
                    for r in across
                    if r["method"] == method
                    and r["condition"] == cond
                    and r["protocol"] == protocol
                    and r["subset"] == "scale_matched_excl_Sm70"
                ]
                if not sel:
                    continue
                r = sel[0]
                lines.append(
                    f"| {method} | {label} | {fmt(r['f1_micro'])} | {fmt(r['precision'])} | "
                    f"{fmt(r['recall'])} | {fmt(r['loc_median_px'])} | {fmt(r['fp_per_empty_crop'])} |"
                )
        lines.append("")
    if ALIGN_FAIL.is_file():
        lines += [
            "## Gaussian fitting statistics",
            "See `coordinate_alignment/gaussian_failure_summary.csv` and",
            "`fair_conventional/gaussian_fit_stats.csv`.",
            "",
        ]
    lines += [
        "## Artifacts",
        "- `protocol.md`",
        "- `parent_level_metrics.csv`",
        "- `across_partition_summary.csv`",
        "- `gaussian_fit_stats.csv`",
    ]
    (OUT / "FAIR_CONVENTIONAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    write_protocol()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    conds = list(EVAL_CONDITIONS)
    models = list(MODELS)
    max_patches = None
    if args.smoke:
        seeds = seeds[:1]
        conds = [EVAL_CONDITIONS[0], EVAL_CONDITIONS[3]]
        models = models[:1]
        max_patches = 16

    log(f"start smoke={args.smoke} seeds={seeds}")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    parent_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []

    for seed in seeds:
        split = load_or_build_split(raw, seed)
        n_use = split["n"] if max_patches is None else min(split["n"], max_patches)
        complete_cache: list[np.ndarray] = []
        for i in range(n_use):
            parent = split["parents"][i]
            top, left = split["origins"][i]
            gt = np.asarray(split["gt_raw"][i], dtype=np.float64)
            complete_cache.append(complete_neighborhood_mask(raw, parent, top, left, gt))

        for cond_name, _corr, sev, cond_label in conds:
            methods: dict[str, list[np.ndarray]] = {}
            conv = load_conventional(seed, cond_name, n_use)
            if conv is not None:
                methods["conventional_gaussian"] = conv["conventional_gaussian"]
                methods["oracle_gaussian"] = conv["oracle_gaussian"]
                if conv["n_com"] is not None:
                    for i in range(n_use):
                        a_gt, b_gt, c_gt = map_columns(
                            raw, split["parents"][i], split["origins"][i][0], split["origins"][i][1]
                        )
                        fit_rows.append(
                            {
                                "split_seed": seed,
                                "condition": cond_name,
                                "patch_index": i,
                                "parent": split["parents"][i],
                                "n_gt_com": int(len(c_gt)),
                                "n_complete": int(np.sum(complete_cache[i])) if len(complete_cache[i]) else 0,
                                "n_conv_com": int(conv["n_com"][i]),
                                "n_a_detected": int(conv["n_fit_a"][i]) if conv["n_fit_a"] is not None else -1,
                            }
                        )
            for display, slug in models:
                ml = load_ml_predictions(seed, slug, cond_name, n_use)
                if ml is not None:
                    methods[display] = ml

            for method, preds in methods.items():
                by_parent_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
                by_parent_com: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for i in range(n_use):
                    gt = np.asarray(split["gt_raw"][i], dtype=np.float64)
                    pred = np.asarray(preds[i], dtype=np.float64).reshape(-1, 2)
                    by_parent_all[split["parents"][i]].append(score_all_sites(pred, gt, MATCH_PX))
                    by_parent_com[split["parents"][i]].append(
                        score_common_neighborhood(pred, gt, complete_cache[i], MATCH_PX)
                    )
                for protocol, bank in (
                    ("all_sites", by_parent_all),
                    ("common_neighborhood", by_parent_com),
                ):
                    for parent, plist in bank.items():
                        pooled = parent_pool(plist)
                        parent_rows.append(
                            {
                                "method": method,
                                "protocol": protocol,
                                "split_seed": seed,
                                "condition": cond_name,
                                "condition_label": cond_label,
                                "severity": sev,
                                "parent": parent,
                                "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
                                "match_px": MATCH_PX,
                                **{k: pooled[k] for k in pooled},
                            }
                        )
                log(f"  scored {method} s{seed} {cond_name}")

    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    write_csv(OUT / "gaussian_fit_stats.csv", fit_rows)

    across = []
    for subset, pred in (
        ("all_test_parents", lambda r: True),
        ("scale_matched_excl_Sm70", lambda r: r["parent"] != ANOMALOUS_PARENT),
    ):
        grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in parent_rows:
            if pred(row):
                grouped[(row["method"], row["protocol"], row["condition"])].append(row)
        for (method, protocol, cond), rows in grouped.items():
            across.append(
                {
                    "method": method,
                    "protocol": protocol,
                    "condition": cond,
                    "subset": subset,
                    "n_parent_rows": len(rows),
                    "f1_micro": _nanmean([r["f1_micro"] for r in rows]),
                    "precision": _nanmean([r["precision"] for r in rows]),
                    "recall": _nanmean([r["recall"] for r in rows]),
                    "coverage": _nanmean([r["coverage"] for r in rows]),
                    "loc_median_px": _nanmean([r["loc_median_px"] for r in rows]),
                    "fp_per_empty_crop": _nanmean([r["fp_per_empty_crop"] for r in rows]),
                    "n_pred_ignored": _nanmean([r["n_pred_ignored"] for r in rows]),
                }
            )
    write_csv(OUT / "across_partition_summary.csv", across)
    elapsed = time.time() - t0
    write_report(across, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seeds": seeds,
                "conditions": [c[0] for c in conds],
                "match_px": MATCH_PX,
                "protocols": ["all_sites", "common_neighborhood"],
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
