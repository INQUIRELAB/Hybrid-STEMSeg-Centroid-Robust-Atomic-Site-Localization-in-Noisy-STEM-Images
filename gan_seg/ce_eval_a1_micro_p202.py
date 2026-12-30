"""Follow-up rescoring and partition-202 HPO sensitivity.

  A1R   Rescore the completed A1 noise caches with all-crop micro-F1
  P202  Partition-202 hyperparameter-selection sensitivity

Neither job retrains models. A1R reuses A1 centroid caches. P202 reuses
existing s202 search-trial checkpoints.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/recommended_analyses/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


import numpy as np
import torch

from gan_seg.ce_arch_hpo_parent_holdout import (
    BASE_LRS,
    LOWER_BOUNDARY_LR,
    UPPER_BOUNDARY_LR,
    optimizer_for,
    trial_dir_for,
)
from gan_seg.ce_eval_lattice_deformation import write_csv
from gan_seg.ce_eval_parent_holdout_geometry import (
    CONDITIONS,
    MATCH_PX,
    MODELS,
    PARENT_SEEDS,
    load_or_build_split,
)
from gan_seg.ce_eval_recommended_analyses import (
    ANOMALOUS_PARENT,
    NOISE_SEEDS,
    ORIGINAL_NOISE_SEED,
    OUT_ROOT,
    _fmt,
    _nanmean,
    _nanstd,
    cache_a1,
    detection_scores,
    infer_centroids,
    log,
    read_csv,
    unique_parent_table,
    write_json,
)
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.losses import CombinedSegLoss
from gan_seg.metrics_detection import centroids_from_mask

A1_ORIG = OUT_ROOT / "A1_noise_realizations"
GEOM_PARENT = (
    OUT_ROOT.parent / "parent_holdout_geometry" / "parent_level_metrics.csv"
)
DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / "results_communications_engineering"
    / "reviewer_resolution"
    / "data_parent_holdout"
)
P202_SEED = 202
POS_WEIGHT = 18.0
LAMBDA_DICE = 0.5


def allcrop_micro(patch_rows: list[dict[str, float]]) -> dict[str, float]:
    """Pool TP/FP/FN over every crop, including empty-GT crops."""
    tp = float(sum(r["tp"] for r in patch_rows))
    fp = float(sum(r["fp"] for r in patch_rows))
    fn = float(sum(r["fn"] for r in patch_rows))
    n_gt = float(sum(r["n_gt"] for r in patch_rows))
    n_pred = tp + fp
    n_empty = int(sum(1 for r in patch_rows if r["n_gt"] == 0))
    empty_fp_patches = int(sum(1 for r in patch_rows if r["n_gt"] == 0 and r["n_pred"] > 0))
    empty_fp_sites = float(sum(r["n_pred"] for r in patch_rows if r["n_gt"] == 0))
    rec = tp / n_gt if n_gt else float("nan")
    prec = (tp / n_pred) if n_pred else (0.0 if n_gt else float("nan"))
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else float("nan")
    loc_vals = [r["loc_median_px"] for r in patch_rows if np.isfinite(r["loc_median_px"])]
    return {
        "n_patches": len(patch_rows),
        "n_patches_empty_gt": n_empty,
        "n_empty_with_fp": empty_fp_patches,
        "empty_fp_sites": empty_fp_sites,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "loc_median_px": float(np.median(loc_vals)) if loc_vals else float("nan"),
        "loc_mae_px": _nanmean([r["loc_mae_px"] for r in patch_rows]),
    }


def score_parent_crops(
    cents: list[np.ndarray],
    gt_list: list[np.ndarray],
    parents: list[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    patch_rows: list[dict[str, Any]] = []
    by_parent: dict[str, list[dict[str, float]]] = defaultdict(list)
    for i, parent in enumerate(parents):
        sc = detection_scores(cents[i], gt_list[i], MATCH_PX)
        row = {"parent": parent, "patch_index": i, **sc}
        patch_rows.append(row)
        by_parent[parent].append(sc)
    parent_scores = {p: allcrop_micro(rows) for p, rows in by_parent.items()}
    return patch_rows, parent_scores


def run_a1r(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "A1_allcrop_micro_f1"
    out.mkdir(parents=True, exist_ok=True)

    seeds = PARENT_SEEDS[:1] if smoke else list(PARENT_SEEDS)
    models = MODELS[:1] if smoke else list(MODELS)
    noise_seeds = NOISE_SEEDS[:2] if smoke else list(NOISE_SEEDS)
    conds = [CONDITIONS[0], CONDITIONS[2]] if smoke else list(CONDITIONS)

    from gan_seg.ce_eval_recommended_analyses import load_raw

    raw = load_raw()
    splits = {seed: load_or_build_split(raw, seed) for seed in seeds}
    if smoke:
        for seed in seeds:
            split = splits[seed]
            keep = list(range(min(8, split["n"])))
            split["n"] = len(keep)
            split["gt_raw"] = [split["gt_raw"][i] for i in keep]
            split["parents"] = [split["parents"][i] for i in keep]

    parent_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    for seed in seeds:
        split = splits[seed]
        n = split["n"]
        for display, slug in models:
            for cond_name, corr, sev, cond_label in conds:
                real_seeds = [ORIGINAL_NOISE_SEED] if corr == "clean" else noise_seeds
                for noise_seed in real_seeds:
                    cpath = cache_a1(seed, slug, cond_name, noise_seed)
                    if not cpath.is_file():
                        raise FileNotFoundError(cpath)
                    z = np.load(cpath, allow_pickle=True)
                    cents = [np.asarray(p, dtype=np.float64) for p in z["centroids"]]
                    if smoke:
                        cents = cents[:n]
                    if len(cents) != n:
                        raise RuntimeError(f"{cpath.name}: {len(cents)} centroids != {n} patches")
                    _, parent_scores = score_parent_crops(cents, split["gt_raw"], split["parents"])
                    for parent, agg in parent_scores.items():
                        parent_rows.append(
                            {
                                "split_seed": seed,
                                "model": display,
                                "slug": slug,
                                "condition": cond_name,
                                "condition_label": cond_label,
                                "sigma": sev,
                                "noise_seed": noise_seed,
                                "parent": parent,
                                "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
                                **agg,
                            }
                        )
                    # Split-level all-crop micro pools every test crop, including Sm_7_0.
                    # Headline summaries later drop Sm_7_0 at the parent level.
                    scale_parents = [p for p in parent_scores if p != ANOMALOUS_PARENT]
                    tp = sum(parent_scores[p]["tp"] for p in scale_parents)
                    fp = sum(parent_scores[p]["fp"] for p in scale_parents)
                    fn = sum(parent_scores[p]["fn"] for p in scale_parents)
                    pooled_rows.append(
                        {
                            "split_seed": seed,
                            "model": display,
                            "condition": cond_name,
                            "sigma": sev,
                            "noise_seed": noise_seed,
                            "n_scale_matched_parents": len(scale_parents),
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "f1_allcrop_micro": (
                                (2.0 * tp / (2.0 * tp + fp + fn))
                                if (2.0 * tp + fp + fn) > 0
                                else float("nan")
                            ),
                        }
                    )
                    log(f"A1R s{seed} {display:20s} {cond_name:12s} noise={noise_seed} scored")

    write_csv(out / "parent_split_realization_metrics.csv", parent_rows)
    write_csv(out / "split_pooled_allcrop_micro.csv", pooled_rows)

    metric_keys = ["f1", "precision", "recall", "loc_median_px", "loc_mae_px"]
    real_parent_rows: list[dict[str, Any]] = []
    for noise_seed in sorted({int(r["noise_seed"]) for r in parent_rows}):
        subset = [r for r in parent_rows if int(r["noise_seed"]) == noise_seed]
        uniq, _ = unique_parent_table(subset, ["model", "condition", "sigma"], metric_keys)
        for row in uniq:
            row["noise_seed"] = noise_seed
            real_parent_rows.append(row)
    write_csv(out / "unique_parent_realization_metrics.csv", real_parent_rows)

    by_real: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in real_parent_rows:
        if row["parent"] == ANOMALOUS_PARENT:
            continue
        by_real[(row["model"], row["condition"], row["sigma"], row["noise_seed"])].append(row)
    real_means: list[dict[str, Any]] = []
    for key, rs in by_real.items():
        rec = {
            "model": key[0],
            "condition": key[1],
            "sigma": key[2],
            "noise_seed": key[3],
            "n_unique_parents": len(rs),
        }
        for m in metric_keys:
            rec[m] = _nanmean([r[m] for r in rs])
        real_means.append(rec)
    real_means.sort(key=lambda r: (r["model"], float(r["sigma"]), int(r["noise_seed"])))
    write_csv(out / "realization_unique_parent_means.csv", real_means)

    summary: list[dict[str, Any]] = []
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in real_means:
        grouped[(row["model"], row["condition"], row["sigma"])].append(row)
    orig = {
        (r["model"], r["condition"]): r
        for r in read_csv(A1_ORIG / "realization_mean_sd_summary.csv")
    }
    for key, rs in grouped.items():
        rec = {
            "model": key[0],
            "condition": key[1],
            "sigma": key[2],
            "n_realizations": len(rs),
            "n_unique_parents": rs[0]["n_unique_parents"],
            "noise_seeds": ",".join(str(r["noise_seed"]) for r in rs),
        }
        for m in metric_keys:
            rec[f"{m}_mean"] = _nanmean([r[m] for r in rs])
            rec[f"{m}_sd"] = _nanstd([r[m] for r in rs])
            rec[f"{m}_min"] = float(np.nanmin([r[m] for r in rs])) if rs else float("nan")
            rec[f"{m}_max"] = float(np.nanmax([r[m] for r in rs])) if rs else float("nan")
        old = orig.get((key[0], key[1]))
        rec["f1_original_a1_mean"] = float(old["f1_mean"]) if old else float("nan")
        rec["delta_f1_allcrop_minus_original"] = (
            rec["f1_mean"] - rec["f1_original_a1_mean"]
            if old and np.isfinite(rec["f1_original_a1_mean"])
            else float("nan")
        )
        summary.append(rec)
    summary.sort(key=lambda r: (r["model"], float(r["sigma"])))
    write_csv(out / "realization_mean_sd_summary.csv", summary)

    geom = [
        r
        for r in read_csv(GEOM_PARENT)
        if r.get("regime") == "hpo" and r.get("parent_frame") != ANOMALOUS_PARENT
    ]
    geom_idx = {
        (int(r["split_seed"]), r["model"], r["condition"], r["parent_frame"]): r for r in geom
    }
    repro: list[dict[str, Any]] = []
    for row in parent_rows:
        if int(row["noise_seed"]) != ORIGINAL_NOISE_SEED or row["parent"] == ANOMALOUS_PARENT:
            continue
        g = geom_idx.get((int(row["split_seed"]), row["model"], row["condition"], row["parent"]))
        if g is None:
            continue
        repro.append(
            {
                "split_seed": row["split_seed"],
                "model": row["model"],
                "condition": row["condition"],
                "parent": row["parent"],
                "f1_a1r_allcrop_micro": row["f1"],
                "f1_archived_geometry": float(g["f1_micro"]),
                "f1_abs_diff": abs(float(row["f1"]) - float(g["f1_micro"])),
            }
        )
    write_csv(out / "seed42_geometry_audit.csv", repro)

    elapsed = time.time() - t0
    _write_a1r_report(out, summary, repro, elapsed, smoke, noise_seeds, conds)
    write_json(
        out / "run_manifest.json",
        {
            "task": "A1R",
            "smoke": smoke,
            "f1_definition": "all-crop micro-F1: 2TP/(2TP+FP+FN) pooled over every crop, including empty-GT crops",
            "gt_source": "archived xy_COM",
            "match_px": MATCH_PX,
            "noise_seeds": list(noise_seeds),
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# A1R protocol",
                "",
                "- Rescore existing A1 centroid caches; no new inference and no retraining",
                "- Ground truth: archived raw xy_COM mapped into each test crop",
                "- Matching gate: 6 px, greedy assignment",
                "- Parent F1 is all-crop micro-F1: TP/FP/FN pooled over every crop of that parent",
                "- Empty-GT crops contribute false positives and are not dropped",
                "- Unique-parent aggregation; summaries exclude Sm_7_0",
                "- Realization mean and sample SD use the same 5 noise seeds as A1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"A1R done in {elapsed:.1f}s -> {out}")


def _write_a1r_report(
    out: Path,
    summary: list[dict[str, Any]],
    repro: list[dict[str, Any]],
    elapsed: float,
    smoke: bool,
    noise_seeds: Iterable[int],
    conds: list[tuple],
) -> None:
    max_diff = max((float(r["f1_abs_diff"]) for r in repro), default=float("nan"))
    lines = [
        "# A1R. A1 rescored with all-crop micro-F1",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "The original A1 parent score pooled only nonempty crops, then averaged",
        "unique-parent F1 values. This rescoring uses the geometry-consistent",
        "all-crop micro-F1: TP, FP and FN are pooled over every crop of a parent,",
        "including empty-GT crops. Unique-parent means and noise-realization",
        "mean ± SD are then recomputed from the same A1 caches.",
        "",
        f"- Seed-42 vs archived geometry max |ΔF1|: **{_fmt(max_diff, 4)}**",
        f"- Noise seeds: {', '.join(str(s) for s in noise_seeds)}",
        f"- Conditions: {', '.join(c[0] for c in conds)}",
        "",
        "| Model | Cond | n real. | All-crop F1 mean | F1 SD | Original A1 F1 | Δ vs original | Loc mean (px) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['n_realizations']} | "
            f"{_fmt(r['f1_mean'])} | {_fmt(r['f1_sd'], 4)} | {_fmt(r['f1_original_a1_mean'])} | "
            f"{_fmt(r['delta_f1_allcrop_minus_original'], 4)} | {_fmt(r['loc_median_px_mean'])} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `parent_split_realization_metrics.csv`",
        "- `unique_parent_realization_metrics.csv`",
        "- `realization_unique_parent_means.csv`",
        "- `realization_mean_sd_summary.csv`",
        "- `split_pooled_allcrop_micro.csv`",
        "- `seed42_geometry_audit.csv`",
    ]
    (out / "A1R_ALLCROP_MICRO_F1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _best_val_from_log(log_path: Path) -> dict[str, Any]:
    rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    best = min(rows, key=lambda r: float(r["val_loss"]))
    last = rows[-1]
    return {
        "epochs_ran": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "last_epoch": int(last["epoch"]),
        "last_val_loss": float(last["val_loss"]),
        "best_is_epoch0": int(best["epoch"]) == 0,
    }


def _load_val_split(seed: int) -> dict[str, Any]:
    root = DATA_ROOT / f"split_s{seed}"
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ds = ShardedPatchDataset(str(root), split="val")
    val_keys = list(man["val_keys"])
    ppk = int(man["patches_per_key_val"])
    if len(ds) != len(val_keys) * ppk:
        raise RuntimeError(f"val split s{seed}: dataset {len(ds)} != {len(val_keys) * ppk}")
    imgs, masks, parents = [], [], []
    for i in range(len(ds)):
        img, mask = ds[i]
        imgs.append(img.contiguous())
        masks.append(mask.contiguous())
        parents.append(val_keys[i // ppk])
    return {
        "imgs": imgs,
        "masks": masks,
        "parents": parents,
        "val_keys": val_keys,
        "n": len(ds),
        "gt_mask": [centroids_from_mask(m[0].numpy() > 0.5).astype(np.float64) for m in masks],
    }


def _eval_ckpt_val(
    model: torch.nn.Module,
    val: dict[str, Any],
    loss_fn: CombinedSegLoss,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    n = val["n"]
    cents: list[np.ndarray] = []
    patch_loss = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = torch.stack(val["imgs"][start:end], dim=0).to(device)
        yb = torch.stack(val["masks"][start:end], dim=0).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
            for j in range(end - start):
                loss = loss_fn(logits[j : j + 1], yb[j : j + 1])
                patch_loss[start + j] = float(loss.item())
        for j in range(pb.shape[0]):
            cents.append(centroids_from_mask(pb[j] > 0.5).astype(np.float64))
    _, parent_scores = score_parent_crops(cents, val["gt_mask"], val["parents"])
    rec: dict[str, Any] = {
        "val_loss_all": float(np.mean(patch_loss)),
        "n_val_patches": n,
    }
    for pk in val["val_keys"]:
        idx = [i for i, p in enumerate(val["parents"]) if p == pk]
        rec[f"val_loss_{pk}"] = float(np.mean(patch_loss[idx])) if idx else float("nan")
        if pk in parent_scores:
            rec[f"val_f1_{pk}"] = parent_scores[pk]["f1"]
            rec[f"val_precision_{pk}"] = parent_scores[pk]["precision"]
            rec[f"val_recall_{pk}"] = parent_scores[pk]["recall"]
            rec[f"n_empty_{pk}"] = parent_scores[pk]["n_patches_empty_gt"]
            rec[f"empty_fp_sites_{pk}"] = parent_scores[pk]["empty_fp_sites"]
        else:
            rec[f"val_f1_{pk}"] = float("nan")
            rec[f"val_precision_{pk}"] = float("nan")
            rec[f"val_recall_{pk}"] = float("nan")
            rec[f"n_empty_{pk}"] = 0
            rec[f"empty_fp_sites_{pk}"] = 0.0
    scale_keys = [pk for pk in val["val_keys"] if pk != ANOMALOUS_PARENT]
    present = [pk for pk in val["val_keys"] if pk in parent_scores]
    rec["val_f1_mean_parents"] = _nanmean([rec[f"val_f1_{pk}"] for pk in present])
    rec["val_f1_excl_Sm70"] = _nanmean(
        [rec[f"val_f1_{pk}"] for pk in scale_keys if pk in parent_scores]
    )
    rec["val_loss_excl_Sm70"] = _nanmean(
        [rec[f"val_loss_{pk}"] for pk in scale_keys if f"val_loss_{pk}" in rec]
    )
    patch_scores = [detection_scores(cents[i], val["gt_mask"][i], MATCH_PX) for i in range(n)]
    pooled = allcrop_micro(patch_scores)
    rec["val_f1_allcrop_micro_pooled"] = pooled["f1"]
    rec["val_fp"] = pooled["fp"]
    rec["val_fn"] = pooled["fn"]
    rec["val_tp"] = pooled["tp"]
    return rec


def _eval_ckpt_test(
    model: torch.nn.Module,
    split: dict[str, Any],
    conds: list[tuple],
    device: torch.device,
    batch_size: int,
    noise_seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for cond_name, corr, sev, cond_label in conds:
        cents = infer_centroids(
            model,
            split["imgs"],
            cond_name,
            corr,
            sev,
            noise_seed,
            device,
            batch_size,
        )
        _, parent_scores = score_parent_crops(cents, split["gt_raw"], split["parents"])
        for parent, agg in parent_scores.items():
            rows.append(
                {
                    "condition": cond_name,
                    "condition_label": cond_label,
                    "sigma": sev,
                    "noise_seed": noise_seed if corr != "clean" else ORIGINAL_NOISE_SEED,
                    "parent": parent,
                    "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
                    **agg,
                }
            )
    return rows


def _select_trial(
    trials: list[dict[str, Any]],
    metric: str,
    maximize: bool,
    allowed_lrs: Iterable[float] | None = None,
    ckpt_kind: str = "best",
) -> dict[str, Any]:
    cand = [t for t in trials if t["ckpt_kind"] == ckpt_kind]
    if allowed_lrs is not None:
        allowed = {float(x) for x in allowed_lrs}
        cand = [t for t in cand if float(t["lr"]) in allowed]
    if not cand:
        raise RuntimeError(f"no candidates for {metric}")
    if maximize:
        cand = sorted(cand, key=lambda t: (-float(t[metric]), float(t["lr"])))
    else:
        cand = sorted(cand, key=lambda t: (float(t[metric]), float(t["lr"])))
    return cand[0]


def run_p202(smoke: bool = False, batch_size: int = 16) -> None:
    t0 = time.time()
    out = OUT_ROOT / "P202_hpo_sensitivity"
    cache = out / "eval_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    models = MODELS[:1] if smoke else list(MODELS)
    conds = [CONDITIONS[0]] if smoke else list(CONDITIONS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = CombinedSegLoss(pos_weight=POS_WEIGHT, dice_weight=LAMBDA_DICE).to(device)

    val = _load_val_split(P202_SEED)
    if smoke:
        keep = [i for i, p in enumerate(val["parents"]) if p == val["val_keys"][0]][:4]
        keep += [i for i, p in enumerate(val["parents"]) if p == val["val_keys"][-1]][:4]
        val["n"] = len(keep)
        val["imgs"] = [val["imgs"][i] for i in keep]
        val["masks"] = [val["masks"][i] for i in keep]
        val["parents"] = [val["parents"][i] for i in keep]
        val["gt_mask"] = [val["gt_mask"][i] for i in keep]

    from gan_seg.ce_eval_recommended_analyses import load_raw

    raw = load_raw()
    test_split = load_or_build_split(raw, P202_SEED)
    if smoke:
        keep = list(range(min(8, test_split["n"])))
        test_split["n"] = len(keep)
        test_split["imgs"] = [test_split["imgs"][i] for i in keep]
        test_split["gt_raw"] = [test_split["gt_raw"][i] for i in keep]
        test_split["parents"] = [test_split["parents"][i] for i in keep]

    trial_rows: list[dict[str, Any]] = []
    for display, slug in models:
        opt = optimizer_for(slug)
        lrs = list(BASE_LRS) + [LOWER_BOUNDARY_LR, UPPER_BOUNDARY_LR]
        if smoke:
            lrs = [BASE_LRS[0], LOWER_BOUNDARY_LR]
        for lr in lrs:
            td = trial_dir_for(P202_SEED, slug, lr, opt)
            if not (td / "gan_seg_best.pt").is_file():
                if lr == UPPER_BOUNDARY_LR:
                    continue
                raise FileNotFoundError(td / "gan_seg_best.pt")
            log_stats = _best_val_from_log(td / "train_log.jsonl")
            for ckpt_kind, ckpt_name in (("best", "gan_seg_best.pt"), ("last", "gan_seg_last.pt")):
                ckpt = td / ckpt_name
                if not ckpt.is_file():
                    raise FileNotFoundError(ckpt)
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
                scores = _eval_ckpt_val(model, val, loss_fn, device, batch_size)
                rec = {
                    "split_seed": P202_SEED,
                    "model": display,
                    "slug": slug,
                    "lr": lr,
                    "optimizer": opt,
                    "ckpt_kind": ckpt_kind,
                    "trial_dir": str(td.relative_to(Path(__file__).resolve().parents[1])),
                    "is_base_grid": float(lr) in {float(x) for x in BASE_LRS},
                    **log_stats,
                    **scores,
                }
                trial_rows.append(rec)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                f1_70 = scores.get(f"val_f1_{ANOMALOUS_PARENT}", float("nan"))
                log(
                    f"P202 val {display:20s} lr={lr:g} {ckpt_kind:4s} "
                    f"loss={scores['val_loss_all']:.3f} "
                    f"F1ex={scores['val_f1_excl_Sm70']:.3f} "
                    f"F1_70={float(f1_70):.3f}"
                )
    write_csv(out / "trial_val_scores.csv", trial_rows)

    rules = [
        {
            "rule": "original_best_val_loss",
            "metric": "best_val_loss",
            "maximize": False,
            "ckpt_kind": "best",
            "allowed_lrs": None,
            "description": "Original protocol: lowest recorded best val loss, including Sm_7_0 and boundary LRs",
        },
        {
            "rule": "base_grid_best_val_loss",
            "metric": "best_val_loss",
            "maximize": False,
            "ckpt_kind": "best",
            "allowed_lrs": BASE_LRS,
            "description": "Lowest recorded best val loss on the base LR grid only",
        },
        {
            "rule": "best_val_loss_excl_Sm70",
            "metric": "val_loss_excl_Sm70",
            "maximize": False,
            "ckpt_kind": "best",
            "allowed_lrs": None,
            "description": "Lowest recomputed val loss on scale-matched val parent Sm_10_0",
        },
        {
            "rule": "best_val_f1_incl_Sm70",
            "metric": "val_f1_mean_parents",
            "maximize": True,
            "ckpt_kind": "best",
            "allowed_lrs": None,
            "description": "Highest mean val all-crop micro-F1 across both val parents",
        },
        {
            "rule": "best_val_f1_excl_Sm70",
            "metric": "val_f1_excl_Sm70",
            "maximize": True,
            "ckpt_kind": "best",
            "allowed_lrs": None,
            "description": "Highest val all-crop micro-F1 on Sm_10_0 only",
        },
        {
            "rule": "last_val_f1_excl_Sm70",
            "metric": "val_f1_excl_Sm70",
            "maximize": True,
            "ckpt_kind": "last",
            "allowed_lrs": None,
            "description": "Highest Sm_10_0 all-crop micro-F1 using the last checkpoint rather than epoch-0 best",
        },
        {
            "rule": "last_val_loss_excl_Sm70",
            "metric": "val_loss_excl_Sm70",
            "maximize": False,
            "ckpt_kind": "last",
            "allowed_lrs": None,
            "description": "Lowest Sm_10_0 val loss using the last checkpoint",
        },
    ]

    selection_rows: list[dict[str, Any]] = []
    selected_eval_keys: dict[tuple, dict[str, Any]] = {}
    for display, slug in models:
        model_trials = [r for r in trial_rows if r["model"] == display]
        original = None
        for rule in rules:
            # Original rule must use recorded log loss, not recomputed loss.
            winner = _select_trial(
                model_trials,
                rule["metric"],
                bool(rule["maximize"]),
                rule["allowed_lrs"],
                rule["ckpt_kind"],
            )
            if rule["rule"] == "original_best_val_loss":
                original = winner
            selection_rows.append(
                {
                    "model": display,
                    "slug": slug,
                    "rule": rule["rule"],
                    "description": rule["description"],
                    "lr": winner["lr"],
                    "ckpt_kind": winner["ckpt_kind"],
                    "best_epoch": winner["best_epoch"],
                    "best_is_epoch0": winner["best_is_epoch0"],
                    "best_val_loss": winner["best_val_loss"],
                    "val_loss_excl_Sm70": winner["val_loss_excl_Sm70"],
                    "val_f1_excl_Sm70": winner["val_f1_excl_Sm70"],
                    "val_f1_Sm_7_0": winner.get("val_f1_Sm_7_0"),
                    "val_f1_Sm_10_0": winner.get("val_f1_Sm_10_0"),
                    "selection_changed_vs_original": (
                        original is not None
                        and (
                            float(winner["lr"]) != float(original["lr"])
                            or winner["ckpt_kind"] != original["ckpt_kind"]
                        )
                    ),
                }
            )
            key = (slug, float(winner["lr"]), winner["ckpt_kind"])
            selected_eval_keys[key] = {
                "model": display,
                "slug": slug,
                "lr": winner["lr"],
                "ckpt_kind": winner["ckpt_kind"],
                "trial_dir": winner["trial_dir"],
            }
    write_csv(out / "selection_by_rule.csv", selection_rows)

    # Clean test scores for every best-checkpoint trial, diagnostic only.
    test_parent_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    eval_jobs: list[dict[str, Any]] = []
    for rec in trial_rows:
        if rec["ckpt_kind"] != "best":
            continue
        eval_jobs.append(
            {
                "model": rec["model"],
                "slug": rec["slug"],
                "lr": rec["lr"],
                "ckpt_kind": "best",
                "trial_dir": rec["trial_dir"],
                "scope": "all_best_trials_clean",
                "conds": [CONDITIONS[0]],
            }
        )
    for key, rec in selected_eval_keys.items():
        eval_jobs.append({**rec, "scope": "selected_full", "conds": conds})

    # Deduplicate identical checkpoint/condition work while retaining scopes.
    done_cache: dict[tuple, list[dict[str, Any]]] = {}
    for job in eval_jobs:
        ckpt_name = "gan_seg_best.pt" if job["ckpt_kind"] == "best" else "gan_seg_last.pt"
        ckpt = Path(__file__).resolve().parents[1] / job["trial_dir"] / ckpt_name
        for cond_name, corr, sev, cond_label in job["conds"]:
            cache_key = (job["slug"], float(job["lr"]), job["ckpt_kind"], cond_name)
            if cache_key not in done_cache:
                model = load_benchmark_model(job["slug"], str(ckpt), device)
                model.eval()
                parent_cond_rows = _eval_ckpt_test(
                    model,
                    test_split,
                    [(cond_name, corr, sev, cond_label)],
                    device,
                    batch_size,
                    ORIGINAL_NOISE_SEED,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                done_cache[cache_key] = parent_cond_rows
                log(
                    f"P202 test {job['model']:20s} lr={float(job['lr']):g} "
                    f"{job['ckpt_kind']:4s} {cond_name:12s} scored"
                )
            for row in done_cache[cache_key]:
                test_parent_rows.append(
                    {
                        "scope": job["scope"],
                        "model": job["model"],
                        "slug": job["slug"],
                        "lr": job["lr"],
                        "ckpt_kind": job["ckpt_kind"],
                        **row,
                    }
                )

    write_csv(out / "test_parent_metrics.csv", test_parent_rows)

    # Summaries for selected rules: mean over the 3 s202 test parents, and excl Sm_7_0.
    selected_summary: list[dict[str, Any]] = []
    for sel in selection_rows:
        rows = [
            r
            for r in test_parent_rows
            if r["scope"] == "selected_full"
            and r["model"] == sel["model"]
            and float(r["lr"]) == float(sel["lr"])
            and r["ckpt_kind"] == sel["ckpt_kind"]
        ]
        by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cond[r["condition"]].append(r)
        for cond_name, rs in by_cond.items():
            # unique parent rows; selected_full may repeat if multiple rules share a ckpt
            uniq = {}
            for r in rs:
                uniq[r["parent"]] = r
            parents = list(uniq.values())
            scale = [r for r in parents if r["parent"] != ANOMALOUS_PARENT]
            use = scale if scale else parents
            selected_summary.append(
                {
                    "model": sel["model"],
                    "rule": sel["rule"],
                    "lr": sel["lr"],
                    "ckpt_kind": sel["ckpt_kind"],
                    "condition": cond_name,
                    "sigma": use[0]["sigma"] if use else float("nan"),
                    "n_test_parents": len(parents),
                    "n_scale_matched_parents": len(scale),
                    "f1_all_test_parents": _nanmean([r["f1"] for r in parents]),
                    "f1_scale_matched": _nanmean([r["f1"] for r in use]),
                    "loc_median_px_scale_matched": _nanmean([r["loc_median_px"] for r in use]),
                }
            )
    write_csv(out / "selected_test_summary.csv", selected_summary)

    # Diagnostic ranking of every best trial on clean test, scale-matched parents.
    for rec in trial_rows:
        if rec["ckpt_kind"] != "best":
            continue
        rows = [
            r
            for r in test_parent_rows
            if r["scope"] == "all_best_trials_clean"
            and r["model"] == rec["model"]
            and float(r["lr"]) == float(rec["lr"])
            and r["condition"] == "clean"
        ]
        uniq = {r["parent"]: r for r in rows}
        scale = [r for r in uniq.values() if r["parent"] != ANOMALOUS_PARENT]
        diag_rows.append(
            {
                "model": rec["model"],
                "lr": rec["lr"],
                "best_val_loss": rec["best_val_loss"],
                "val_f1_excl_Sm70": rec["val_f1_excl_Sm70"],
                "val_f1_Sm_7_0": rec.get("val_f1_Sm_7_0"),
                "test_f1_scale_matched": _nanmean([r["f1"] for r in scale]),
                "test_f1_all_parents": _nanmean([r["f1"] for r in uniq.values()]),
            }
        )
    write_csv(out / "trial_clean_test_diagnostic.csv", diag_rows)

    elapsed = time.time() - t0
    _write_p202_report(out, trial_rows, selection_rows, selected_summary, diag_rows, elapsed, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "P202",
            "smoke": smoke,
            "split_seed": P202_SEED,
            "retraining": False,
            "val_keys": val["val_keys"] if not smoke else ["smoke"],
            "test_keys": test_split.get("test_keys"),
            "f1_definition": "all-crop micro-F1",
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# P202 protocol",
                "",
                "- Partition seed 202 only; no retraining",
                "- Validation parents: Sm_10_0 and anomalous Sm_7_0",
                "- Test parents: Sm_0_0, Sm_20_0, Sm_20_1; never used for selection",
                "- Original selection metric remains lowest recorded best clean val loss",
                "- Sensitivity rules exclude Sm_7_0, switch to all-crop micro-F1, drop the 2e-5 boundary, or use last checkpoints",
                "- Test F1 is all-crop micro-F1 against archived xy_COM at 6 px",
                "- Scale-matched test summaries use the three s202 test parents, none of which is Sm_7_0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"P202 done in {elapsed:.1f}s -> {out}")


def _write_p202_report(
    out: Path,
    trial_rows: list[dict[str, Any]],
    selection_rows: list[dict[str, Any]],
    selected_summary: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    elapsed: float,
    smoke: bool,
) -> None:
    n_epoch0 = sum(1 for r in trial_rows if r["ckpt_kind"] == "best" and r["best_is_epoch0"])
    n_best = sum(1 for r in trial_rows if r["ckpt_kind"] == "best")
    n_changed = sum(1 for r in selection_rows if r["selection_changed_vs_original"] and r["rule"] != "original_best_val_loss")
    n_alt = sum(1 for r in selection_rows if r["rule"] != "original_best_val_loss")
    lines = [
        "# P202. Partition-202 hyperparameter-selection sensitivity",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Seed 202 validation contains `Sm_10_0` and anomalous `Sm_7_0`. The",
        "original protocol selected every architecture at the `2e-5` boundary by",
        "lowest clean validation loss, and most trial best checkpoints are epoch 0.",
        "This analysis reselects among the existing search-trial checkpoints under",
        "alternative validation rules and then scores the selected models on the",
        "untouched s202 test parents. Test parents are never used for selection.",
        "",
        f"- Best checkpoints at epoch 0: **{n_epoch0}/{n_best}**",
        f"- Alternative selections that differ from the original winner: **{n_changed}/{n_alt}**",
        "",
        "## Selected configuration by rule",
        "",
        "| Model | Rule | LR | Ckpt | Changed | Val F1 Sm_10_0 | Val F1 Sm_7_0 |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for r in selection_rows:
        lines.append(
            f"| {r['model']} | `{r['rule']}` | {float(r['lr']):g} | {r['ckpt_kind']} | "
            f"{r['selection_changed_vs_original']} | {_fmt(r['val_f1_Sm_10_0'])} | "
            f"{_fmt(r['val_f1_Sm_7_0'])} |"
        )
    lines += [
        "",
        "## Clean held-out test all-crop micro-F1 of selected models",
        "",
        "| Model | Rule | LR | Ckpt | Test F1 | Loc median (px) |",
        "|---|---|---:|---|---:|---:|",
    ]
    for r in selected_summary:
        if r["condition"] != "clean":
            continue
        lines.append(
            f"| {r['model']} | `{r['rule']}` | {float(r['lr']):g} | {r['ckpt_kind']} | "
            f"{_fmt(r['f1_scale_matched'])} | {_fmt(r['loc_median_px_scale_matched'])} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `trial_val_scores.csv`",
        "- `selection_by_rule.csv`",
        "- `selected_test_summary.csv`",
        "- `trial_clean_test_diagnostic.csv`",
        "- `test_parent_metrics.csv`",
    ]
    (out / "P202_HPO_SENSITIVITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


TASKS = {
    "A1R": run_a1r,
    "P202": run_p202,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(TASKS) + ["ALL"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = ["A1R", "P202"] if args.task == "ALL" else [args.task]
    for task in tasks:
        log(f"starting {task} smoke={args.smoke}")
        if task == "P202":
            run_p202(smoke=args.smoke, batch_size=args.batch_size)
        else:
            run_a1r(smoke=args.smoke)


if __name__ == "__main__":
    main()
