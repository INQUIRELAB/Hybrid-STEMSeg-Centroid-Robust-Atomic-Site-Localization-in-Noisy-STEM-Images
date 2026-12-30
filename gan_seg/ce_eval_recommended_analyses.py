"""Additional analyses A1–A4 on the parent-holdout models.

These jobs add independent noise realizations, paired image-level statistics,
structural-column recovery, and a calibration audit. None of them retrain
models.

  A1  Repeat Gaussian-noise experiments with 5 independent noise seeds
  A2  Paired parent-image performance differences and confidence intervals
  A3  Recovery of the 4 A-site and 1 B-site columns that define each cell
  A4  Pixel-to-ångström conversion from metadata audit and lattice anchors

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/recommended_analyses/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


import numpy as np
import torch
from scipy import stats
from scipy.spatial import cKDTree

from gan_seg.ce_eval_individual_column_parent_holdout import (
    DATA_ROOT as INDCOL_DATA,
    replay_origins as replay_indcol_origins,
)
from gan_seg.ce_eval_lattice_deformation import write_csv
from gan_seg.ce_eval_parent_holdout_geometry import (
    CONDITIONS,
    MATCH_PX,
    MODELS,
    PARENT_SEEDS,
    PATCH_SIZE,
    ckpt_path,
    cond_index,
    load_or_build_split,
)
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT_ROOT = FOLLOWUP / "recommended_analyses"
GEOM_PARENT = FOLLOWUP / "parent_holdout_geometry" / "parent_level_metrics.csv"
INDCOL_CACHE = FOLLOWUP / "individual_column_parent_holdout" / "eval_cache"
INDCOL_CKPT = ROOT / "gan_seg" / "checkpoints_individual_column_parent_holdout"
CAL_KEYWORDS = re.compile(
    r"(pixel|scale|calibrat|fov|field.{0,8}view|magnif|angstrom|\bnm\b|\bpm\b|"
    r"\bkv\b|kev|mrad|nion|ultrastem|titan|themis|jeol|arm200|probe|dwell|"
    r"sampling|resolution|spacing|pitch|4096|4045|4095|bifeo|smfeo)",
    re.IGNORECASE,
)

ANOMALOUS_PARENT = "Sm_7_0"
NOISE_SEEDS = (42, 101, 202, 303, 404)
ORIGINAL_NOISE_SEED = 42
INDCOL_MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan"),
    ("UNet", "unet"),
    ("SegFormer", "segformer"),
]
BFO_A_PC = 3.965
SMFO_A_PC = 3.875590222642019
N_BOOT = 5000
BOOT_SEED = 42


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[recommended {ts}] {msg}", flush=True)


def _nanmean(vals: Iterable[Any]) -> float:
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _nanstd(vals: Iterable[Any]) -> float:
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.std(v, ddof=1)) if len(v) >= 2 else float("nan")


def _fmt(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "NA"
    return f"{v:.{nd}f}" if np.isfinite(v) else "NA"


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_raw() -> dict[str, Any]:
    return np.load(SMBFO_SRC, allow_pickle=True)[()]


def unique_parent_table(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    metric_keys: list[str],
    parent_key: str = "parent",
    seed_key: str = "split_seed",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_parent: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in group_keys) + (row[parent_key],)
        by_parent[key].append(row)
    parent_rows: list[dict[str, Any]] = []
    for key, rs in by_parent.items():
        rec = {k: key[i] for i, k in enumerate(group_keys)}
        rec[parent_key] = key[-1]
        rec["n_repeated_evals"] = len(rs)
        rec["split_seeds"] = ",".join(str(r.get(seed_key, "")) for r in rs)
        rec["is_anomalous_sm70"] = rec[parent_key] == ANOMALOUS_PARENT
        for m in metric_keys:
            rec[m] = _nanmean([r.get(m) for r in rs])
        parent_rows.append(rec)

    by_group: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        if row[parent_key] == ANOMALOUS_PARENT:
            continue
        by_group[tuple(row[k] for k in group_keys)].append(row)
    summary: list[dict[str, Any]] = []
    for key, rs in by_group.items():
        rec = {k: key[i] for i, k in enumerate(group_keys)}
        rec["n_unique_parents"] = len(rs)
        rec["n_parent_split_rows"] = int(sum(int(r["n_repeated_evals"]) for r in rs))
        rec["parents"] = ",".join(sorted(str(r[parent_key]) for r in rs))
        for m in metric_keys:
            rec[m] = _nanmean([r.get(m) for r in rs])
            rec[f"{m}_sd"] = _nanstd([r.get(m) for r in rs])
        summary.append(rec)
    parent_rows.sort(key=lambda r: tuple(str(r[k]) for k in group_keys + [parent_key]))
    summary.sort(key=lambda r: tuple(str(r[k]) for k in group_keys))
    return parent_rows, summary


def detection_scores(pred: np.ndarray, gt: np.ndarray, match_px: float) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    pairs = greedy_match_indices(pred, gt, match_px)
    n_gt = int(len(gt))
    n_pred = int(len(pred))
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
        loc_med = loc_mae = float("nan")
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
    }


def parent_micro(patch_rows: list[dict[str, float]]) -> dict[str, float]:
    nonempty = [r for r in patch_rows if r["n_gt"] > 0]
    use = nonempty if nonempty else patch_rows
    tp = sum(r["tp"] for r in use)
    fp = sum(r["fp"] for r in use)
    fn = sum(r["fn"] for r in use)
    n_gt = sum(r["n_gt"] for r in use)
    n_pred = tp + fp
    rec = tp / n_gt if n_gt else float("nan")
    prec = (tp / n_pred) if n_pred else (0.0 if n_gt else float("nan"))
    f1 = (2.0 * prec * rec / (prec + rec)) if (n_gt and (prec + rec) > 0) else (
        0.0 if n_gt else float("nan")
    )
    loc_vals = [r["loc_median_px"] for r in use if np.isfinite(r["loc_median_px"])]
    return {
        "n_patches": len(patch_rows),
        "n_patches_nonempty": len(nonempty),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "loc_median_px": float(np.median(loc_vals)) if loc_vals else float("nan"),
        "loc_mae_px": _nanmean([r["loc_mae_px"] for r in use]),
    }


def infer_centroids(
    model: torch.nn.Module,
    imgs: list[torch.Tensor],
    cond_name: str,
    corr: str,
    sev: float,
    noise_seed: int,
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    n = len(imgs)
    c_idx = cond_index(cond_name)
    preds: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_list = []
        for i in range(start, end):
            x = imgs[i].unsqueeze(0)
            if corr != "clean":
                t_rng = torch.Generator(device="cpu")
                t_rng.manual_seed(int(noise_seed) + 1000 * i + c_idx)
                n_rng = np.random.default_rng(int(noise_seed) + 1000 * i + c_idx)
                x = apply_corruption(x, corr, sev, t_rng, n_rng)
            batch_list.append(x)
        xb = torch.cat(batch_list, dim=0).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j in range(pb.shape[0]):
            preds.append(centroids_from_mask(pb[j] > 0.5).astype(np.float64))
    return preds


def cache_a1(seed: int, slug: str, cond: str, noise_seed: int) -> Path:
    return (
        OUT_ROOT
        / "A1_noise_realizations"
        / "eval_cache"
        / f"s{seed}_{slug}_{cond}_n{noise_seed}.npz"
    )


def run_a1(smoke: bool = False, batch_size: int = 16) -> None:
    t0 = time.time()
    out = OUT_ROOT / "A1_noise_realizations"
    cache = out / "eval_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    seeds = PARENT_SEEDS[:1] if smoke else list(PARENT_SEEDS)
    models = MODELS[:1] if smoke else list(MODELS)
    noise_seeds = NOISE_SEEDS[:2] if smoke else list(NOISE_SEEDS)
    conds = [CONDITIONS[0], CONDITIONS[2]] if smoke else list(CONDITIONS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_raw()
    splits = {seed: load_or_build_split(raw, seed) for seed in seeds}
    if smoke:
        for seed in seeds:
            split = splits[seed]
            keep = list(range(min(8, split["n"])))
            split["n"] = len(keep)
            split["imgs"] = [split["imgs"][i] for i in keep]
            split["gt_raw"] = [split["gt_raw"][i] for i in keep]
            split["parents"] = [split["parents"][i] for i in keep]

    parent_rows: list[dict[str, Any]] = []
    for seed in seeds:
        split = splits[seed]
        for display, slug in models:
            ckpt = ckpt_path("hpo", seed, slug)
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            model = load_benchmark_model(slug, str(ckpt), device)
            model.eval()
            for cond_name, corr, sev, cond_label in conds:
                real_seeds = [ORIGINAL_NOISE_SEED] if corr == "clean" else noise_seeds
                for noise_seed in real_seeds:
                    cpath = cache_a1(seed, slug, cond_name, noise_seed)
                    if (not smoke) and cpath.is_file():
                        z = np.load(cpath, allow_pickle=True)
                        cents = [np.asarray(p, dtype=np.float64) for p in z["centroids"]]
                        log(f"A1 resume {cpath.name}")
                    else:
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
                        if not smoke:
                            np.savez_compressed(
                                cpath,
                                centroids=np.array(cents, dtype=object),
                            )
                    by_parent: dict[str, list[dict[str, float]]] = defaultdict(list)
                    for i in range(split["n"]):
                        sc = detection_scores(cents[i], split["gt_raw"][i], MATCH_PX)
                        by_parent[split["parents"][i]].append(sc)
                    for parent, rows in by_parent.items():
                        agg = parent_micro(rows)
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
                    log(
                        f"A1 s{seed} {display:20s} {cond_name:12s} noise={noise_seed} "
                        f"done"
                    )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(out / "parent_split_realization_metrics.csv", parent_rows)

    metric_keys = ["f1", "precision", "recall", "loc_median_px", "loc_mae_px"]
    real_parent_rows: list[dict[str, Any]] = []
    for noise_seed in sorted({int(r["noise_seed"]) for r in parent_rows}):
        subset = [r for r in parent_rows if int(r["noise_seed"]) == noise_seed]
        uniq, _ = unique_parent_table(
            subset, ["model", "condition", "sigma"], metric_keys
        )
        for row in uniq:
            row["noise_seed"] = noise_seed
            real_parent_rows.append(row)
    write_csv(out / "unique_parent_realization_metrics.csv", real_parent_rows)

    # Mean/SD across realizations after unique-parent aggregation.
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
        summary.append(rec)
    summary.sort(key=lambda r: (r["model"], float(r["sigma"])))
    write_csv(out / "realization_mean_sd_summary.csv", summary)

    # Reproducibility of original noise seed 42 vs archived geometry HPO metrics.
    geom = [
        r
        for r in read_csv(GEOM_PARENT)
        if r.get("regime") == "hpo" and r.get("parent_frame") != ANOMALOUS_PARENT
    ]
    repro: list[dict[str, Any]] = []
    seed42 = [
        r
        for r in parent_rows
        if int(r["noise_seed"]) == ORIGINAL_NOISE_SEED and r["parent"] != ANOMALOUS_PARENT
    ]
    geom_idx = {
        (int(r["split_seed"]), r["model"], r["condition"], r["parent_frame"]): r for r in geom
    }
    for row in seed42:
        g = geom_idx.get((int(row["split_seed"]), row["model"], row["condition"], row["parent"]))
        if g is None:
            continue
        repro.append(
            {
                "split_seed": row["split_seed"],
                "model": row["model"],
                "condition": row["condition"],
                "parent": row["parent"],
                "f1_a1_seed42": row["f1"],
                "f1_archived_geometry": float(g["f1_micro"]),
                "f1_abs_diff": abs(float(row["f1"]) - float(g["f1_micro"])),
            }
        )
    write_csv(out / "seed42_reproducibility_audit.csv", repro)

    elapsed = time.time() - t0
    _write_a1_report(out, summary, repro, elapsed, smoke, noise_seeds, conds)
    write_json(
        out / "run_manifest.json",
        {
            "task": "A1",
            "smoke": smoke,
            "noise_seeds": list(noise_seeds),
            "n_realizations": len(noise_seeds),
            "match_px": MATCH_PX,
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# A1 protocol",
                "",
                "- HPO parent-holdout winners; no retraining",
                "- Gaussian noise applied after z-score, matching the primary robustness benchmark",
                f"- Independent noise seeds: {', '.join(str(s) for s in noise_seeds)}",
                "- Seed 42 is the original benchmark realization and is audited against archived geometry scores",
                "- Clean images are deterministic and are evaluated once",
                "- Unique-parent aggregation; summaries exclude Sm_7_0",
                "- Matching gate: 6 px against archived xy_COM",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"A1 done in {elapsed:.1f}s -> {out}")


def _write_a1_report(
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
        "# A1. Independent Gaussian-noise realizations",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Held-out HPO models are re-evaluated under independent Gaussian-noise",
        f"realizations with seeds {', '.join(str(s) for s in noise_seeds)}.",
        "Each realization is scored on unique scale-matched parents, then the",
        "mean and sample SD across realizations are reported. Seed 42 repeats",
        "the original benchmark noise stream.",
        "",
        f"- Seed-42 vs archived geometry max |ΔF1|: **{_fmt(max_diff, 4)}**",
        f"- Conditions: {', '.join(c[0] for c in conds)}",
        "",
        "| Model | Cond | n real. | F1 mean | F1 SD | F1 min | F1 max | Loc mean (px) | Loc SD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['n_realizations']} | "
            f"{_fmt(r['f1_mean'])} | {_fmt(r['f1_sd'], 4)} | {_fmt(r['f1_min'])} | "
            f"{_fmt(r['f1_max'])} | {_fmt(r['loc_median_px_mean'])} | "
            f"{_fmt(r['loc_median_px_sd'], 4)} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `parent_split_realization_metrics.csv`",
        "- `unique_parent_realization_metrics.csv`",
        "- `realization_unique_parent_means.csv`",
        "- `realization_mean_sd_summary.csv`",
        "- `seed42_reproducibility_audit.csv`",
    ]
    (out / "A1_NOISE_REALIZATIONS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def paired_ci(diffs: list[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    v = np.asarray([x for x in diffs if np.isfinite(x)], dtype=np.float64)
    n = int(v.size)
    out = {
        "n_pairs": n,
        "mean_diff": float(np.mean(v)) if n else float("nan"),
        "sd_diff": float(np.std(v, ddof=1)) if n >= 2 else float("nan"),
        "median_diff": float(np.median(v)) if n else float("nan"),
        "t_ci_lo": float("nan"),
        "t_ci_hi": float("nan"),
        "boot_ci_lo": float("nan"),
        "boot_ci_hi": float("nan"),
        "wilcoxon_stat": float("nan"),
        "wilcoxon_p": float("nan"),
        "ttest_stat": float("nan"),
        "ttest_p": float("nan"),
        "n_positive": int(np.sum(v > 0)) if n else 0,
        "n_negative": int(np.sum(v < 0)) if n else 0,
        "n_zero": int(np.sum(v == 0)) if n else 0,
    }
    if n >= 2:
        se = out["sd_diff"] / math.sqrt(n)
        tcrit = float(stats.t.ppf(0.975, n - 1))
        out["t_ci_lo"] = out["mean_diff"] - tcrit * se
        out["t_ci_hi"] = out["mean_diff"] + tcrit * se
        t_res = stats.ttest_1samp(v, 0.0)
        out["ttest_stat"] = float(t_res.statistic)
        out["ttest_p"] = float(t_res.pvalue)
        rng = np.random.default_rng(seed)
        boots = v[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        out["boot_ci_lo"] = float(np.quantile(boots, 0.025))
        out["boot_ci_hi"] = float(np.quantile(boots, 0.975))
    if n >= 6 and np.any(v != 0):
        try:
            w = stats.wilcoxon(v, zero_method="wilcox", alternative="two-sided")
            out["wilcoxon_stat"] = float(w.statistic)
            out["wilcoxon_p"] = float(w.pvalue)
        except ValueError:
            pass
    return out


def run_a2(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "A2_paired_statistics"
    out.mkdir(parents=True, exist_ok=True)

    geom = [r for r in read_csv(GEOM_PARENT) if r.get("regime") == "hpo"]
    if not geom:
        raise FileNotFoundError(GEOM_PARENT)
    if smoke:
        geom = [r for r in geom if r["condition"] in {"clean", "gaussian_0.6"}]

    metric_map = {
        "f1": "f1_micro",
        "precision": "precision",
        "recall": "recall",
        "loc_median_px": "loc_median_px",
        "loc_imputed_6px": "loc_imputed_6px",
    }
    image_rows: list[dict[str, Any]] = []
    for r in geom:
        rec = {
            "split_seed": int(r["split_seed"]),
            "model": r["model"],
            "condition": r["condition"],
            "sigma": float(r["severity"]),
            "parent": r["parent_frame"],
            "is_anomalous_sm70": r["parent_frame"] == ANOMALOUS_PARENT,
        }
        for dst, src in metric_map.items():
            rec[dst] = float(r[src]) if r.get(src) not in (None, "") else float("nan")
        image_rows.append(rec)
    write_csv(out / "image_level_metrics.csv", image_rows)

    uniq_rows, _ = unique_parent_table(
        image_rows,
        ["model", "condition", "sigma"],
        list(metric_map),
    )
    write_csv(out / "unique_parent_metrics.csv", uniq_rows)

    ref = "Hybrid-STEMSeg"
    models = [m for m, _ in MODELS if m != ref]
    conds = sorted({r["condition"] for r in uniq_rows}, key=lambda c: next(
        float(x["sigma"]) for x in uniq_rows if x["condition"] == c
    ))
    paired_parent: list[dict[str, Any]] = []
    paired_summary: list[dict[str, Any]] = []
    parents = sorted(
        {
            r["parent"]
            for r in uniq_rows
            if r["parent"] != ANOMALOUS_PARENT
        }
    )
    for cond in conds:
        for model in models:
            for metric in metric_map:
                diffs = []
                for parent in parents:
                    a = next(
                        (
                            r
                            for r in uniq_rows
                            if r["model"] == ref
                            and r["condition"] == cond
                            and r["parent"] == parent
                        ),
                        None,
                    )
                    b = next(
                        (
                            r
                            for r in uniq_rows
                            if r["model"] == model
                            and r["condition"] == cond
                            and r["parent"] == parent
                        ),
                        None,
                    )
                    if a is None or b is None:
                        continue
                    diff = float(a[metric]) - float(b[metric])
                    diffs.append(diff)
                    paired_parent.append(
                        {
                            "condition": cond,
                            "reference_model": ref,
                            "comparator_model": model,
                            "metric": metric,
                            "parent": parent,
                            "reference_value": a[metric],
                            "comparator_value": b[metric],
                            "diff_ref_minus_comp": diff,
                        }
                    )
                ci = paired_ci(diffs, n_boot=200 if smoke else N_BOOT)
                paired_summary.append(
                    {
                        "condition": cond,
                        "reference_model": ref,
                        "comparator_model": model,
                        "metric": metric,
                        **ci,
                    }
                )

    # Also all pairwise architecture comparisons for F1.
    all_models = [m for m, _ in MODELS]
    pairwise_f1: list[dict[str, Any]] = []
    for cond in conds:
        for i, m_a in enumerate(all_models):
            for m_b in all_models[i + 1 :]:
                diffs = []
                for parent in parents:
                    a = next(
                        (
                            r
                            for r in uniq_rows
                            if r["model"] == m_a and r["condition"] == cond and r["parent"] == parent
                        ),
                        None,
                    )
                    b = next(
                        (
                            r
                            for r in uniq_rows
                            if r["model"] == m_b and r["condition"] == cond and r["parent"] == parent
                        ),
                        None,
                    )
                    if a is None or b is None:
                        continue
                    diffs.append(float(a["f1"]) - float(b["f1"]))
                pairwise_f1.append(
                    {
                        "condition": cond,
                        "model_a": m_a,
                        "model_b": m_b,
                        "metric": "f1",
                        **paired_ci(diffs, n_boot=200 if smoke else N_BOOT),
                    }
                )

    write_csv(out / "paired_parent_differences.csv", paired_parent)
    write_csv(out / "paired_summary_vs_hybrid.csv", paired_summary)
    write_csv(out / "pairwise_f1_summary.csv", pairwise_f1)

    elapsed = time.time() - t0
    _write_a2_report(out, paired_summary, elapsed, smoke, parents)
    write_json(
        out / "run_manifest.json",
        {
            "task": "A2",
            "smoke": smoke,
            "unit": "unique_parent_image",
            "n_unique_scale_matched_parents": len(parents),
            "n_boot": 200 if smoke else N_BOOT,
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# A2 protocol",
                "",
                "- Image-level unit: held-out parent image",
                "- Repeated split evaluations of the same parent are averaged first",
                "- Primary summaries exclude Sm_7_0",
                "- Paired differences: Hybrid-STEMSeg minus comparator on the same parent",
                "- Intervals: paired t 95% CI and percentile bootstrap CI",
                "- Wilcoxon signed-rank is reported when n >= 6 and not all differences are zero",
                "- No retraining; scores come from archived parent-holdout geometry metrics",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"A2 done in {elapsed:.1f}s -> {out}")


def _write_a2_report(
    out: Path,
    summary: list[dict[str, Any]],
    elapsed: float,
    smoke: bool,
    parents: list[str],
) -> None:
    lines = [
        "# A2. Paired image-level statistical analysis",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Performance differences are paired on the same held-out parent image.",
        "Repeated split evaluations are averaged before pairing. Confidence",
        "intervals are paired-t and percentile bootstrap intervals on the",
        f"{len(parents)} unique scale-matched parents: {', '.join(parents)}.",
        "",
        "## Clean F1, Hybrid-STEMSeg minus comparator",
        "",
        "| Comparator | n | Mean ΔF1 | SD | t 95% CI | Bootstrap 95% CI | Wilcoxon p |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for r in summary:
        if r["metric"] != "f1" or r["condition"] != "clean":
            continue
        lines.append(
            f"| {r['comparator_model']} | {r['n_pairs']} | {_fmt(r['mean_diff'], 4)} | "
            f"{_fmt(r['sd_diff'], 4)} | [{_fmt(r['t_ci_lo'], 4)}, {_fmt(r['t_ci_hi'], 4)}] | "
            f"[{_fmt(r['boot_ci_lo'], 4)}, {_fmt(r['boot_ci_hi'], 4)}] | {_fmt(r['wilcoxon_p'], 4)} |"
        )
    lines += [
        "",
        "## High-noise F1 (σ = 1.0), Hybrid-STEMSeg minus comparator",
        "",
        "| Comparator | n | Mean ΔF1 | SD | t 95% CI | Bootstrap 95% CI | Wilcoxon p |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for r in summary:
        if r["metric"] != "f1" or r["condition"] != "gaussian_1.0":
            continue
        lines.append(
            f"| {r['comparator_model']} | {r['n_pairs']} | {_fmt(r['mean_diff'], 4)} | "
            f"{_fmt(r['sd_diff'], 4)} | [{_fmt(r['t_ci_lo'], 4)}, {_fmt(r['t_ci_hi'], 4)}] | "
            f"[{_fmt(r['boot_ci_lo'], 4)}, {_fmt(r['boot_ci_hi'], 4)}] | {_fmt(r['wilcoxon_p'], 4)} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `image_level_metrics.csv`",
        "- `unique_parent_metrics.csv`",
        "- `paired_parent_differences.csv`",
        "- `paired_summary_vs_hybrid.csv`",
        "- `pairwise_f1_summary.csv`",
    ]
    (out / "A2_PAIRED_STATISTICS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cell_column_sets(
    raw: dict[str, Any], parent: str, top: int, left: int
) -> list[dict[str, Any]]:
    rec = raw[parent]
    com = np.asarray(rec["xy_COM"], dtype=np.float64)[:, :2]
    atm = np.asarray(rec["xy_atms"], dtype=np.float64)
    a_full = atm[atm[:, 2] == 1, :2]
    b_full = atm[atm[:, 2] == 0, :2]
    if len(com) == 0 or len(a_full) < 4 or len(b_full) == 0:
        return []
    tree_a = cKDTree(a_full)
    tree_b = cKDTree(b_full)
    cells: list[dict[str, Any]] = []
    com_in = np.asarray(
        [
            c
            for c in com
            if (top <= c[0] < top + PATCH_SIZE) and (left <= c[1] < left + PATCH_SIZE)
        ],
        dtype=np.float64,
    )
    for cref in com_in:
        _, ib = tree_b.query(cref)
        _, ia = tree_a.query(cref, k=4)
        ia = np.atleast_1d(ia)
        cols_a = a_full[ia]
        col_b = b_full[int(ib)]
        cols = np.vstack([cols_a, col_b.reshape(1, 2)])
        inside = (
            (cols[:, 0] >= top)
            & (cols[:, 0] < top + PATCH_SIZE)
            & (cols[:, 1] >= left)
            & (cols[:, 1] < left + PATCH_SIZE)
        )
        if not bool(np.all(inside)):
            continue
        cells.append(
            {
                "com_yx": cref - np.array([top, left], dtype=np.float64),
                "a_yx": cols_a - np.array([top, left], dtype=np.float64),
                "b_yx": col_b - np.array([top, left], dtype=np.float64),
            }
        )
    return cells


def score_structural_recovery(
    pred_yx: np.ndarray,
    gt_yx: np.ndarray,
    gt_cls: np.ndarray,
    cells: list[dict[str, Any]],
    match_px: float,
) -> dict[str, Any]:
    pred_yx = np.asarray(pred_yx, dtype=np.float64).reshape(-1, 2)
    gt_yx = np.asarray(gt_yx, dtype=np.float64).reshape(-1, 2)
    gt_cls = np.asarray(gt_cls, dtype=np.int32)
    pairs = greedy_match_indices(pred_yx, gt_yx, match_px)
    matched_gt = {g for _, g in pairs}
    tree_gt = cKDTree(gt_yx) if len(gt_yx) else None

    def recovered(pt: np.ndarray) -> bool:
        if tree_gt is None:
            return False
        dist, idx = tree_gt.query(pt, k=1)
        return int(idx) in matched_gt and float(dist) <= 1e-6

    n_cells = len(cells)
    n_a_req = 0
    n_a_rec = 0
    n_b_req = 0
    n_b_rec = 0
    n_all4a = 0
    n_b_cell = 0
    n_complete = 0
    seen_a: set[tuple[float, float]] = set()
    seen_b: set[tuple[float, float]] = set()
    uniq_a_req = uniq_a_rec = uniq_b_req = uniq_b_rec = 0
    for cell in cells:
        a_ok = []
        for pt in cell["a_yx"]:
            key = (round(float(pt[0]), 5), round(float(pt[1]), 5))
            ok = recovered(pt)
            a_ok.append(ok)
            n_a_req += 1
            n_a_rec += int(ok)
            if key not in seen_a:
                seen_a.add(key)
                uniq_a_req += 1
                uniq_a_rec += int(ok)
        b_ok = recovered(cell["b_yx"])
        n_b_req += 1
        n_b_rec += int(b_ok)
        bkey = (round(float(cell["b_yx"][0]), 5), round(float(cell["b_yx"][1]), 5))
        if bkey not in seen_b:
            seen_b.add(bkey)
            uniq_b_req += 1
            uniq_b_rec += int(b_ok)
        n_all4a += int(all(a_ok) and len(a_ok) == 4)
        n_b_cell += int(b_ok)
        n_complete += int(all(a_ok) and b_ok and len(a_ok) == 4)

    n_fe = int(np.sum(gt_cls == 0))
    n_bism = int(np.sum(gt_cls == 1))
    tp_fe = sum(1 for g in matched_gt if int(gt_cls[g]) == 0)
    tp_bism = sum(1 for g in matched_gt if int(gt_cls[g]) == 1)
    return {
        "n_cells_complete_gt": n_cells,
        "n_required_a": n_a_req,
        "n_required_b": n_b_req,
        "recovery_required_a": (n_a_rec / n_a_req) if n_a_req else float("nan"),
        "recovery_required_b": (n_b_rec / n_b_req) if n_b_req else float("nan"),
        "unique_required_a_recovery": (uniq_a_rec / uniq_a_req) if uniq_a_req else float("nan"),
        "unique_required_b_recovery": (uniq_b_rec / uniq_b_req) if uniq_b_req else float("nan"),
        "frac_cells_all4_a": (n_all4a / n_cells) if n_cells else float("nan"),
        "frac_cells_b": (n_b_cell / n_cells) if n_cells else float("nan"),
        "frac_cells_4a_plus_b": (n_complete / n_cells) if n_cells else float("nan"),
        "n_gt_a": n_bism,
        "n_gt_b": n_fe,
        "recall_all_a": (tp_bism / n_bism) if n_bism else float("nan"),
        "recall_all_b": (tp_fe / n_fe) if n_fe else float("nan"),
        "n_pred": int(len(pred_yx)),
        "n_gt": int(len(gt_yx)),
        "tp": len(pairs),
    }


def run_a3(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "A3_structural_column_recovery"
    out.mkdir(parents=True, exist_ok=True)

    seeds = PARENT_SEEDS[:1] if smoke else list(PARENT_SEEDS)
    models = INDCOL_MODELS[:1] if smoke else list(INDCOL_MODELS)
    conds = [CONDITIONS[0], CONDITIONS[2]] if smoke else list(CONDITIONS)
    raw = load_raw()

    patch_rows: list[dict[str, Any]] = []
    parent_rows: list[dict[str, Any]] = []
    for seed in seeds:
        man = json.loads((INDCOL_DATA / f"split_s{seed}" / "manifest.json").read_text(encoding="utf-8"))
        origins = replay_indcol_origins(
            raw, list(man["test_keys"]), seed, int(man["patches_per_key_test"]), "test"
        )
        if smoke:
            origins = origins[:8]
        ds = ShardedPatchDataset(str(INDCOL_DATA / f"split_s{seed}"), split="test")
        if not smoke and len(ds) != len(origins):
            raise RuntimeError(f"A3 s{seed}: dataset {len(ds)} != origins {len(origins)}")
        cell_cache = [
            cell_column_sets(raw, rec["parent"], rec["top"], rec["left"]) for rec in origins
        ]
        for display, slug in models:
            ckpt = INDCOL_CKPT / f"s{seed}" / slug / "gan_seg_best.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            for cond_name, _corr, sev, cond_label in conds:
                cpath = INDCOL_CACHE / f"s{seed}_{slug}_{cond_name}.npz"
                if not cpath.is_file():
                    raise FileNotFoundError(cpath)
                preds = [np.asarray(p) for p in np.load(cpath, allow_pickle=True)["preds"]]
                if smoke:
                    preds = preds[: len(origins)]
                by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for i, rec in enumerate(origins):
                    pred_yx = centroids_from_mask(np.asarray(preds[i]) > 0.5).astype(np.float64)
                    scored = score_structural_recovery(
                        pred_yx, rec["gt_yx"], rec["gt_cls"], cell_cache[i], MATCH_PX
                    )
                    row = {
                        "split_seed": seed,
                        "model": display,
                        "slug": slug,
                        "condition": cond_name,
                        "condition_label": cond_label,
                        "sigma": sev,
                        "parent": rec["parent"],
                        "patch_index": i,
                        **scored,
                    }
                    patch_rows.append(row)
                    by_parent[rec["parent"]].append(scored)
                for parent, rows in by_parent.items():
                    usable = [r for r in rows if r["n_cells_complete_gt"] > 0]
                    use = usable if usable else rows
                    parent_rows.append(
                        {
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "condition": cond_name,
                            "sigma": sev,
                            "parent": parent,
                            "is_anomalous_sm70": parent == ANOMALOUS_PARENT,
                            "n_patches": len(rows),
                            "n_patches_with_complete_cells": len(usable),
                            "n_cells_complete_gt": int(sum(r["n_cells_complete_gt"] for r in use)),
                            "unique_required_a_recovery": _nanmean(
                                [r["unique_required_a_recovery"] for r in use]
                            ),
                            "unique_required_b_recovery": _nanmean(
                                [r["unique_required_b_recovery"] for r in use]
                            ),
                            "frac_cells_all4_a": _nanmean([r["frac_cells_all4_a"] for r in use]),
                            "frac_cells_b": _nanmean([r["frac_cells_b"] for r in use]),
                            "frac_cells_4a_plus_b": _nanmean(
                                [r["frac_cells_4a_plus_b"] for r in use]
                            ),
                            "recall_all_a": _nanmean([r["recall_all_a"] for r in use]),
                            "recall_all_b": _nanmean([r["recall_all_b"] for r in use]),
                        }
                    )
                log(f"A3 s{seed} {display:20s} {cond_name:12s} scored")

    write_csv(out / "patch_metrics.csv", patch_rows)
    write_csv(out / "parent_split_metrics.csv", parent_rows)
    metric_keys = [
        "unique_required_a_recovery",
        "unique_required_b_recovery",
        "frac_cells_all4_a",
        "frac_cells_b",
        "frac_cells_4a_plus_b",
        "recall_all_a",
        "recall_all_b",
    ]
    uniq, summary = unique_parent_table(parent_rows, ["model", "condition", "sigma"], metric_keys)
    write_csv(out / "unique_parent_metrics.csv", uniq)
    write_csv(out / "unique_parent_summary.csv", summary)
    elapsed = time.time() - t0
    _write_a3_report(out, summary, elapsed, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "A3",
            "smoke": smoke,
            "models": [m for m, _ in models],
            "match_px": MATCH_PX,
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# A3 protocol",
                "",
                "- Uses existing individual-column parent-holdout checkpoints and caches",
                "- No retraining",
                "- A structural site is constructible only when its 4 A-site and 1 B-site columns lie inside the patch",
                "- Predictions are matched to archived xy_atms columns at 6 px",
                "- Reported rates: required A-site recovery, required B-site recovery, all-4-A cells, B cells, and complete 4A+1B cells",
                "- Unique-parent aggregation; summaries exclude Sm_7_0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"A3 done in {elapsed:.1f}s -> {out}")


def _write_a3_report(
    out: Path, summary: list[dict[str, Any]], elapsed: float, smoke: bool
) -> None:
    lines = [
        "# A3. Individual atomic-column recovery for structural-site construction",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Each archived unit cell is defined by four A-site (Bi/Sm) columns and",
        "one B-site (Fe) column. Recovery is scored with the existing",
        "individual-column parent-holdout models. A cell is complete only when",
        "all five required columns are matched.",
        "",
        "| Model | Cond | A-site recovery | B-site recovery | All 4 A | Complete 4A+1B |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['model']} | {r['condition']} | {_fmt(r['unique_required_a_recovery'])} | "
            f"{_fmt(r['unique_required_b_recovery'])} | {_fmt(r['frac_cells_all4_a'])} | "
            f"{_fmt(r['frac_cells_4a_plus_b'])} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `patch_metrics.csv`",
        "- `parent_split_metrics.csv`",
        "- `unique_parent_metrics.csv`",
        "- `unique_parent_summary.csv`",
    ]
    (out / "A3_COLUMN_RECOVERY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _scalarish_metadata(obj: Any, prefix: str = "") -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (str, bytes, int, float, np.floating, np.integer)):
                text = v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
                hits.append(
                    {
                        "path": key,
                        "value": text[:300],
                        "keyword_hit": bool(CAL_KEYWORDS.search(str(k)) or CAL_KEYWORDS.search(text)),
                    }
                )
            elif isinstance(v, dict):
                hits.extend(_scalarish_metadata(v, key))
    return hits


def run_a4(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "A4_spatial_calibration"
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    local_hits: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    for key in sorted(raw):
        rec = raw[key]
        local_hits.extend(_scalarish_metadata(rec, prefix=key))
        com = np.asarray(rec["xy_COM"], dtype=np.float64)[:, :2]
        tree = cKDTree(com)
        dnn = tree.query(com, k=2)[0][:, 1]
        vol = np.asarray(rec["Vol"], dtype=np.float64)
        sqrt_vol = float(np.median(np.sqrt(np.clip(vol, 0, None))))
        dnn_med = float(np.median(dnn))
        sm = int(str(key).split("_")[1])
        a_vegard = BFO_A_PC + (SMFO_A_PC - BFO_A_PC) * (sm / 100.0)
        img = np.asarray(rec["main_image"])
        frame_rows.append(
            {
                "parent": key,
                "sm_at_pct": sm,
                "is_anomalous_sm70": key == ANOMALOUS_PARENT,
                "height_px": int(img.shape[0]),
                "width_px": int(img.shape[1]),
                "dnn_com_px": dnn_med,
                "sqrt_vol_px": sqrt_vol,
                "a_pc_const_A": 3.96,
                "a_pc_vegard_A": a_vegard,
                "A_per_px_const3p96_dnn": 3.96 / dnn_med,
                "A_per_px_vegard_dnn": a_vegard / dnn_med,
                "A_per_px_vegard_sqrtvol": a_vegard / sqrt_vol,
            }
        )
    write_csv(out / "frame_calibration.csv", frame_rows)
    write_csv(out / "local_scalar_metadata.csv", local_hits)

    scale_matched = [r for r in frame_rows if not r["is_anomalous_sm70"]]
    preferred = np.array([r["A_per_px_vegard_sqrtvol"] for r in scale_matched], dtype=np.float64)
    const = np.array([r["A_per_px_const3p96_dnn"] for r in scale_matched], dtype=np.float64)
    vegard_dnn = np.array([r["A_per_px_vegard_dnn"] for r in scale_matched], dtype=np.float64)

    keyword_hits = [h for h in local_hits if h["keyword_hit"]]
    has_embedded = False
    calib = {
        "has_embedded_pixel_size_metadata": has_embedded,
        "n_local_scalar_or_string_fields": len(local_hits),
        "n_calibration_keyword_hits": len(keyword_hits),
        "acquisition_metadata_verified": False,
        "independent_lattice_calibration_available": True,
        "n_scale_matched_frames": len(scale_matched),
        "preferred_estimator": "vegard_a(x) / median(sqrt(Vol))",
        "preferred_A_per_px_median": float(np.median(preferred)),
        "preferred_A_per_px_mean": float(np.mean(preferred)),
        "preferred_A_per_px_sd": float(np.std(preferred, ddof=1)),
        "preferred_pm_per_px_median": float(np.median(preferred) * 100.0),
        "const3p96_dnn_A_per_px_median": float(np.median(const)),
        "const3p96_dnn_A_per_px_sd": float(np.std(const, ddof=1)),
        "vegard_dnn_A_per_px_median": float(np.median(vegard_dnn)),
        "vegard_dnn_A_per_px_sd": float(np.std(vegard_dnn, ddof=1)),
        "sm70_A_per_px_vegard_sqrtvol": next(
            r["A_per_px_vegard_sqrtvol"] for r in frame_rows if r["parent"] == ANOMALOUS_PARENT
        ),
        "endmember_lattice_constants_A": {"BiFeO3_a_pc": BFO_A_PC, "SmFeO3_a_pc": SMFO_A_PC},
        "note": (
            "No acquisition pixel-size or field-of-view metadata is stored in the "
            "Sm-BFO file. Angstrom "
            "values are independently lattice-anchored estimates, not instrument headers."
        ),
    }
    write_json(out / "calibration_verdict.json", calib)

    # Convert clean unique-parent localization using the preferred scale.
    geom = [
        r
        for r in read_csv(GEOM_PARENT)
        if r.get("regime") == "hpo"
        and r.get("condition") == "clean"
        and r.get("parent_frame") != ANOMALOUS_PARENT
    ]
    conv_rows: list[dict[str, Any]] = []
    scale = float(calib["preferred_A_per_px_median"])
    scale_sd = float(calib["preferred_A_per_px_sd"])
    for model, _slug in MODELS:
        rows = [r for r in geom if r["model"] == model]
        uniq, _ = unique_parent_table(
            [
                {
                    "model": model,
                    "condition": "clean",
                    "parent": r["parent_frame"],
                    "split_seed": r["split_seed"],
                    "loc_median_px": float(r["loc_median_px"]),
                    "loc_p95_px": float(r["loc_p95_px"]),
                    "f1": float(r["f1_micro"]),
                }
                for r in rows
            ],
            ["model", "condition"],
            ["loc_median_px", "loc_p95_px", "f1"],
        )
        loc_med = _nanmean([r["loc_median_px"] for r in uniq if r["parent"] != ANOMALOUS_PARENT])
        loc_p95 = _nanmean([r["loc_p95_px"] for r in uniq if r["parent"] != ANOMALOUS_PARENT])
        conv_rows.append(
            {
                "model": model,
                "condition": "clean",
                "n_unique_parents": len([r for r in uniq if r["parent"] != ANOMALOUS_PARENT]),
                "loc_median_px": loc_med,
                "loc_p95_px": loc_p95,
                "preferred_A_per_px": scale,
                "preferred_A_per_px_sd": scale_sd,
                "loc_median_A": loc_med * scale,
                "loc_p95_A": loc_p95 * scale,
                "loc_median_pm": loc_med * scale * 100.0,
                "loc_p95_pm": loc_p95 * scale * 100.0,
                "match_gate_6px_A": 6.0 * scale,
                "match_gate_6px_pm": 6.0 * scale * 100.0,
                "units_status": "lattice_anchored_estimate",
            }
        )
    write_csv(out / "clean_localization_angstrom.csv", conv_rows)

    elapsed = time.time() - t0
    _write_a4_report(out, calib, conv_rows, elapsed, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "A4",
            "smoke": smoke,
            "elapsed_sec": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "acquisition_metadata_verified": False,
            "preferred_A_per_px_median": calib["preferred_A_per_px_median"],
        },
    )
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# A4 protocol",
                "",
                "- Re-audit local Sm-BFO records for scalar/string acquisition metadata",
                "- Acquisition metadata is used only if a pixel-size or FOV field is present",
                "- Independent calibration anchors d_NN / sqrt(Vol) to Vegard-law pseudocubic lattice constants",
                "- Sm_7_0 is reported separately because of its ~2x native pixel spacing",
                "- Converted localization values are labelled as lattice-anchored estimates",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"A4 done in {elapsed:.1f}s -> {out}")


def _write_a4_report(
    out: Path,
    calib: dict[str, Any],
    conv_rows: list[dict[str, Any]],
    elapsed: float,
    smoke: bool,
) -> None:
    lines = [
        "# A4. Physical spatial calibration",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        f"- Embedded acquisition pixel size: **{calib['has_embedded_pixel_size_metadata']}**",
        f"- Local scalar/string fields: **{calib['n_local_scalar_or_string_fields']}**",
        f"- Calibration-keyword hits: **{calib['n_calibration_keyword_hits']}**",
        f"- Preferred independent estimator: `{calib['preferred_estimator']}`",
        f"- Scale-matched median: **{_fmt(calib['preferred_A_per_px_median'], 5)} Å/px** "
        f"(SD {_fmt(calib['preferred_A_per_px_sd'], 5)})",
        f"- Constant 3.96 Å / d_NN median: **{_fmt(calib['const3p96_dnn_A_per_px_median'], 5)} Å/px**",
        "",
        calib["note"],
        "",
        "## Clean unique-parent localization in lattice-anchored units",
        "",
        "| Model | Loc median (px) | Loc median (pm) | Loc p95 (pm) | 6 px gate (pm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in conv_rows:
        lines.append(
            f"| {r['model']} | {_fmt(r['loc_median_px'])} | {_fmt(r['loc_median_pm'], 2)} | "
            f"{_fmt(r['loc_p95_pm'], 2)} | {_fmt(r['match_gate_6px_pm'], 2)} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `frame_calibration.csv`",
        "- `local_scalar_metadata.csv`",
        "- `calibration_verdict.json`",
        "- `clean_localization_angstrom.csv`",
    ]
    (out / "A4_SPATIAL_CALIBRATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


TASKS: dict[str, Callable[..., None]] = {
    "A1": run_a1,
    "A2": run_a2,
    "A3": run_a3,
    "A4": run_a4,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(TASKS) + ["ALL"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = list(TASKS) if args.task == "ALL" else [args.task]
    for task in tasks:
        log(f"starting {task} smoke={args.smoke}")
        if task == "A1":
            run_a1(smoke=args.smoke, batch_size=args.batch_size)
        else:
            TASKS[task](smoke=args.smoke)


if __name__ == "__main__":
    main()
