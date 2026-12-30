"""Refined evaluation analyses E1–E7. None of these jobs retrain models.

  E1  Constant-field MAE on the same measurable sites as the model
  E2  Equal-area Gaussian noise in the primary z-scored units
  E3  Unique-parent aggregation of repeated parent evaluations
  E4  Localization against original and training-corrected references
  E5  Pairwise common-site structural metrics with coverage and counts
  E6  Optimal vs greedy matching, including the corrected coordinate convention
  E7  Architecture-specific HPO audit of search spaces, scores and selection

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/essential_corrections/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from gan_seg.ce_eval_conventional_gaussian import map_columns
from gan_seg.ce_eval_equal_area_scale import (
    INDEPENDENT_SEEDS,
    MATCH_FRAC,
    SIGMAS as EQUAL_AREA_SIGMAS,
    aggregate_patches,
    infer_native,
    infer_upsampled_tiled,
    parent_dnn,
    score_native,
    training_derived_scales,
    upsample_native,
    zscore_clip,
)
from gan_seg.ce_eval_lattice_deformation import (
    MIN_CORR_SITES,
    STRICT_MATCH_FRAC,
    TILE_MARGIN_PX,
    evaluate_points,
    load_parent_lattice,
    patch_lattice_view,
    pearson_corr,
    write_csv,
)
from gan_seg.ce_eval_matched_region_structure import (
    EVAL_CONDS as STRUCT_CONDS,
    restrict_patch_preds,
)
from gan_seg.ce_eval_parent_holdout_geometry import (
    CONDITIONS,
    MATCH_PX,
    MODELS,
    PATCH_SIZE,
    cache_file as geometry_cache_file,
    ckpt_path,
)
from gan_seg.ce_arch_hpo_parent_holdout import (
    BASE_LRS,
    LOWER_BOUNDARY_LR,
    UPPER_BOUNDARY_LR,
    is_trial_complete,
    optimizer_for,
    trial_dir_for,
)
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT_ROOT = FOLLOWUP / "essential_corrections"
ORIGIN_CACHE = FOLLOWUP / "parent_holdout_geometry" / "patch_origins"
DATA_ROOT = (
    ROOT / "results_communications_engineering" / "reviewer_resolution" / "data_parent_holdout"
)
ALIGN_SUMMARY = FOLLOWUP / "coordinate_alignment" / "heldout_alignment_summary.csv"
CONV_CACHE = FOLLOWUP / "conventional_gaussian" / "eval_cache"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]
REGIME = "hpo"
NOISE_SEED = 42
LOC_CONDS = [c for c in CONDITIONS if c[0] != "gaussian_2.0"]


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[essential {ts}] {msg}", flush=True)


def _nanmean(vals: Iterable[Any]) -> float:
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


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


def load_origins(seed: int) -> dict[str, np.ndarray]:
    path = ORIGIN_CACHE / f"split_s{seed}_test_origins.npz"
    z = np.load(path, allow_pickle=True)
    return {
        "parent": np.asarray(z["parent"]),
        "top": np.asarray(z["top"], dtype=np.int32),
        "left": np.asarray(z["left"], dtype=np.int32),
    }


def load_manifest(seed: int) -> dict[str, Any]:
    return json.loads((DATA_ROOT / f"split_s{seed}" / "manifest.json").read_text(encoding="utf-8"))


def train_offsets() -> dict[int, np.ndarray]:
    rows = read_csv(ALIGN_SUMMARY)
    out: dict[int, np.ndarray] = {}
    for r in rows:
        if r["reference_transform"] == "train_wide_offset":
            out[int(r["split_seed"])] = np.array(
                [float(r["train_offset_y_px"]), float(r["train_offset_x_px"])],
                dtype=np.float64,
            )
    if len(out) != 3:
        raise RuntimeError(f"missing train-wide offsets in {ALIGN_SUMMARY}")
    return out


def load_mask_centroids(path: Path, n_use: int) -> list[np.ndarray]:
    z = np.load(path, allow_pickle=True)
    preds = []
    for p in z["preds"][:n_use]:
        preds.append(centroids_from_mask(np.asarray(p) > 0.5).astype(np.float64))
    return preds


def patch_gt(raw: dict[str, Any], parent: str, top: int, left: int) -> np.ndarray:
    _a, _b, com = map_columns(raw, parent, top, left)
    return np.asarray(com, dtype=np.float64).reshape(-1, 2)


def unique_parent_table(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    metric_keys: list[str],
    parent_key: str = "parent",
    seed_key: str = "split_seed",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Average repeated parent evaluations, then average unique parents."""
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
        by_group[tuple(row[k] for k in group_keys)].append(row)
    summary: list[dict[str, Any]] = []
    for key, rs in by_group.items():
        rec = {k: key[i] for i, k in enumerate(group_keys)}
        rec["n_unique_parents"] = len(rs)
        rec["n_parent_split_rows"] = int(sum(int(r["n_repeated_evals"]) for r in rs))
        rec["parents"] = ",".join(sorted(str(r[parent_key]) for r in rs))
        for m in metric_keys:
            rec[m] = _nanmean([r.get(m) for r in rs])
        summary.append(rec)
    parent_rows.sort(key=lambda r: tuple(str(r[k]) for k in group_keys + [parent_key]))
    summary.sort(key=lambda r: tuple(str(r[k]) for k in group_keys))
    return parent_rows, summary


def detection_scores(
    pred: np.ndarray,
    gt: np.ndarray,
    match_px: float,
    matcher: str = "greedy",
) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    pairs = match_pairs(pred, gt, match_px, matcher)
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
        loc_mae = float(np.mean(loc))
        loc_med = float(np.median(loc))
        loc_p95 = float(np.quantile(loc, 0.95))
    else:
        loc_mae = loc_med = loc_p95 = float("nan")
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "loc_mae_px": loc_mae,
        "loc_median_px": loc_med,
        "loc_p95_px": loc_p95,
    }


def match_pairs(
    pred: np.ndarray,
    gt: np.ndarray,
    match_px: float,
    matcher: str,
) -> list[tuple[int, int]]:
    if len(pred) == 0 or len(gt) == 0:
        return []
    if matcher == "greedy":
        return greedy_match_indices(pred, gt, match_px)
    dists = cdist(pred, gt)
    if matcher == "greedy_sorted":
        cand = [
            (float(dists[i, j]), i, j)
            for i in range(len(pred))
            for j in range(len(gt))
            if dists[i, j] <= match_px
        ]
        cand.sort()
        used_p: set[int] = set()
        used_g: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for _d, i, j in cand:
            if i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
                pairs.append((i, j))
        return pairs
    if matcher == "hungarian":
        return _hungarian_pairs(dists, match_px)
    raise KeyError(matcher)


def _hungarian_pairs(dists: np.ndarray, tau: float) -> list[tuple[int, int]]:
    n_p, n_g = dists.shape
    if n_p == 0 or n_g == 0:
        return []
    big = tau + 1e4
    cost = np.full((n_p + n_g, n_p + n_g), tau, dtype=np.float64)
    cost[:n_p, :n_g] = np.where(dists <= tau, dists, big)
    cost[n_p:, n_g:] = 0.0
    r_ind, c_ind = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(r_ind, c_ind):
        if r < n_p and c < n_g and dists[r, c] <= tau:
            pairs.append((int(r), int(c)))
    return pairs


def identical_site_maes(
    ref_eps: np.ndarray,
    pred_eps: np.ndarray,
    eligible: np.ndarray,
    measurable: np.ndarray,
) -> dict[str, Any]:
    both = eligible & measurable & np.isfinite(ref_eps) & np.isfinite(pred_eps)
    old_mask = eligible & np.isfinite(ref_eps)
    out: dict[str, Any] = {
        "n_eligible": int(old_mask.sum()),
        "n_identical_measurable": int(both.sum()),
        "eps_corr_identical": pearson_corr(
            np.where(both, ref_eps, np.nan), np.where(both, pred_eps, np.nan)
        ),
        "corr_defined": int(both.sum()) >= MIN_CORR_SITES,
    }
    if both.any():
        ref = ref_eps[both]
        pred = pred_eps[both]
        baseline = float(np.median(ref))
        out["eps_mae_model"] = float(np.mean(np.abs(pred - ref)))
        out["constant_field_mae_identical"] = float(np.mean(np.abs(ref - baseline)))
        out["beats_constant_field"] = bool(
            out["eps_mae_model"] < out["constant_field_mae_identical"]
        )
    else:
        out["eps_mae_model"] = float("nan")
        out["constant_field_mae_identical"] = float("nan")
        out["beats_constant_field"] = False
    if old_mask.any():
        ref_old = ref_eps[old_mask]
        out["constant_field_mae_eligible_only"] = float(
            np.mean(np.abs(ref_old - float(np.median(ref_old))))
        )
    else:
        out["constant_field_mae_eligible_only"] = float("nan")
    return out


def parent_cache_lattices(raw: dict[str, Any], parents: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {pk: load_parent_lattice(raw, pk) for pk in sorted(set(parents))}


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------
def run_e1(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E1_constant_field"
    pack_dir = out / "site_packs"
    out.mkdir(parents=True, exist_ok=True)
    pack_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    seeds = PARENT_SEEDS[:1] if smoke else PARENT_SEEDS
    models = MODELS[:1] if smoke else list(MODELS)
    conds = STRUCT_CONDS[:1] if smoke else list(STRUCT_CONDS)
    n_limit = 12 if smoke else None

    parent_rows: list[dict[str, Any]] = []
    for seed in seeds:
        origins = load_origins(seed)
        n = len(origins["parent"]) if n_limit is None else min(n_limit, len(origins["parent"]))
        lattices = parent_cache_lattices(raw, origins["parent"][:n])
        views = []
        for i in range(n):
            pk = str(origins["parent"][i])
            views.append(
                patch_lattice_view(lattices[pk], int(origins["top"][i]), int(origins["left"][i]))
            )
        for display, slug in models:
            for cond_name, _c, _s, cond_label in conds:
                cpath = geometry_cache_file(REGIME, seed, slug, cond_name)
                if not cpath.is_file():
                    log(f"E1 missing cache {cpath.name}")
                    continue
                cents = load_mask_centroids(cpath, n)
                by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
                packs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
                for i in range(n):
                    pk = str(origins["parent"][i])
                    view = views[i]
                    pred = restrict_patch_preds(cents[i], TILE_MARGIN_PX)
                    d0 = float(lattices[pk]["d0"])
                    pack = evaluate_points(
                        view["pts"],
                        pred,
                        view["neighbors"],
                        view["eligible"],
                        d0,
                        lattices[pk]["A0"],
                        lattices[pk]["B0"],
                        MATCH_PX,
                    )
                    mets = identical_site_maes(
                        pack["ref_map"]["eps"],
                        pack["pred_map"]["eps"],
                        pack["eligible"],
                        pack["measurable"],
                    )
                    rec = {
                        "n_gt": int(len(view["pts"])),
                        "measurable_fraction": pack["metrics"]["measurable_fraction"],
                        **mets,
                    }
                    if rec["n_gt"] > 0:
                        by_parent[pk].append(rec)
                    packs[pk]["ref_eps"].append(np.asarray(pack["ref_map"]["eps"], dtype=np.float64))
                    packs[pk]["pred_eps"].append(np.asarray(pack["pred_map"]["eps"], dtype=np.float64))
                    packs[pk]["measurable"].append(np.asarray(pack["measurable"], dtype=bool))
                    packs[pk]["eligible"].append(np.asarray(pack["eligible"], dtype=bool))
                for pk, rows in by_parent.items():
                    parent_rows.append(
                        {
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "condition": cond_name,
                            "condition_label": cond_label,
                            "parent": pk,
                            "match_label": "6px",
                            "n_populated_patches": len(rows),
                            "measurable_fraction": _nanmean([r["measurable_fraction"] for r in rows]),
                            "n_identical_measurable": _nanmean(
                                [r["n_identical_measurable"] for r in rows]
                            ),
                            "eps_mae_model": _nanmean([r["eps_mae_model"] for r in rows]),
                            "constant_field_mae_identical": _nanmean(
                                [r["constant_field_mae_identical"] for r in rows]
                            ),
                            "constant_field_mae_eligible_only": _nanmean(
                                [r["constant_field_mae_eligible_only"] for r in rows]
                            ),
                            "eps_corr_identical": _nanmean([r["eps_corr_identical"] for r in rows]),
                            "beats_constant_field": _nanmean(
                                [float(r["beats_constant_field"]) for r in rows]
                            ),
                            "n_corr_defined_patches": int(sum(1 for r in rows if r["corr_defined"])),
                        }
                    )
                    pack = packs[pk]
                    np.savez_compressed(
                        pack_dir / f"s{seed}_{slug}_{pk}_{cond_name}.npz",
                        ref_eps=np.concatenate(pack["ref_eps"]) if pack["ref_eps"] else np.zeros(0),
                        pred_eps=np.concatenate(pack["pred_eps"]) if pack["pred_eps"] else np.zeros(0),
                        measurable=np.concatenate(pack["measurable"])
                        if pack["measurable"]
                        else np.zeros(0, dtype=bool),
                        eligible=np.concatenate(pack["eligible"])
                        if pack["eligible"]
                        else np.zeros(0, dtype=bool),
                    )
                log(f"E1 scored s{seed} {display} {cond_name}")

    write_csv(out / "parent_split_metrics.csv", parent_rows)
    metric_keys = [
        "measurable_fraction",
        "n_identical_measurable",
        "eps_mae_model",
        "constant_field_mae_identical",
        "constant_field_mae_eligible_only",
        "eps_corr_identical",
        "beats_constant_field",
    ]
    uniq_rows, summary = unique_parent_table(
        parent_rows, ["model", "condition", "condition_label", "match_label"], metric_keys
    )
    write_csv(out / "unique_parent_metrics.csv", uniq_rows)
    excl = [r for r in parent_rows if r["parent"] != ANOMALOUS_PARENT]
    _u, summary_excl = unique_parent_table(
        excl, ["model", "condition", "condition_label", "match_label"], metric_keys
    )
    for r in summary:
        r["subset"] = "all_unique_test_parents"
    for r in summary_excl:
        r["subset"] = "scale_matched_excl_Sm70"
    write_csv(out / "unique_parent_summary.csv", summary + summary_excl)
    _write_e1_report(out, summary_excl, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E1",
            "smoke": smoke,
            "identical_site_baseline": True,
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E1 done in {time.time() - t0:.1f}s -> {out}")


def _write_e1_report(out: Path, summary: list[dict[str, Any]], elapsed: float, smoke: bool) -> None:
    lines = [
        "# E1. Constant-field baseline on identical measurable sites",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Model MAE and constant-field MAE are both computed on the same",
        "eligible, measurable sites with finite reference and predicted ε.",
        "The constant field is the median reference ε on those identical sites.",
        "The previous eligible-only constant MAE is retained as a diagnostic.",
        "Summaries average repeated split evaluations of a parent before",
        "averaging unique scale-matched parents, excluding `Sm_7_0`.",
        "",
        "| Model | Cond | Model MAE | Constant MAE identical | Constant MAE eligible-only | Beats baseline | Meas. frac |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for display, _ in MODELS:
        for cond, _c, _s, label in STRUCT_CONDS:
            sel = [r for r in summary if r["model"] == display and r["condition"] == cond]
            if not sel:
                continue
            r = sel[0]
            lines.append(
                f"| {display} | {label} | {_fmt(r['eps_mae_model'], 5)} | "
                f"{_fmt(r['constant_field_mae_identical'], 5)} | "
                f"{_fmt(r['constant_field_mae_eligible_only'], 5)} | "
                f"{_fmt(r['beats_constant_field'], 2)} | {_fmt(r['measurable_fraction'])} |"
            )
    lines += [
        "",
        "## Artifacts",
        "- `parent_split_metrics.csv`",
        "- `unique_parent_metrics.csv`",
        "- `unique_parent_summary.csv`",
        "- `site_packs/`",
    ]
    (out / "E1_CONSTANT_FIELD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# E1 protocol",
                "",
                "- Patch-scope HPO predictions from parent-holdout geometry caches",
                "- Matching gate: 6 px",
                "- Model MAE and constant-field MAE share identical measurable sites",
                "- Unique-parent aggregation",
                "",
            ]
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------
def primary_consistent_noise(patch: np.ndarray, sigma: float, noise_key: int) -> np.ndarray:
    """Z-score/clip like stored patches, then add Gaussian noise in z-units."""
    z = zscore_clip(patch)
    if sigma <= 0:
        return z
    rng = np.random.default_rng(int(noise_key))
    return (z + rng.normal(0.0, float(sigma), size=z.shape)).astype(np.float32)


def old_raw_noise(patch: np.ndarray, sigma: float, noise_key: int) -> np.ndarray:
    x = np.asarray(patch, dtype=np.float32)
    if sigma <= 0:
        return x
    rng = np.random.default_rng(int(noise_key))
    return (x + rng.normal(0.0, float(sigma), size=x.shape)).astype(np.float32)


def run_e2(smoke: bool = False, batch_size: int = 8) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E2_equal_area_noise"
    cache = out / "eval_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    seeds = list(INDEPENDENT_SEEDS[:1] if smoke else INDEPENDENT_SEEDS)
    models = MODELS[:1] if smoke else list(MODELS)
    sigmas = EQUAL_AREA_SIGMAS[:1] if smoke else EQUAL_AREA_SIGMAS
    n_limit = 4 if smoke else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img70, _ = clean_image(raw[ANOMALOUS_PARENT]["main_image"])
    img70 = np.asarray(img70, dtype=np.float32)
    com70 = np.asarray(raw[ANOMALOUS_PARENT]["xy_COM"], dtype=np.float64)
    dnn = parent_dnn(com70)
    match_px = MATCH_FRAC * dnn
    scale_rows = training_derived_scales(raw, seeds)
    write_csv(out / "training_derived_scale.csv", scale_rows)
    scale_by_seed = {int(r["split_seed"]): float(r["training_derived_scale"]) for r in scale_rows}

    audit_rows = _noise_audit(img70, seeds, n_limit)
    write_csv(out / "noise_normalization_audit.csv", audit_rows)

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        origins = load_origins(seed)
        idx70 = [i for i, p in enumerate(origins["parent"]) if str(p) == ANOMALOUS_PARENT]
        if n_limit is not None:
            idx70 = idx70[:n_limit]
        natives, gts = [], []
        for i in idx70:
            top, left = int(origins["top"][i]), int(origins["left"][i])
            natives.append(img70[top : top + PATCH_SIZE, left : left + PATCH_SIZE].copy())
            gts.append(patch_gt(raw, ANOMALOUS_PARENT, top, left))
        s_train = scale_by_seed[seed]
        methods = [("native_1.0x", 1.0), ("fixed_2.0x", 2.0), (f"training_{s_train:.4f}x", s_train)]
        log(f"E2 s{seed}: {len(natives)} Sm_7_0 patches; device={device}")
        for display, slug in models:
            ckpt = ckpt_path(REGIME, seed, slug)
            if not ckpt.is_file():
                log(f"E2 missing {ckpt}")
                continue
            model = None
            for method, scale in methods:
                for sigma in sigmas:
                    cpath = cache / f"s{seed}_{slug}_{method.replace('/', '_')}_sig{sigma:.1f}.npz"
                    cached = None
                    if cpath.is_file() and not smoke:
                        z = np.load(cpath, allow_pickle=True)
                        cached = [np.asarray(p, dtype=np.float64) for p in z["preds"]]
                        if len(cached) != len(natives):
                            cached = None
                    if cached is None and model is None:
                        model = load_benchmark_model(slug, str(ckpt), device)
                        model.eval()
                    preds_store = []
                    mets = []
                    t_inf = time.time()
                    for j, native in enumerate(natives):
                        if cached is not None:
                            pred = cached[j]
                        else:
                            noise_key = NOISE_SEED + 1000 * idx70[j] + int(round(10 * sigma))
                            noisy_z = primary_consistent_noise(native, sigma, noise_key)
                            if abs(scale - 1.0) < 1e-8:
                                pred = infer_native(model, noisy_z, device)
                            else:
                                up, zy, zx = upsample_native(noisy_z, scale)
                                pred = infer_upsampled_tiled(
                                    model, up, zy, zx, device, batch_size
                                )
                        preds_store.append(np.asarray(pred, dtype=np.float64))
                        mets.append(score_native(pred, gts[j], match_px, dnn))
                    if cached is None and not smoke:
                        np.savez_compressed(cpath, preds=np.array(preds_store, dtype=object))
                    agg = aggregate_patches(mets)
                    rec = {
                        "split_seed": seed,
                        "parent": ANOMALOUS_PARENT,
                        "model": display,
                        "slug": slug,
                        "method": method,
                        "scale_factor": scale,
                        "sigma": sigma,
                        "noise_pipeline": "zscore_then_gaussian",
                        "match_px_native": match_px,
                        **agg,
                    }
                    rows.append(rec)
                    log(
                        f"  E2 s{seed} {display:20s} {method:22s} σ={sigma:.1f} "
                        f"F1={agg['f1_micro']:.4f} ({time.time() - t_inf:.1f}s)"
                    )
            if model is not None:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(out / "equal_area_eval.csv", rows)
    # Unique-image aggregation: Sm_7_0 is one parent; average the two split models first.
    metric_keys = ["f1_micro", "precision", "recall", "loc_median_px", "coverage"]
    parent_rows, summary = unique_parent_table(
        rows, ["model", "method", "sigma", "noise_pipeline"], metric_keys
    )
    write_csv(out / "unique_parent_metrics.csv", parent_rows)
    write_csv(out / "unique_parent_summary.csv", summary)
    _write_e2_report(out, audit_rows, summary, match_px, dnn, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E2",
            "smoke": smoke,
            "noise_pipeline": "zscore_then_gaussian",
            "matches_primary_robustness_units": True,
            "elapsed_sec": round(time.time() - t0, 2),
            "device": str(device),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E2 done in {time.time() - t0:.1f}s -> {out}")


def _noise_audit(img70: np.ndarray, seeds: list[int], n_limit: int | None) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        origins = load_origins(seed)
        idx70 = [i for i, p in enumerate(origins["parent"]) if str(p) == ANOMALOUS_PARENT]
        if n_limit is not None:
            idx70 = idx70[:n_limit]
        for sigma in (0.0, 1.0, 1.5):
            old_stds, new_stds, primary_stds, raw_stds = [], [], [], []
            for i in idx70:
                top, left = int(origins["top"][i]), int(origins["left"][i])
                native = img70[top : top + PATCH_SIZE, left : left + PATCH_SIZE]
                raw_stds.append(float(native.std()))
                key = NOISE_SEED + 1000 * i + int(round(10 * sigma))
                old = zscore_clip(old_raw_noise(native, sigma, key))
                new = primary_consistent_noise(native, sigma, key)
                clean_z = zscore_clip(native)
                old_stds.append(float((old - clean_z).std()) if sigma > 0 else 0.0)
                new_stds.append(float((new - clean_z).std()) if sigma > 0 else 0.0)
                x = torch.from_numpy(clean_z)[None, None]
                t_rng = torch.Generator(device="cpu")
                t_rng.manual_seed(key)
                n_rng = np.random.default_rng(key)
                noisy = apply_corruption(x, "gaussian" if sigma > 0 else "clean", sigma, t_rng, n_rng)
                primary_stds.append(float((noisy[0, 0].numpy() - clean_z).std()) if sigma > 0 else 0.0)
            rows.append(
                {
                    "split_seed": seed,
                    "sigma_nominal": sigma,
                    "n_patches": len(idx70),
                    "native_raw_std_mean": _nanmean(raw_stds),
                    "old_raw_add_then_zscore_delta_std": _nanmean(old_stds),
                    "new_zscore_then_gaussian_delta_std": _nanmean(new_stds),
                    "primary_apply_corruption_delta_std": _nanmean(primary_stds),
                    "old_over_primary_ratio": (
                        _nanmean(old_stds) / _nanmean(primary_stds)
                        if _nanmean(primary_stds) > 0
                        else float("nan")
                    ),
                    "new_over_primary_ratio": (
                        _nanmean(new_stds) / _nanmean(primary_stds)
                        if _nanmean(primary_stds) > 0
                        else float("nan")
                    ),
                }
            )
    return rows


def _write_e2_report(
    out: Path,
    audit: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    match_px: float,
    dnn: float,
    elapsed: float,
    smoke: bool,
) -> None:
    lines = [
        "# E2. Equal-area Gaussian noise normalization",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "The primary robustness benchmark adds Gaussian noise to already z-scored",
        "patches. The previous equal-area runner added `N(0, σ)` to raw intensities",
        "and only then z-scored, so nominal σ = 1.0 or 1.5 was far milder than the",
        "primary benchmark. This rerun z-scores first and then adds noise in those",
        "same z-scored units. Native noise realizations remain shared across scales.",
        "",
        f"- Native `Sm_7_0` d_NN: **{dnn:.3f} px**",
        f"- Matching tolerance: **{match_px:.3f} px**",
        "",
        "## Noise-severity audit",
        "",
        "| Split | σ | Old Δstd after z-score | New Δstd | Primary Δstd | Old/primary | New/primary |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in audit:
        lines.append(
            f"| s{r['split_seed']} | {float(r['sigma_nominal']):.1f} | "
            f"{_fmt(r['old_raw_add_then_zscore_delta_std'], 4)} | "
            f"{_fmt(r['new_zscore_then_gaussian_delta_std'], 4)} | "
            f"{_fmt(r['primary_apply_corruption_delta_std'], 4)} | "
            f"{_fmt(r['old_over_primary_ratio'], 3)} | {_fmt(r['new_over_primary_ratio'], 3)} |"
        )
    methods = []
    for r in summary:
        if r["method"] not in methods:
            methods.append(r["method"])
    for sigma in (0.0, 1.0, 1.5):
        lines += [
            "",
            f"## σ = {sigma:.1f}, unique-parent mean of split-trained models on `Sm_7_0`",
            "",
            "| Model | " + " | ".join(methods) + " |",
            "|---|" + "|".join(["---:" for _ in methods]) + "|",
        ]
        for display, _ in MODELS:
            vals = []
            for method in methods:
                sel = [
                    r["f1_micro"]
                    for r in summary
                    if r["model"] == display and r["method"] == method and float(r["sigma"]) == sigma
                ]
                vals.append(_fmt(_nanmean(sel), 4))
            lines.append(f"| {display} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "## Artifacts",
        "- `noise_normalization_audit.csv`",
        "- `equal_area_eval.csv`",
        "- `unique_parent_summary.csv`",
    ]
    (out / "E2_EQUAL_AREA_NOISE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# E2 protocol",
                "",
                "- Native Sm_7_0 crops, equal area, predictions mapped back to native coordinates",
                "- Noise: per-patch z-score/clip, then Gaussian noise with the primary σ units",
                "- Shared native noise keys across scale factors",
                "- Seeds 42 and 101; unique-image aggregation of the two Sm_7_0 evaluations",
                "",
            ]
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------
def run_e3(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E3_unique_parent_aggregation"
    out.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            "parent_holdout_hpo",
            FOLLOWUP / "parent_holdout_hpo" / "per_parent_results.csv",
            ["model", "sigma"],
            ["centroid_f1"],
            "test_parent",
        ),
        (
            "matched_region_part_b_patch",
            FOLLOWUP / "matched_region_structure" / "part_b_structure_metrics.csv",
            ["model", "condition", "match_label", "scope"],
            [
                "detection_f1",
                "measurable_fraction",
                "eps_corr_original",
                "eps_corr_detrended",
                "eps_mae_model",
                "constant_field_mae",
            ],
            "parent",
        ),
        (
            "fair_conventional",
            FOLLOWUP / "fair_conventional" / "parent_level_metrics.csv",
            ["method", "protocol", "condition"],
            ["f1_micro", "precision", "recall", "loc_median_px", "coverage"],
            "parent",
        ),
        (
            "coordinate_alignment_localization",
            FOLLOWUP / "coordinate_alignment" / "localization_by_reference.csv",
            ["method", "reference_transform"],
            ["f1_micro", "loc_median_px"],
            "parent",
        ),
        (
            "equal_area_scale",
            FOLLOWUP / "equal_area_scale" / "equal_area_eval.csv",
            ["model", "method", "sigma"],
            ["f1_micro", "precision", "recall", "loc_median_px"],
            None,
        ),
    ]

    inventory = []
    for name, path, group_keys, metric_keys, parent_key in jobs:
        rows = read_csv(path)
        if not rows:
            inventory.append({"source": name, "path": str(path.relative_to(ROOT)), "status": "missing", "n_rows": 0})
            continue
        if parent_key is None:
            # equal-area rows are split-level evaluations of the single parent Sm_7_0
            for r in rows:
                r["parent"] = ANOMALOUS_PARENT
            parent_key = "parent"
        # keep numeric conversion
        conv = []
        for r in rows:
            rec = dict(r)
            if name == "matched_region_part_b_patch" and rec.get("scope") != "patch":
                continue
            conv.append(rec)
        parent_rows, summary = unique_parent_table(conv, group_keys, metric_keys, parent_key=parent_key)
        excl_src = [r for r in conv if str(r[parent_key]) != ANOMALOUS_PARENT]
        _p, summary_excl = unique_parent_table(
            excl_src, group_keys, metric_keys, parent_key=parent_key
        )
        for r in summary:
            r["subset"] = "all_unique_parents"
            r["source"] = name
        for r in summary_excl:
            r["subset"] = "excl_Sm70"
            r["source"] = name
        write_csv(out / f"{name}_unique_parent_metrics.csv", parent_rows)
        write_csv(out / f"{name}_unique_parent_summary.csv", summary + summary_excl)
        n_split_rows = len(conv)
        inventory.append(
            {
                "source": name,
                "path": str(path.relative_to(ROOT)),
                "status": "ok",
                "n_input_rows": n_split_rows,
                "n_unique_parent_rows": len(parent_rows),
                "repeated_parent_evals_present": any(int(r["n_repeated_evals"]) > 1 for r in parent_rows),
            }
        )
        log(f"E3 aggregated {name}: {n_split_rows} rows -> {len(parent_rows)} unique-parent rows")

    # Also refresh any newly written essential-correction parent tables.
    for name, path, group_keys, metric_keys in (
        (
            "E1_constant_field",
            OUT_ROOT / "E1_constant_field" / "parent_split_metrics.csv",
            ["model", "condition", "match_label"],
            ["eps_mae_model", "constant_field_mae_identical", "eps_corr_identical"],
        ),
        (
            "E4_coordinate_localization",
            OUT_ROOT / "E4_coordinate_alignment" / "parent_split_metrics.csv",
            ["method", "condition", "reference_transform", "match_label"],
            ["f1", "loc_median_px", "loc_mae_px"],
        ),
        (
            "E6_matching",
            OUT_ROOT / "E6_matching" / "parent_split_metrics.csv",
            ["method", "condition", "reference_transform", "matcher", "match_label"],
            ["f1", "loc_median_px"],
        ),
    ):
        rows = read_csv(path)
        if not rows:
            inventory.append({"source": name, "path": str(path.relative_to(ROOT)), "status": "pending_or_missing", "n_rows": 0})
            continue
        parent_rows, summary = unique_parent_table(rows, group_keys, metric_keys)
        write_csv(out / f"{name}_unique_parent_summary.csv", summary)
        inventory.append(
            {
                "source": name,
                "path": str(path.relative_to(ROOT)),
                "status": "ok",
                "n_input_rows": len(rows),
                "n_unique_parent_rows": len(parent_rows),
            }
        )

    write_csv(out / "aggregation_inventory.csv", inventory)
    _write_e3_report(out, inventory, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E3",
            "smoke": smoke,
            "rule": "average repeated evaluations of each parent, then average unique parents",
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E3 done in {time.time() - t0:.1f}s -> {out}")


def _write_e3_report(out: Path, inventory: list[dict[str, Any]], elapsed: float, smoke: bool) -> None:
    hpo = read_csv(out / "parent_holdout_hpo_unique_parent_summary.csv")
    lines = [
        "# E3. Unique-parent statistical aggregation",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "The three parent-holdout splits share some test parents:",
        "`Sm_20_0` is tested in seeds 42 and 202, and `Sm_7_0` is tested in seeds",
        "42 and 101. Previous summaries averaged the 9 parent-split rows, which",
        "over-weighted those repeated images. The corrected rule averages the",
        "repeated evaluations of each parent first, then averages unique parents.",
        "",
        "## Inventory",
        "",
        "| Source | Status | Input rows | Unique-parent rows | Repeated parents |",
        "|---|---|---:|---:|---|",
    ]
    for r in inventory:
        lines.append(
            f"| {r['source']} | {r['status']} | {r.get('n_input_rows', r.get('n_rows', 0))} | "
            f"{r.get('n_unique_parent_rows', 0)} | {r.get('repeated_parent_evals_present', '')} |"
        )
    clean = [
        r
        for r in hpo
        if str(r.get("sigma")) in {"0", "0.0"} and r.get("subset") == "excl_Sm70"
    ]
    if clean:
        lines += [
            "",
            "## Parent-holdout HPO clean Centroid-F1, unique scale-matched parents",
            "",
            "| Model | Unique parents | Parent-split rows | F1 |",
            "|---|---:|---:|---:|",
        ]
        for r in clean:
            lines.append(
                f"| {r['model']} | {r['n_unique_parents']} | {r['n_parent_split_rows']} | "
                f"{_fmt(r['centroid_f1'], 4)} |"
            )
    lines += [
        "",
        "## Artifacts",
        "- `aggregation_inventory.csv`",
        "- `*_unique_parent_metrics.csv`",
        "- `*_unique_parent_summary.csv`",
    ]
    (out / "E3_UNIQUE_PARENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "Average repeated evaluations of each parent image before averaging across unique images.\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E4 / E6 shared scoring
# ---------------------------------------------------------------------------
def _iter_eval_units(smoke: bool) -> tuple[list[int], list[tuple[str, str]], list[tuple]]:
    seeds = PARENT_SEEDS[:1] if smoke else PARENT_SEEDS
    models = MODELS[:1] if smoke else list(MODELS)
    conds = LOC_CONDS[:1] if smoke else list(LOC_CONDS)
    return seeds, models, conds


def _load_method_preds(
    method: str,
    slug: str | None,
    seed: int,
    cond_name: str,
    n: int,
) -> list[np.ndarray] | None:
    if method in {d for d, _ in MODELS}:
        path = geometry_cache_file(REGIME, seed, slug, cond_name)
        if not path.is_file():
            return None
        return load_mask_centroids(path, n)
    path = CONV_CACHE / f"s{seed}_{cond_name}.npz"
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=True)
    key = "com_pred" if method == "conventional_gaussian" else "com_oracle"
    return [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in z[key][:n]]


def _score_localization_grid(
    smoke: bool,
    matchers: list[str],
    transforms: list[str],
) -> list[dict[str, Any]]:
    raw = load_raw()
    offsets = train_offsets()
    seeds, models, conds = _iter_eval_units(smoke)
    n_limit = 12 if smoke else None
    methods: list[tuple[str, str | None]] = [(d, s) for d, s in models]
    if not smoke or True:
        methods += [("conventional_gaussian", None), ("oracle_gaussian", None)]
        if smoke:
            methods = methods[:1] + [("conventional_gaussian", None)]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        origins = load_origins(seed)
        n = len(origins["parent"]) if n_limit is None else min(n_limit, len(origins["parent"]))
        gts = []
        dnns = []
        for i in range(n):
            pk = str(origins["parent"][i])
            gts.append(patch_gt(raw, pk, int(origins["top"][i]), int(origins["left"][i])))
            dnns.append(parent_dnn(np.asarray(raw[pk]["xy_COM"], dtype=np.float64)))
        off = offsets[seed]
        for method, slug in methods:
            for cond_name, _c, _s, cond_label in conds:
                preds = _load_method_preds(method, slug, seed, cond_name, n)
                if preds is None:
                    log(f"missing preds {method} s{seed} {cond_name}")
                    continue
                by_parent: dict[tuple, list[dict[str, float]]] = defaultdict(list)
                for i in range(n):
                    pk = str(origins["parent"][i])
                    gt0 = gts[i]
                    pred = restrict_patch_preds(preds[i], TILE_MARGIN_PX)
                    for tname in transforms:
                        gt = gt0 if tname == "unmodified" else gt0 + off
                        for match_label, match_px in (
                            ("6px", MATCH_PX),
                            ("10pct", STRICT_MATCH_FRAC * float(dnns[i])),
                        ):
                            for matcher in matchers:
                                mets = detection_scores(pred, gt, match_px, matcher)
                                by_parent[(pk, tname, match_label, matcher)].append(mets)
                for (pk, tname, match_label, matcher), mets in by_parent.items():
                    populated = [m for m in mets if m["n_gt"] > 0]
                    use = populated or mets
                    rows.append(
                        {
                            "split_seed": seed,
                            "method": method,
                            "condition": cond_name,
                            "condition_label": cond_label,
                            "parent": pk,
                            "reference_transform": tname,
                            "match_label": match_label,
                            "matcher": matcher,
                            "n_populated_patches": len(populated),
                            "f1": _nanmean([m["f1"] for m in use]),
                            "precision": _nanmean([m["precision"] for m in use]),
                            "recall": _nanmean([m["recall"] for m in use]),
                            "loc_median_px": _nanmean([m["loc_median_px"] for m in use]),
                            "loc_mae_px": _nanmean([m["loc_mae_px"] for m in use]),
                            "loc_p95_px": _nanmean([m["loc_p95_px"] for m in use]),
                        }
                    )
                log(f"scored {method} s{seed} {cond_name}")
    return rows


def run_e4(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E4_coordinate_alignment"
    out.mkdir(parents=True, exist_ok=True)
    rows = _score_localization_grid(
        smoke, matchers=["greedy"], transforms=["unmodified", "train_wide_offset"]
    )
    write_csv(out / "parent_split_metrics.csv", rows)
    metrics = ["f1", "precision", "recall", "loc_median_px", "loc_mae_px", "loc_p95_px"]
    uniq, summary = unique_parent_table(
        rows, ["method", "condition", "reference_transform", "match_label", "matcher"], metrics
    )
    excl = [r for r in rows if r["parent"] != ANOMALOUS_PARENT]
    _u, summary_excl = unique_parent_table(
        excl, ["method", "condition", "reference_transform", "match_label", "matcher"], metrics
    )
    for r in summary:
        r["subset"] = "all_unique_test_parents"
    for r in summary_excl:
        r["subset"] = "scale_matched_excl_Sm70"
    write_csv(out / "unique_parent_metrics.csv", uniq)
    write_csv(out / "unique_parent_summary.csv", summary + summary_excl)
    _write_e4_report(out, summary_excl, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E4",
            "smoke": smoke,
            "reference_transforms": ["unmodified", "train_wide_offset"],
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E4 done in {time.time() - t0:.1f}s -> {out}")


def _write_e4_report(out: Path, summary: list[dict[str, Any]], elapsed: float, smoke: bool) -> None:
    lines = [
        "# E4. Localization with original and training-corrected references",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Reference coordinates are scored as archived `xy_COM` and after the",
        "training-only offset estimated in the coordinate-alignment audit.",
        "Held-out parents never contribute to that offset. Matching uses greedy",
        "assignment at 6 px and at 10% of parent d_NN. Summaries use unique-parent",
        "aggregation and exclude `Sm_7_0`.",
        "",
        "## Clean, 6 px, unique scale-matched parents",
        "",
        "| Method | Reference | F1 | Loc median (px) | Loc MAE (px) | Loc p95 (px) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    methods = [d for d, _ in MODELS] + ["conventional_gaussian", "oracle_gaussian"]
    for method in methods:
        for tname in ("unmodified", "train_wide_offset"):
            sel = [
                r
                for r in summary
                if r["method"] == method
                and r["condition"] == "clean"
                and r["reference_transform"] == tname
                and r["match_label"] == "6px"
            ]
            if not sel:
                continue
            r = sel[0]
            lines.append(
                f"| {method} | `{tname}` | {_fmt(r['f1'], 4)} | {_fmt(r['loc_median_px'])} | "
                f"{_fmt(r['loc_mae_px'])} | {_fmt(r['loc_p95_px'])} |"
            )
    lines += [
        "",
        "## Artifacts",
        "- `parent_split_metrics.csv`",
        "- `unique_parent_metrics.csv`",
        "- `unique_parent_summary.csv`",
    ]
    (out / "E4_COORDINATE_ALIGNMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "Localization errors using original and training-derived corrected reference coordinates.\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------
def run_e5(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E5_common_site_structure"
    out.mkdir(parents=True, exist_ok=True)
    pack_dir = OUT_ROOT / "E1_constant_field" / "site_packs"
    if not pack_dir.is_dir():
        raise FileNotFoundError("E5 requires E1 site_packs; run E1 first")

    seeds = PARENT_SEEDS[:1] if smoke else PARENT_SEEDS
    models = MODELS[:1] if smoke else list(MODELS)
    conds = STRUCT_CONDS[:1] if smoke else list(STRUCT_CONDS)
    pair_rows: list[dict[str, Any]] = []
    for seed in seeds:
        man = load_manifest(seed)
        parents = list(man["test_keys"])
        if smoke:
            parents = parents[:1]
        for cond_name, _c, _s, cond_label in conds:
            packs: dict[str, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)
            for display, slug in models:
                for pk in parents:
                    path = pack_dir / f"s{seed}_{slug}_{pk}_{cond_name}.npz"
                    if not path.is_file():
                        continue
                    z = np.load(path)
                    packs[pk][display] = {
                        "ref_eps": np.asarray(z["ref_eps"]),
                        "pred_eps": np.asarray(z["pred_eps"]),
                        "measurable": np.asarray(z["measurable"], dtype=bool),
                        "eligible": np.asarray(z["eligible"], dtype=bool),
                    }
            for pk, model_packs in packs.items():
                names = [d for d, _ in models if d in model_packs]
                for i, a in enumerate(names):
                    for b in names[i:]:
                        pa, pb = model_packs[a], model_packs[b]
                        n = min(len(pa["eligible"]), len(pb["eligible"]))
                        eligible = pa["eligible"][:n] & pb["eligible"][:n]
                        common = (
                            eligible
                            & pa["measurable"][:n]
                            & pb["measurable"][:n]
                            & np.isfinite(pa["pred_eps"][:n])
                            & np.isfinite(pb["pred_eps"][:n])
                            & np.isfinite(pa["ref_eps"][:n])
                        )
                        n_elig = int(eligible.sum())
                        n_common = int(common.sum())
                        rec_base = {
                            "split_seed": seed,
                            "parent": pk,
                            "condition": cond_name,
                            "condition_label": cond_label,
                            "model_a": a,
                            "model_b": b,
                            "n_eligible": n_elig,
                            "n_common_measurable": n_common,
                            "coverage_common": (n_common / n_elig) if n_elig else float("nan"),
                            "n_valid_corr": n_common,
                            "corr_defined": n_common >= MIN_CORR_SITES,
                        }
                        for label, pack in ((a, pa), (b, pb)):
                            both = common
                            rec = dict(rec_base)
                            rec["scored_model"] = label
                            rec["eps_corr"] = pearson_corr(
                                np.where(both, pack["ref_eps"][:n], np.nan),
                                np.where(both, pack["pred_eps"][:n], np.nan),
                            )
                            rec["eps_mae"] = (
                                float(np.mean(np.abs(pack["pred_eps"][:n][both] - pack["ref_eps"][:n][both])))
                                if both.any()
                                else float("nan")
                            )
                            pair_rows.append(rec)
            log(f"E5 pairwise s{seed} {cond_name}")

    write_csv(out / "pairwise_parent_split_metrics.csv", pair_rows)
    metrics = [
        "n_eligible",
        "n_common_measurable",
        "coverage_common",
        "n_valid_corr",
        "eps_corr",
        "eps_mae",
    ]
    uniq, summary = unique_parent_table(
        pair_rows,
        ["model_a", "model_b", "scored_model", "condition", "condition_label"],
        metrics,
    )
    excl = [r for r in pair_rows if r["parent"] != ANOMALOUS_PARENT]
    _u, summary_excl = unique_parent_table(
        excl,
        ["model_a", "model_b", "scored_model", "condition", "condition_label"],
        metrics,
    )
    for r in summary:
        r["subset"] = "all_unique_test_parents"
    for r in summary_excl:
        r["subset"] = "scale_matched_excl_Sm70"
    write_csv(out / "pairwise_unique_parent_metrics.csv", uniq)
    write_csv(out / "pairwise_unique_parent_summary.csv", summary + summary_excl)
    _write_e5_report(out, summary_excl, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E5",
            "smoke": smoke,
            "pairwise": True,
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E5 done in {time.time() - t0:.1f}s -> {out}")


def _write_e5_report(out: Path, summary: list[dict[str, Any]], elapsed: float, smoke: bool) -> None:
    lines = [
        "# E5. Pairwise common-site structural evaluation",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Each model pair is scored on the intersection of measurable sites.",
        "Reported quantities are pairwise correlation, MAE, coverage and the",
        "number of valid sites. Summaries use unique-parent aggregation and",
        "exclude `Sm_7_0`.",
        "",
        "## Clean self-pairs and Hybrid-STEMSeg pairs, unique scale-matched parents",
        "",
        "| Model A | Model B | Scored model | Corr | MAE | Coverage | N common |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["condition"] != "clean":
            continue
        if r["model_a"] != r["model_b"] and "Hybrid-STEMSeg" not in {r["model_a"], r["model_b"]}:
            continue
        lines.append(
            f"| {r['model_a']} | {r['model_b']} | {r['scored_model']} | {_fmt(r['eps_corr'])} | "
            f"{_fmt(r['eps_mae'], 5)} | {_fmt(r['coverage_common'])} | {_fmt(r['n_common_measurable'], 1)} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `pairwise_parent_split_metrics.csv`",
        "- `pairwise_unique_parent_metrics.csv`",
        "- `pairwise_unique_parent_summary.csv`",
    ]
    (out / "E5_COMMON_SITE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "Pairwise common-site correlation, MAE, coverage and valid sample counts.\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E6
# ---------------------------------------------------------------------------
def run_e6(smoke: bool = False) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E6_matching"
    out.mkdir(parents=True, exist_ok=True)
    rows = _score_localization_grid(
        smoke,
        matchers=["greedy", "greedy_sorted", "hungarian"],
        transforms=["unmodified", "train_wide_offset"],
    )
    write_csv(out / "parent_split_metrics.csv", rows)
    metrics = ["f1", "precision", "recall", "loc_median_px", "loc_mae_px"]
    uniq, summary = unique_parent_table(
        rows, ["method", "condition", "reference_transform", "match_label", "matcher"], metrics
    )
    excl = [r for r in rows if r["parent"] != ANOMALOUS_PARENT]
    _u, summary_excl = unique_parent_table(
        excl, ["method", "condition", "reference_transform", "match_label", "matcher"], metrics
    )
    for r in summary:
        r["subset"] = "all_unique_test_parents"
    for r in summary_excl:
        r["subset"] = "scale_matched_excl_Sm70"
    write_csv(out / "unique_parent_metrics.csv", uniq)
    write_csv(out / "unique_parent_summary.csv", summary + summary_excl)

    deltas = []
    for r in summary_excl:
        if r["matcher"] != "hungarian":
            continue
        base = [
            x
            for x in summary_excl
            if x["method"] == r["method"]
            and x["condition"] == r["condition"]
            and x["reference_transform"] == r["reference_transform"]
            and x["match_label"] == r["match_label"]
            and x["matcher"] == "greedy"
        ]
        if not base:
            continue
        g = base[0]
        deltas.append(
            {
                "method": r["method"],
                "condition": r["condition"],
                "reference_transform": r["reference_transform"],
                "match_label": r["match_label"],
                "f1_greedy": g["f1"],
                "f1_hungarian": r["f1"],
                "delta_f1_hungarian_minus_greedy": float(r["f1"]) - float(g["f1"])
                if np.isfinite(float(r["f1"])) and np.isfinite(float(g["f1"]))
                else float("nan"),
                "loc_median_greedy": g["loc_median_px"],
                "loc_median_hungarian": r["loc_median_px"],
                "delta_loc_hungarian_minus_greedy": float(r["loc_median_px"]) - float(g["loc_median_px"])
                if np.isfinite(float(r["loc_median_px"])) and np.isfinite(float(g["loc_median_px"]))
                else float("nan"),
            }
        )
    write_csv(out / "hungarian_minus_greedy.csv", deltas)
    _write_e6_report(out, summary_excl, deltas, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E6",
            "smoke": smoke,
            "matchers": ["greedy", "greedy_sorted", "hungarian"],
            "reference_transforms": ["unmodified", "train_wide_offset"],
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E6 done in {time.time() - t0:.1f}s -> {out}")


def _write_e6_report(
    out: Path,
    summary: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
    elapsed: float,
    smoke: bool,
) -> None:
    lines = [
        "# E6. Optimal versus greedy matching",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        "Detection and localization metrics are recomputed with prediction-order",
        "greedy matching, distance-sorted greedy matching, and Hungarian partial",
        "assignment. Both original and training-corrected reference coordinates",
        "are used. Summaries use unique-parent aggregation and exclude `Sm_7_0`.",
        "",
        "## Clean, 6 px, corrected references, unique scale-matched parents",
        "",
        "| Method | Matcher | F1 | Loc median (px) |",
        "|---|---|---:|---:|",
    ]
    for r in summary:
        if r["condition"] != "clean" or r["match_label"] != "6px":
            continue
        if r["reference_transform"] != "train_wide_offset":
            continue
        lines.append(
            f"| {r['method']} | `{r['matcher']}` | {_fmt(r['f1'], 4)} | {_fmt(r['loc_median_px'])} |"
        )
    lines += [
        "",
        "## Hungarian minus greedy, clean",
        "",
        "| Method | Reference | Gate | ΔF1 | Δ loc median (px) |",
        "|---|---|---|---:|---:|",
    ]
    for r in deltas:
        if r["condition"] != "clean":
            continue
        lines.append(
            f"| {r['method']} | `{r['reference_transform']}` | {r['match_label']} | "
            f"{_fmt(r['delta_f1_hungarian_minus_greedy'], 4)} | "
            f"{_fmt(r['delta_loc_hungarian_minus_greedy'], 4)} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `parent_split_metrics.csv`",
        "- `unique_parent_summary.csv`",
        "- `hungarian_minus_greedy.csv`",
    ]
    (out / "E6_MATCHING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "Compare detection and localization under greedy and optimal assignment, with original and corrected coordinates.\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# E7
# ---------------------------------------------------------------------------
def _best_val_from_log(log_path: Path) -> dict[str, Any]:
    rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    best = min(rows, key=lambda r: float(r["val_loss"]))
    return {
        "epochs_ran": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "first_val_loss": float(rows[0]["val_loss"]),
        "last_val_loss": float(rows[-1]["val_loss"]),
        "best_is_epoch0": int(best["epoch"]) == 0,
        "val_worsened": float(rows[-1]["val_loss"]) > float(rows[0]["val_loss"]),
    }


def run_e7(smoke: bool = False, eval_val: bool = True) -> None:
    t0 = time.time()
    out = OUT_ROOT / "E7_hpo_verification"
    out.mkdir(parents=True, exist_ok=True)

    search_space_rows = []
    for display, slug in MODELS:
        search_space_rows.append(
            {
                "model": display,
                "slug": slug,
                "optimizer": optimizer_for(slug),
                "base_lr_grid": ",".join(f"{lr:g}" for lr in BASE_LRS),
                "boundary_lrs": f"{LOWER_BOUNDARY_LR:g},{UPPER_BOUNDARY_LR:g}",
                "weight_decay": 1e-4,
                "architecture_specific_parameters": "optimizer only; LR grid shared",
                "selection_metric": "lowest best clean validation loss",
            }
        )
    write_csv(out / "search_spaces.csv", search_space_rows)

    trial_rows = []
    missing = []
    seeds = PARENT_SEEDS[:1] if smoke else PARENT_SEEDS
    models = MODELS[:1] if smoke else list(MODELS)
    for seed in seeds:
        for display, slug in models:
            opt = optimizer_for(slug)
            expected = list(BASE_LRS)
            td_base = [trial_dir_for(seed, slug, lr, opt) for lr in BASE_LRS]
            # include boundary dirs if present
            for lr in (LOWER_BOUNDARY_LR, UPPER_BOUNDARY_LR):
                td = trial_dir_for(seed, slug, lr, opt)
                if td.is_dir():
                    expected.append(lr)
                    td_base.append(td)
            for lr, td in zip(expected, td_base):
                complete = is_trial_complete(td) if td.is_dir() else False
                rec = {
                    "split_seed": seed,
                    "model": display,
                    "slug": slug,
                    "lr": lr,
                    "optimizer": opt,
                    "trial_dir": str(td.relative_to(ROOT)),
                    "complete": complete,
                    "has_best_ckpt": (td / "gan_seg_best.pt").is_file(),
                }
                log_path = td / "train_log.jsonl"
                if log_path.is_file():
                    rec.update(_best_val_from_log(log_path))
                trial_rows.append(rec)
                if not complete:
                    missing.append(rec)
    write_csv(out / "trial_validation_scores.csv", trial_rows)

    selected = read_csv(FOLLOWUP / "parent_holdout_hpo" / "hpo_selected.csv")
    write_csv(out / "selected_configurations.csv", selected)
    test_parent = read_csv(FOLLOWUP / "parent_holdout_hpo" / "per_parent_results.csv")
    _u, test_summary = unique_parent_table(
        test_parent, ["model", "sigma"], ["centroid_f1"], parent_key="test_parent"
    )
    write_csv(out / "final_test_unique_parent.csv", test_summary)

    val_rows: list[dict[str, Any]] = []
    if eval_val and not missing:
        val_rows = _eval_hpo_val_parents(seeds, models, smoke=smoke)
        write_csv(out / "val_parent_breakdown.csv", val_rows)

    s202 = [r for r in trial_rows if int(r["split_seed"]) == 202]
    s202_epoch0 = sum(1 for r in s202 if r.get("best_is_epoch0"))
    retraining_required = bool(missing)
    reasons = []
    if missing:
        reasons.append(f"{len(missing)} search trials are incomplete or missing checkpoints")
    else:
        reasons.append("All declared parent-holdout HPO trials and promoted checkpoints are present")
    reasons.append(
        "Search spaces are architecture-specific in optimizer (Adam vs AdamW) and share one LR grid"
    )
    if s202:
        reasons.append(
            f"Seed 202 selected epoch-0 checkpoints on {s202_epoch0}/{len(s202)} recorded trials; validation includes anomalous Sm_7_0"
        )
    verdict = {
        "retraining_required": retraining_required,
        "n_missing_or_incomplete_trials": len(missing),
        "s202_epoch0_best_trials": s202_epoch0,
        "s202_n_trials": len(s202),
        "existing_optimization_sufficient_for_declared_protocol": not retraining_required,
        "notes": reasons,
    }
    write_json(out / "verdict.json", verdict)
    _write_e7_report(out, search_space_rows, trial_rows, selected, test_summary, val_rows, verdict, time.time() - t0, smoke)
    write_json(
        out / "run_manifest.json",
        {
            "task": "E7",
            "smoke": smoke,
            "eval_val": eval_val,
            "retraining_required": retraining_required,
            "elapsed_sec": round(time.time() - t0, 2),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    log(f"E7 done in {time.time() - t0:.1f}s -> {out}")
    if retraining_required:
        raise SystemExit("E7 found incomplete HPO artifacts; retraining is required")


def _eval_hpo_val_parents(
    seeds: list[int],
    models: list[tuple[str, str]],
    smoke: bool,
) -> list[dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    n_limit = 8 if smoke else None
    for seed in seeds:
        man = load_manifest(seed)
        val_keys = list(man["val_keys"])
        ppk = int(man["patches_per_key_val"])
        ds = ShardedPatchDataset(str(DATA_ROOT / f"split_s{seed}"), split="val")
        n = len(ds) if n_limit is None else min(n_limit, len(ds))
        parents = [val_keys[i // ppk] for i in range(n)]
        for display, slug in models:
            opt = optimizer_for(slug)
            trial_dirs = []
            for lr in list(BASE_LRS) + [LOWER_BOUNDARY_LR, UPPER_BOUNDARY_LR]:
                td = trial_dir_for(seed, slug, lr, opt)
                if (td / "gan_seg_best.pt").is_file():
                    trial_dirs.append((lr, td))
            if smoke:
                trial_dirs = trial_dirs[:1]
            for lr, td in trial_dirs:
                model = load_benchmark_model(slug, str(td / "gan_seg_best.pt"), device)
                by_parent: dict[str, list[float]] = defaultdict(list)
                for i in range(n):
                    img, mask = ds[i]
                    x = img.unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = seg_logits_from_model(model, x)
                        pred = (logits > 0.0)[0, 0].cpu().numpy()
                    gt = centroids_from_mask(mask[0].numpy() > 0.5)
                    pc = centroids_from_mask(pred > 0.5)
                    mets = detection_scores(pc, gt, MATCH_PX, "greedy")
                    if mets["n_gt"] > 0:
                        by_parent[parents[i]].append(mets["f1"])
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                rec = {
                    "split_seed": seed,
                    "model": display,
                    "slug": slug,
                    "lr": lr,
                    "optimizer": opt,
                    "n_val_patches": n,
                }
                for pk in val_keys:
                    rec[f"val_f1_{pk}"] = _nanmean(by_parent.get(pk, []))
                    rec[f"is_anomalous_{pk}"] = pk == ANOMALOUS_PARENT
                rec["val_f1_mean_parents"] = _nanmean([rec[f"val_f1_{pk}"] for pk in val_keys])
                scale_matched = [pk for pk in val_keys if pk != ANOMALOUS_PARENT]
                rec["val_f1_excl_Sm70"] = _nanmean([rec[f"val_f1_{pk}"] for pk in scale_matched])
                rows.append(rec)
                log(f"E7 val s{seed} {display} lr={lr:g} F1={rec['val_f1_mean_parents']:.3f}")
    return rows


def _write_e7_report(
    out: Path,
    spaces: list[dict[str, Any]],
    trials: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    test_summary: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    verdict: dict[str, Any],
    elapsed: float,
    smoke: bool,
) -> None:
    lines = [
        "# E7. Architecture-specific HPO verification",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        f"Smoke: {smoke}",
        "",
        f"- Retraining required: **{verdict['retraining_required']}**",
        f"- Declared protocol artifacts complete: **{verdict['existing_optimization_sufficient_for_declared_protocol']}**",
        "",
        "## Search spaces",
        "",
        "| Model | Optimizer | Base LR grid | Architecture-specific parameters |",
        "|---|---|---|---|",
    ]
    for r in spaces:
        lines.append(
            f"| {r['model']} | {r['optimizer']} | {r['base_lr_grid']} | {r['architecture_specific_parameters']} |"
        )
    lines += [
        "",
        "## Selected configurations",
        "",
        "| Split | Model | LR | Optimizer | Best val loss | Base grid |",
        "|---|---|---:|---|---:|---|",
    ]
    for r in selected:
        lines.append(
            f"| s{r['split_seed']} | {r['model']} | {r['lr']} | {r['optimizer']} | "
            f"{_fmt(r['best_val_loss'], 4)} | {r['is_base_grid']} |"
        )
    clean = [r for r in test_summary if str(r.get("sigma")) in {"0", "0.0"}]
    lines += [
        "",
        "## Final clean test Centroid-F1, unique-parent aggregation",
        "",
        "| Model | Unique parents | F1 |",
        "|---|---:|---:|",
    ]
    for r in clean:
        lines.append(f"| {r['model']} | {r['n_unique_parents']} | {_fmt(r['centroid_f1'], 4)} |")
    if val_rows:
        lines += [
            "",
            "## Validation F1 by parent for recorded trials",
            "",
            "This diagnostic does not reselect models. It records whether a",
            "validation parent, including `Sm_7_0` on seed 202, dominates the score.",
            "",
            "| Split | Model | LR | Val F1 mean | Val F1 excl. Sm_7_0 |",
            "|---|---|---:|---:|---:|",
        ]
        for r in val_rows:
            lines.append(
                f"| s{r['split_seed']} | {r['model']} | {r['lr']} | "
                f"{_fmt(r['val_f1_mean_parents'], 4)} | {_fmt(r['val_f1_excl_Sm70'], 4)} |"
            )
    lines += ["", "## Notes"]
    for note in verdict["notes"]:
        lines.append(f"- {note}")
    lines += [
        "",
        "## Artifacts",
        "- `search_spaces.csv`",
        "- `trial_validation_scores.csv`",
        "- `selected_configurations.csv`",
        "- `final_test_unique_parent.csv`",
        "- `val_parent_breakdown.csv`",
        "- `verdict.json`",
    ]
    (out / "E7_HPO_VERIFICATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "protocol.md").write_text(
        "\n".join(
            [
                "# E7 protocol",
                "",
                "- Verify architecture-specific search spaces, validation scores, selected configurations and test performance",
                "- Retrain only if declared trial artifacts are missing or incomplete",
                "- Validation-parent breakdown uses existing search checkpoints and does not reselect on test parents",
                "",
            ]
        ),
        encoding="utf-8",
    )


TASKS: dict[str, Callable[..., None]] = {
    "E1": run_e1,
    "E2": run_e2,
    "E3": run_e3,
    "E4": run_e4,
    "E5": run_e5,
    "E6": run_e6,
    "E7": run_e7,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(TASKS) + ["ALL"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-val-eval", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [*TASKS, "E3"] if args.task == "ALL" else [args.task]  # E3 also reads E4-E6 outputs
    for task in tasks:
        log(f"starting {task} smoke={args.smoke}")
        if task == "E2":
            run_e2(smoke=args.smoke, batch_size=args.batch_size)
        elif task == "E7":
            run_e7(smoke=args.smoke, eval_val=not args.skip_val_eval)
        else:
            TASKS[task](smoke=args.smoke)


if __name__ == "__main__":
    main()
