"""Matched-region structural-measurement validation.

High detection F1 can coexist with weaker structural maps if the comparison
mixes inference boundaries, missing neighbourhoods or broad spatial trends.
This runner separates those effects.

Part A. Full-frame vs patch inference
  For each held-out parent, tiled full-frame predictions are restricted to the
  original test-patch interiors and compared with direct patch inference on the
  same reference sites and neighbourhood definitions.

Part B. Structural robustness
  Original deformation correlation, detrended correlation, constant-field
  baseline MAE, common-measurable-site comparison, coverage by deformation
  quantile, and the number of parents with a defined correlation.
  Matching uses both the 6 px gate and the 10% lattice-spacing gate.
  Noise levels: clean, σ = 0.6, 1.0 and 1.5.

Maps remain relative lattice-deformation measurements. Absolute strain and
independently calibrated pixel size are not claimed.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/matched_region_structure/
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

from gan_seg.ce_eval_lattice_deformation import (
    MIN_CORR_SITES,
    STRICT_MATCH_FRAC,
    TILE_MARGIN_PX,
    define_reference_neighbors,
    eligible_mask,
    evaluate_points,
    infer_full_frame,
    load_parent_lattice,
    patch_lattice_view,
    pearson_corr,
    spearman_corr,
    write_csv,
)
from gan_seg.ce_eval_parent_holdout_geometry import (
    MATCH_PX,
    MODELS,
    NOISE_SEED,
    PATCH_SIZE,
    cache_file as geometry_cache_file,
    ckpt_path,
    infer_condition,
    load_or_build_split,
)
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.metrics_detection import centroids_from_mask

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "matched_region_structure"
CACHE = OUT / "eval_cache"
LATTICE_CACHE = FOLLOWUP / "lattice_deformation" / "eval_cache"

ANOMALOUS_PARENT = "Sm_7_0"
PARENT_SEEDS = [42, 101, 202]
REGIME = "hpo"
EVAL_CONDS = [
    ("clean", "clean", 0.0, "Clean"),
    ("gaussian_0.6", "gaussian", 0.6, "Moderate"),
    ("gaussian_1.0", "gaussian", 1.0, "High"),
    ("gaussian_1.5", "gaussian", 1.5, "Severe"),
]
QUANTILES = (0.0, 0.25, 0.50, 0.75, 1.0)


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[matched_struct {ts}] {msg}", flush=True)


def _nanmean(vals: list[float]) -> float:
    v = [float(x) for x in vals if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def cond_index(name: str) -> int:
    for i, (n, *_) in enumerate(EVAL_CONDS):
        if n == name:
            return i
    raise KeyError(name)


def cache_fullframe(seed: int, slug: str, parent: str, cond: str) -> Path:
    return CACHE / f"fullframe_{REGIME}_s{seed}_{slug}_{parent}_{cond}.npz"


def lattice_fullframe_clean(seed: int, slug: str, parent: str) -> Path:
    return LATTICE_CACHE / f"fullframe_{REGIME}_s{seed}_{slug}_{parent}.npz"


def add_fullframe_noise(img: np.ndarray, sigma: float, seed: int, parent: str, cond: str) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(img, dtype=np.float32)
    # Parent-level noise field on the cleaned image, then tiled z-score as usual.
    key = NOISE_SEED + 17 * seed + cond_index(cond) * 10007 + sum(ord(c) for c in parent)
    rng = np.random.default_rng(key)
    x = np.asarray(img, dtype=np.float32)
    # Apply noise after a global z-score so sigma is comparable to patch eval.
    mu, sd = float(x.mean()), float(x.std()) + 1e-6
    z = (x - mu) / sd
    z = z + rng.normal(0.0, float(sigma), size=z.shape).astype(np.float32)
    return (z * sd + mu).astype(np.float32)


def detrend_plane(pts: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    m = np.isfinite(values)
    if int(m.sum()) < 6:
        return out
    y = pts[m, 0]
    x = pts[m, 1]
    A = np.stack([np.ones(int(m.sum())), y, x], axis=1)
    coef, *_ = np.linalg.lstsq(A, values[m], rcond=None)
    out[m] = values[m] - (coef[0] + coef[1] * y + coef[2] * x)
    return out


def constant_field_mae(ref_eps: np.ndarray, mask: np.ndarray) -> float:
    v = ref_eps[mask & np.isfinite(ref_eps)]
    if v.size == 0:
        return float("nan")
    baseline = float(np.median(v))
    return float(np.mean(np.abs(v - baseline)))


def structural_extras(
    pts: np.ndarray,
    ref_eps: np.ndarray,
    pred_eps: np.ndarray,
    eligible: np.ndarray,
    measurable: np.ndarray,
) -> dict[str, Any]:
    both = eligible & measurable & np.isfinite(ref_eps) & np.isfinite(pred_eps)
    ref_d = detrend_plane(pts, np.where(eligible, ref_eps, np.nan))
    pred_d = detrend_plane(pts, np.where(measurable, pred_eps, np.nan))
    both_d = both & np.isfinite(ref_d) & np.isfinite(pred_d)
    extras = {
        "eps_corr_original": pearson_corr(
            np.where(both, ref_eps, np.nan), np.where(both, pred_eps, np.nan)
        ),
        "eps_corr_spearman_original": spearman_corr(
            np.where(both, ref_eps, np.nan), np.where(both, pred_eps, np.nan)
        ),
        "eps_corr_detrended": pearson_corr(
            np.where(both_d, ref_d, np.nan), np.where(both_d, pred_d, np.nan)
        ),
        "constant_field_mae": constant_field_mae(ref_eps, eligible),
        "n_corr_sites": int(both.sum()),
        "corr_defined": int(both.sum()) >= MIN_CORR_SITES
        and np.isfinite(
            pearson_corr(np.where(both, ref_eps, np.nan), np.where(both, pred_eps, np.nan))
        ),
    }
    if both.any():
        extras["eps_mae_model"] = float(np.mean(np.abs(pred_eps[both] - ref_eps[both])))
        extras["beats_constant_field"] = bool(
            np.isfinite(extras["eps_mae_model"])
            and np.isfinite(extras["constant_field_mae"])
            and extras["eps_mae_model"] < extras["constant_field_mae"]
        )
    else:
        extras["eps_mae_model"] = float("nan")
        extras["beats_constant_field"] = False
    # Coverage by |eps| quantile of eligible reference sites.
    elig_eps = np.abs(ref_eps[eligible & np.isfinite(ref_eps)])
    if elig_eps.size:
        edges = np.quantile(elig_eps, QUANTILES)
        abs_eps = np.abs(ref_eps)
        for i in range(len(QUANTILES) - 1):
            lo, hi = float(edges[i]), float(edges[i + 1])
            in_bin = eligible & np.isfinite(ref_eps) & (abs_eps >= lo) & (
                abs_eps <= hi if i == len(QUANTILES) - 2 else abs_eps < hi
            )
            n_bin = int(in_bin.sum())
            n_meas = int((in_bin & measurable).sum())
            extras[f"coverage_q{i+1}"] = (n_meas / n_bin) if n_bin else float("nan")
            extras[f"n_q{i+1}"] = n_bin
    else:
        for i in range(len(QUANTILES) - 1):
            extras[f"coverage_q{i+1}"] = float("nan")
            extras[f"n_q{i+1}"] = 0
    extras["_ref_eps"] = ref_eps
    extras["_pred_eps"] = pred_eps
    extras["_measurable"] = measurable
    extras["_eligible"] = eligible
    extras["_pts"] = pts
    return extras


def extract_patch_preds(full_pred: np.ndarray, top: int, left: int, interior_margin: float) -> np.ndarray:
    if len(full_pred) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    local = full_pred.copy()
    local[:, 0] -= top
    local[:, 1] -= left
    keep = (
        (local[:, 0] >= interior_margin)
        & (local[:, 0] < PATCH_SIZE - interior_margin)
        & (local[:, 1] >= interior_margin)
        & (local[:, 1] < PATCH_SIZE - interior_margin)
    )
    return local[keep]


def restrict_patch_preds(pred: np.ndarray, interior_margin: float) -> np.ndarray:
    if len(pred) == 0:
        return pred
    keep = (
        (pred[:, 0] >= interior_margin)
        & (pred[:, 0] < PATCH_SIZE - interior_margin)
        & (pred[:, 1] >= interior_margin)
        & (pred[:, 1] < PATCH_SIZE - interior_margin)
    )
    return pred[keep]


def common_site_metrics(
    packs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compare models on the intersection of measurable sites."""
    if not packs:
        return {}
    names = list(packs)
    eligible = packs[names[0]]["_eligible"]
    common = eligible.copy()
    for name in names:
        common = common & packs[name]["_measurable"] & np.isfinite(packs[name]["_pred_eps"])
    ref = packs[names[0]]["_ref_eps"]
    out = {}
    for name in names:
        pred = packs[name]["_pred_eps"]
        both = common & np.isfinite(ref) & np.isfinite(pred)
        out[name] = {
            "n_common_measurable": int(both.sum()),
            "common_eps_corr": pearson_corr(
                np.where(both, ref, np.nan), np.where(both, pred, np.nan)
            ),
            "common_eps_mae": float(np.mean(np.abs(pred[both] - ref[both]))) if both.any() else float("nan"),
        }
    return out


def get_fullframe_pred(
    model_holder: dict[str, Any],
    seed: int,
    slug: str,
    display: str,
    parent_key: str,
    parent: dict[str, Any],
    cond_name: str,
    sigma: float,
    device: torch.device,
    batch_size: int,
    smoke: bool,
) -> np.ndarray:
    cpath = cache_fullframe(seed, slug, parent_key, cond_name)
    if cpath.is_file() and not smoke:
        z = np.load(cpath)
        log(f"  resume {cpath.name}")
        return np.asarray(z["pred_yx"], dtype=np.float64)
    if cond_name == "clean":
        old = lattice_fullframe_clean(seed, slug, parent_key)
        if old.is_file() and not smoke:
            z = np.load(old)
            pred = np.asarray(z["pred_yx"], dtype=np.float64)
            np.savez_compressed(cpath, pred_yx=pred)
            log(f"  reuse lattice clean full-frame {old.name}")
            return pred
    if model_holder.get("model") is None:
        ckpt = ckpt_path(REGIME, seed, slug)
        model_holder["model"] = load_benchmark_model(slug, str(ckpt), device)
        model_holder["model"].eval()
        model_holder["slug"] = slug
    img = add_fullframe_noise(parent["img"], sigma, seed, parent_key, cond_name)
    log(f"full-frame s{seed} {display} {parent_key} {cond_name}")
    pred = infer_full_frame(model_holder["model"], img, device, batch_size)
    if not smoke:
        np.savez_compressed(cpath, pred_yx=pred)
    return pred


def get_patch_preds(
    model_holder: dict[str, Any],
    seed: int,
    slug: str,
    split: dict[str, Any],
    cond_name: str,
    corr: str,
    sev: float,
    device: torch.device,
    batch_size: int,
    smoke: bool,
) -> list[np.ndarray]:
    gpath = geometry_cache_file(REGIME, seed, slug, cond_name)
    if gpath.is_file() and not smoke:
        z = np.load(gpath, allow_pickle=True)
        return [np.asarray(p) for p in z["preds"]]
    if model_holder.get("model") is None:
        ckpt = ckpt_path(REGIME, seed, slug)
        model_holder["model"] = load_benchmark_model(slug, str(ckpt), device)
        model_holder["model"].eval()
    log(f"patch infer s{seed} {slug} {cond_name}")
    return infer_condition(model_holder["model"], split, cond_name, corr, sev, device, batch_size)


def write_protocol() -> None:
    text = """# Matched-region structural-measurement validation

## Part A
Tiled full-frame predictions are cropped to each original test-patch interior
and compared with direct inference on the same patch. Reference sites and
lattice neighbourhoods are identical.

## Part B
Structural metrics are recomputed with:
- original ε correlation
- plane-detrended ε correlation
- constant-field baseline MAE (median reference ε)
- common-measurable-site comparison across models
- measurable coverage by |ε| quartile
- count of parents with a defined correlation

Matching gates: 6 px and 10% of parent d_NN.
Noise: clean, σ = 0.6, 1.0, 1.5.

Primary maps are not interpolated. Missed neighbourhoods remain gaps.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def write_report(part_a: list[dict[str, Any]], part_b: list[dict[str, Any]], elapsed: float) -> None:
    def fmt(x: Any, nd: int = 3) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "NA"
        return f"{v:.{nd}f}" if np.isfinite(v) else "NA"

    lines = [
        "# Matched-region structural-measurement validation",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## Part A. Full-frame extract vs direct patch inference",
        "",
        "Clean, 6 px match, scale-matched parents excluding `Sm_7_0`:",
        "",
        "| Model | Full-frame extract F1 | Direct patch F1 | Extract ε corr | Patch ε corr |",
        "|---|---:|---:|---:|---:|",
    ]
    for display, _ in MODELS:
        sel = [
            r
            for r in part_a
            if r["model"] == display
            and r["condition"] == "clean"
            and r["match_label"] == "6px"
            and r["parent"] != ANOMALOUS_PARENT
        ]
        lines.append(
            f"| {display} | {fmt(_nanmean([r['fullframe_extract_f1'] for r in sel]))} | "
            f"{fmt(_nanmean([r['direct_patch_f1'] for r in sel]))} | "
            f"{fmt(_nanmean([r['fullframe_extract_eps_corr'] for r in sel]))} | "
            f"{fmt(_nanmean([r['direct_patch_eps_corr'] for r in sel]))} |"
        )
    lines += [
        "",
        "## Part B. Structural robustness, patch scope, 6 px, excl. Sm_7_0",
        "",
        "| Model | Cond | F1 | ε corr | Detrended corr | Model MAE | Constant MAE | Meas. frac | N parents corr defined |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for display, _ in MODELS:
        for cond, _c, _s, label in EVAL_CONDS:
            sel = [
                r
                for r in part_b
                if r["model"] == display
                and r["condition"] == cond
                and r["match_label"] == "6px"
                and r["scope"] == "patch"
                and r["parent"] != ANOMALOUS_PARENT
            ]
            n_def = sum(1 for r in sel if r.get("corr_defined"))
            lines.append(
                f"| {display} | {label} | {fmt(_nanmean([r['detection_f1'] for r in sel]))} | "
                f"{fmt(_nanmean([r['eps_corr_original'] for r in sel]))} | "
                f"{fmt(_nanmean([r['eps_corr_detrended'] for r in sel]))} | "
                f"{fmt(_nanmean([r['eps_mae_model'] for r in sel]), 5)} | "
                f"{fmt(_nanmean([r['constant_field_mae'] for r in sel]), 5)} | "
                f"{fmt(_nanmean([r['measurable_fraction'] for r in sel]))} | "
                f"{n_def}/{len(sel)} |"
            )
    # Coverage by quantile at high noise
    lines += [
        "",
        "## Coverage by |ε| quartile, patch, σ = 1.0, 6 px, excl. Sm_7_0",
        "",
        "| Model | Q1 (low) | Q2 | Q3 | Q4 (high) |",
        "|---|---:|---:|---:|---:|",
    ]
    for display, _ in MODELS:
        sel = [
            r
            for r in part_b
            if r["model"] == display
            and r["condition"] == "gaussian_1.0"
            and r["match_label"] == "6px"
            and r["scope"] == "patch"
            and r["parent"] != ANOMALOUS_PARENT
        ]
        qs = [fmt(_nanmean([r[f"coverage_q{i}"] for r in sel])) for i in range(1, 5)]
        lines.append(f"| {display} | " + " | ".join(qs) + " |")
    lines += [
        "",
        "## Interpretation constraint",
        "High detection F1 coexists with intact structural fidelity only if detrended",
        "correlation, constant-field comparison and missing-neighbourhood coverage",
        "remain consistent with the original maps. Conditional averages must be read",
        "together with the number of parents for which correlation is defined.",
        "",
        "Maps are relative lattice deformation, not absolute strain.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `part_a_matched_region.csv`",
        "- `part_b_structure_metrics.csv`",
        "- `common_measurable_sites.csv`",
    ]
    (OUT / "MATCHED_REGION_STRUCTURE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-fullframe", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_protocol()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = PARENT_SEEDS[:1] if args.smoke else PARENT_SEEDS
    models = MODELS[:1] if args.smoke else list(MODELS)
    conds = EVAL_CONDS[:1] if args.smoke else EVAL_CONDS
    max_patches = 8 if args.smoke else None

    log(f"start device={device} smoke={args.smoke}")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    parent_cache = {k: load_parent_lattice(raw, k) for k in sorted(raw)}
    neighbor_cache = {}
    for k, parent in parent_cache.items():
        neigh = define_reference_neighbors(parent["com"], parent["a"], parent["b"], parent["d0"])
        neighbor_cache[k] = {"neighbors": neigh, "eligible": eligible_mask(neigh, 4)}

    part_a: list[dict[str, Any]] = []
    part_b: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []

    for seed in seeds:
        split = load_or_build_split(raw, seed)
        man_test = list(split["test_keys"])
        n_use = split["n"] if max_patches is None else min(split["n"], max_patches)
        for display, slug in models:
            ckpt = ckpt_path(REGIME, seed, slug)
            if not ckpt.is_file():
                log(f"WARN missing {ckpt}")
                continue
            holder: dict[str, Any] = {}
            for cond_name, corr, sev, cond_label in conds:
                patch_masks = get_patch_preds(
                    holder, seed, slug, split, cond_name, corr, sev, device, args.batch_size, args.smoke
                )
                full_by_parent: dict[str, np.ndarray] = {}
                if not args.skip_fullframe:
                    parents_needed = sorted({split["parents"][i] for i in range(n_use)})
                    if not args.smoke:
                        parents_needed = man_test
                    for pk in parents_needed:
                        full_by_parent[pk] = get_fullframe_pred(
                            holder,
                            seed,
                            slug,
                            display,
                            pk,
                            parent_cache[pk],
                            cond_name,
                            sev,
                            device,
                            args.batch_size,
                            args.smoke,
                        )

                # Part A + patch-scope Part B, aggregated per parent
                by_parent_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
                by_parent_b_patch: dict[str, list[dict[str, Any]]] = defaultdict(list)

                for i in range(n_use):
                    pk = split["parents"][i]
                    top, left = split["origins"][i]
                    view = patch_lattice_view(parent_cache[pk], top, left)
                    pred_patch = centroids_from_mask(np.asarray(patch_masks[i]) > 0.5).astype(np.float64)
                    pred_patch_int = restrict_patch_preds(pred_patch, TILE_MARGIN_PX)
                    d0 = parent_cache[pk]["d0"]
                    match_specs = [("6px", MATCH_PX), ("10pct", STRICT_MATCH_FRAC * float(d0))]
                    pred_ff = None
                    if pk in full_by_parent:
                        pred_ff = extract_patch_preds(full_by_parent[pk], top, left, TILE_MARGIN_PX)
                    for match_label, match_px in match_specs:
                        pack_p = evaluate_points(
                            view["pts"],
                            pred_patch_int,
                            view["neighbors"],
                            view["eligible"],
                            d0,
                            parent_cache[pk]["A0"],
                            parent_cache[pk]["B0"],
                            match_px,
                        )
                        extras_p = structural_extras(
                            view["pts"],
                            pack_p["ref_map"]["eps"],
                            pack_p["pred_map"]["eps"],
                            pack_p["eligible"],
                            pack_p["measurable"],
                        )
                        rec_b = {
                            "n_gt": int(len(view["pts"])),
                            "detection_f1": (
                                2.0 * pack_p["metrics"]["tp"]
                                / max(
                                    2.0 * pack_p["metrics"]["tp"]
                                    + pack_p["metrics"]["fp"]
                                    + pack_p["metrics"]["fn"],
                                    1.0,
                                )
                                if (pack_p["metrics"]["tp"] + pack_p["metrics"]["fn"])
                                else float("nan")
                            ),
                            "measurable_fraction": pack_p["metrics"]["measurable_fraction"],
                            "match_label": match_label,
                            **{k: extras_p[k] for k in extras_p if not k.startswith("_")},
                        }
                        by_parent_b_patch[pk].append(rec_b)
                        rec_a = {
                            "match_label": match_label,
                            "direct_patch_f1": rec_b["detection_f1"],
                            "direct_patch_eps_corr": extras_p["eps_corr_original"],
                            "direct_patch_meas": pack_p["metrics"]["measurable_fraction"],
                            "n_gt": int(len(view["pts"])),
                        }
                        if pred_ff is not None:
                            pack_f = evaluate_points(
                                view["pts"],
                                pred_ff,
                                view["neighbors"],
                                view["eligible"],
                                d0,
                                parent_cache[pk]["A0"],
                                parent_cache[pk]["B0"],
                                match_px,
                            )
                            extras_f = structural_extras(
                                view["pts"],
                                pack_f["ref_map"]["eps"],
                                pack_f["pred_map"]["eps"],
                                pack_f["eligible"],
                                pack_f["measurable"],
                            )
                            tp, fp, fn = (
                                pack_f["metrics"]["tp"],
                                pack_f["metrics"]["fp"],
                                pack_f["metrics"]["fn"],
                            )
                            rec_a["fullframe_extract_f1"] = (
                                (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
                            )
                            rec_a["fullframe_extract_eps_corr"] = extras_f["eps_corr_original"]
                            rec_a["fullframe_extract_meas"] = pack_f["metrics"]["measurable_fraction"]
                        else:
                            rec_a["fullframe_extract_f1"] = float("nan")
                            rec_a["fullframe_extract_eps_corr"] = float("nan")
                            rec_a["fullframe_extract_meas"] = float("nan")
                        by_parent_a[pk].append(rec_a)

                for pk in sorted(by_parent_a):
                    d0 = parent_cache[pk]["d0"]
                    for match_label, match_px in [("6px", MATCH_PX), ("10pct", STRICT_MATCH_FRAC * float(d0))]:
                        a_rows = [r for r in by_parent_a[pk] if r["match_label"] == match_label and r["n_gt"] > 0]
                        part_a.append(
                            {
                                "split_seed": seed,
                                "model": display,
                                "slug": slug,
                                "condition": cond_name,
                                "condition_label": cond_label,
                                "parent": pk,
                                "match_label": match_label,
                                "match_px": match_px,
                                "n_populated_patches": len(a_rows),
                                "fullframe_extract_f1": _nanmean([r["fullframe_extract_f1"] for r in a_rows]),
                                "direct_patch_f1": _nanmean([r["direct_patch_f1"] for r in a_rows]),
                                "fullframe_extract_eps_corr": _nanmean(
                                    [r["fullframe_extract_eps_corr"] for r in a_rows]
                                ),
                                "direct_patch_eps_corr": _nanmean([r["direct_patch_eps_corr"] for r in a_rows]),
                                "fullframe_extract_meas": _nanmean([r["fullframe_extract_meas"] for r in a_rows]),
                                "direct_patch_meas": _nanmean([r["direct_patch_meas"] for r in a_rows]),
                            }
                        )
                        b_rows = [
                            r
                            for r in by_parent_b_patch[pk]
                            if r["match_label"] == match_label and r["n_gt"] > 0
                        ]
                        rec = {
                            "scope": "patch",
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "condition": cond_name,
                            "condition_label": cond_label,
                            "parent": pk,
                            "match_label": match_label,
                            "match_px": match_px,
                            "n_populated_patches": len(b_rows),
                            "is_anomalous_sm70": pk == ANOMALOUS_PARENT,
                        }
                        for key in (
                            "detection_f1",
                            "measurable_fraction",
                            "eps_corr_original",
                            "eps_corr_detrended",
                            "eps_mae_model",
                            "constant_field_mae",
                            "coverage_q1",
                            "coverage_q2",
                            "coverage_q3",
                            "coverage_q4",
                        ):
                            rec[key] = _nanmean([r[key] for r in b_rows])
                        rec["corr_defined"] = bool(
                            np.isfinite(rec["eps_corr_original"]) and rec["n_populated_patches"] > 0
                        )
                        rec["n_corr_defined_patches"] = int(
                            sum(1 for r in b_rows if r.get("corr_defined"))
                        )
                        rec["beats_constant_field"] = bool(
                            np.isfinite(rec["eps_mae_model"])
                            and np.isfinite(rec["constant_field_mae"])
                            and rec["eps_mae_model"] < rec["constant_field_mae"]
                        )
                        part_b.append(rec)

                # Full-frame parent-scope Part B
                if not args.skip_fullframe:
                    for pk, pred in full_by_parent.items():
                        parent = parent_cache[pk]
                        neigh = neighbor_cache[pk]
                        for match_label, match_px in [
                            ("6px", MATCH_PX),
                            ("10pct", STRICT_MATCH_FRAC * float(parent["d0"])),
                        ]:
                            pack = evaluate_points(
                                parent["com"],
                                pred,
                                neigh["neighbors"],
                                neigh["eligible"],
                                parent["d0"],
                                parent["A0"],
                                parent["B0"],
                                match_px,
                            )
                            extras = structural_extras(
                                parent["com"],
                                pack["ref_map"]["eps"],
                                pack["pred_map"]["eps"],
                                pack["eligible"],
                                pack["measurable"],
                            )
                            tp, fp, fn = pack["metrics"]["tp"], pack["metrics"]["fp"], pack["metrics"]["fn"]
                            rec = {
                                "scope": "fullframe",
                                "split_seed": seed,
                                "model": display,
                                "slug": slug,
                                "condition": cond_name,
                                "condition_label": cond_label,
                                "parent": pk,
                                "match_label": match_label,
                                "match_px": match_px,
                                "n_populated_patches": 1,
                                "is_anomalous_sm70": pk == ANOMALOUS_PARENT,
                                "detection_f1": (
                                    (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
                                ),
                                "measurable_fraction": pack["metrics"]["measurable_fraction"],
                                "eps_corr_original": extras["eps_corr_original"],
                                "eps_corr_detrended": extras["eps_corr_detrended"],
                                "eps_mae_model": extras["eps_mae_model"],
                                "constant_field_mae": extras["constant_field_mae"],
                                "coverage_q1": extras["coverage_q1"],
                                "coverage_q2": extras["coverage_q2"],
                                "coverage_q3": extras["coverage_q3"],
                                "coverage_q4": extras["coverage_q4"],
                                "corr_defined": bool(extras["corr_defined"]),
                                "n_corr_defined_patches": int(bool(extras["corr_defined"])),
                                "beats_constant_field": extras["beats_constant_field"],
                            }
                            part_b.append(rec)

                log(f"  scored s{seed} {display} {cond_name}")
            if holder.get("model") is not None:
                del holder["model"]
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Common-measurable comparison at parent full-frame clean 6px if available
        # Computed after all models: reload from part_b is insufficient for site masks.
        # A second pass uses cached full-frame predictions.
        if not args.skip_fullframe and not args.smoke:
            for cond_name, _c, sev, _l in conds:
                for pk in man_test:
                    packs = {}
                    parent = parent_cache[pk]
                    neigh = neighbor_cache[pk]
                    for display, slug in models:
                        cpath = cache_fullframe(seed, slug, pk, cond_name)
                        if not cpath.is_file():
                            continue
                        pred = np.asarray(np.load(cpath)["pred_yx"], dtype=np.float64)
                        pack = evaluate_points(
                            parent["com"],
                            pred,
                            neigh["neighbors"],
                            neigh["eligible"],
                            parent["d0"],
                            parent["A0"],
                            parent["B0"],
                            MATCH_PX,
                        )
                        extras = structural_extras(
                            parent["com"],
                            pack["ref_map"]["eps"],
                            pack["pred_map"]["eps"],
                            pack["eligible"],
                            pack["measurable"],
                        )
                        packs[display] = extras
                    common = common_site_metrics(packs)
                    for display, mets in common.items():
                        common_rows.append(
                            {
                                "split_seed": seed,
                                "parent": pk,
                                "condition": cond_name,
                                "model": display,
                                "match_label": "6px",
                                **mets,
                            }
                        )

    write_csv(OUT / "part_a_matched_region.csv", part_a)
    write_csv(OUT / "part_b_structure_metrics.csv", part_b)
    write_csv(OUT / "common_measurable_sites.csv", common_rows)
    elapsed = time.time() - t0
    write_report(part_a, part_b, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "seeds": seeds,
                "conditions": [c[0] for c in conds],
                "match_gates": ["6px", "10pct_dnn"],
                "interpolation_in_primary_maps": False,
                "absolute_strain_claimed": False,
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
