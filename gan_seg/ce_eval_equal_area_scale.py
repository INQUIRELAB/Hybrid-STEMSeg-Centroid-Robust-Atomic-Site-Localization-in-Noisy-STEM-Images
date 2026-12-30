"""Equal-area, training-derived scale normalization on held-out Sm_7_0.

ce_eval_blind_spatial_scale resamples a `256/s` native window to 256 px,
so native and resampled crops cover different physical areas. This runner
holds the native STEM region fixed:

  1. Take each independent `Sm_7_0` test crop (256 x 256 native).
  2. Run native 1.0x inference on that crop.
  3. Upsample the *same* native crop by 2.0x and by a training-derived factor.
  4. Tile the upsampled field, deduplicate overlapping detections, and map
     predictions back into native coordinates.
  5. Score identical interior reference sites with one native-coordinate,
     lattice-relative matching tolerance.

Training-derived scale uses directional FFT periods of the training parents
only, divided by the `Sm_7_0` FFT period. Seeds 42 and 101 hold `Sm_7_0` out
as a test parent. Noise realizations are generated on the native crop and
shared across scale factors.

Output:
  results_communications_engineering/hpo_optimized/reviewer_followup/equal_area_scale/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any


import numpy as np
import torch
from scipy.ndimage import zoom as nd_zoom
from scipy.spatial import cKDTree

from gan_seg.ce_eval_blind_spatial_scale import estimate_frame
from gan_seg.ce_eval_lattice_deformation import merge_centroids, tile_origins
from gan_seg.ce_eval_parent_holdout_geometry import (
    MODELS,
    PATCH_SIZE,
    ckpt_path,
    load_or_build_split,
)
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "equal_area_scale"
CACHE = OUT / "eval_cache"
SPACING_CSV = FOLLOWUP / "blind_spatial_scale" / "frame_image_spacing.csv"

ANOMALOUS_PARENT = "Sm_7_0"
INDEPENDENT_SEEDS = (42, 101)
SIGMAS = (0.0, 1.0, 1.5)
NOISE_SEED = 42
TILE_STRIDE = 128
TILE_MARGIN_PX = 6.0
MERGE_RADIUS_NATIVE_FRAC = 0.20
MATCH_FRAC = 0.10
INTERIOR_MARGIN_FRAC = 0.50
REGIME = "hpo"


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[equal_area {ts}] {msg}", flush=True)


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


def load_manifest(seed: int) -> dict[str, Any]:
    path = (
        ROOT
        / "results_communications_engineering"
        / "reviewer_resolution"
        / "data_parent_holdout"
        / f"split_s{seed}"
        / "manifest.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def load_cached_fft() -> dict[str, float]:
    out: dict[str, float] = {}
    if not SPACING_CSV.is_file():
        return out
    with SPACING_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["frame_key"]] = float(row["fft_period_px"])
    return out


def training_derived_scales(raw: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    cached = load_cached_fft()
    fft: dict[str, float] = {}
    for key in sorted(raw):
        if key in cached and np.isfinite(cached[key]):
            fft[key] = cached[key]
        else:
            log(f"estimating FFT spacing for {key}")
            fft[key] = float(estimate_frame(raw[key]["main_image"])["fft_period_px"])
    d70 = float(fft[ANOMALOUS_PARENT])
    rows = []
    for seed in seeds:
        man = load_manifest(seed)
        train_keys = list(man["train_keys"])
        d_train = float(np.median([fft[k] for k in train_keys]))
        scale = d_train / d70
        rows.append(
            {
                "split_seed": seed,
                "train_keys": ",".join(train_keys),
                "fft_train_median_px": d_train,
                "fft_sm70_px": d70,
                "training_derived_scale": scale,
                "n_train": len(train_keys),
                "sm70_used_as_denominator_only": True,
                "annotations_used": False,
            }
        )
        log(f"s{seed} training-derived scale = {scale:.4f} (train FFT {d_train:.3f} / Sm70 {d70:.3f})")
    return rows


def parent_dnn(com: np.ndarray) -> float:
    pts = np.asarray(com, dtype=np.float64)[:, :2]
    return float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))


def zscore_clip(img: np.ndarray) -> np.ndarray:
    p = np.asarray(img, dtype=np.float32)
    mu, sd = float(p.mean()), float(p.std()) + 1e-6
    return np.clip(((p - mu) / sd).astype(np.float32), -6.0, 6.0)


def native_noise(patch: np.ndarray, sigma: float, noise_key: int) -> np.ndarray:
    x = np.asarray(patch, dtype=np.float32)
    if sigma <= 0:
        return x
    rng = np.random.default_rng(int(noise_key))
    return (x + rng.normal(0.0, float(sigma), size=x.shape)).astype(np.float32)


def upsample_native(patch: np.ndarray, scale: float) -> tuple[np.ndarray, float, float]:
    if abs(scale - 1.0) < 1e-8:
        h, w = patch.shape
        return patch.astype(np.float32), 1.0, 1.0
    up = nd_zoom(np.asarray(patch, dtype=np.float32), float(scale), order=3)
    zy = up.shape[0] / float(patch.shape[0])
    zx = up.shape[1] / float(patch.shape[1])
    return up.astype(np.float32), float(zy), float(zx)


def infer_native(model: torch.nn.Module, patch_z: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(patch_z)[None, None].to(device)
    with torch.no_grad():
        logits = seg_logits_from_model(model, x)
        pred = (logits > 0.0).float()[0, 0].cpu().numpy()
    cents = centroids_from_mask(pred > 0.5).astype(np.float64)
    if cents.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return cents


def infer_upsampled_tiled(
    model: torch.nn.Module,
    up: np.ndarray,
    zy: float,
    zx: float,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    h, w = up.shape
    ps = PATCH_SIZE
    if h < ps or w < ps:
        pad = np.zeros((max(h, ps), max(w, ps)), dtype=np.float32)
        pad[:h, :w] = up
        up = pad
        h, w = up.shape
    origins = tile_origins(h, w, ps, TILE_STRIDE)
    collected: list[np.ndarray] = []
    for start in range(0, len(origins), batch_size):
        batch_origins = origins[start : start + batch_size]
        tiles = [zscore_clip(up[t : t + ps, lf : lf + ps]) for t, lf in batch_origins]
        xb = torch.from_numpy(np.stack(tiles, axis=0))[:, None].to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, xb)
            pb = (logits > 0.0)[:, 0].cpu().numpy()
        for j, (top, left) in enumerate(batch_origins):
            cents = centroids_from_mask(pb[j] > 0.5).astype(np.float64)
            if len(cents) == 0:
                continue
            keep = (
                (cents[:, 0] >= TILE_MARGIN_PX)
                & (cents[:, 0] < ps - TILE_MARGIN_PX)
                & (cents[:, 1] >= TILE_MARGIN_PX)
                & (cents[:, 1] < ps - TILE_MARGIN_PX)
            )
            cents = cents[keep]
            if len(cents) == 0:
                continue
            cents[:, 0] = (cents[:, 0] + top) / zy
            cents[:, 1] = (cents[:, 1] + left) / zx
            collected.append(cents)
    if not collected:
        return np.zeros((0, 2), dtype=np.float64)
    native = np.concatenate(collected, axis=0)
    inside = (
        (native[:, 0] >= 0.0)
        & (native[:, 0] < PATCH_SIZE)
        & (native[:, 1] >= 0.0)
        & (native[:, 1] < PATCH_SIZE)
    )
    native = native[inside]
    dnn_native = 12.65
    return merge_centroids(native, MERGE_RADIUS_NATIVE_FRAC * dnn_native)


def interior_mask(gt: np.ndarray, dnn: float) -> np.ndarray:
    if len(gt) == 0:
        return np.zeros(0, dtype=bool)
    m = INTERIOR_MARGIN_FRAC * float(dnn)
    return (
        (gt[:, 0] >= m)
        & (gt[:, 0] < PATCH_SIZE - m)
        & (gt[:, 1] >= m)
        & (gt[:, 1] < PATCH_SIZE - m)
    )


def score_native(
    pred: np.ndarray,
    gt: np.ndarray,
    match_px: float,
    dnn: float,
) -> dict[str, float]:
    interior = interior_mask(gt, dnn)
    gt_i = gt[interior] if len(gt) else gt
    if len(pred):
        pred_i = pred[interior_mask(pred, dnn)]
    else:
        pred_i = pred
    n_gt = int(len(gt_i))
    n_pred = int(len(pred_i))
    pairs = greedy_match_indices(pred_i, gt_i, match_px)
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
        loc = np.linalg.norm(pred_i[p_idx] - gt_i[g_idx], axis=1)
        loc_mae = float(np.mean(loc))
        loc_med = float(np.median(loc))
    else:
        loc_mae = float("nan")
        loc_med = float("nan")
    return {
        "n_gt_interior": n_gt,
        "n_pred_interior": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "coverage": rec,
        "loc_mae_px": loc_mae,
        "loc_median_px": loc_med,
        "n_gt_all": int(len(gt)),
        "n_pred_all": int(len(pred)),
    }


def cache_file(seed: int, slug: str, method: str, sigma: float) -> Path:
    safe = method.replace("/", "_")
    return CACHE / f"s{seed}_{slug}_{safe}_sig{sigma:.1f}.npz"


def aggregate_patches(mets: list[dict[str, float]]) -> dict[str, float]:
    tp = int(sum(m["tp"] for m in mets))
    fp = int(sum(m["fp"] for m in mets))
    fn = int(sum(m["fn"] for m in mets))
    n_gt = int(sum(m["n_gt_interior"] for m in mets))
    n_pred = int(sum(m["n_pred_interior"] for m in mets))
    rec = (tp / n_gt) if n_gt else float("nan")
    if n_gt:
        prec = (tp / n_pred) if n_pred else 0.0
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    else:
        prec = float("nan")
        f1 = float("nan")
    loc = [m["loc_mae_px"] for m in mets if np.isfinite(m["loc_mae_px"])]
    loc_med = [m["loc_median_px"] for m in mets if np.isfinite(m["loc_median_px"])]
    populated = [m for m in mets if m["n_gt_interior"] > 0]
    f1_pop = [m["f1"] for m in populated if np.isfinite(m["f1"])]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt_interior": n_gt,
        "n_pred_interior": n_pred,
        "precision": prec,
        "recall": rec,
        "f1_micro": f1,
        "coverage": rec,
        "loc_mae_px": float(np.mean(loc)) if loc else float("nan"),
        "loc_median_px": float(np.median(loc_med)) if loc_med else float("nan"),
        "f1_patch_populated": float(np.mean(f1_pop)) if f1_pop else float("nan"),
        "n_patches": len(mets),
        "n_populated_patches": len(populated),
        "empty_interior_fraction": (
            (len(mets) - len(populated)) / len(mets) if mets else float("nan")
        ),
    }


def write_protocol(scale_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Equal-area training-derived scale normalization",
        "",
        "## Design",
        "Each independent native `Sm_7_0` test crop is the evaluation field of view.",
        "Native 1.0x inference uses that crop directly. Scale-corrected inference",
        "upsamples the same native crop, tiles the enlarged field, maps detections",
        "back to native coordinates and deduplicates overlaps.",
        "",
        "## Controlled quantities",
        "- Identical native image area",
        "- Identical interior reference sites",
        "- Common native-coordinate matching tolerance: 10% of `Sm_7_0` `d_NN(xy_COM)`",
        "- Shared native-resolution noise realizations across scale factors",
        "- Training-derived resampling estimated from training-parent FFT periods only",
        "",
        "## Training-derived factors",
    ]
    for r in scale_rows:
        lines.append(
            f"- seed {r['split_seed']}: {r['training_derived_scale']:.4f}x "
            f"(train FFT median {r['fft_train_median_px']:.3f} / Sm_7_0 {r['fft_sm70_px']:.3f})"
        )
    lines += [
        "",
        "These remain controlled resampling tests, not a validated microscope calibration.",
    ]
    (OUT / "protocol.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(rows: list[dict[str, Any]], scale_rows: list[dict[str, Any]], match_px: float, dnn: float, elapsed: float) -> None:
    def fmt(x: Any, nd: int = 4) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "NA"
        return f"{v:.{nd}f}" if np.isfinite(v) else "NA"

    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    lines = [
        "# Equal-area, training-derived scale normalization",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        f"Elapsed: {elapsed:.1f} s",
        "",
        "## Protocol controls",
        f"- Native `Sm_7_0` d_NN (`xy_COM`): **{dnn:.3f} px**",
        f"- Matching tolerance: **{match_px:.3f} px** (10% of native d_NN)",
        "- Interior margin: 0.5 d_NN from the native crop edge",
        "- Predictions mapped back to native coordinates before scoring",
        "",
        "## Training-derived scale",
        "",
        "| Seed | Train FFT median (px) | Sm_7_0 FFT (px) | Scale |",
        "|---|---:|---:|---:|",
    ]
    for r in scale_rows:
        lines.append(
            f"| {r['split_seed']} | {r['fft_train_median_px']:.3f} | {r['fft_sm70_px']:.3f} | "
            f"{r['training_derived_scale']:.4f} |"
        )
    for sigma in SIGMAS:
        lines += [
            "",
            f"## σ = {sigma:.1f}, mean across seeds 42 and 101",
            "",
            "| Model | " + " | ".join(methods) + " |",
            "|---|" + "|".join(["---:"] * len(methods)) + "|",
        ]
        for display, _ in MODELS:
            vals = []
            for method in methods:
                sel = [
                    float(r["f1_micro"])
                    for r in rows
                    if r["model"] == display and r["method"] == method and float(r["sigma"]) == sigma
                ]
                vals.append(fmt(float(np.mean(sel)) if sel else float("nan")))
            lines.append(f"| {display} | " + " | ".join(vals) + " |")
    # Persistence check
    persist = []
    for display, _ in MODELS:
        native = [
            float(r["f1_micro"])
            for r in rows
            if r["model"] == display and r["method"] == "native_1.0x" and float(r["sigma"]) == 0.0
        ]
        trained = [
            float(r["f1_micro"])
            for r in rows
            if r["model"] == display and str(r["method"]).startswith("training_") and float(r["sigma"]) == 0.0
        ]
        persist.append(
            (
                display,
                float(np.mean(native)) if native else float("nan"),
                float(np.mean(trained)) if trained else float("nan"),
            )
        )
    recovered = all(np.isfinite(t) and t > n + 0.2 for _, n, t in persist)
    lines += [
        "",
        "## Success criterion",
        (
            "Scale-normalization improvement persists under equal area, identical interior sites and a common native tolerance."
            if recovered
            else "Scale-normalization improvement does **not** uniformly persist once area, sites and tolerance are controlled. See the tables above."
        ),
        "",
        "These are controlled resampling tests, not a validated microscope calibration.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `training_derived_scale.csv`",
        "- `equal_area_eval.csv`",
    ]
    (OUT / "EQUAL_AREA_SCALE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(INDEPENDENT_SEEDS[:1] if args.smoke else INDEPENDENT_SEEDS)
    models = MODELS[:1] if args.smoke else list(MODELS)
    sigmas = SIGMAS[:1] if args.smoke else SIGMAS
    n_limit = 4 if args.smoke else None

    log(f"start device={device} smoke={args.smoke}")
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    scale_rows = training_derived_scales(raw, seeds)
    write_csv(OUT / "training_derived_scale.csv", scale_rows)
    write_protocol(scale_rows)
    scale_by_seed = {int(r["split_seed"]): float(r["training_derived_scale"]) for r in scale_rows}

    img70, _ = clean_image(raw[ANOMALOUS_PARENT]["main_image"])
    img70 = np.asarray(img70, dtype=np.float32)
    com70 = np.asarray(raw[ANOMALOUS_PARENT]["xy_COM"], dtype=np.float64)
    dnn = parent_dnn(com70)
    match_px = MATCH_FRAC * dnn
    log(f"Sm_7_0 d_NN={dnn:.3f} px; match={match_px:.3f} px")

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        split = load_or_build_split(raw, seed)
        idx70 = [i for i, p in enumerate(split["parents"]) if p == ANOMALOUS_PARENT]
        if n_limit is not None:
            idx70 = idx70[:n_limit]
        origins = [split["origins"][i] for i in idx70]
        gts = []
        natives = []
        for top, left in origins:
            natives.append(img70[top : top + PATCH_SIZE, left : left + PATCH_SIZE].copy())
            inside = (
                (com70[:, 0] >= top)
                & (com70[:, 0] < top + PATCH_SIZE)
                & (com70[:, 1] >= left)
                & (com70[:, 1] < left + PATCH_SIZE)
            )
            gts.append(com70[inside, :2] - np.array([top, left], dtype=np.float64))
        s_train = scale_by_seed[seed]
        methods = [
            ("native_1.0x", 1.0),
            ("fixed_2.0x", 2.0),
            (f"training_{s_train:.4f}x", s_train),
        ]
        log(f"s{seed}: {len(origins)} Sm_7_0 patches; methods={[m for m,_ in methods]}")
        for display, slug in models:
            ckpt = ckpt_path(REGIME, seed, slug)
            if not ckpt.is_file():
                log(f"WARN missing {ckpt}")
                continue
            need_model = args.smoke or any(
                not cache_file(seed, slug, method, sigma).is_file()
                for method, _ in methods
                for sigma in sigmas
            )
            model = None
            if need_model:
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
            for method, scale in methods:
                for sigma in sigmas:
                    cpath = cache_file(seed, slug, method, sigma)
                    cached = None
                    if cpath.is_file() and not args.smoke:
                        z = np.load(cpath, allow_pickle=True)
                        cached = [np.asarray(p, dtype=np.float64) for p in z["preds"]]
                        if len(cached) != len(natives):
                            cached = None
                    preds_store: list[np.ndarray] = []
                    mets = []
                    t_inf = time.time()
                    for j, native in enumerate(natives):
                        if cached is not None:
                            pred = cached[j]
                        else:
                            noise_key = NOISE_SEED + 1000 * idx70[j] + int(round(10 * sigma))
                            noisy = native_noise(native, sigma, noise_key)
                            if abs(scale - 1.0) < 1e-8:
                                pred = infer_native(model, zscore_clip(noisy), device)
                            else:
                                up, zy, zx = upsample_native(noisy, scale)
                                pred = infer_upsampled_tiled(
                                    model, up, zy, zx, device, args.batch_size
                                )
                        preds_store.append(np.asarray(pred, dtype=np.float64))
                        mets.append(score_native(pred, gts[j], match_px, dnn))
                    if cached is None and not args.smoke:
                        np.savez_compressed(cpath, preds=np.array(preds_store, dtype=object))
                    agg = aggregate_patches(mets)
                    rec = {
                        "split_seed": seed,
                        "model": display,
                        "slug": slug,
                        "method": method,
                        "scale_factor": scale,
                        "sigma": sigma,
                        "match_px_native": match_px,
                        "d_nn_native_px": dnn,
                        "equal_area": True,
                        **agg,
                    }
                    rows.append(rec)
                    log(
                        f"  s{seed} {display:20s} {method:22s} σ={sigma:.1f} "
                        f"F1={agg['f1_micro']:.4f} rec={agg['recall']:.4f} "
                        f"({time.time()-t_inf:.1f}s)"
                    )
            if model is not None:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(OUT / "equal_area_eval.csv", rows)
    elapsed = time.time() - t0
    write_report(rows, scale_rows, match_px, dnn, elapsed)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "device": str(device),
                "seeds": seeds,
                "sigmas": list(sigmas),
                "match_frac": MATCH_FRAC,
                "match_px_native": match_px,
                "equal_area": True,
                "training_derived_uses_annotations": False,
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
