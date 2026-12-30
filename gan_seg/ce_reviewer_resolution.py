"""Parent-holdout splits, matched-protocol training and shared evaluation routines.

Usage:
  python -m gan_seg.ce_reviewer_resolution --phase prepare   # build the three 9/2/3 splits
  python -m gan_seg.ce_reviewer_resolution --phase parent    # matched protocol (lr 2e-4, Adam)

The centroid-sensitivity and Pt/Fe routines are called by ce_reviewer_hpo_followup.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "results_communications_engineering" / "reviewer_resolution"
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
COM_PROC = ROOT / "data" / "processed" / "sm_bfo_com"
CKPT_BENCH = ROOT / "gan_seg" / "checkpoints_hpo_optimized"

MODELS_MAIN = [
    ("hybrid-nogan", "Hybrid-STEMSeg"),
    ("hybrid-notransformer", "Hybrid-NoTransformer"),
    ("unet", "UNet"),
    ("deeplabv3plus", "DeepLabV3+"),
    ("segformer", "SegFormer"),
]
SIGMAS = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
PARENT_SEEDS = [42, 101, 202]
PTFE_SEEDS = [42, 101, 202]
PTFE_KS = [0, 1, 3, 5, 10]


def log(msg: str) -> None:
    print(msg, flush=True)
    (RR / "logs").mkdir(parents=True, exist_ok=True)
    with (RR / "logs" / "orchestrator.log").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def task4_centroid_sensitivity() -> None:
    log("[Task4] centroid sensitivity")
    out = RR / "centroid_sensitivity"
    (out / "current_pipeline.md").write_text(
        """# Current centroid post-processing pipeline

## Mask-benchmark path (Hybrid / UNet / DeepLab / SegFormer on xy_COM)

1. Model outputs **logits** (no softmax; binary segmentation).
2. Binarize: `pred = (logits > 0.0)` ⇔ probability threshold ≈ 0.5 after sigmoid.
3. Connected components: `skimage.measure.label(mask > 0.5)` (default connectivity=2 in 2D).
4. No explicit min/max component size filter in `centroid_metrics`.
5. No morphological opening/closing/dilation/erosion in the primary F1 path.
6. No hole filling in the primary F1 path.
7. Centroid: `regionprops(...).centroid` (center of mass of each component).
8. Matching: greedy nearest-neighbor in `scipy.spatial.distance.cdist` order over predictions;
   each GT matched at most once; distance threshold default **6.0 pixels** (fixed px, not Å-scaled).
9. Unmatched predictions = FP; unmatched GT = FN.
10. Border: components touching border are kept.
11. Merged/split components: handled only implicitly via connected components + greedy match
    (no explicit split/merge repair).

Source: `gan_seg/eval_cross_domain.py::centroid_metrics`, `gan_seg/eval_noise_SOTA.py`.
""",
        encoding="utf-8",
    )

    import torch
    from gan_seg.dataset_preprocessed import ShardedPatchDataset
    from gan_seg.eval_noise_SOTA import load_benchmark_model
    from gan_seg.inference_centroid import seg_logits_from_model
    from skimage.measure import label, regionprops
    from scipy.spatial.distance import cdist

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(COM_PROC), split="val")
    n = min(300, len(ds))
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    tolerances = [2, 4, 6, 8, 10]
    conditions = [("clean", 0.0), ("gaussian", 0.6), ("gaussian", 1.0), ("gaussian", 1.5)]
    seed = 123

    thr_rows = []
    tol_rows = []

    def pred_cents_from_prob(prob: np.ndarray, t: float) -> np.ndarray:
        lbl = label(prob > t)
        return np.array([p.centroid for p in regionprops(lbl)])

    def metrics_from_cents(pred_c, gt_c, r):
        if len(pred_c) == 0 and len(gt_c) == 0:
            return 1.0, 1.0, 1.0, 0.0, 0
        if len(pred_c) == 0 or len(gt_c) == 0:
            return 0.0, 0.0, 0.0, float("nan"), len(pred_c)
        dists = cdist(pred_c, gt_c)
        matched_gt, matched_pred = set(), set()
        loc_errs = []
        tp = 0
        for p_idx in range(len(pred_c)):
            g_idx = int(np.argmin(dists[p_idx]))
            d = float(dists[p_idx, g_idx])
            if d <= r and g_idx not in matched_gt:
                matched_gt.add(g_idx)
                matched_pred.add(p_idx)
                tp += 1
                loc_errs.append(d)
        fp = len(pred_c) - len(matched_pred)
        fn = len(gt_c) - len(matched_gt)
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-6)
        return pr, rc, f1, float(np.mean(loc_errs)) if loc_errs else float("nan"), len(pred_c)

    for slug, display in MODELS_MAIN:
        ckpt = CKPT_BENCH / slug / "gan_seg_best.pt"
        if not ckpt.is_file():
            log(f"[Task4] missing ckpt {ckpt}")
            continue
        model = load_benchmark_model(slug, str(ckpt), device)
        for corr, sev in conditions:
            # cache probs for all patches once per condition
            probs = []
            gts = []
            for i in range(n):
                img, mask = ds[i]
                gt = mask[0].numpy()
                x = img.unsqueeze(0).to(device)
                if sev > 0:
                    g = torch.Generator(device=device)
                    g.manual_seed(seed + i)
                    x = x + torch.randn_like(x, generator=g) * sev
                with torch.no_grad():
                    logits = seg_logits_from_model(model, x)
                    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
                probs.append(prob)
                gts.append(gt)

            # threshold grid at default match 6
            for t in thresholds:
                prs, rcs, f1s, locs, npred = [], [], [], [], []
                for prob, gt in zip(probs, gts):
                    gt_c = pred_cents_from_prob(gt, 0.5)
                    pred_c = pred_cents_from_prob(prob, t)
                    pr, rc, f1, loc, np_ = metrics_from_cents(pred_c, gt_c, 6.0)
                    prs.append(pr); rcs.append(rc); f1s.append(f1); npred.append(np_)
                    if not math.isnan(loc):
                        locs.append(loc)
                thr_rows.append(
                    {
                        "model": display,
                        "condition": f"{corr}_{sev}" if sev else "clean",
                        "prob_threshold": t,
                        "match_px": 6.0,
                        "centroid_f1": float(np.mean(f1s)),
                        "precision": float(np.mean(prs)),
                        "recall": float(np.mean(rcs)),
                        "mean_localization_error_px": float(np.mean(locs)) if locs else float("nan"),
                        "mean_pred_centroid_count": float(np.mean(npred)),
                        "n_patches": n,
                    }
                )

            # tolerance grid at default prob thr 0.5
            for r in tolerances:
                prs, rcs, f1s, locs, npred = [], [], [], [], []
                for prob, gt in zip(probs, gts):
                    gt_c = pred_cents_from_prob(gt, 0.5)
                    pred_c = pred_cents_from_prob(prob, 0.5)
                    pr, rc, f1, loc, np_ = metrics_from_cents(pred_c, gt_c, float(r))
                    prs.append(pr); rcs.append(rc); f1s.append(f1); npred.append(np_)
                    if not math.isnan(loc):
                        locs.append(loc)
                tol_rows.append(
                    {
                        "model": display,
                        "condition": f"{corr}_{sev}" if sev else "clean",
                        "prob_threshold": 0.5,
                        "match_px": r,
                        "centroid_f1": float(np.mean(f1s)),
                        "precision": float(np.mean(prs)),
                        "recall": float(np.mean(rcs)),
                        "mean_localization_error_px": float(np.mean(locs)) if locs else float("nan"),
                        "mean_pred_centroid_count": float(np.mean(npred)),
                        "n_patches": n,
                    }
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"[Task4] finished model {display}")

    write_csv(out / "threshold_grid.csv", thr_rows)
    write_csv(out / "tolerance_grid.csv", tol_rows)

    # ranking stability at match=6, thr=0.5
    rank_rows = []
    for cond in ["clean", "gaussian_0.6", "gaussian_1.0", "gaussian_1.5"]:
        subset = [r for r in thr_rows if r["condition"] == cond and abs(r["prob_threshold"] - 0.5) < 1e-9]
        order = sorted(subset, key=lambda r: -r["centroid_f1"])
        rank_rows.append(
            {
                "condition": cond,
                "prob_threshold": 0.5,
                "match_px": 6,
                "ranking": " > ".join(r["model"] for r in order),
                "f1_values": ";".join(f"{r['model']}={r['centroid_f1']:.4f}" for r in order),
            }
        )
    # check reversals across thresholds at σ=1.0
    for t in thresholds:
        subset = [r for r in thr_rows if r["condition"] == "gaussian_1.0" and abs(r["prob_threshold"] - t) < 1e-9]
        order = sorted(subset, key=lambda r: -r["centroid_f1"])
        rank_rows.append(
            {
                "condition": "gaussian_1.0",
                "prob_threshold": t,
                "match_px": 6,
                "ranking": " > ".join(r["model"] for r in order),
                "f1_values": ";".join(f"{r['model']}={r['centroid_f1']:.4f}" for r in order),
            }
        )
    for rpx in tolerances:
        subset = [r for r in tol_rows if r["condition"] == "gaussian_1.0" and r["match_px"] == rpx]
        order = sorted(subset, key=lambda r: -r["centroid_f1"])
        rank_rows.append(
            {
                "condition": "gaussian_1.0",
                "prob_threshold": 0.5,
                "match_px": rpx,
                "ranking": " > ".join(r["model"] for r in order),
                "f1_values": ";".join(f"{r['model']}={r['centroid_f1']:.4f}" for r in order),
            }
        )
    write_csv(out / "ranking_stability.csv", rank_rows)

    ranks_at_default = [r["ranking"] for r in rank_rows if r["condition"] == "gaussian_1.0"]
    unique_ranks = sorted(set(ranks_at_default))
    (out / "sensitivity_report.md").write_text(
        f"""# Centroid threshold / tolerance sensitivity

## Pipeline
See `current_pipeline.md`. Sensitivity uses **probability** thresholds on sigmoid(logits)
(default operating point ≈ 0.5), and match radii in pixels.

## Ranking stability (Gaussian σ=1.0)

Unique rankings observed across threshold/tolerance grid:
{chr(10).join('- ' + r for r in unique_ranks)}

Qualitative stability: {"STABLE (single ranking)" if len(unique_ranks) <= 1 else "RANKING CHANGES under some settings — see ranking_stability.csv"}.

## Notes
- Evaluation: all 300 `sm_bfo_com` val patches; seed 123 for noise.
""",
        encoding="utf-8",
    )
    log("[Task4] done")


def task5_ptfe_heldout() -> None:
    log("[Task5] Pt/Fe held-out protocol")
    out = RR / "ptfe_heldout"
    from gan_seg.jacs_data import discover_pairs, DEFAULT_JACS_EXTRACTED

    pairs = discover_pairs(DEFAULT_JACS_EXTRACTED)
    n = len(pairs)
    if n == 0:
        raise SystemExit("No Pt/Fe frames found. Run scripts/download_jacs_single_atom_tem_dataset.py first.")
    n_pt = sum(1 for p in pairs if p["category"] == "Pt")
    n_fe = sum(1 for p in pairs if p["category"] == "Fe")

    # Fixed held-out test set: first 20% of a seed-42 permutation.
    rng = np.random.default_rng(42)
    order = rng.permutation(n).tolist()
    n_test = max(5, int(round(0.2 * n)))
    test_idx = order[:n_test]
    pool_idx = order[n_test:]
    max_k = 10
    if len(pool_idx) < max_k + 2:
        max_k = max(0, len(pool_idx) - 2)
        (out / "HELDOUT_TEST_NOT_FEASIBLE.md").write_text(
            f"Partial constraint: pool size {len(pool_idx)} limits max K to {max_k}.\n",
            encoding="utf-8",
        )

    test_ids = [pairs[i]["id"] for i in test_idx]
    pool_ids = [pairs[i]["id"] for i in pool_idx]
    write_csv(
        out / "split_manifest.csv",
        [
            {
                "n_total": n,
                "n_pt": n_pt,
                "n_fe": n_fe,
                "n_test": len(test_idx),
                "n_pool": len(pool_idx),
                "test_ids": ",".join(test_ids),
                "pool_ids": ",".join(pool_ids),
                "split_seed": 42,
                "max_k": max_k,
            }
        ],
    )

    (out / "protocol.md").write_text(
        f"""# Pt/Fe held-out test protocol

- Total labeled frames: **{n}** (Pt={n_pt}, Fe={n_fe})
- Fixed test set (seed 42 permutation, first {len(test_idx)}): {test_ids}
- Adaptation/validation pool: remaining {len(pool_idx)} frames
- For each seed and K: sample K adaptation frames from **pool only**;
  remaining pool frames = validation for checkpoint selection;
  **test set never used** until final reporting.
- K ∈ {PTFE_KS} (capped by max_k={max_k})
- Seeds: {PTFE_SEEDS}
- Init: `{CKPT_BENCH.relative_to(ROOT)}`
- Adaptation: Adam lr 1e-4, up to 40 epochs, patience 10, batch size 1, best validation F1
- Checkpoints: `{(RR / "checkpoints_ptfe_heldout").relative_to(ROOT)}`
""",
        encoding="utf-8",
    )

    _run_ptfe_grid(pairs, test_idx, pool_idx, max_k)
    log("[Task5] done")


def _run_ptfe_grid(pairs, test_idx, pool_idx, max_k: int) -> None:
    import torch
    import tifffile
    from gan_seg.jacs_data import crop_div8, load_csv_coords_yx, normalize_patch2d
    from gan_seg.dataset_patches import build_atom_mask_from_com
    from gan_seg.eval_cross_domain import centroid_metrics, iou_np
    from gan_seg.losses import CombinedSegLoss
    from gan_seg.train_benchmark import get_model
    from gan_seg.train_jacs_fewshot import load_pretrained, set_batchnorm_eval

    out = RR / "ptfe_heldout"
    ckpt_root = RR / "checkpoints_ptfe_heldout"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    match_px = 6.0
    mask_sigma = 3.0
    per_seed = []

    def load_rec(rec):
        img = tifffile.imread(rec["image"])
        if img.ndim != 2:
            img = np.squeeze(img)
        img = np.asarray(img, dtype=np.float32)
        coords = load_csv_coords_yx(Path(rec["csv"]))
        img_c, coords_c = crop_div8(img, coords)
        x = torch.from_numpy(normalize_patch2d(img_c)).unsqueeze(0)  # (1,1,H,W)
        m = build_atom_mask_from_com(img_c.shape[0], img_c.shape[1], coords_c, 0, 0, mask_sigma)
        y = torch.from_numpy(m.astype(np.float32)[None, None, ...])  # (1,1,H,W)
        return x, y, m

    @torch.no_grad()
    def eval_indices(model, indices):
        model.eval()
        f1s, ious, prs, rcs = [], [], [], []
        for i in indices:
            x, y, gt = load_rec(pairs[i])
            x = x.to(device)
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            pred = (logits > 0).float()[0, 0].cpu().numpy()
            pr, rc, f1 = centroid_metrics(pred, gt, match_px)
            f1s.append(f1); ious.append(iou_np(pred, gt)); prs.append(pr); rcs.append(rc)
        return float(np.mean(f1s)), float(np.mean(ious)), float(np.mean(prs)), float(np.mean(rcs))

    models = [("hybrid-nogan", "Hybrid-STEMSeg"), ("unet", "UNet"), ("deeplabv3plus", "DeepLabV3+"), ("segformer", "SegFormer")]
    ks = [k for k in PTFE_KS if k <= max_k]

    for slug, display in models:
        init = CKPT_BENCH / slug / "gan_seg_best.pt"
        if not init.is_file():
            log(f"[Task5] skip missing {init}")
            continue
        for seed in PTFE_SEEDS:
            for k in ks:
                tag = f"{slug}_k{k}_s{seed}"
                save_dir = ckpt_root / tag
                save_dir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(seed)
                pool = list(pool_idx)
                rng.shuffle(pool)
                if k == 0:
                    train_i, val_i = [], pool
                else:
                    if len(pool) < k + 1:
                        log(f"[Task5] skip {tag}: pool too small")
                        continue
                    train_i = pool[:k]
                    val_i = pool[k:]
                model = get_model(slug, device)
                load_pretrained(model, init, device, strict=False)
                if k > 0:
                    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
                    crit = CombinedSegLoss(pos_weight=18.0, dice_weight=0.5)
                    best_val = -1.0
                    best_state = None
                    patience, bad = 10, 0
                    for epoch in range(40):
                        model.train()
                        if slug == "deeplabv3plus":
                            set_batchnorm_eval(model)
                        rng.shuffle(train_i)
                        for ti in train_i:
                            x, y, _ = load_rec(pairs[ti])
                            x, y = x.to(device), y.to(device)
                            opt.zero_grad(set_to_none=True)
                            logits = model(x)
                            if isinstance(logits, (tuple, list)):
                                logits = logits[0]
                            loss = crit(logits, y)
                            loss.backward()
                            opt.step()
                        vf1, *_ = eval_indices(model, val_i)
                        if vf1 > best_val:
                            best_val = vf1
                            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
                            bad = 0
                        else:
                            bad += 1
                            if bad >= patience:
                                break
                    if best_state is not None:
                        model.load_state_dict(best_state)
                    torch.save({"G": model.state_dict(), "tag": tag, "init_ckpt": str(init.relative_to(ROOT) if init.is_relative_to(ROOT) else init)}, save_dir / "gan_seg_best.pt")
                tf1, tiou, tpr, trc = eval_indices(model, test_idx)
                row = {
                    "model": display,
                    "slug": slug,
                    "K": k,
                    "seed": seed,
                    "test_f1": tf1,
                    "test_iou": tiou,
                    "test_precision": tpr,
                    "test_recall": trc,
                    "n_train": len(train_i),
                    "n_val": len(val_i),
                    "n_test": len(test_idx),
                }
                per_seed.append(row)
                log(f"[Task5] {tag} testF1={tf1:.4f}")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    write_csv(out / "per_seed_results.csv", per_seed)
    # summary
    summary = []
    for display in ["Hybrid-STEMSeg", "UNet", "DeepLabV3+", "SegFormer"]:
        for k in ks:
            sub = [r for r in per_seed if r["model"] == display and r["K"] == k]
            if not sub:
                continue
            summary.append(
                {
                    "model": display,
                    "K": k,
                    "n_seeds": len(sub),
                    "test_f1_mean": float(np.mean([r["test_f1"] for r in sub])),
                    "test_f1_std": float(np.std([r["test_f1"] for r in sub])),
                    "test_iou_mean": float(np.mean([r["test_iou"] for r in sub])),
                    "test_iou_std": float(np.std([r["test_iou"] for r in sub])),
                }
            )
    write_csv(out / "summary.csv", summary)


def _preprocess_tvt(out_root: Path, train_keys, val_keys, test_keys, seed: int) -> None:
    """Write train/val/test shards for one parent-disjoint split."""
    from gan_seg.preprocess_dataset import clean_image, sample_patch, write_shards

    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    ps, sigma = 256, 3.0
    out_root.mkdir(parents=True, exist_ok=True)

    def collect(keys, n_per, rng):
        patches = []
        for k in keys:
            img, _ = clean_image(raw[k]["main_image"])
            com = np.asarray(raw[k]["xy_COM"], dtype=np.float64)
            for _ in range(n_per):
                patches.append(sample_patch(img, com, ps, sigma, rng))
        return patches

    tr = collect(train_keys, 400, np.random.default_rng(seed + 1))
    va = collect(val_keys, 100, np.random.default_rng(seed + 2))
    te = collect(test_keys, 100, np.random.default_rng(seed + 3))
    tr_s, tr_c = write_shards(out_root, "train", tr, 500)
    va_s, va_c = write_shards(out_root, "val", va, 500)
    te_s, te_c = write_shards(out_root, "test", te, 500)
    man = {
        "version": 1,
        "source": SMBFO_SRC.name,
        "patch_size": ps,
        "sigma": sigma,
        "seed": seed,
        "split_strategy": "parent_disjoint_train_val_test_reviewer_resolution",
        "train_keys": train_keys,
        "val_keys": val_keys,
        "test_keys": test_keys,
        "patches_per_key_train": 400,
        "patches_per_key_val": 100,
        "patches_per_key_test": 100,
        "splits": {
            "train": {"shards": tr_s, "counts": tr_c},
            "val": {"shards": va_s, "counts": va_c},
            "test": {"shards": te_s, "counts": te_c},
        },
        "total_train": len(tr),
        "total_val": len(va),
        "total_test": len(te),
    }
    (out_root / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


def task1_parent_holdout(prepare_only: bool = False) -> None:
    log("[Task1] parent-level independent Sm-BFO evaluation")
    out = RR / "parent_holdout"
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    keys = sorted(raw.keys())
    assert len(keys) == 14

    split_rows = []
    for seed in PARENT_SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(keys).tolist()
        # 9 train / 2 val / 3 test
        test_keys = sorted(order[:3])
        val_keys = sorted(order[3:5])
        train_keys = sorted(order[5:])
        assert len(train_keys) == 9 and len(val_keys) == 2 and len(test_keys) == 3
        assert not (set(train_keys) & set(val_keys) or set(train_keys) & set(test_keys) or set(val_keys) & set(test_keys))
        assert len(set(train_keys) | set(val_keys) | set(test_keys)) == 14
        split_rows.append(
            {
                "split_seed": seed,
                "n_train": 9,
                "n_val": 2,
                "n_test": 3,
                "train_keys": ",".join(train_keys),
                "val_keys": ",".join(val_keys),
                "test_keys": ",".join(test_keys),
            }
        )
        data_root = RR / "data_parent_holdout" / f"split_s{seed}"
        if not (data_root / "manifest.json").exists():
            log(f"[Task1] preprocessing split seed={seed}")
            _preprocess_tvt(data_root, train_keys, val_keys, test_keys, seed)
        else:
            log(f"[Task1] reuse existing processed {data_root.relative_to(ROOT)}")
    write_csv(out / "split_manifest.csv", split_rows)

    (out / "protocol.md").write_text(
        f"""# Independent parent-held-out Sm-BFO protocol

- Parents: 14; split = **9 train / 2 val / 3 test** (parent-disjoint)
- Repeated splits: seeds {PARENT_SEEDS}
- Checkpoint selection: **validation parents only** (best val loss)
- Test parents: never used for training, early stopping, or hyperparameter choices
- Matched protocol: Adam, lr 2e-4, weight decay 1e-4, pos_weight 18, epochs 100, patience 15, batch 8
- Patches/key: train 400, val 100, test 100
- Models: Hybrid-STEMSeg, Hybrid-NoTransformer, UNet, DeepLabV3+, SegFormer
- Checkpoints: `reviewer_resolution/checkpoints_parent_holdout/` only
""",
        encoding="utf-8",
    )

    if prepare_only:
        return

    from gan_seg.experiment_io import mask_train_resume_state

    def _mask_training_complete(save_dir: Path, max_epochs: int = 100, patience: int = 15) -> bool:
        """True only if best ckpt exists and early-stop / max-epoch criteria were met."""
        best = save_dir / "gan_seg_best.pt"
        log_path = save_dir / "train_log.jsonl"
        if not best.is_file() or not log_path.is_file():
            return False
        start_epoch, _, epochs_no_improve = mask_train_resume_state(log_path)
        return start_epoch >= max_epochs or epochs_no_improve >= patience

    per_split = []
    per_parent = []
    for seed in PARENT_SEEDS:
        data_root = RR / "data_parent_holdout" / f"split_s{seed}"
        for slug, display in MODELS_MAIN:
            save_dir = RR / "checkpoints_parent_holdout" / f"s{seed}_{slug}"
            best = save_dir / "gan_seg_best.pt"
            last = save_dir / "gan_seg_last.pt"
            if _mask_training_complete(save_dir):
                log(f"[Task1] reuse ckpt {best}")
            else:
                log(f"[Task1] training {display} seed={seed}")
                cmd = [
                    sys.executable, "-m", "gan_seg.train_benchmark",
                    "--model", slug,
                    "--label-semantics", "xy_COM",
                    "--processed", str(data_root),
                    "--save", str(save_dir),
                    "--epochs", "100",
                    "--patience", "15",
                    "--lr", "2e-4",
                    "--batch", "8",
                    "--seed", str(seed),
                    "--num-workers", "2",
                ]
                if last.is_file():
                    cmd.extend(["--resume", "last"])
                    log(f"[Task1] resuming from {last}")
                subprocess.run(cmd, check=True, cwd=str(ROOT))
            # evaluate on test
            rows = _eval_holdout_model(slug, best, data_root, seed, display)
            per_split.extend(rows["per_split"])
            per_parent.extend(rows["per_parent"])

    write_csv(out / "per_split_results.csv", per_split)
    write_csv(out / "per_parent_results.csv", per_parent)
    # summary mean±SD across splits
    summary = []
    for _, display in MODELS_MAIN:
        for sig in SIGMAS:
            sub = [r for r in per_split if r["model"] == display and abs(float(r["sigma"]) - sig) < 1e-9]
            if not sub:
                continue
            summary.append(
                {
                    "model": display,
                    "sigma": sig,
                    "n_splits": len(sub),
                    "centroid_f1_mean": float(np.mean([r["centroid_f1"] for r in sub])),
                    "centroid_f1_std": float(np.std([r["centroid_f1"] for r in sub])),
                    "iou_mean": float(np.mean([r["iou"] for r in sub])),
                    "iou_std": float(np.std([r["iou"] for r in sub])),
                }
            )
    write_csv(out / "summary.csv", summary)
    log("[Task1] done")


def _eval_holdout_model(slug, ckpt, data_root, seed, display):
    import torch
    from gan_seg.dataset_preprocessed import ShardedPatchDataset
    from gan_seg.eval_noise_SOTA import load_benchmark_model
    from gan_seg.eval_cross_domain import centroid_metrics, iou_np
    from gan_seg.inference_centroid import seg_logits_from_model
    from gan_seg.geometry_metrics import greedy_match_distances, nn_spacing_errors_matched
    from skimage.measure import label, regionprops

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_benchmark_model(slug, str(ckpt), device)
    ds = ShardedPatchDataset(str(data_root), split="test")
    man = json.loads((data_root / "manifest.json").read_text())
    test_keys = man["test_keys"]
    n = len(ds)
    per_parent_acc = defaultdict(lambda: defaultdict(list))
    split_rows = []
    parent_rows = []
    eval_seed = 123

    def cents(m):
        return np.array([p.centroid for p in regionprops(label(m > 0.5))])

    for sig in SIGMAS:
        f1s, ious, prs, rcs, cerrs, nerrs = [], [], [], [], [], []
        for i in range(n):
            parent = test_keys[i // 100]
            img, mask = ds[i]
            gt = mask[0].numpy()
            x = img.unsqueeze(0).to(device)
            if sig > 0:
                g = torch.Generator(device=device)
                g.manual_seed(eval_seed + i)
                x = x + torch.randn_like(x, generator=g) * sig
            with torch.no_grad():
                logits = seg_logits_from_model(model, x)
                pred = (logits > 0).float()[0, 0].cpu().numpy()
            pr, rc, f1 = centroid_metrics(pred, gt, 6.0)
            iou = iou_np(pred, gt)
            pc, gc = cents(pred), cents(gt)
            if len(pc) and len(gc):
                loc, *_ = greedy_match_distances(pc, gc, 6.0)
                nn = nn_spacing_errors_matched(pc, gc, 6.0)
                ce = float(np.mean(loc)) if len(loc) else float("nan")
                ne = float(np.mean(nn)) if len(nn) else float("nan")
            else:
                ce, ne = float("nan"), float("nan")
            f1s.append(f1); ious.append(iou); prs.append(pr); rcs.append(rc)
            if not math.isnan(ce):
                cerrs.append(ce)
            if not math.isnan(ne):
                nerrs.append(ne)
            per_parent_acc[(parent, sig)]["f1"].append(f1)
        split_rows.append(
            {
                "model": display,
                "split_seed": seed,
                "sigma": sig,
                "centroid_f1": float(np.mean(f1s)),
                "iou": float(np.mean(ious)),
                "precision": float(np.mean(prs)),
                "recall": float(np.mean(rcs)),
                "mean_centroid_error": float(np.mean(cerrs)) if cerrs else float("nan"),
                "mean_nn_spacing_error": float(np.mean(nerrs)) if nerrs else float("nan"),
                "n_test_patches": n,
            }
        )
    for (parent, sig), d in per_parent_acc.items():
        parent_rows.append(
            {
                "model": display,
                "split_seed": seed,
                "test_parent": parent,
                "sigma": sig,
                "centroid_f1": float(np.mean(d["f1"])),
                "n_patches": len(d["f1"]),
            }
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"per_split": split_rows, "per_parent": parent_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="prepare", choices=["prepare", "parent"])
    args = ap.parse_args()
    (RR / "parent_holdout").mkdir(parents=True, exist_ok=True)
    task1_parent_holdout(prepare_only=args.phase == "prepare")


if __name__ == "__main__":
    main()
