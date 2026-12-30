"""Independent parent-holdout evaluation of the individual-column target.

This runner trains three representative models on the
independent parent partitions and evaluates the `xy_atms` individual-column
target on held-out test parents:

  - Hybrid-STEMSeg
  - SegFormer
  - U-Net

Matched predictions are grouped by the archived chemical identity of the
reference site (`xy_atms` class 1 = Bi/Sm A-site, class 0 = Fe B-site).
No chemical-classification head is trained. Recall and localization error
are reported separately for the brighter Bi/Sm columns and the weaker Fe
columns, including under Gaussian noise.

Writes:
  data shards: results_communications_engineering/hpo_optimized/reviewer_followup/
               individual_column_parent_holdout/data/split_s<seed>/
  checkpoints: gan_seg/checkpoints_individual_column_parent_holdout/s<seed>/<slug>/
  results:     .../reviewer_followup/individual_column_parent_holdout/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


import numpy as np
import torch

from gan_seg.ce_recalc_structural_errors import coverage_flag
from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.experiment_io import mask_train_resume_state
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.preprocess_dataset import clean_image, sample_patch, write_shards
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
SMBFO_SRC = ROOT / "data" / "SmBFO_composition_series.npy"
RR = ROOT / "results_communications_engineering" / "reviewer_resolution"
COM_DATA = RR / "data_parent_holdout"
FOLLOWUP = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP / "individual_column_parent_holdout"
DATA_ROOT = OUT / "data"
CKPT_ROOT = ROOT / "gan_seg" / "checkpoints_individual_column_parent_holdout"
CACHE = OUT / "eval_cache"
TRAIN_LOGS = FOLLOWUP / "logs" / "individual_column_trials"

PARENT_SEEDS = (42, 101, 202)
MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan", 2e-4, "adam"),
    ("UNet", "unet", 2e-4, "adam"),
    ("SegFormer", "segformer", 2e-4, "adamw"),
]
CONDITIONS = [
    ("clean", "clean", 0.0, "Clean"),
    ("gaussian_0.3", "gaussian", 0.3, "Mild"),
    ("gaussian_0.6", "gaussian", 0.6, "Moderate"),
    ("gaussian_1.0", "gaussian", 1.0, "High"),
    ("gaussian_1.5", "gaussian", 1.5, "Severe"),
    ("gaussian_2.0", "gaussian", 2.0, "Extreme"),
]
PATCH_SIZE = 256
MASK_SIGMA = 3.0
MATCH_PX = 6.0
MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 8
WEIGHT_DECAY = 1e-4
LAMBDA_DICE = 0.5
NUM_WORKERS = 2
NOISE_SEED = 42
ANOMALOUS_PARENT = "Sm_7_0"
CLASS_FE = 0
CLASS_BIS = 1


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ind_col {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def ckpt_dir(seed: int, slug: str) -> Path:
    return CKPT_ROOT / f"s{seed}" / slug


def is_run_complete(save_dir: Path, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> bool:
    best = save_dir / "gan_seg_best.pt"
    log_path = save_dir / "train_log.jsonl"
    if not best.is_file() or not log_path.is_file():
        return False
    start_epoch, _, epochs_no_improve = mask_train_resume_state(log_path)
    return start_epoch >= max_epochs or epochs_no_improve >= patience


def write_protocol(pos_weights: dict[int, float]) -> None:
    pw_txt = ", ".join(f"s{s}={pos_weights[s]:.3f}" for s in sorted(pos_weights))
    text = f"""# Independent individual-column evaluation

## Goal
Train Hybrid-STEMSeg, SegFormer and U-Net on the existing parent-disjoint
9/2/3 splits and evaluate the individual-column (`xy_atms`) target on
held-out test parents.

## Data
- Parent partitions: the existing `data_parent_holdout` keys for seeds 42, 101, 202
- Crop RNG: identical to `_preprocess_tvt` (`seed+1/2/3`), so image patches match
  the `xy_COM` parent-holdout shards
- Masks: Gaussian disks (`sigma={MASK_SIGMA}`, threshold 0.25) stamped on
  archived `xy_atms[:, :2]` (A- and B-site columns merged)
- Evaluation coordinates: raw `xy_atms` mapped into each test patch, not
  mask centroids (mask centroids merge on `Sm_7_0`)

## Training
- Models: Hybrid-STEMSeg, U-Net, SegFormer
- Recipe: matched parent-holdout baseline (`lr=2e-4`; Adam for Hybrid/U-Net,
  AdamW for SegFormer)
- `pos_weight` is class-balanced from each split's train `neg/pos` ratio
  ({pw_txt})
- Max epochs `{MAX_EPOCHS}`, patience `{PATIENCE}`, batch `{BATCH_SIZE}`
- Test parents are never used for training or early stopping

## Metrics
- Aggregate individual-column F1, precision, recall, median localization error
- Parent F1 is the pooled site-level F1 on that parent. A parent with
  reference columns and zero predictions is scored F1 = 0 and precision = 0;
  it is kept in the across-parent mean.
- `f1_mean` is the unweighted mean of parent F1 values. `f1_micro_pooled`
  pools TP/FP/FN over all selected parents.
- Localization medians are conditional on at least one match. Imputed
  localization (`loc_imputed_6px`) charges unmatched columns 6 px.
- Sublattice recall and localization for Bi/Sm (`class 1`) and Fe (`class 0`)
- Predictions are matched to all reference columns; identity is taken from
  the matched reference site
- Headline summaries exclude `Sm_7_0`, where `sigma=3` disks overlap
- Match tolerance: `{MATCH_PX}` px

This evaluation does not train a chemical classifier.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def preprocess_split(raw: dict[str, Any], seed: int) -> dict[str, Any]:
    com_man_path = COM_DATA / f"split_s{seed}" / "manifest.json"
    if not com_man_path.is_file():
        raise FileNotFoundError(com_man_path)
    com_man = json.loads(com_man_path.read_text(encoding="utf-8"))
    train_keys = list(com_man["train_keys"])
    val_keys = list(com_man["val_keys"])
    test_keys = list(com_man["test_keys"])
    out_root = DATA_ROOT / f"split_s{seed}"
    man_path = out_root / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        ok = True
        for sp in ("train", "val", "test"):
            for rel in man["splits"][sp]["shards"]:
                if not (out_root / rel).is_file():
                    ok = False
        if ok:
            log(f"Reuse existing xy_atms shards for split_s{seed}")
            return man

    log(f"Preprocessing xy_atms parent-holdout shards for split_s{seed}")
    out_root.mkdir(parents=True, exist_ok=True)

    def collect(keys: list[str], n_per: int, rng: np.random.Generator):
        patches = []
        for k in keys:
            img, _ = clean_image(raw[k]["main_image"])
            atms = np.asarray(raw[k]["xy_atms"], dtype=np.float64)[:, :2]
            for _ in range(n_per):
                patches.append(sample_patch(img, atms, PATCH_SIZE, MASK_SIGMA, rng))
        return patches

    tr = collect(train_keys, int(com_man["patches_per_key_train"]), np.random.default_rng(seed + 1))
    va = collect(val_keys, int(com_man["patches_per_key_val"]), np.random.default_rng(seed + 2))
    te = collect(test_keys, int(com_man["patches_per_key_test"]), np.random.default_rng(seed + 3))
    tr_s, tr_c = write_shards(out_root, "train", tr, 500)
    va_s, va_c = write_shards(out_root, "val", va, 500)
    te_s, te_c = write_shards(out_root, "test", te, 500)
    man = {
        "version": 1,
        "source": SMBFO_SRC.name,
        "label_semantics": "xy_atms",
        "patch_size": PATCH_SIZE,
        "sigma": MASK_SIGMA,
        "seed": seed,
        "split_strategy": "parent_disjoint_train_val_test_individual_column",
        "parent_keys_source": str(com_man_path.relative_to(ROOT)),
        "train_keys": train_keys,
        "val_keys": val_keys,
        "test_keys": test_keys,
        "patches_per_key_train": int(com_man["patches_per_key_train"]),
        "patches_per_key_val": int(com_man["patches_per_key_val"]),
        "patches_per_key_test": int(com_man["patches_per_key_test"]),
        "splits": {
            "train": {"shards": tr_s, "counts": tr_c},
            "val": {"shards": va_s, "counts": va_c},
            "test": {"shards": te_s, "counts": te_c},
        },
        "total_train": len(tr),
        "total_val": len(va),
        "total_test": len(te),
    }
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def verify_images_match_com(seed: int, n_check: int = 32) -> dict[str, Any]:
    atm = ShardedPatchDataset(str(DATA_ROOT / f"split_s{seed}"), split="test", preload=False)
    com = ShardedPatchDataset(str(COM_DATA / f"split_s{seed}"), split="test", preload=False)
    n = min(n_check, len(atm), len(com))
    max_diff = 0.0
    n_mismatch = 0
    for i in range(n):
        xa, _ = atm[i]
        xc, _ = com[i]
        d = float(np.max(np.abs(xa.numpy() - xc.numpy())))
        max_diff = max(max_diff, d)
        if d > 1e-5:
            n_mismatch += 1
    return {
        "seed": seed,
        "n_checked": n,
        "n_image_mismatch": n_mismatch,
        "max_image_absdiff": max_diff,
        "ok": n_mismatch == 0,
    }


def train_pos_weight(seed: int) -> dict[str, float]:
    ds = ShardedPatchDataset(str(DATA_ROOT / f"split_s{seed}"), split="train")
    fg = 0.0
    tot = 0.0
    for i in range(len(ds)):
        _, mask = ds[i]
        m = mask.numpy()
        fg += float(m.sum())
        tot += float(m.size)
    bg = tot - fg
    pw = bg / max(fg, 1.0)
    return {
        "seed": seed,
        "n_train": len(ds),
        "fg_fraction": fg / max(tot, 1.0),
        "neg_pos": pw,
        "pos_weight": pw,
    }


def replay_origins(
    raw: dict[str, Any], keys: list[str], seed: int, n_per: int, split: str
) -> list[dict[str, Any]]:
    offset = {"train": 1, "val": 2, "test": 3}[split]
    rng = np.random.default_rng(seed + offset)
    rows: list[dict[str, Any]] = []
    for key in keys:
        img, _ = clean_image(raw[key]["main_image"])
        atms = np.asarray(raw[key]["xy_atms"], dtype=np.float64)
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
            inside = (
                (atms[:, 0] >= top)
                & (atms[:, 0] < top + PATCH_SIZE)
                & (atms[:, 1] >= left)
                & (atms[:, 1] < left + PATCH_SIZE)
            )
            pts = atms[inside]
            yx = np.stack([pts[:, 0] - top, pts[:, 1] - left], axis=1) if len(pts) else np.zeros((0, 2))
            cls = pts[:, 2].astype(np.int32) if len(pts) else np.zeros((0,), dtype=np.int32)
            rows.append(
                {
                    "parent": key,
                    "local_index": local_i,
                    "top": top,
                    "left": left,
                    "gt_yx": yx.astype(np.float64),
                    "gt_cls": cls,
                    "atms_full": atms,
                    "img": img,
                }
            )
    return rows


def verify_test_reconstruction(raw: dict[str, Any], seed: int, origin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ds = ShardedPatchDataset(str(DATA_ROOT / f"split_s{seed}"), split="test")
    n_img = n_mask = 0
    max_img = max_mask = 0.0
    n = min(len(ds), len(origin_rows))
    for i in range(n):
        rec = origin_rows[i]
        img = rec["img"]
        top, left = rec["top"], rec["left"]
        patch = img[top : top + PATCH_SIZE, left : left + PATCH_SIZE].copy()
        p = patch[np.newaxis, ...]
        mu, sd = float(p.mean()), float(p.std()) + 1e-6
        p = np.clip(((p - mu) / sd).astype(np.float32), -6.0, 6.0)
        mask = build_atom_mask_from_com(
            PATCH_SIZE, PATCH_SIZE, rec["atms_full"][:, :2], top, left, MASK_SIGMA
        )
        x, y = ds[i]
        di = float(np.max(np.abs(x.numpy()[0] - p[0])))
        dm = float(np.max(np.abs(y.numpy()[0] - mask)))
        max_img = max(max_img, di)
        max_mask = max(max_mask, dm)
        n_img += int(di > 1e-5)
        n_mask += int(dm > 1e-5)
    return {
        "seed": seed,
        "n_checked": n,
        "n_image_mismatch": n_img,
        "n_mask_mismatch": n_mask,
        "max_image_absdiff": max_img,
        "max_mask_absdiff": max_mask,
        "ok": n_img == 0 and n_mask == 0,
    }


def train_one(seed: int, display: str, slug: str, lr: float, opt: str, pos_weight: float, smoke: bool) -> bool:
    save_dir = ckpt_dir(seed, slug)
    run_name = f"s{seed}_{slug}"
    TRAIN_LOGS.mkdir(parents=True, exist_ok=True)
    trial_log = TRAIN_LOGS / f"{run_name}.log"
    epochs = 1 if smoke else MAX_EPOCHS
    patience = 1 if smoke else PATIENCE
    if is_run_complete(save_dir, max_epochs=epochs, patience=patience) and not smoke:
        log(f"SKIP complete {run_name}")
        return True
    cmd = [
        sys.executable,
        "-m",
        "gan_seg.train_benchmark",
        "--model",
        slug,
        "--processed",
        str(DATA_ROOT / f"split_s{seed}"),
        "--label-semantics",
        "xy_atms",
        "--checkpoints-base",
        str(CKPT_ROOT / f"s{seed}"),
        "--run-name",
        run_name,
        "--save",
        str(save_dir),
        "--batch",
        str(BATCH_SIZE),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--lr",
        str(lr),
        "--weight-decay",
        str(WEIGHT_DECAY),
        "--optimizer",
        opt,
        "--seed",
        str(seed),
        "--pos-weight",
        str(pos_weight),
        "--lambda-dice",
        str(LAMBDA_DICE),
        "--num-workers",
        str(NUM_WORKERS),
    ]
    if (save_dir / "gan_seg_last.pt").is_file() and (save_dir / "train_log.jsonl").is_file():
        cmd.extend(["--resume", "last"])
        log(f"RESUME {run_name}")
    else:
        log(f"START  {run_name} ({display}, lr={lr}, opt={opt}, pw={pos_weight:.3f})")
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with trial_log.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{dt.datetime.now(dt.timezone.utc).isoformat()}] CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt_min = (time.time() - t0) / 60.0
    if proc.returncode == 0:
        log(f"DONE   {run_name} in {dt_min:.1f} min")
        return True
    log(f"FAIL   {run_name} exit={proc.returncode} after {dt_min:.1f} min")
    return False


def cond_index(name: str) -> int:
    for i, (n, *_) in enumerate(CONDITIONS):
        if n == name:
            return i
    return 0


def infer_condition(
    model: torch.nn.Module,
    imgs: list[torch.Tensor],
    cond_name: str,
    corr: str,
    sev: float,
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
                t_rng.manual_seed(NOISE_SEED + 1000 * i + c_idx)
                n_rng = np.random.default_rng(NOISE_SEED + 1000 * i + c_idx)
                x = apply_corruption(x, corr, sev, t_rng, n_rng)
            batch_list.append(x)
        batch = torch.cat(batch_list, dim=0).to(device)
        with torch.no_grad():
            logits = seg_logits_from_model(model, batch)
            pred = (logits > 0.0).float().cpu().numpy()
        for b in range(pred.shape[0]):
            preds.append(pred[b, 0])
    return preds


def score_patch(
    pred_bin: np.ndarray,
    gt_yx: np.ndarray,
    gt_cls: np.ndarray,
    match_px: float,
) -> dict[str, Any]:
    pred_yx = centroids_from_mask(pred_bin).astype(np.float64)
    pairs = greedy_match_indices(pred_yx, gt_yx, match_px)
    matched_gt = {g for _, g in pairs}
    loc_all = []
    loc_by = {CLASS_FE: [], CLASS_BIS: []}
    tp_by = {CLASS_FE: 0, CLASS_BIS: 0}
    n_by = {
        CLASS_FE: int(np.sum(gt_cls == CLASS_FE)),
        CLASS_BIS: int(np.sum(gt_cls == CLASS_BIS)),
    }
    for p_i, g_i in pairs:
        d = float(np.linalg.norm(pred_yx[p_i] - gt_yx[g_i]))
        loc_all.append(d)
        cls = int(gt_cls[g_i])
        if cls in loc_by:
            loc_by[cls].append(d)
            tp_by[cls] += 1
    n_gt = len(gt_yx)
    n_pred = len(pred_yx)
    tp = len(pairs)
    fn = n_gt - tp
    fp = n_pred - tp
    rec = tp / n_gt if n_gt else float("nan")
    prec = tp / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (n_gt and np.isfinite(rec) and (prec + rec) > 0) else (
        1.0 if n_gt == 0 and n_pred == 0 else 0.0
    )
    out: dict[str, Any] = {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec if n_gt else float("nan"),
        "f1": f1,
        "loc": np.asarray(loc_all, dtype=np.float64),
        "loc_fe": np.asarray(loc_by[CLASS_FE], dtype=np.float64),
        "loc_bism": np.asarray(loc_by[CLASS_BIS], dtype=np.float64),
        "n_fe": n_by[CLASS_FE],
        "n_bism": n_by[CLASS_BIS],
        "tp_fe": tp_by[CLASS_FE],
        "tp_bism": tp_by[CLASS_BIS],
        "fn_fe": n_by[CLASS_FE] - tp_by[CLASS_FE],
        "fn_bism": n_by[CLASS_BIS] - tp_by[CLASS_BIS],
        "empty_gt": n_gt == 0,
        "matched_gt": matched_gt,
    }
    return out


def median_or_nan(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def aggregate_parent(patch_scores: list[dict[str, Any]], parent: str, nonempty_only: bool = True) -> dict[str, Any]:
    rows = [s for s in patch_scores if (not nonempty_only) or (not s["empty_gt"])]
    n_gt = sum(s["n_gt"] for s in rows)
    tp = sum(s["tp"] for s in rows)
    fp = sum(s["fp"] for s in rows)
    fn = sum(s["fn"] for s in rows)
    n_fe = sum(s["n_fe"] for s in rows)
    n_bism = sum(s["n_bism"] for s in rows)
    tp_fe = sum(s["tp_fe"] for s in rows)
    tp_bism = sum(s["tp_bism"] for s in rows)
    loc = np.concatenate([s["loc"] for s in rows]) if rows else np.zeros(0)
    loc_fe = np.concatenate([s["loc_fe"] for s in rows]) if rows else np.zeros(0)
    loc_bism = np.concatenate([s["loc_bism"] for s in rows]) if rows else np.zeros(0)
    rec = tp / n_gt if n_gt else float("nan")
    n_pred = tp + fp
    # A non-empty parent with zero detections is a collapse, not an undefined score.
    # Precision and F1 are 0 so the parent remains in across-partition averages.
    if n_gt:
        prec = (tp / n_pred) if n_pred else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    else:
        prec = float("nan")
        f1 = float("nan")
    loc_imp = ((float(loc.sum()) + fn * MATCH_PX) / n_gt) if n_gt else float("nan")
    return {
        "parent_frame": parent,
        "n_patches": len(patch_scores),
        "n_patches_nonempty": sum(1 for s in patch_scores if not s["empty_gt"]),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "collapsed": int(bool(n_gt) and n_pred == 0),
        "coverage": rec,
        "coverage_flag": coverage_flag(rec if np.isfinite(rec) else 0.0),
        "loc_median_px": median_or_nan(loc),
        "loc_imputed_6px": loc_imp,
        "n_fe": n_fe,
        "n_bism": n_bism,
        "recall_fe": tp_fe / n_fe if n_fe else float("nan"),
        "recall_bism": tp_bism / n_bism if n_bism else float("nan"),
        "recall_bism_minus_fe": (
            (tp_bism / n_bism) - (tp_fe / n_fe) if n_fe and n_bism else float("nan")
        ),
        "loc_median_fe_px": median_or_nan(loc_fe),
        "loc_median_bism_px": median_or_nan(loc_bism),
        "loc_imputed_fe_6px": (
            (float(loc_fe.sum()) + (n_fe - tp_fe) * MATCH_PX) / n_fe if n_fe else float("nan")
        ),
        "loc_imputed_bism_6px": (
            (float(loc_bism.sum()) + (n_bism - tp_bism) * MATCH_PX) / n_bism if n_bism else float("nan")
        ),
    }


def cache_file(seed: int, slug: str, cond: str) -> Path:
    return CACHE / f"s{seed}_{slug}_{cond}.npz"


def evaluate_all(
    raw: dict[str, Any],
    seeds: list[int],
    models: list[tuple[str, str, float, str]],
    conds: list[tuple[str, str, float, str]],
    batch_size: int,
    smoke: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_rows: list[dict[str, Any]] = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        man = json.loads((DATA_ROOT / f"split_s{seed}" / "manifest.json").read_text(encoding="utf-8"))
        test_keys = list(man["test_keys"])
        origins = replay_origins(raw, test_keys, seed, int(man["patches_per_key_test"]), "test")
        audit = verify_test_reconstruction(raw, seed, origins)
        if not audit["ok"]:
            raise RuntimeError(f"xy_atms reconstruction failed for seed {seed}: {audit}")
        ds = ShardedPatchDataset(str(DATA_ROOT / f"split_s{seed}"), split="test")
        imgs = [ds[i][0].contiguous() for i in range(len(ds))]
        if smoke:
            keep = list(range(min(8, len(imgs))))
            imgs = [imgs[i] for i in keep]
            origins = [origins[i] for i in keep]
        parents = [r["parent"] for r in origins]
        log(f"Evaluating split s{seed} n={len(imgs)} device={device}")
        for display, slug, _lr, _opt in models:
            ckpt = ckpt_dir(seed, slug) / "gan_seg_best.pt"
            if not ckpt.is_file():
                log(f"WARN missing checkpoint {ckpt}")
                continue
            caches_ok = (not smoke) and all(
                cache_file(seed, slug, c[0]).is_file() for c in conds
            )
            model = None
            if not caches_ok:
                model = load_benchmark_model(slug, str(ckpt), device)
                model.eval()
            for cond_name, corr, sev, _lab in conds:
                cpath = cache_file(seed, slug, cond_name)
                if cpath.is_file() and not smoke:
                    z = np.load(cpath, allow_pickle=True)
                    preds = [np.asarray(p) for p in z["preds"]]
                    log(f"  resume cache {cpath.name}")
                else:
                    if model is None:
                        model = load_benchmark_model(slug, str(ckpt), device)
                        model.eval()
                    preds = infer_condition(model, imgs, cond_name, corr, sev, device, batch_size)
                    if not smoke:
                        np.savez_compressed(cpath, preds=np.array(preds, dtype=object))
                by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for i, pred in enumerate(preds):
                    sc = score_patch(pred, origins[i]["gt_yx"], origins[i]["gt_cls"], MATCH_PX)
                    by_parent[parents[i]].append(sc)
                for parent, scores in by_parent.items():
                    rec = aggregate_parent(scores, parent, nonempty_only=True)
                    rec.update(
                        {
                            "split_seed": seed,
                            "model": display,
                            "slug": slug,
                            "condition": cond_name,
                            "sigma": sev if corr == "gaussian" else 0.0,
                            "subset": "all_test_parents",
                        }
                    )
                    parent_rows.append(rec)
                log(
                    f"  s{seed} {display:16s} {cond_name:12s} "
                    f"parents={sorted(by_parent)}"
                )
            if model is not None:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_csv(OUT / "parent_level_metrics.csv", parent_rows)
    across = summarize_across(parent_rows)
    write_csv(OUT / "across_partition_summary.csv", across)
    return parent_rows, across


def summarize_across(parent_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = [
        "f1",
        "precision",
        "recall",
        "loc_median_px",
        "loc_imputed_6px",
        "recall_fe",
        "recall_bism",
        "recall_bism_minus_fe",
        "loc_median_fe_px",
        "loc_median_bism_px",
        "loc_imputed_fe_6px",
        "loc_imputed_bism_6px",
    ]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in parent_rows:
        groups[(r["model"], r["condition"])].append(r)
    out = []
    for (model, cond), rows in groups.items():
        for subset, pred in (
            ("all_test_parents", lambda r: True),
            ("scale_matched_excl_Sm70", lambda r: r["parent_frame"] != ANOMALOUS_PARENT),
            ("Sm_7_0_only", lambda r: r["parent_frame"] == ANOMALOUS_PARENT),
        ):
            sel = [r for r in rows if pred(r)]
            if not sel:
                continue
            rec: dict[str, Any] = {
                "model": model,
                "condition": cond,
                "subset": subset,
                "n_parent_evals": len(sel),
                "n_splits": len({r["split_seed"] for r in sel}),
                "n_collapsed": int(sum(int(r.get("collapsed", 0)) for r in sel)),
            }
            # Detection scores keep every parent, including collapse (F1 = 0).
            # Localization medians stay conditional on at least one match.
            detection = {
                "f1",
                "precision",
                "recall",
                "recall_fe",
                "recall_bism",
                "recall_bism_minus_fe",
                "loc_imputed_6px",
                "loc_imputed_fe_6px",
                "loc_imputed_bism_6px",
            }
            for m in metrics:
                raw_vals = [float(r[m]) for r in sel]
                if m in detection:
                    vals = [v if np.isfinite(v) else 0.0 for v in raw_vals]
                else:
                    vals = [v for v in raw_vals if np.isfinite(v)]
                rec[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
                rec[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            tp = int(sum(int(r["tp"]) for r in sel))
            fp = int(sum(int(r["fp"]) for r in sel))
            fn = int(sum(int(r["fn"]) for r in sel))
            rec["tp_pooled"] = tp
            rec["fp_pooled"] = fp
            rec["fn_pooled"] = fn
            rec["precision_pooled"] = (tp / (tp + fp)) if (tp + fp) else 0.0
            rec["recall_pooled"] = (tp / (tp + fn)) if (tp + fn) else float("nan")
            rec["f1_micro_pooled"] = (
                (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
            )
            out.append(rec)
    return out


def write_report(
    across: list[dict[str, Any]],
    pw_rows: list[dict[str, Any]],
    audits: list[dict[str, Any]],
) -> None:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Independent individual-column evaluation",
        "",
        f"Generated: {now}",
        "",
        "## Protocol",
        "- Models: Hybrid-STEMSeg, SegFormer, U-Net",
        "- Splits: existing parent-disjoint seeds 42 / 101 / 202",
        "- Target: individual cation columns (`xy_atms`)",
        "- Training recipe: matched parent-holdout `lr=2e-4`, class-balanced `pos_weight`",
        "- Sublattice metrics use archived reference identity after matching",
        "",
        "## Train class balance",
        "",
        "| Split | Train fg fraction | neg/pos = pos_weight |",
        "|---|---:|---:|",
    ]
    for r in pw_rows:
        lines.append(f"| s{r['seed']} | {r['fg_fraction']:.4f} | {r['pos_weight']:.3f} |")
    lines += ["", "## Reconstruction audits", ""]
    for a in audits:
        lines.append(
            f"- split s{a['seed']}: ok={a['ok']} max_img={a['max_image_absdiff']:.3e} "
            f"max_mask={a['max_mask_absdiff']:.3e}"
        )
    headline = [r for r in across if r["subset"] == "scale_matched_excl_Sm70"]
    lines += [
        "",
        "## Scale-matched test parents, excluding Sm_7_0",
        "",
        "| Model | Condition | F1 parent-mean | F1 micro | Recall | Loc (px) | Recall Bi/Sm | Recall Fe | Δ recall (Bi/Sm−Fe) | Loc Bi/Sm | Loc Fe | Collapsed parents |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Any, nd: int = 4) -> str:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "NA"
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "NA"

    for r in headline:
        lines.append(
            f"| {r['model']} | {r['condition']} | {_fmt(r['f1_mean'])} | {_fmt(r['f1_micro_pooled'])} | "
            f"{_fmt(r['recall_mean'])} | {_fmt(r['loc_median_px_mean'], 3)} | {_fmt(r['recall_bism_mean'])} | "
            f"{_fmt(r['recall_fe_mean'])} | {_fmt(r['recall_bism_minus_fe_mean'])} | "
            f"{_fmt(r['loc_median_bism_px_mean'], 3)} | {_fmt(r['loc_median_fe_px_mean'], 3)} | "
            f"{int(r.get('n_collapsed', 0))} |"
        )
    sm70 = [r for r in across if r["subset"] == "Sm_7_0_only" and r["condition"] == "clean"]
    if sm70:
        lines += [
            "",
            "## Sm_7_0 diagnostic (native ~0.5× magnification; disks overlap)",
            "",
            "| Model | F1 parent-mean | F1 micro | Recall Bi/Sm | Recall Fe |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in sm70:
            lines.append(
                f"| {r['model']} | {_fmt(r['f1_mean'])} | {_fmt(r['f1_micro_pooled'])} | "
                f"{_fmt(r['recall_bism_mean'])} | {_fmt(r['recall_fe_mean'])} |"
            )
    lines += [
        "",
        "## Notes",
        "- Predictions are not chemically classified; a match inherits the reference-site identity.",
        "- `Sm_7_0` is reported separately because `sigma=3` disks merge at native spacing.",
        "- Empty-GT patches are excluded from the parent aggregates above.",
        "- Parent F1 is 0 when a non-empty parent has no detections. Those parents are kept in the mean.",
        "- Localization medians are conditional on a match; collapsed parents do not contribute a median.",
        "",
        "## Artifacts",
        "- `protocol.md`",
        "- `parent_level_metrics.csv`",
        "- `across_partition_summary.csv`",
        "- `train_class_balance.csv`",
        "- `reconstruction_audit.csv`",
        "",
    ]
    (OUT / "INDIVIDUAL_COLUMN_PARENT_HOLDOUT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", default="all", choices=["preprocess", "train", "eval", "all"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seeds", default="42,101,202")
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]

    pw_rows: list[dict[str, Any]] = []
    img_audits: list[dict[str, Any]] = []
    if args.phase in ("preprocess", "all", "train", "eval"):
        for seed in seeds:
            preprocess_split(raw, seed)
            img_audit = verify_images_match_com(seed, n_check=16 if args.smoke else 64)
            img_audits.append(img_audit)
            if not img_audit["ok"]:
                raise RuntimeError(f"Image patches diverged from xy_COM parent-holdout: {img_audit}")
            pw_rows.append(train_pos_weight(seed))
            log(
                f"split s{seed}: image_match_ok maxdiff={img_audit['max_image_absdiff']:.3e} "
                f"pos_weight={pw_rows[-1]['pos_weight']:.3f}"
            )
        write_csv(OUT / "image_match_vs_com_audit.csv", img_audits)
        write_csv(OUT / "train_class_balance.csv", pw_rows)
        write_protocol({int(r["seed"]): float(r["pos_weight"]) for r in pw_rows})

    models = MODELS[:1] if args.smoke else list(MODELS)
    if args.phase in ("train", "all"):
        pw_by = {int(r["seed"]): float(r["pos_weight"]) for r in pw_rows}
        ok = True
        for seed in seeds:
            for display, slug, lr, opt in models:
                ok = train_one(seed, display, slug, lr, opt, pw_by[seed], smoke=args.smoke) and ok
        if not ok:
            raise RuntimeError("One or more individual-column training runs failed")

    if args.phase in ("eval", "all"):
        conds = CONDITIONS[:2] if args.smoke else list(CONDITIONS)
        parent_rows, across = evaluate_all(
            raw, seeds, models, conds, args.batch_size, smoke=args.smoke
        )
        recon = []
        for seed in seeds:
            man = json.loads((DATA_ROOT / f"split_s{seed}" / "manifest.json").read_text(encoding="utf-8"))
            origins = replay_origins(
                raw, list(man["test_keys"]), seed, int(man["patches_per_key_test"]), "test"
            )
            recon.append(verify_test_reconstruction(raw, seed, origins))
        write_csv(OUT / "reconstruction_audit.csv", recon)
        write_report(across, pw_rows, recon)
        man = {
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "seeds": seeds,
            "n_parent_rows": len(parent_rows),
        }
        (OUT / "run_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        log(f"Wrote {OUT / 'INDIVIDUAL_COLUMN_PARENT_HOLDOUT_REPORT.md'}")


if __name__ == "__main__":
    main()
