"""Alternative-target (xy_atms) comparisons on data/processed/sm_bfo_centroid.

Phases:
  train   Fixed-lr mask models, AtomAI and AtomSegNet baselines
          (gan_seg/checkpoints_runs/), then models using the (lr, optimizer)
          selected on xy_COM with pos_weight 18 or 3.2
          (gan_seg/checkpoints_alt_target_hpo/). Completed runs are skipped.
  audit   Table of training settings for every run.
  eval    Evaluation on the 300 validation patches under 9 conditions.

Output: results_communications_engineering/hpo_optimized/reviewer_followup/alt_target_comparisons/
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_cross_domain import iou_np
from gan_seg.eval_noise_SOTA import load_benchmark_model
from gan_seg.geometry_metrics import greedy_match_indices
from gan_seg.inference_centroid import seg_logits_from_model
from gan_seg.metrics_detection import centroids_from_mask
from gan_seg.robustness_corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]
HPO_ROOT = ROOT / "results_communications_engineering" / "hpo_optimized"
FOLLOWUP_ROOT = HPO_ROOT / "reviewer_followup"
WIN_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_optimized"
RUNS_ROOT = ROOT / "gan_seg" / "checkpoints_runs"
ALT_CKPT_ROOT = ROOT / "gan_seg" / "checkpoints_alt_target_hpo"
ATM_PROC = ROOT / "data" / "processed" / "sm_bfo_centroid"
OUT = FOLLOWUP_ROOT / "alt_target_comparisons"

# Fixed-setting runs: (config stem, trainer module)
CONFIG_DIR = ROOT / "experiments" / "configs" / "xy_atms"
FIXED_JOBS = [
    ("hybrid_nogan_mask", "train_benchmark"),
    ("unet_mask", "train_benchmark"),
    ("deeplabv3plus_mask", "train_benchmark"),
    ("segformer_mask", "train_benchmark"),
    ("atomai_unet", "train_atomai_xy_atms"),
    ("atomsegnet_unet", "train_atomsegnet_xy_atms"),
]

# Mask-only training jobs with settings transferred from xy_COM HPO.
# hybrid-nogan at pos_weight 18 is identical to its fixed-lr run.
# Tuple: (run_name, slug, display, regime, lr, optimizer, pos_weight)
TRAIN_JOBS = [
    # Regime A: HPO-transferred (lr, optimizer) from xy_COM hpo_selected.csv, pos_weight=18.0
    ("xy_atms_hybrid-notransformer_pw18_lr1e-3_adam", "hybrid-notransformer", "Hybrid-NoTransformer", "hpo_transferred_pw18", 1e-3, "adam", 18.0),
    ("xy_atms_unet_pw18_lr5e-4_adam", "unet", "UNet", "hpo_transferred_pw18", 5e-4, "adam", 18.0),
    ("xy_atms_deeplabv3plus_pw18_lr1e-4_adam", "deeplabv3plus", "DeepLabV3+", "hpo_transferred_pw18", 1e-4, "adam", 18.0),
    ("xy_atms_segformer_pw18_lr1e-4_adamw", "segformer", "SegFormer", "hpo_transferred_pw18", 1e-4, "adamw", 18.0),
    # Regime B: HPO-transferred (lr, optimizer) + class-balanced pos_weight=3.2 (train neg/pos=3.18)
    ("xy_atms_hybrid-nogan_pw3p2_lr2e-4_adam", "hybrid-nogan", "Hybrid-STEMSeg", "hpo_transferred_pw3p2", 2e-4, "adam", 3.2),
    ("xy_atms_hybrid-notransformer_pw3p2_lr1e-3_adam", "hybrid-notransformer", "Hybrid-NoTransformer", "hpo_transferred_pw3p2", 1e-3, "adam", 3.2),
    ("xy_atms_unet_pw3p2_lr5e-4_adam", "unet", "UNet", "hpo_transferred_pw3p2", 5e-4, "adam", 3.2),
    ("xy_atms_deeplabv3plus_pw3p2_lr1e-4_adam", "deeplabv3plus", "DeepLabV3+", "hpo_transferred_pw3p2", 1e-4, "adam", 3.2),
    ("xy_atms_segformer_pw3p2_lr1e-4_adamw", "segformer", "SegFormer", "hpo_transferred_pw3p2", 1e-4, "adamw", 3.2),
]

EVAL_CONDITIONS = [
    ("clean", "clean", 0.0),
    ("gaussian_0.3", "gaussian", 0.3),
    ("gaussian_0.6", "gaussian", 0.6),
    ("gaussian_1.0", "gaussian", 1.0),
    ("gaussian_1.5", "gaussian", 1.5),
    ("gaussian_2.0", "gaussian", 2.0),
    ("poisson_10", "poisson", 10.0),
    ("blur_1.0", "blur", 1.0),
    ("mixed_1.0", "mixed", 1.0),
]


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[alt_tgt {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(p)


def parse_train_log(log_path: Path) -> tuple[int, float | None, int | None]:
    """Return (n_epochs, best_val_loss, best_epoch)."""
    if not log_path.is_file():
        return 0, None, None
    n_ep = 0
    best_v: float | None = None
    best_ep: int | None = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        n_ep += 1
        ep = rec.get("epoch", n_ep - 1)
        val = None
        for k in ("val_seg", "val_loss"):
            if k in rec and isinstance(rec[k], (int, float)):
                val = float(rec[k])
                break
        if val is None and isinstance(rec.get("val"), dict):
            for k in ("loss_total", "loss_seg"):
                if k in rec["val"] and isinstance(rec["val"][k], (int, float)):
                    val = float(rec["val"][k])
                    break
        if val is not None and np.isfinite(val):
            if best_v is None or val < best_v:
                best_v = val
                best_ep = int(ep)
    return n_ep, best_v, best_ep


def is_run_complete(run_dir: Path, epochs_budget: int = 100, patience: int = 15) -> bool:
    if not (run_dir / "gan_seg_best.pt").is_file():
        return False
    n_ep, best_v, best_ep = parse_train_log(run_dir / "train_log.jsonl")
    if n_ep == 0 or best_v is None or best_ep is None:
        return False
    if n_ep >= epochs_budget:
        return True
    # Early stopped if at least `patience` epochs elapsed after best_ep
    return (n_ep - 1 - best_ep) >= patience


def phase_audit() -> list[dict[str, Any]]:
    log("Phase audit: building protocol_qualification_table.csv")
    rows: list[dict[str, Any]] = []

    def _add_dir(rdir: Path, regime: str, hpo_status: str, extra_flags: list[str] | None = None) -> None:
        cfg_p = rdir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        tr = cfg.get("training", {})
        ds = cfg.get("dataset", {})
        ls = cfg.get("loss", {})
        md = cfg.get("model", {})
        best_p = rdir / "gan_seg_best.pt"
        n_ep, best_v, best_ep = parse_train_log(rdir / "train_log.jsonl")
        flags = list(extra_flags or [])
        if not best_p.is_file():
            flags.append("INCOMPLETE_NO_CKPT")
        pw = ls.get("pos_weight")
        if pw is not None and "sm_bfo_centroid" in str(ds.get("processed_root", "")) and float(pw) >= 15.0:
            flags.append(f"POS_WEIGHT_{pw}_IS_{float(pw)/3.179:.1f}X_OVER_NEG_POS_3.18")
        task = cfg.get("task", md.get("family", ""))
        if task == "atomai_segmentor":
            flags.append("DICE_ONLY_LOSS_NO_BCE")
        if task == "atomsegnet_unet":
            flags.append("SIGMOID_HEAD_THRESH_0.5")
        rows.append(
            {
                "run_name": rdir.name,
                "path": rel(rdir),
                "regime": regime,
                "target_domain": ds.get("label_semantics", ""),
                "processed_root": ds.get("processed_root", ""),
                "task_type": task,
                "model_name": md.get("name", md.get("family", cfg.get("atomai", {}).get("model", ""))),
                "hpo_status": hpo_status,
                "lr": tr.get("lr", ""),
                "optimizer": tr.get("optimizer", "adam (default)"),
                "weight_decay": tr.get("weight_decay", ""),
                "batch_size": tr.get("batch_size", ""),
                "epochs_budget": tr.get("epochs", ""),
                "patience": tr.get("patience", ""),
                "seed": tr.get("seed", ""),
                "pos_weight": pw if pw is not None else "",
                "lambda_dice": ls.get("lambda_dice", ""),
                "has_best_ckpt": best_p.is_file(),
                "epochs_ran": n_ep,
                "best_epoch": best_ep if best_ep is not None else "",
                "best_val_loss": round(best_v, 6) if best_v is not None else "",
                "caveat_flags": ";".join(flags),
            }
        )

    # Legacy checkpoints_runs
    if RUNS_ROOT.is_dir():
        for d in sorted(RUNS_ROOT.iterdir()):
            if not d.is_dir():
                continue
            nm = d.name
            if nm.endswith("_mask_seed42"):
                _add_dir(d, "legacy_fixed_lr", "none (fixed lr=2e-4 Adam)", ["NO_HPO"])
            elif "atomai_unet_seed42" in nm or "atomsegnet_unet_seed42" in nm:
                _add_dir(d, "legacy_domain_baseline", "none (fixed default lr=1e-3)", ["NO_HPO"])
    # Primary xy_COM HPO winners
    if WIN_ROOT.is_dir():
        for d in sorted(WIN_ROOT.iterdir()):
            if d.is_dir() and (d / "gan_seg_best.pt").is_file():
                _add_dir(d, "primary_com_hpo", "arch-specific HPO on xy_COM val")

    # Updated xy_atms runs (if present)
    if ALT_CKPT_ROOT.is_dir():
        for d in sorted(ALT_CKPT_ROOT.iterdir()):
            if not d.is_dir():
                continue
            reg = "hpo_transferred_pw3p2" if "_pw3p2_" in d.name else "hpo_transferred_pw18"
            _add_dir(
                d,
                reg,
                "HPO-transferred (lr, opt) from xy_COM; not re-tuned on xy_atms",
                ["HPO_TRANSFERRED_NOT_INDEPENDENT_XY_ATMS_HPO"],
            )

    write_csv(OUT / "protocol_qualification_table.csv", rows)
    log(f"Wrote {rel(OUT / 'protocol_qualification_table.csv')} ({len(rows)} rows)")
    return rows


def phase_train(epochs: int = 100, patience: int = 15, batch: int = 8) -> None:
    for stem, trainer in FIXED_JOBS:
        rdir = RUNS_ROOT / f"sm_bfo_centroid_{stem}_seed42"
        if is_run_complete(rdir, epochs_budget=epochs, patience=patience):
            log(f"  [SKIP complete] {rdir.name}")
            continue
        cmd = [sys.executable, "-m", f"gan_seg.{trainer}", "--config", str(CONFIG_DIR / f"{stem}_seed42.json"),
               "--epochs", str(epochs), "--patience", str(patience), "--batch", str(batch)]
        if (rdir / "gan_seg_last.pt").is_file():
            cmd.append("--resume")
        log(f"  [START] {rdir.name}")
        subprocess.run(cmd, cwd=str(ROOT), check=True)

    log(f"Phase train: {len(TRAIN_JOBS)} updated xy_atms mask-only runs -> {rel(ALT_CKPT_ROOT)}")
    ALT_CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    for run_name, slug, display, regime, lr, opt, pw in TRAIN_JOBS:
        rdir = ALT_CKPT_ROOT / run_name
        if is_run_complete(rdir, epochs_budget=epochs, patience=patience):
            log(f"  [SKIP complete] {run_name}")
            continue
        cmd = [
            sys.executable,
            "-m",
            "gan_seg.train_benchmark",
            "--model",
            slug,
            "--processed",
            str(ATM_PROC),
            "--checkpoints-base",
            str(ALT_CKPT_ROOT),
            "--run-name",
            run_name,
            "--batch",
            str(batch),
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
            "--weight-decay",
            "1e-4",
            "--optimizer",
            opt,
            "--patience",
            str(patience),
            "--seed",
            "42",
            "--pos-weight",
            str(pw),
            "--lambda-dice",
            "0.5",
            "--label-semantics",
            "xy_atms",
            "--num-workers",
            "4",
        ]
        if (rdir / "gan_seg_last.pt").is_file():
            cmd.append("--resume")
        log(f"  [START] {run_name} ({display}, lr={lr}, opt={opt}, pw={pw})")
        t0 = time.time()
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        log(f"  [DONE] {run_name} in {(time.time() - t0) / 60.0:.1f} min")


def phase_eval(seed: int = 42, match_px: float = 6.0, batch_size: int = 16) -> None:
    from gan_seg.ce_domain_baselines import try_load_atomai, try_load_atomsegnet

    log("Phase eval: evaluating all legacy + updated models on sm_bfo_centroid/val (300 patches)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.loads((ATM_PROC / "manifest.json").read_text(encoding="utf-8"))
    val_keys = list(man["val_keys"])
    ppk = int(man["patches_per_key_val"])
    ds = ShardedPatchDataset(str(ATM_PROC), split="val")
    n = len(ds)

    imgs: list[torch.Tensor] = []
    gt_masks: list[np.ndarray] = []
    gt_yxs: list[np.ndarray] = []
    parents: list[str] = []
    for i in range(n):
        img, mask = ds[i]
        imgs.append(img.contiguous())
        gm = mask[0].numpy()
        gt_masks.append(gm)
        gt_yxs.append(centroids_from_mask(gm))
        blk = i // ppk
        parents.append(val_keys[blk] if blk < len(val_keys) else f"unknown_{blk}")

    n_empty = sum(1 for g in gt_yxs if len(g) == 0)
    log(f"sm_bfo_centroid/val: n={n}, empty_gt={n_empty} ({n_empty/n:.4f}), nonempty_gt={n-n_empty}")

    # Build list of (label, regime, slug, ckpt_path_or_none, loader_kind, threshold)
    eval_specs: list[tuple[str, str, str, Path | None, str, float]] = [
        ("Hybrid-STEMSeg", "legacy_fixed_lr", "hybrid-nogan", RUNS_ROOT / "sm_bfo_centroid_hybrid_nogan_mask_seed42/gan_seg_best.pt", "bench", 0.0),
        ("UNet", "legacy_fixed_lr", "unet", RUNS_ROOT / "sm_bfo_centroid_unet_mask_seed42/gan_seg_best.pt", "bench", 0.0),
        ("DeepLabV3+", "legacy_fixed_lr", "deeplabv3plus", RUNS_ROOT / "sm_bfo_centroid_deeplabv3plus_mask_seed42/gan_seg_best.pt", "bench", 0.0),
        ("SegFormer", "legacy_fixed_lr", "segformer", RUNS_ROOT / "sm_bfo_centroid_segformer_mask_seed42/gan_seg_best.pt", "bench", 0.0),
        ("AtomAI-UNet", "legacy_domain_baseline", "atomai", RUNS_ROOT / "sm_bfo_centroid_atomai_unet_seed42/gan_seg_best.pt", "atomai", 0.0),
        ("AtomSegNet", "legacy_domain_baseline", "atomsegnet", RUNS_ROOT / "sm_bfo_centroid_atomsegnet_unet_seed42/gan_seg_best.pt", "atomsegnet", 0.5),
    ]
    for run_name, slug, display, regime, lr, opt, pw in TRAIN_JOBS:
        ck = ALT_CKPT_ROOT / run_name / "gan_seg_best.pt"
        if ck.is_file():
            eval_specs.append((display, regime, slug, ck, "bench", 0.0))
    for display, slug in (
        ("Hybrid-STEMSeg", "hybrid-nogan"),
        ("Hybrid-NoTransformer", "hybrid-notransformer"),
        ("UNet", "unet"),
        ("DeepLabV3+", "deeplabv3plus"),
        ("SegFormer", "segformer"),
    ):
        ck = WIN_ROOT / slug / "gan_seg_best.pt"
        if ck.is_file():
            eval_specs.append((display, "cross_target_com_hpo", slug, ck, "bench", 0.0))

    full_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []

    for display, regime, slug, ckpt, lkind, thresh in eval_specs:
        if ckpt is not None and not ckpt.is_file():
            continue
        if lkind == "bench":
            model = load_benchmark_model(slug, str(ckpt), device)
        elif lkind == "atomai":
            model, msg = try_load_atomai(device)
            if model is None:
                log(f"WARN skip AtomAI: {msg}")
                continue
        elif lkind == "atomsegnet":
            model, msg = try_load_atomsegnet(device)
            if model is None:
                log(f"WARN skip AtomSegNet: {msg}")
                continue
        else:
            continue
        model.eval()
        log(f"  Eval [{regime}] {display} ({rel(ckpt) if ckpt else lkind})")

        for c_idx, (cond_name, corr, sev) in enumerate(EVAL_CONDITIONS):
            preds: list[np.ndarray] = []
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                blist = []
                for i in range(start, end):
                    x = imgs[i].unsqueeze(0)
                    if corr != "clean":
                        tr = torch.Generator(device="cpu")
                        tr.manual_seed(seed + 1000 * i + c_idx)
                        nr = np.random.default_rng(seed + 1000 * i + c_idx)
                        x = apply_corruption(x, corr, sev, tr, nr)
                    blist.append(x)
                xb = torch.cat(blist, dim=0).to(device)
                with torch.no_grad():
                    logits = seg_logits_from_model(model, xb)
                    pb = (logits > thresh)[:, 0].cpu().numpy()
                for j in range(pb.shape[0]):
                    preds.append(pb[j])

            f1_all, f1_non, iou_non = [], [], []
            tp_tot = fp_tot = fn_tot = gt_tot = 0
            loc_all: list[np.ndarray] = []
            loc_sum_tot = 0.0
            by_f: dict[str, dict[str, Any]] = {
                pk: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "f1_non": []} for pk in val_keys
            }
            for i in range(n):
                pb = preds[i]
                gy = gt_yxs[i]
                py = centroids_from_mask(pb)
                pairs = greedy_match_indices(py, gy, match_px)
                tp = len(pairs)
                fp = len(py) - tp
                fn = len(gy) - tp
                tp_tot += tp; fp_tot += fp; fn_tot += fn; gt_tot += len(gy)
                pk = parents[i]
                by_f[pk]["tp"] += tp; by_f[pk]["fp"] += fp; by_f[pk]["fn"] += fn; by_f[pk]["gt"] += len(gy)
                if len(gy) == 0 and len(py) == 0:
                    f1_all.append(1.0)
                else:
                    f1_i = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
                    f1_all.append(f1_i)
                    if len(gy) > 0:
                        f1_non.append(f1_i)
                        iou_non.append(iou_np(pb.astype(np.float32), gt_masks[i]))
                        by_f[pk]["f1_non"].append(f1_i)
                if tp > 0:
                    pi = np.array([p for p, _ in pairs], dtype=np.int64)
                    gi = np.array([g for _, g in pairs], dtype=np.int64)
                    d = np.linalg.norm(py[pi] - gy[gi], axis=1)
                    loc_all.append(d)
                    loc_sum_tot += float(d.sum())

            f_f1s = []
            for pk in val_keys:
                bf = by_f[pk]
                fm = float(np.mean(bf["f1_non"])) if bf["f1_non"] else float("nan")
                f_f1s.append(fm)
                frame_rows.append(
                    {
                        "regime": regime,
                        "model": display,
                        "condition": cond_name,
                        "parent_frame": pk,
                        "n_gt_atoms": bf["gt"],
                        "tp": bf["tp"],
                        "fp": bf["fp"],
                        "fn": bf["fn"],
                        "atom_coverage": bf["tp"] / bf["gt"] if bf["gt"] > 0 else float("nan"),
                        "f1_micro": (2.0 * bf["tp"] / (2.0 * bf["tp"] + bf["fp"] + bf["fn"])) if (2 * bf["tp"] + bf["fp"] + bf["fn"]) > 0 else float("nan"),
                        "f1_patch_nonempty": fm,
                    }
                )
            loc_cat = np.concatenate(loc_all) if loc_all else np.zeros(0)
            full_rows.append(
                {
                    "regime": regime,
                    "model": display,
                    "slug": slug,
                    "condition": cond_name,
                    "threshold": thresh,
                    "n_patches_total": n,
                    "n_patches_empty_gt": n_empty,
                    "n_patches_nonempty_gt": n - n_empty,
                    "n_gt_atoms": gt_tot,
                    "tp": tp_tot,
                    "fp": fp_tot,
                    "fn": fn_tot,
                    "atom_coverage": tp_tot / gt_tot if gt_tot > 0 else float("nan"),
                    "precision": tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else float("nan"),
                    "f1_micro": (2.0 * tp_tot / (2.0 * tp_tot + fp_tot + fn_tot)) if (2 * tp_tot + fp_tot + fn_tot) > 0 else float("nan"),
                    "f1_patch_nonempty": float(np.mean(f1_non)) if f1_non else float("nan"),
                    "f1_patch_all300": float(np.mean(f1_all)),
                    "iou_nonempty": float(np.mean(iou_non)) if iou_non else float("nan"),
                    "loc_median_px": float(np.median(loc_cat)) if loc_cat.size else float("nan"),
                    "loc_imputed_6px": (loc_sum_tot + fn_tot * match_px) / gt_tot if gt_tot > 0 else float("nan"),
                    "frame_f1_mean": float(np.nanmean(f_f1s)),
                    "frame_f1_min": float(np.nanmin(f_f1s)),
                    "frame_f1_max": float(np.nanmax(f_f1s)),
                    "ckpt": rel(ckpt) if ckpt else "",
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(OUT / "alt_target_eval_full.csv", full_rows)
    write_csv(OUT / "alt_target_frame_level.csv", frame_rows)

    # Gaussian pivot (non-empty F1)
    g_conds = ["clean", "gaussian_0.3", "gaussian_0.6", "gaussian_1.0", "gaussian_1.5", "gaussian_2.0"]
    g_sigs = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.0])
    piv: dict[tuple[str, str], dict[str, Any]] = {}
    for r in full_rows:
        if r["condition"] in g_conds:
            k = (r["regime"], r["model"])
            piv.setdefault(k, {"regime": r["regime"], "model": r["model"]})[r["condition"]] = r["f1_patch_nonempty"]
    piv_rows = []
    for k, d in sorted(piv.items()):
        vals = [float(d.get(c, float("nan"))) for c in g_conds]
        d["auc_nonempty"] = float(np.trapezoid(vals, g_sigs)) if all(np.isfinite(vals)) else float("nan")
        piv_rows.append(d)
    write_csv(OUT / "alt_target_gaussian_pivot_nonempty.csv", piv_rows)

    # Report
    def _f(v: Any) -> str:
        try:
            fv = float(v)
            return f"{fv:.4f}" if np.isfinite(fv) else "NaN"
        except Exception:
            return "NaN"

    lines = [
        "# Alternative-Target (`xy_atms`) Comparisons & Protocol Qualification",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Protocol Notes",
        "- **Legacy `xy_atms` mask-only runs** (`checkpoints_runs/sm_bfo_centroid_*_mask_seed42`) used a **fixed, un-tuned protocol** (`lr = 2e-4`, Adam, `pos_weight = 18.0`, single seed 42, no HPO). Because `sm_bfo_centroid` merges both A- and B-site cation sublattices, its train `neg/pos` ratio is **3.18** (vs `7.21` for `sm_bfo_com`), so `pos_weight = 18.0` over-weights foreground by **5.7×**.",
        "- **Domain baselines** (`AtomAI-UNet`, `AtomSegNet`) used their fixed default `lr = 1e-3`, with different losses/heads (Dice-only for `AtomAI-UNet`; sigmoid head with threshold `0.5` for `AtomSegNet`).",
        "- **Empty patches:** `sm_bfo_centroid/val` contains `26/300` empty-GT patches. Primary numbers use `f1_patch_nonempty` (`274/300` populated patches).",
        "- **Updated runs (`hpo_transferred_pw18`, `hpo_transferred_pw3p2`)** transfer the `(lr, optimizer)` selected on `xy_COM` (`hpo_selected.csv`) rather than running an independent full HPO sweep on `xy_atms`; they should be cited as *HPO-transferred* (with `pw = 3.2` adding class-balance matching).",
        "",
        "## Gaussian Robustness Pivot (`f1_patch_nonempty`, 274/300 populated patches)",
        "| Regime | Model | Clean | σ=0.3 | σ=0.6 | σ=1.0 | σ=1.5 | σ=2.0 | AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pr in piv_rows:
        lines.append(
            f"| `{pr['regime']}` | {pr['model']} | "
            + " | ".join(_f(pr.get(c)) for c in g_conds)
            + f" | {_f(pr.get('auc_nonempty'))} |"
        )
    lines += [
        "",
        "## Artifacts",
        "- `protocol_qualification_table.csv` — full hyperparameter & caveat table for every alternative-target run",
        "- `alt_target_eval_full.csv` — all regimes × 9 conditions (`f1_patch_nonempty`, `f1_micro`, `f1_patch_all300`, `atom_coverage`, `loc_median_px`, `loc_imputed_6px`)",
        "- `alt_target_gaussian_pivot_nonempty.csv` — Gaussian robustness pivot + AUC",
        "- `alt_target_frame_level.csv` — per-parent-frame metrics (`Sm_0_2`, `Sm_20_1`, `Sm_7_3`)",
        "",
    ]
    (OUT / "ALT_TARGET_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote {rel(OUT / 'ALT_TARGET_REPORT.md')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("all", "audit", "train", "eval"), default="all")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "train"):
        phase_train(epochs=args.epochs, patience=args.patience, batch=args.batch)
    if args.phase in ("all", "audit"):
        phase_audit()
    if args.phase in ("all", "eval"):
        phase_eval()
    log("ALL DONE")


if __name__ == "__main__":
    main()
