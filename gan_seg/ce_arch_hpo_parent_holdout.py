"""Architecture-specific HPO under independent parent-held-out evaluation (9/2/3).

Strictly leak-free nested protocol on the 3 existing parent-disjoint Sm-BFO splits
(seeds 42, 101, 202; 9 train / 2 val / 3 test parents per split):
  1. Train each architecture over the fixed-budget LR grid [5e-5, 1e-4, 2e-4, 5e-4]
     using Adam for CNN/Hybrid models and AdamW for SegFormer.
  2. Optionally run a single-step boundary extension (2e-5 or 1e-3) strictly when
     the lowest clean validation loss lies on an endpoint of the base grid.
  3. Select the winning hyperparameter setting per (split, model) strictly by
     lowest clean validation loss on the 2 held-out validation parents.
  4. Evaluate ONLY the promoted winner on the untouched 3 held-out test parents
     (300 patches = 100/parent) across Gaussian noise sigma in [0.0, 0.3, 0.6,
     1.0, 1.5, 2.0], matching `ce_reviewer_resolution._eval_holdout_model`.

`--phase selected` trains only the published winning settings.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from gan_seg.ce_reviewer_resolution import (
    MODELS_MAIN,
    PARENT_SEEDS,
    RR,
    SIGMAS,
    SMBFO_SRC,
    _eval_holdout_model,
    _preprocess_tvt,
)
from gan_seg.experiment_io import mask_train_resume_state

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = RR / "data_parent_holdout"
MATCHED_SUMMARY = RR / "parent_holdout" / "summary.csv"
HPO_11_3_SUMMARY = (
    ROOT
    / "results_communications_engineering"
    / "hpo_optimized"
    / "robustness"
    / "full300_gaussian_results.csv"
)
HPO_11_3_SELECTED = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "hpo_selected.csv"
)

SEARCH_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout_search"
WIN_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_parent_holdout"
FOLLOWUP_ROOT = (
    ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup"
)
OUT = FOLLOWUP_ROOT / "parent_holdout_hpo"
EVAL_CACHE = OUT / "eval_cache"
TRIAL_LOGS = FOLLOWUP_ROOT / "logs" / "parent_holdout_hpo_trials"

BASE_LRS = [5e-5, 1e-4, 2e-4, 5e-4]
LOWER_BOUNDARY_LR = 2e-5
UPPER_BOUNDARY_LR = 1e-3

SELECTED_LRS = {
    42: {"hybrid-nogan": 2e-4, "hybrid-notransformer": 1e-4, "unet": 5e-4, "deeplabv3plus": 5e-4, "segformer": 2e-4},
    101: {"hybrid-nogan": 5e-5, "hybrid-notransformer": 5e-5, "unet": 1e-4, "deeplabv3plus": 5e-5, "segformer": 5e-5},
    202: {slug: 2e-5 for slug, _ in MODELS_MAIN},
}

MAX_EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 8
WEIGHT_DECAY = 1e-4
POS_WEIGHT = 18.0
LAMBDA_DICE = 0.5
NUM_WORKERS = 2


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[parent_hpo {ts}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def lr_tag(lr: float) -> str:
    return f"{lr:g}".replace(".", "p")


def optimizer_for(slug: str) -> str:
    return "adamw" if slug == "segformer" else "adam"


def trial_dir_for(seed: int, slug: str, lr: float, opt: str) -> Path:
    return SEARCH_ROOT / f"s{seed}" / f"{slug}__lr{lr_tag(lr)}_{opt}"


def is_trial_complete(save_dir: Path, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> bool:
    best = save_dir / "gan_seg_best.pt"
    log_path = save_dir / "train_log.jsonl"
    if not best.is_file() or not log_path.is_file():
        return False
    start_epoch, _, epochs_no_improve = mask_train_resume_state(log_path)
    return start_epoch >= max_epochs or epochs_no_improve >= patience


def best_val_from_log(log_path: Path) -> tuple[float | None, int, int]:
    """Return (best_val_loss, best_epoch_1based, epochs_ran)."""
    if not log_path.is_file():
        return None, 0, 0
    best_val: float | None = None
    best_ep = 0
    epochs_ran = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ep = int(rec.get("epoch", epochs_ran + 1))
        epochs_ran = max(epochs_ran, ep)
        if "val_loss" not in rec or rec["val_loss"] is None:
            continue
        v = float(rec["val_loss"])
        if math.isnan(v):
            continue
        if best_val is None or v < best_val:
            best_val = v
            best_ep = ep
    return best_val, best_ep, epochs_ran


def verify_splits(seeds: list[int]) -> list[dict[str, Any]]:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.load(SMBFO_SRC, allow_pickle=True)[()]
    keys = sorted(raw.keys())
    if len(keys) != 14:
        raise RuntimeError(f"Expected 14 parent keys in {SMBFO_SRC}, found {len(keys)}")

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        split_dir = DATA_ROOT / f"split_s{seed}"
        man_path = split_dir / "manifest.json"
        if not man_path.is_file():
            log(f"Missing {man_path}; preprocessing parent-disjoint 9/2/3 split for seed={seed}")
            rng = np.random.default_rng(seed)
            order = rng.permutation(keys).tolist()
            test_keys = sorted(order[:3])
            val_keys = sorted(order[3:5])
            train_keys = sorted(order[5:])
            _preprocess_tvt(split_dir, train_keys, val_keys, test_keys, seed)
        man = json.loads(man_path.read_text(encoding="utf-8"))
        tr_k = list(man["train_keys"])
        va_k = list(man["val_keys"])
        te_k = list(man["test_keys"])
        s_tr, s_va, s_te = set(tr_k), set(va_k), set(te_k)
        assert len(tr_k) == 9 and len(va_k) == 2 and len(te_k) == 3, f"Bad counts for seed={seed}"
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), f"Parent overlap for seed={seed}"
        assert (s_tr | s_va | s_te) == set(keys), f"Parent union mismatch for seed={seed}"
        for sp in ("train", "val", "test"):
            shards = man["splits"][sp]["shards"]
            assert shards, f"No shards for seed={seed} split={sp}"
            for rel in shards:
                assert (split_dir / rel).is_file(), f"Missing shard {split_dir / rel}"
        rows.append(
            {
                "split_seed": seed,
                "n_train": len(tr_k),
                "n_val": len(va_k),
                "n_test": len(te_k),
                "total_train_patches": int(man["total_train"]),
                "total_val_patches": int(man["total_val"]),
                "total_test_patches": int(man["total_test"]),
                "train_keys": ",".join(tr_k),
                "val_keys": ",".join(va_k),
                "test_keys": ",".join(te_k),
                "sm_7_0_partition": (
                    "train" if "Sm_7_0" in s_tr else ("val" if "Sm_7_0" in s_va else "test")
                ),
            }
        )
        log(
            f"Verified split_s{seed}: train={len(tr_k)} ({man['total_train']}), "
            f"val={len(va_k)} ({man['total_val']}), test={len(te_k)} ({man['total_test']}), "
            f"Sm_7_0 in {rows[-1]['sm_7_0_partition']}"
        )
    write_csv(OUT / "split_manifest.csv", rows)
    write_protocol(seeds)
    return rows


def write_protocol(seeds: list[int]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = f"""# Architecture-specific HPO under independent parent-held-out evaluation

## Goal
Run architecture-specific hyperparameter optimization (HPO) under a
strictly leak-free **nested 9 train / 2 val / 3 test parent-disjoint protocol** on
Sm-BFO (`xy_COM`), directly matching:
1. The existing parent-held-out splits in `results_communications_engineering/reviewer_resolution/data_parent_holdout/`
   (seeds {seeds}; 400 train / 100 val / 100 test patches per parent).
2. The architecture-specific HPO setup (`gan_seg/ce_arch_hpo_pipeline.py`).

## Locked across all models and splits
- Target semantics: `xy_COM` (`--label-semantics xy_COM`), Gaussian `sigma=3.0`, patch size `256`
- Batch size: `{BATCH_SIZE}`, max epochs: `{MAX_EPOCHS}`, early-stopping patience: `{PATIENCE}`
- Loss: `CombinedSegLoss(pos_weight={POS_WEIGHT}, lambda_dice={LAMBDA_DICE})`
- Weight decay: `{WEIGHT_DECAY}`
- Scheduler: `ReduceLROnPlateau(factor=0.5, patience=5)` (default in `train_benchmark.py`)
- Seed: `--seed <split_seed>`
- Match tolerance: `6.0` px; logit threshold: `0.0`
- Model & checkpoint selection: **lowest best clean validation loss** on the 2 validation parents only
- Test parents are **never** used for training, early stopping, LR selection, or boundary extension
- Stress-test noise levels (`sigma > 0`) are **never** used for selection

## Tuned per architecture (inside each outer split)
- Base LR grid: `{BASE_LRS}`
- Optimizer: `Adam` for `Hybrid-STEMSeg`, `Hybrid-NoTransformer`, `UNet`, `DeepLabV3+`; `AdamW` for `SegFormer`
- Automatic single-step boundary extension (strictly on clean val loss): if a `(split, model)` base-grid winner is at `5e-5`, also run `{LOWER_BOUNDARY_LR}`; if at `5e-4`, also run `{UPPER_BOUNDARY_LR}`.
- Both base-grid winners (`hpo_selected_base.csv`) and boundary-checked winners (`hpo_selected.csv`) are recorded.

## Artifact layout
- Search trials: `gan_seg/checkpoints_hpo_parent_holdout_search/s<seed>/<slug>__lr<tag>_<opt>/`
- Promoted winners: `gan_seg/checkpoints_hpo_parent_holdout/s<seed>/<slug>/`
- Results & report: `results_communications_engineering/hpo_optimized/reviewer_followup/parent_holdout_hpo/`
- Existing checkpoints under `gan_seg/checkpoints_hpo_optimized/` and `reviewer_resolution/checkpoints_parent_holdout/` are untouched.
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def run_single_trial(seed: int, slug: str, lr: float, opt: str) -> bool:
    data_dir = DATA_ROOT / f"split_s{seed}"
    save_dir = trial_dir_for(seed, slug, lr, opt)
    run_name = f"s{seed}_{slug}__lr{lr_tag(lr)}_{opt}"
    TRIAL_LOGS.mkdir(parents=True, exist_ok=True)
    trial_log = TRIAL_LOGS / f"{run_name}.log"

    if is_trial_complete(save_dir):
        best_v, best_ep, eps = best_val_from_log(save_dir / "train_log.jsonl")
        log(f"SKIP complete {run_name} (epochs={eps}, best_ep={best_ep}, best_val={best_v:.6f})")
        return True

    cmd = [
        sys.executable,
        "-m",
        "gan_seg.train_benchmark",
        "--model",
        slug,
        "--processed",
        str(data_dir),
        "--label-semantics",
        "xy_COM",
        "--checkpoints-base",
        str(SEARCH_ROOT / f"s{seed}"),
        "--run-name",
        run_name,
        "--save",
        str(save_dir),
        "--batch",
        str(BATCH_SIZE),
        "--epochs",
        str(MAX_EPOCHS),
        "--patience",
        str(PATIENCE),
        "--lr",
        str(lr),
        "--weight-decay",
        str(WEIGHT_DECAY),
        "--optimizer",
        opt,
        "--seed",
        str(seed),
        "--pos-weight",
        str(POS_WEIGHT),
        "--lambda-dice",
        str(LAMBDA_DICE),
        "--num-workers",
        str(NUM_WORKERS),
    ]
    if (save_dir / "gan_seg_last.pt").is_file() and (save_dir / "train_log.jsonl").is_file():
        cmd.extend(["--resume", "last"])
        log(f"RESUME {run_name} from gan_seg_last.pt (log -> {trial_log.relative_to(ROOT)})")
    else:
        log(f"START  {run_name} (log -> {trial_log.relative_to(ROOT)})")

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")

    t0 = time.time()
    save_dir.mkdir(parents=True, exist_ok=True)
    with trial_log.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{dt.datetime.now(dt.timezone.utc).isoformat()}] CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt_min = (time.time() - t0) / 60.0

    best_v, best_ep, eps = best_val_from_log(save_dir / "train_log.jsonl")
    if proc.returncode == 0:
        bv_str = f"{best_v:.6f}" if best_v is not None else "nan"
        log(f"DONE   {run_name} in {dt_min:.1f} min (epochs={eps}, best_ep={best_ep}, best_val={bv_str})")
        return True
    raise RuntimeError(f"{run_name} failed (exit={proc.returncode}) after {dt_min:.1f} min; see {trial_log.relative_to(ROOT)}")


def _best_lr_in_list(seed: int, slug: str, opt: str, lrs: list[float]) -> tuple[float | None, float | None]:
    best_lr: float | None = None
    best_v: float | None = None
    for lr in lrs:
        td = trial_dir_for(seed, slug, lr, opt)
        if not is_trial_complete(td):
            continue
        v, _, _ = best_val_from_log(td / "train_log.jsonl")
        if v is None:
            continue
        if best_v is None or v < best_v:
            best_v = v
            best_lr = lr
    return best_lr, best_v


def run_training(seeds: list[int], models: list[tuple[str, str]], boundary_check: bool = True) -> None:
    for seed in seeds:
        log(f"========== SPLIT s{seed} START ==========")
        for slug, display in models:
            opt = optimizer_for(slug)
            for lr in BASE_LRS:
                run_single_trial(seed, slug, lr, opt)
            if boundary_check:
                win_lr, win_v = _best_lr_in_list(seed, slug, opt, BASE_LRS)
                if win_lr is not None and abs(win_lr - min(BASE_LRS)) < 1e-12:
                    log(
                        f"Boundary check (lower) for s{seed} {display}: "
                        f"base winner lr={win_lr:g} (val={win_v:.6f}) -> running lr={LOWER_BOUNDARY_LR:g}"
                    )
                    run_single_trial(seed, slug, LOWER_BOUNDARY_LR, opt)
                elif win_lr is not None and abs(win_lr - max(BASE_LRS)) < 1e-12:
                    log(
                        f"Boundary check (upper) for s{seed} {display}: "
                        f"base winner lr={win_lr:g} (val={win_v:.6f}) -> running lr={UPPER_BOUNDARY_LR:g}"
                    )
                    run_single_trial(seed, slug, UPPER_BOUNDARY_LR, opt)
        log(f"========== SPLIT s{seed} TRAINING COMPLETE -> incremental select+eval ==========")
        done_seeds = [s for s in seeds if s == seed or (WIN_ROOT / f"s{s}").exists()]
        try:
            select_winners(done_seeds, models)
            evaluate_winners(done_seeds, models)
        except Exception as exc:
            log(f"WARN incremental select+eval after s{seed} raised {exc!r}; continuing queue")


def select_winners(seeds: list[int], models: list[tuple[str, str]]) -> list[dict[str, Any]]:
    OUT.mkdir(parents=True, exist_ok=True)
    WIN_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    winners_base: list[dict[str, Any]] = []
    winners_final: list[dict[str, Any]] = []

    for seed in seeds:
        split_search = SEARCH_ROOT / f"s{seed}"
        if not split_search.exists():
            continue
        for slug, display in models:
            opt = optimizer_for(slug)
            trials = sorted(split_search.glob(f"{slug}__lr*_{opt}"))
            model_rows: list[dict[str, Any]] = []
            for td in trials:
                if not is_trial_complete(td):
                    continue
                cfg_path = td / "config.json"
                cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
                tr = cfg.get("training", {})
                lr_val = float(tr["lr"]) if "lr" in tr else float("nan")
                best_v, best_ep, eps = best_val_from_log(td / "train_log.jsonl")
                is_base = any(abs(lr_val - b) < 1e-12 for b in BASE_LRS)
                row = {
                    "split_seed": seed,
                    "model": display,
                    "slug": slug,
                    "lr": lr_val,
                    "optimizer": tr.get("optimizer", opt),
                    "weight_decay": float(tr.get("weight_decay", WEIGHT_DECAY)),
                    "is_base_grid": is_base,
                    "epochs_ran": eps,
                    "best_epoch": best_ep,
                    "best_val_loss": best_v,
                    "trial_dir": str(td.relative_to(ROOT)),
                }
                model_rows.append(row)
                all_rows.append(row)

            valid = [r for r in model_rows if r["best_val_loss"] is not None]
            if not valid:
                continue
            valid_base = [r for r in valid if r["is_base_grid"]]
            if valid_base:
                winners_base.append(min(valid_base, key=lambda r: float(r["best_val_loss"])))
            win = min(valid, key=lambda r: float(r["best_val_loss"]))

            dest = WIN_ROOT / f"s{seed}" / slug
            dest.mkdir(parents=True, exist_ok=True)
            src = ROOT / win["trial_dir"]
            for name in ("gan_seg_best.pt", "gan_seg_last.pt", "config.json", "train_log.jsonl"):
                s_file = src / name
                if s_file.is_file():
                    shutil.copy2(s_file, dest / name)
            meta = {
                **win,
                "promoted_to": str(dest.relative_to(ROOT)),
                "selection_rule": "lowest best clean validation loss on 2 validation parents (nested, test untouched)",
                "n_completed_trials": len(valid),
            }
            (dest / "hpo_selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            winners_final.append(meta)
            log(
                f"[select] s{seed} {display:20s}: lr={win['lr']:g} opt={win['optimizer']} "
                f"val={win['best_val_loss']:.6f} (base={win['is_base_grid']}, n={len(valid)})"
            )

    write_csv(OUT / "hpo_all_trials.csv", all_rows)
    write_csv(OUT / "hpo_selected_base.csv", winners_base)
    write_csv(OUT / "hpo_selected.csv", winners_final)
    (OUT / "hpo_selected.json").write_text(json.dumps(winners_final, indent=2), encoding="utf-8")
    return winners_final


def _load_csv_if_exists(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate_winners(seeds: list[int], models: list[tuple[str, str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    EVAL_CACHE.mkdir(parents=True, exist_ok=True)

    per_split: list[dict[str, Any]] = []
    per_parent: list[dict[str, Any]] = []
    selected_map: dict[tuple[int, str], dict[str, Any]] = {}

    for seed in seeds:
        data_root = DATA_ROOT / f"split_s{seed}"
        if not (data_root / "manifest.json").is_file():
            continue
        for slug, display in models:
            win_dir = WIN_ROOT / f"s{seed}" / slug
            ckpt = win_dir / "gan_seg_best.pt"
            meta_path = win_dir / "hpo_selection.json"
            if not ckpt.is_file() or not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            selected_map[(seed, slug)] = meta

            cache_path = EVAL_CACHE / f"s{seed}_{slug}.json"
            cached = None
            if cache_path.is_file():
                obj = json.loads(cache_path.read_text(encoding="utf-8"))
                if obj.get("trial_dir") == meta.get("trial_dir") and obj.get("best_val_loss") == meta.get("best_val_loss"):
                    cached = obj

            if cached is None:
                log(f"[eval] s{seed} {display:20s} ({meta['trial_dir']}) on untouched test parents...")
                res = _eval_holdout_model(slug, ckpt, data_root, seed, display)
                cached = {
                    "split_seed": seed,
                    "slug": slug,
                    "model": display,
                    "trial_dir": meta["trial_dir"],
                    "lr": meta["lr"],
                    "optimizer": meta["optimizer"],
                    "best_val_loss": meta["best_val_loss"],
                    "is_base_grid": meta["is_base_grid"],
                    "per_split": res["per_split"],
                    "per_parent": res["per_parent"],
                }
                cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            else:
                log(f"[eval] reuse cache for s{seed} {display:20s} ({meta['trial_dir']})")

            for r in cached["per_split"]:
                per_split.append(
                    {
                        **r,
                        "slug": slug,
                        "selected_lr": meta["lr"],
                        "selected_optimizer": meta["optimizer"],
                        "best_val_loss": meta["best_val_loss"],
                        "is_base_grid": meta["is_base_grid"],
                    }
                )
            for r in cached["per_parent"]:
                per_parent.append({**r, "slug": slug})

    write_csv(OUT / "per_split_results.csv", per_split)
    write_csv(OUT / "per_parent_results.csv", per_parent)

    # Summary: all test parents (matches reviewer_resolution/parent_holdout/summary.csv)
    summary_all = _aggregate_summary(per_split, models)
    write_csv(OUT / "summary.csv", summary_all)

    # Summary: excluding Sm_7_0 (per-split average over remaining test parents)
    per_split_no70: list[dict[str, Any]] = []
    grouped = defaultdict(list)
    for r in per_parent:
        if r["test_parent"] == "Sm_7_0":
            continue
        grouped[(r["model"], r["slug"], int(r["split_seed"]), float(r["sigma"]))].append(
            float(r["centroid_f1"])
        )
    for (display, slug, seed, sig), vals in sorted(grouped.items()):
        per_split_no70.append(
            {
                "model": display,
                "slug": slug,
                "split_seed": seed,
                "sigma": sig,
                "centroid_f1": float(np.mean(vals)),
                "n_test_parents_excl_sm70": len(vals),
            }
        )
    summary_no70: list[dict[str, Any]] = []
    for slug, display in models:
        for sig in SIGMAS:
            sub = [
                r
                for r in per_split_no70
                if r["slug"] == slug and abs(float(r["sigma"]) - sig) < 1e-9
            ]
            if not sub:
                continue
            vals = [float(r["centroid_f1"]) for r in sub]
            summary_no70.append(
                {
                    "model": display,
                    "slug": slug,
                    "sigma": sig,
                    "n_splits": len(sub),
                    "centroid_f1_mean": float(np.mean(vals)),
                    "centroid_f1_std": float(np.std(vals)),
                }
            )
    write_csv(OUT / "summary_excl_Sm70.csv", summary_no70)

    _write_comparisons(summary_all, selected_map, models, seeds)
    _write_report(summary_all, summary_no70, selected_map, models, seeds)


def _aggregate_summary(
    per_split: list[dict[str, Any]], models: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for slug, display in models:
        for sig in SIGMAS:
            sub = [
                r
                for r in per_split
                if r["slug"] == slug and abs(float(r["sigma"]) - sig) < 1e-9
            ]
            if not sub:
                continue

            def _ms(key: str) -> tuple[float, float]:
                vals = [float(r[key]) for r in sub if r[key] is not None and not math.isnan(float(r[key]))]
                if not vals:
                    return float("nan"), float("nan")
                return float(np.mean(vals)), float(np.std(vals))

            f1_m, f1_s = _ms("centroid_f1")
            iou_m, iou_s = _ms("iou")
            pr_m, pr_s = _ms("precision")
            rc_m, rc_s = _ms("recall")
            ce_m, ce_s = _ms("mean_centroid_error")
            nn_m, nn_s = _ms("mean_nn_spacing_error")
            rows.append(
                {
                    "model": display,
                    "slug": slug,
                    "sigma": sig,
                    "n_splits": len(sub),
                    "centroid_f1_mean": f1_m,
                    "centroid_f1_std": f1_s,
                    "iou_mean": iou_m,
                    "iou_std": iou_s,
                    "precision_mean": pr_m,
                    "recall_mean": rc_m,
                    "mean_centroid_error_px": ce_m,
                    "mean_nn_spacing_error_px": nn_m,
                }
            )
    return rows


def _write_comparisons(
    summary_all: list[dict[str, Any]],
    selected_map: dict[tuple[int, str], dict[str, Any]],
    models: list[tuple[str, str]],
    seeds: list[int],
) -> None:
    matched = _load_csv_if_exists(MATCHED_SUMMARY)
    if matched and summary_all:
        cmp_rows = []
        for slug, display in models:
            for sig in SIGMAS:
                o = next(
                    (
                        r
                        for r in matched
                        if r["model"] == display and abs(float(r["sigma"]) - sig) < 1e-9
                    ),
                    None,
                )
                n = next(
                    (
                        r
                        for r in summary_all
                        if r["slug"] == slug and abs(float(r["sigma"]) - sig) < 1e-9
                    ),
                    None,
                )
                if o is None or n is None:
                    continue
                om = float(o["centroid_f1_mean"])
                nm = float(n["centroid_f1_mean"])
                cmp_rows.append(
                    {
                        "model": display,
                        "sigma": sig,
                        "n_splits_hpo": n["n_splits"],
                        "matched_f1_mean": om,
                        "matched_f1_std": float(o["centroid_f1_std"]),
                        "arch_hpo_f1_mean": nm,
                        "arch_hpo_f1_std": float(n["centroid_f1_std"]),
                        "delta_f1": nm - om,
                    }
                )
        write_csv(OUT / "compare_vs_matched_parent_holdout.csv", cmp_rows)

    hpo_11_3 = _load_csv_if_exists(HPO_11_3_SUMMARY)
    if hpo_11_3 and summary_all:
        cmp_rows = []
        for slug, display in models:
            for sig in SIGMAS:
                o = next(
                    (
                        r
                        for r in hpo_11_3
                        if r["slug"] == slug and abs(float(r["noise_std"]) - sig) < 1e-9
                    ),
                    None,
                )
                n = next(
                    (
                        r
                        for r in summary_all
                        if r["slug"] == slug and abs(float(r["sigma"]) - sig) < 1e-9
                    ),
                    None,
                )
                if o is None or n is None:
                    continue
                om = float(o["centroid_f1"])
                nm = float(n["centroid_f1_mean"])
                cmp_rows.append(
                    {
                        "model": display,
                        "sigma": sig,
                        "n_splits_parent_hpo": n["n_splits"],
                        "hpo_11_3_val_f1": om,
                        "parent_hpo_test_f1_mean": nm,
                        "parent_hpo_test_f1_std": float(n["centroid_f1_std"]),
                        "delta_parent_minus_11_3": nm - om,
                    }
                )
        write_csv(OUT / "compare_vs_11_3_hpo.csv", cmp_rows)

    sel_11_3 = {r["slug"]: r for r in _load_csv_if_exists(HPO_11_3_SELECTED)}
    stab_rows = []
    for slug, display in models:
        row: dict[str, Any] = {
            "model": display,
            "slug": slug,
            "optimizer": optimizer_for(slug),
            "lr_11_3_hpo": sel_11_3[slug]["lr"] if slug in sel_11_3 else "",
        }
        for s in seeds:
            m = selected_map.get((s, slug))
            row[f"lr_s{s}"] = f"{m['lr']:g}" if m else ""
            row[f"val_s{s}"] = f"{m['best_val_loss']:.6f}" if m else ""
        stab_rows.append(row)
    write_csv(OUT / "lr_stability.csv", stab_rows)


def _write_report(
    summary_all: list[dict[str, Any]],
    summary_no70: list[dict[str, Any]],
    selected_map: dict[tuple[int, str], dict[str, Any]],
    models: list[tuple[str, str]],
    seeds: list[int],
) -> None:
    if not summary_all:
        return
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Architecture-Specific HPO under Independent Parent-Held-Out Evaluation",
        "",
        f"Generated: {now}",
        "",
        "## Selected hyperparameters per outer split (clean val loss only)",
        "",
        "| Model | Opt | " + " | ".join(f"s{s} LR (val)" for s in seeds) + " |",
        "|---|---|" + "|".join("---" for _ in seeds) + "|",
    ]
    for slug, display in models:
        cells = []
        for s in seeds:
            m = selected_map.get((s, slug))
            if m:
                tag = "" if m["is_base_grid"] else "*"
                cells.append(f"{m['lr']:g}{tag} ({m['best_val_loss']:.4f})")
            else:
                cells.append("—")
        lines.append(f"| {display} | {optimizer_for(slug)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "*`*` indicates a single-step boundary extension trial triggered strictly by clean validation loss.*",
        "",
        "## Held-out test Centroid-F1 (mean ± SD across splits, all 3 test parents)",
        "",
        "| Model | n | " + " | ".join(f"σ={sig:g}" for sig in SIGMAS) + " |",
        "|---|---:|" + "|".join("---:" for _ in SIGMAS) + "|",
    ]
    for slug, display in models:
        sub = {float(r["sigma"]): r for r in summary_all if r["slug"] == slug}
        if not sub:
            continue
        n_sp = int(next(iter(sub.values()))["n_splits"])
        cells = [
            f"{sub[sig]['centroid_f1_mean']:.4f} ± {sub[sig]['centroid_f1_std']:.4f}"
            if sig in sub
            else "—"
            for sig in SIGMAS
        ]
        lines.append(f"| {display} | {n_sp} | " + " | ".join(cells) + " |")

    if summary_no70:
        lines += [
            "",
            "## Held-out test Centroid-F1 excluding `Sm_7_0` (mean ± SD across splits)",
            "",
            "| Model | n | " + " | ".join(f"σ={sig:g}" for sig in SIGMAS) + " |",
            "|---|---:|" + "|".join("---:" for _ in SIGMAS) + "|",
        ]
        for slug, display in models:
            sub = {float(r["sigma"]): r for r in summary_no70 if r["slug"] == slug}
            if not sub:
                continue
            n_sp = int(next(iter(sub.values()))["n_splits"])
            cells = [
                f"{sub[sig]['centroid_f1_mean']:.4f} ± {sub[sig]['centroid_f1_std']:.4f}"
                if sig in sub
                else "—"
                for sig in SIGMAS
            ]
            lines.append(f"| {display} | {n_sp} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Output files",
        "- `protocol.md`, `split_manifest.csv`",
        "- `hpo_all_trials.csv`, `hpo_selected_base.csv`, `hpo_selected.csv`, `lr_stability.csv`",
        "- `per_split_results.csv`, `per_parent_results.csv`",
        "- `summary.csv`, `summary_excl_Sm70.csv`",
        "- `compare_vs_matched_parent_holdout.csv`, `compare_vs_11_3_hpo.csv`",
        "",
    ]
    (OUT / "PARENT_HOLDOUT_HPO_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("verify-splits", "run", "selected", "select", "eval", "all"),
        default="all",
    )
    ap.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in PARENT_SEEDS),
        help="Comma-separated parent split seeds (default: 42,101,202)",
    )
    ap.add_argument(
        "--models",
        type=str,
        default=",".join(slug for slug, _ in MODELS_MAIN),
        help="Comma-separated model slugs",
    )
    ap.add_argument(
        "--no-boundary-check",
        action="store_true",
        help="Disable single-step 2e-5/1e-3 boundary extension",
    )
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    wanted = {x.strip() for x in args.models.split(",") if x.strip()}
    models = [(slug, disp) for slug, disp in MODELS_MAIN if slug in wanted]
    if not models:
        raise SystemExit("No valid models selected.")

    t0 = time.time()
    log(
        f"START phase={args.phase} seeds={seeds} models={[m[0] for m in models]} "
        f"boundary_check={not args.no_boundary_check}"
    )

    if args.phase in ("verify-splits", "selected", "all"):
        verify_splits(seeds)
    if args.phase in ("run", "all"):
        run_training(seeds, models, boundary_check=not args.no_boundary_check)
    if args.phase == "selected":
        for seed in seeds:
            for slug, _ in models:
                run_single_trial(seed, slug, SELECTED_LRS[seed][slug], optimizer_for(slug))
    if args.phase in ("select", "selected", "all"):
        select_winners(seeds, models)
    if args.phase in ("eval", "all"):
        evaluate_winners(seeds, models)

    log(f"DONE phase={args.phase} in {(time.time() - t0) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
