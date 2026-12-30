"""Architecture-specific learning-rate search on the 11/3 diagnostic split.

Phases:
  train     Run the full search grid (resumable).
  selected  Train only the published winning settings and promote them directly.
  ablate    Train the SegFormer Adam controls and the pos_weight ablation.
  select    Promote the trial with the lowest validation loss per architecture.
  eval      Gaussian robustness of the promoted models on 300 validation patches.
  all       protocol + train + select + eval.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.eval_noise_SOTA import evaluate_centroids_noisy, load_benchmark_model
from gan_seg.experiment_io import mask_train_resume_state

ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_search"
WIN_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_optimized"
OUT = ROOT / "results_communications_engineering" / "hpo_optimized"
ABL_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_ablation"
PW_ROOT = ROOT / "gan_seg" / "checkpoints_pos_weight_ablation"

BASE_LRS = [5e-5, 1e-4, 2e-4, 5e-4]
EXTRA_LRS = {"unet": [1e-3], "hybrid-notransformer": [1e-3]}
SELECTED_LRS = {
    "hybrid-nogan": 2e-4,
    "hybrid-notransformer": 1e-3,
    "unet": 5e-4,
    "deeplabv3plus": 1e-4,
    "segformer": 1e-4,
}

MODELS = [
    ("Hybrid-STEMSeg", "hybrid-nogan"),
    ("Hybrid-NoTransformer", "hybrid-notransformer"),
    ("UNet", "unet"),
    ("DeepLabV3+", "deeplabv3plus"),
    ("SegFormer", "segformer"),
]


def _best_val_from_log(log_path: Path) -> float | None:
    if not log_path.is_file():
        return None
    best = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        v = float(rec["val_loss"])
        best = v if best is None else min(best, v)
    return best


def select_winners() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    WIN_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    winners: list[dict] = []

    for display, slug in MODELS:
        trials = sorted(SEARCH_ROOT.glob(f"{slug}__*"))
        best_row = None
        for trial_dir in trials:
            ckpt = trial_dir / "gan_seg_best.pt"
            cfg_path = trial_dir / "config.json"
            if not ckpt.is_file():
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
            train = cfg.get("training", {})
            best_val = _best_val_from_log(trial_dir / "train_log.jsonl")
            row = {
                "model": display,
                "slug": slug,
                "trial_dir": str(trial_dir.relative_to(ROOT)),
                "lr": train.get("lr"),
                "optimizer": train.get("optimizer", "adam"),
                "weight_decay": train.get("weight_decay", 1e-4),
                "best_val_loss": best_val,
                "has_best_ckpt": True,
            }
            rows.append(row)
            if best_val is None:
                continue
            if best_row is None or best_val < float(best_row["best_val_loss"]):
                best_row = row

        if best_row is None:
            print(f"[select] NO winner for {slug}", flush=True)
            continue

        dest = WIN_ROOT / slug
        dest.mkdir(parents=True, exist_ok=True)
        src = ROOT / best_row["trial_dir"]
        for name in ("gan_seg_best.pt", "gan_seg_last.pt", "config.json", "train_log.jsonl"):
            s = src / name
            if s.is_file():
                shutil.copy2(s, dest / name)
        meta = {
            **best_row,
            "promoted_to": str(dest.relative_to(ROOT)),
            "selection_rule": "lowest best validation loss among completed HPO trials",
        }
        (dest / "hpo_selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        winners.append(meta)
        print(
            f"[select] {slug}: lr={best_row['lr']} opt={best_row['optimizer']} "
            f"val={best_row['best_val_loss']:.6f} <- {best_row['trial_dir']}",
            flush=True,
        )

    with (OUT / "hpo_all_trials.csv").open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with (OUT / "hpo_selected.csv").open("w", newline="", encoding="utf-8") as f:
        if winners:
            w = csv.DictWriter(f, fieldnames=list(winners[0].keys()))
            w.writeheader()
            w.writerows(winners)
    (OUT / "hpo_selected.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    return winners


def eval_full300(seed: int = 123) -> None:
    out = OUT / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardedPatchDataset(str(ROOT / "data/processed/sm_bfo_com"), split="val")
    levels = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
    rows = []
    for display, slug in MODELS:
        path = WIN_ROOT / slug / "gan_seg_best.pt"
        if not path.is_file():
            print(f"[full300] missing {path}", flush=True)
            continue
        model = load_benchmark_model(slug, str(path), device)
        for sig in levels:
            pr, rc, f1 = evaluate_centroids_noisy(
                model, ds, device, 6.0, sig, n_samples=300, seed=seed
            )
            rows.append(
                {
                    "model": display,
                    "slug": slug,
                    "noise_std": sig,
                    "centroid_f1": f1,
                    "precision": pr,
                    "recall": rc,
                    "n_patches": 300,
                    "seed": seed,
                    "ckpt": str(path.relative_to(ROOT)),
                }
            )
            print(f"[full300] {display:22s} σ={sig:.1f} F1={f1:.4f}", flush=True)

    path = out / "full300_gaussian_results.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[full300] wrote {path}", flush=True)


def write_protocol() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = """# Architecture-specific HPO protocol

## Goal
Select a learning rate per architecture on the diagnostic validation split.

## Locked (same for all models)
- Dataset: `data/processed/sm_bfo_com` (xy_COM), seed 42 split
- Batch 8, epochs 100, patience 15
- Loss: CombinedSegLoss pos_weight=18, λ_Dice=0.5
- Scheduler: ReduceLROnPlateau(factor=0.5, patience=5)
- Match tolerance: 6 px; logit threshold 0.0
- Selection metric: **lowest best validation loss** (clean val only)
- Stress-test metrics (Gaussian σ, few-shot, etc.) are **not** used for selection

## Tuned per architecture
| Model | Optimizer | LR grid | weight_decay |
|-------|-----------|---------|--------------|
| Hybrid-STEMSeg | Adam | 5e-5, 1e-4, 2e-4, 5e-4 | 1e-4 |
| Hybrid-NoTransformer | Adam | 5e-5, 1e-4, 2e-4, 5e-4, 1e-3 | 1e-4 |
| U-Net | Adam | 5e-5, 1e-4, 2e-4, 5e-4, 1e-3 | 1e-4 |
| DeepLabV3+ | Adam | 5e-5, 1e-4, 2e-4, 5e-4 | 1e-4 |
| SegFormer | AdamW (architecture-default) | 5e-5, 1e-4, 2e-4, 5e-4 | 1e-4 |

## Artifacts
- Trials: `gan_seg/checkpoints_hpo_search/<slug>__lr<lr>_<opt>/`
- Winners: `gan_seg/checkpoints_hpo_optimized/<slug>/`
- Eval: `results_communications_engineering/hpo_optimized/`
"""
    (OUT / "protocol.md").write_text(text, encoding="utf-8")


def optimizer_for(slug: str) -> str:
    return "adamw" if slug == "segformer" else "adam"


def lr_tag(lr: float) -> str:
    return f"{lr:g}".replace(".", "p")


def run_trial(base: Path, run: str, slug: str, lr: float, opt: str, pos_weight: float = 18.0) -> None:
    save = base / run
    log_path = save / "train_log.jsonl"
    done, _, stale = mask_train_resume_state(log_path)
    if (save / "gan_seg_best.pt").is_file() and (done >= 100 or stale >= 15):
        print(f"[skip] {run}", flush=True)
        return
    cmd = [
        sys.executable, "-m", "gan_seg.train_benchmark",
        "--model", slug, "--processed", "data/processed/sm_bfo_com",
        "--label-semantics", "xy_COM", "--checkpoints-base", str(base),
        "--run-name", run, "--save", str(save),
        "--batch", "8", "--epochs", "100", "--patience", "15",
        "--lr", str(lr), "--weight-decay", "1e-4", "--optimizer", opt,
        "--seed", "42", "--pos-weight", str(pos_weight), "--lambda-dice", "0.5",
        "--num-workers", "2",
    ]
    if (save / "gan_seg_last.pt").is_file():
        cmd += ["--resume", "last"]
    print(f"[train] {run}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def train_search(slugs: list[str], selected_only: bool = False) -> None:
    for slug in slugs:
        opt = optimizer_for(slug)
        for lr in [SELECTED_LRS[slug]] if selected_only else BASE_LRS + EXTRA_LRS.get(slug, []):
            run_trial(SEARCH_ROOT, f"{slug}__lr{lr_tag(lr)}_{opt}", slug, lr, opt)


def train_ablations() -> None:
    for lr in (1e-4, 2e-4):
        run_trial(ABL_ROOT, f"segformer__lr{lr_tag(lr)}_adam", "segformer", lr, "adam")
    for slug in ("segformer", "hybrid-nogan"):
        lr, opt = SELECTED_LRS[slug], optimizer_for(slug)
        for pw in (1, 5, 10):
            run_trial(PW_ROOT, f"{slug}__pw{pw}_lr{lr_tag(lr)}_{opt}", slug, lr, opt, float(pw))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("protocol", "train", "selected", "ablate", "select", "eval", "all"), default="all")
    ap.add_argument("--models", default=",".join(SELECTED_LRS), help="Comma-separated models to train")
    ap.add_argument("--seed", type=int, default=123, help="Noise seed for evaluation")
    args = ap.parse_args()
    slugs = [s.strip() for s in args.models.split(",") if s.strip()]

    if args.phase in ("protocol", "train", "selected", "all"):
        write_protocol()
    if args.phase in ("train", "all"):
        train_search(slugs)
    if args.phase == "selected":
        train_search(slugs, selected_only=True)
    if args.phase == "ablate":
        train_ablations()
    if args.phase in ("select", "selected", "all"):
        select_winners()
    if args.phase in ("eval", "all"):
        eval_full300(seed=args.seed)
    print(f"[done] phase={args.phase}", flush=True)


if __name__ == "__main__":
    main()
