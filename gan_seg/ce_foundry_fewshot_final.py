"""
Sm-BFO → Foundry few-shot adaptation grid.

Protocol:
  - Fixed Foundry TVT split 209/45/45 (seed 42)
  - K frames sampled ONLY from train pool (deterministic per adaptation seed)
  - Same train IDs for all models at a given (K, seed)
  - Early stop / LR on Foundry val (never test)
  - Final metrics on Foundry held-out test once
  - K=0: zero-shot (no fine-tune)
  - Init: gan_seg/checkpoints_hpo_optimized
  - Outputs: results_communications_engineering/hpo_optimized/reviewer_followup/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gan_seg.foundry_data import (
    DEFAULT_FOUNDRY_ROOT,
    FoundrySTEMDataset,
    discover_records,
    train_val_test_split,
)
from gan_seg.losses import CombinedSegLoss
from gan_seg.train_benchmark import get_model
from gan_seg.train_foundry_fewshot import evaluate_records
from gan_seg.train_jacs_fewshot import load_pretrained, set_batchnorm_eval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup" / "foundry_fewshot"
CKPT_ROOT = ROOT / "results_communications_engineering" / "hpo_optimized" / "reviewer_followup" / "checkpoints_foundry_fewshot"
INIT_ROOT = ROOT / "gan_seg" / "checkpoints_hpo_optimized"

DISPLAY = {
    "hybrid-nogan": "Hybrid-STEMSeg",
    "unet": "UNet",
    "deeplabv3plus": "DeepLabV3+",
    "segformer": "SegFormer",
}


def select_k_train(train_pool: list[dict], k: int, seed: int) -> list[dict]:
    if k <= 0:
        return []
    if k > len(train_pool):
        raise ValueError(f"K={k} > train pool {len(train_pool)}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_pool))
    return [train_pool[i] for i in order[:k]]


def aggregate_test(rows: list[dict]) -> dict:
    if not rows:
        return {
            "test_f1": 0.0,
            "test_iou": 0.0,
            "test_precision": 0.0,
            "test_recall": 0.0,
            "n_test_frames": 0,
            "tp_proxy": 0,
            "fp_proxy": 0,
            "fn_proxy": 0,
        }
    # per-frame means; matched-atom counts not stored in evaluate_records — use sums of n_gt * recall etc approx
    f1 = float(np.mean([r["f1"] for r in rows]))
    iou = float(np.mean([r["iou"] for r in rows]))
    pr = float(np.mean([r["precision"] for r in rows]))
    rc = float(np.mean([r["recall"] for r in rows]))
    return {
        "test_f1": f1,
        "test_iou": iou,
        "test_precision": pr,
        "test_recall": rc,
        "n_test_frames": len(rows),
        "tp_proxy": "",
        "fp_proxy": "",
        "fn_proxy": "",
    }


def run_one(
    model_slug: str,
    k: int,
    seed: int,
    train_sel: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
    epochs: int,
    patience: int,
    lr: float,
    mask_sigma: float,
    match_px: float,
    freeze_bn: bool,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_path = INIT_ROOT / model_slug / "gan_seg_best.pt"
    if not init_path.is_file():
        raise FileNotFoundError(init_path)

    save_dir = CKPT_ROOT / f"n{k}_seed{seed}" / model_slug
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_path = save_dir / "summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    model = get_model(model_slug, device)
    load_pretrained(model, init_path, device, strict=True)

    t0 = time.perf_counter()
    best_epoch = -1

    if k == 0:
        # zero-shot
        test_rows = evaluate_records(model, test_recs, device, mask_sigma, match_px)
        agg = aggregate_test(test_rows)
        runtime = time.perf_counter() - t0
        # also log val for reference (not used for selection)
        val_rows = evaluate_records(model, val_recs, device, mask_sigma, match_px)
        val_f1 = float(np.mean([r["f1"] for r in val_rows])) if val_rows else float("nan")
        summary = {
            "model": model_slug,
            "display": DISPLAY[model_slug],
            "n_shot": 0,
            "seed": seed,
            "n_train": 0,
            "n_val": len(val_recs),
            "best_epoch": -1,
            "val_f1_at_best": val_f1,
            "adaptation_runtime_s": runtime,
            "train_ids": "",
            "init_ckpt": str(init_path.relative_to(ROOT)),
            **agg,
        }
        (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    train_loader = DataLoader(
        FoundrySTEMDataset(train_sel, mask_sigma=mask_sigma),
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        FoundrySTEMDataset(val_recs, mask_sigma=mask_sigma),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    loss_fn = CombinedSegLoss(pos_weight=18.0, dice_weight=0.5).to(device)

    best_val = math.inf
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        if freeze_bn:
            set_batchnorm_eval(model)
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            opt.zero_grad()
            loss = loss_fn(model(img), mask)
            loss.backward()
            opt.step()

        model.eval()
        sum_v, nv = 0.0, 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                sum_v += loss_fn(model(img), mask).item()
                nv += 1
        val_loss = sum_v / max(1, nv)
        scheduler.step(val_loss)

        ckpt = {
            "G": model.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "n_shot": k,
            "seed": seed,
            "train_ids": [r["id"] for r in train_sel],
            "protocol": "smbfo_to_foundry_fewshot_final",
        }
        torch.save(ckpt, save_dir / "gan_seg_last.pt")
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt, save_dir / "gan_seg_best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    best_path = save_dir / "gan_seg_best.pt"
    if best_path.is_file():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["G"])

    # val F1 at selected ckpt
    val_rows = evaluate_records(model, val_recs, device, mask_sigma, match_px)
    val_f1 = float(np.mean([r["f1"] for r in val_rows])) if val_rows else float("nan")

    test_rows = evaluate_records(model, test_recs, device, mask_sigma, match_px)
    agg = aggregate_test(test_rows)
    runtime = time.perf_counter() - t0

    # richer TP/FP/FN from per-frame precision/recall if possible
    # evaluate_records already has precision/recall; estimate from mean * n_gt not available
    summary = {
        "model": model_slug,
        "display": DISPLAY[model_slug],
        "n_shot": k,
        "seed": seed,
        "n_train": len(train_sel),
        "n_val": len(val_recs),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "val_f1_at_best": val_f1,
        "adaptation_runtime_s": runtime,
        "train_ids": ",".join(r["id"] for r in train_sel),
        "init_ckpt": str(init_path.relative_to(ROOT)),
        "lr": lr,
        "epochs_budget": epochs,
        "patience": patience,
        **agg,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # per-frame test CSV
    if test_rows:
        with (save_dir / "test_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
            w.writeheader()
            w.writerows(test_rows)
    return summary


def paired_stats(all_runs: list[dict], out: Path) -> None:
    rows = []
    for k in (1, 5, 10):
        for other in ("unet", "deeplabv3plus", "segformer"):
            deltas = []
            for seed in (101, 202, 303):
                a = [
                    float(r["test_f1"])
                    for r in all_runs
                    if r["model"] == "hybrid-nogan" and int(r["n_shot"]) == k and int(r["seed"]) == seed
                ]
                b = [
                    float(r["test_f1"])
                    for r in all_runs
                    if r["model"] == other and int(r["n_shot"]) == k and int(r["seed"]) == seed
                ]
                if a and b:
                    deltas.append(a[0] - b[0])
            if not deltas:
                continue
            arr = np.asarray(deltas)
            # bootstrap CI
            rng = np.random.default_rng(42)
            boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(2000)]
            rows.append(
                {
                    "n_shot": k,
                    "model_A": "hybrid-nogan",
                    "model_B": other,
                    "n_seeds": len(arr),
                    "mean_delta_F1": float(arr.mean()),
                    "std_delta_F1": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "ci95_low": float(np.quantile(boots, 0.025)),
                    "ci95_high": float(np.quantile(boots, 0.975)),
                    "note": "n=3 seeds; do not overstate significance",
                }
            )
    if rows:
        path = out / "foundry_fewshot_paired_deltas.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_FOUNDRY_ROOT)
    ap.add_argument("--models", type=str, default="hybrid-nogan,unet,deeplabv3plus,segformer")
    ap.add_argument("--seeds", type=str, default="101,202,303")
    ap.add_argument("--n-shots", type=str, default="0,1,3,5,10")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--mask-sigma", type=float, default=2.5)
    ap.add_argument("--centroid-match-px", type=float, default=6.0)
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    records = discover_records(args.data_root)
    train_pool, val_recs, test_recs = train_val_test_split(
        records, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.split_seed
    )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    n_shots = [int(x) for x in args.n_shots.split(",") if x.strip()]

    # Precompute shared train IDs
    selected_rows = []
    selections: dict[tuple[int, int], list[dict]] = {}
    for seed in seeds:
        for k in n_shots:
            sel = select_k_train(train_pool, k, seed) if k > 0 else []
            selections[(k, seed)] = sel
            selected_rows.append(
                {
                    "n_shot": k,
                    "seed": seed,
                    "train_ids": ",".join(r["id"] for r in sel),
                    "n_train": len(sel),
                    "n_val": len(val_recs),
                    "n_test": len(test_recs),
                    "split_seed": args.split_seed,
                }
            )
    with (OUT / "foundry_selected_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(selected_rows[0].keys()))
        w.writeheader()
        w.writerows(selected_rows)

    all_runs = []
    for k in n_shots:
        for seed in seeds:
            train_sel = selections[(k, seed)]
            for model in models:
                print(f"=== K={k} seed={seed} {model} ===", flush=True)
                summ = run_one(
                    model,
                    k,
                    seed,
                    train_sel,
                    val_recs,
                    test_recs,
                    args.epochs,
                    args.patience,
                    args.lr,
                    args.mask_sigma,
                    args.centroid_match_px,
                    freeze_bn=True,
                )
                print(
                    f"  test F1={summ['test_f1']:.4f} IoU={summ['test_iou']:.4f} "
                    f"best_ep={summ['best_epoch']} time={summ['adaptation_runtime_s']:.1f}s",
                    flush=True,
                )
                all_runs.append(summ)

    all_fieldnames = list(dict.fromkeys(k for r in all_runs for k in r.keys()))
    with (OUT / "foundry_fewshot_all_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_fieldnames, restval="")
        w.writeheader()
        w.writerows(all_runs)

    # Aggregate mean±SD
    agg = []
    for model in models:
        for k in n_shots:
            sub = [r for r in all_runs if r["model"] == model and int(r["n_shot"]) == k]
            if not sub:
                continue
            f1s = [float(r["test_f1"]) for r in sub]
            ious = [float(r["test_iou"]) for r in sub]
            agg.append(
                {
                    "model": model,
                    "display": DISPLAY[model],
                    "n_shot": k,
                    "n_seeds": len(sub),
                    "test_f1_mean": float(np.mean(f1s)),
                    "test_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                    "test_iou_mean": float(np.mean(ious)),
                    "test_iou_std": float(np.std(ious, ddof=1)) if len(ious) > 1 else 0.0,
                    "seeds": ",".join(str(s) for s in seeds),
                }
            )
    with (OUT / "foundry_fewshot_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)

    paired_stats(all_runs, OUT)

    (OUT / "foundry_protocol.md").write_text(
        "\n".join(
            [
                "# Foundry few-shot protocol (Sm-BFO → Foundry)",
                "",
                "## Split",
                f"- TVT seed `{args.split_seed}`: train={len(train_pool)} val={len(val_recs)} test={len(test_recs)}",
                "- Test never used for adaptation or early stopping",
                "- Val (45) used for ReduceLROnPlateau + early stop (identical across models/K)",
                "",
                "## Adaptation seeds",
                f"- `{seeds}`",
                "",
                "## Init",
                f"- `{INIT_ROOT.relative_to(ROOT)}/{{model}}/gan_seg_best.pt` (Sm-BFO)",
                "",
                "## Hyperparameters",
                f"- AdamW lr={args.lr}, weight_decay=1e-4",
                f"- epochs≤{args.epochs}, patience={args.patience}",
                "- CombinedSegLoss pos_weight=18, dice=0.5",
                "- freeze BN in train mode (`set_batchnorm_eval`)",
                "- batch_size=1, full fine-tune (no layer freeze)",
                "",
                "## Checkpoint selection",
                "- lowest validation segmentation loss",
                "",
                f"Checkpoints: `{CKPT_ROOT.relative_to(ROOT)}`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[DONE] wrote results under {OUT}")


if __name__ == "__main__":
    main()
