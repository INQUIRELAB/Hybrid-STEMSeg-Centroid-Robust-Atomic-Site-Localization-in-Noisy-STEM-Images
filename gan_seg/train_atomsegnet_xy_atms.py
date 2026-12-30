"""Train the AtomSegNet U-Net (sigmoid output) on sm_bfo_centroid (xy_atms) shards."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gan_seg.dataset_preprocessed import ShardedPatchDataset
from gan_seg.experiment_io import (
    build_run_name,
    load_config,
    mask_train_resume_state,
    relative_path,
    save_config,
)
from gan_seg.models_atomsegnet import AtomSegNetUNet

DEFAULTS = {"batch_size": 8, "epochs": 100, "lr": 1e-3, "patience": 15, "seed": 42, "log_every_steps": 100}


def parse_args():
    p = argparse.ArgumentParser(description="Train AtomSegNet U-Net on xy_atms shards")
    p.add_argument("--config", type=str, default="")
    p.add_argument("--processed", type=str, default="")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--save", type=str, default="")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--init-pretrained", type=str, default="")
    p.add_argument("--log-every-steps", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=-1)
    p.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default="",
    )
    p.add_argument("--no-pin-memory", action="store_true")
    return p.parse_args()


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.config:
        cfg = load_config(args.config)
    ds = cfg.setdefault("dataset", {})
    proc = relative_path(args.processed or ds.get("processed_root", "data/processed/sm_bfo_centroid"))
    ds["processed_root"] = proc
    ds.setdefault("label_semantics", "xy_atms")
    if args.run_name:
        cfg["run_name"] = args.run_name
    tr = cfg.setdefault("training", {})
    for k, v in [
        ("batch_size", args.batch),
        ("epochs", args.epochs),
        ("lr", args.lr),
        ("patience", args.patience),
        ("seed", args.seed),
        ("log_every_steps", args.log_every_steps),
    ]:
        if v is not None:
            tr[k] = v
        else:
            tr.setdefault(k, DEFAULTS[k])
    seed = int(tr.get("seed", 42))
    if not cfg.get("run_name"):
        cfg["run_name"] = build_run_name(proc, "atomsegnet", "unet", seed, None)
    if args.init_pretrained:
        cfg.setdefault("atomsegnet", {})["init_pretrained"] = args.init_pretrained
    return cfg


def resolve_save_dir(cfg: dict[str, Any], args: argparse.Namespace) -> Path:
    if args.save:
        return Path(args.save)
    base = Path(cfg.get("output", {}).get("checkpoints_base", "gan_seg/checkpoints_runs"))
    return base / cfg["run_name"]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_pretrained(model: AtomSegNetUNet, path: Path, device: torch.device) -> None:
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "G" in state:
        state = state["G"]
    model.load_state_dict(state, strict=False)
    print(f"[init] loaded pretrained weights from {path}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = config_from_args(args)
    save_dir = resolve_save_dir(cfg, args)
    save_dir.mkdir(parents=True, exist_ok=True)

    processed = cfg["dataset"]["processed_root"]
    full_config = {**cfg, "save_dir": relative_path(save_dir), "task": "atomsegnet_unet"}
    save_config(save_dir / "config.json", full_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg["training"]["seed"]))

    train_ds = ShardedPatchDataset(processed, split="train")
    val_ds = ShardedPatchDataset(processed, split="val")
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = (
        args.num_workers
        if args.num_workers >= 0
        else int(cfg["training"].get("num_workers", 4))
    )
    pin_memory = torch.cuda.is_available() and not args.no_pin_memory
    loader_kw = dict(num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    model = AtomSegNetUNet(colordim=1).to(device)
    init_path = cfg.get("atomsegnet", {}).get("init_pretrained") or args.init_pretrained
    if init_path:
        load_pretrained(model, Path(init_path), device)
    else:
        model.init_weights()

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    loss_fn = nn.BCELoss()

    log_path = save_dir / "train_log.jsonl"
    best_val = math.inf
    epochs_no_improve = 0
    start_epoch = 0
    log_every = int(cfg["training"].get("log_every_steps", 100))

    if args.resume:
        ckpt_path = save_dir / "gan_seg_last.pt" if args.resume == "last" else Path(args.resume)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["G"])
        start_epoch, best_val, epochs_no_improve = mask_train_resume_state(log_path)
        if start_epoch <= int(ckpt.get("epoch", start_epoch - 1)):
            start_epoch = int(ckpt["epoch"]) + 1
        print(f"[resume] {ckpt_path} -> epoch {start_epoch}", flush=True)

    max_epochs = int(cfg["training"]["epochs"])
    for epoch in range(start_epoch, max_epochs):
        model.train()
        sum_loss = 0.0
        n_steps = 0
        for i, (img, mask) in enumerate(train_loader):
            img, mask = img.to(device), mask.to(device)
            opt.zero_grad()
            pred = model(img)
            loss = loss_fn(pred, mask)
            loss.backward()
            opt.step()
            sum_loss += loss.item()
            n_steps += 1
            if i % log_every == 0:
                print(f"[atomsegnet] epoch {epoch} step {i} loss={loss.item():.4f}", flush=True)

        model.eval()
        sum_vloss = 0.0
        n_val = 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                loss = loss_fn(model(img), mask)
                sum_vloss += loss.item() * img.size(0)
                n_val += img.size(0)
        val_loss = sum_vloss / max(1, n_val)
        train_loss = sum_loss / max(1, n_steps)
        print(
            f"[atomsegnet] epoch {epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}",
            flush=True,
        )
        append_jsonl(log_path, {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        scheduler.step(val_loss)
        ckpt = {
            "G": model.state_dict(),
            "epoch": epoch,
            "config": full_config,
            "args": {
                "model": "atomsegnet-unet",
                "backend": "atomsegnet",
                "processed": processed,
                "label_semantics": "xy_atms",
            },
            "val_seg": val_loss,
        }
        torch.save(ckpt, save_dir / "gan_seg_last.pt")
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(ckpt, save_dir / "gan_seg_best.pt")
            print(f"  -> new best val {best_val:.6f}", flush=True)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= int(cfg["training"]["patience"]):
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

    print(f"Done. {save_dir / 'gan_seg_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
