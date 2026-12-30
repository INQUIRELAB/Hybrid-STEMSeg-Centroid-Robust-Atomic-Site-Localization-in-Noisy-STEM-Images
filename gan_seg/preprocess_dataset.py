"""Build the 11/3 diagnostic Sm-BFO split as sharded patches.

Steps: replace NaN/Inf with 0, split parent frames into train/val, draw random
crops, z-score each crop (clipped to [-6, 6]) and rasterize binary target masks.

Examples:
  python -m gan_seg.preprocess_dataset
  python -m gan_seg.preprocess_dataset --use-atms --out data/processed/sm_bfo_centroid
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from gan_seg.dataset_patches import build_atom_mask_from_com


def clean_image(img: np.ndarray) -> Tuple[np.ndarray, bool]:
    """float32 HxW, NaN/Inf -> 0. Returns (array, had_invalid)."""
    a = np.asarray(img, dtype=np.float32)
    bad = np.isnan(a).any() or np.isinf(a).any()
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a, bad


def sample_patch(
    img: np.ndarray,
    com: np.ndarray,
    patch_size: int,
    sigma: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """One normalized (1,H,W) image patch and its (1,H,W) binary mask."""
    h, w = img.shape
    ps = patch_size
    # Resample nearly constant crops a few times.
    for _ in range(10):
        top = int(rng.integers(0, h - ps + 1))
        left = int(rng.integers(0, w - ps + 1))
        patch = img[top : top + ps, left : left + ps].copy()
        sd = float(patch.std())
        if sd >= 1e-3:
            break
    mask = build_atom_mask_from_com(ps, ps, com, top, left, sigma)
    p = patch[np.newaxis, ...]
    mu, sd = float(p.mean()), float(p.std()) + 1e-6
    p = ((p - mu) / sd).astype(np.float32)
    p = np.clip(p, -6.0, 6.0)
    m = mask.astype(np.float32)[np.newaxis, ...]
    return p, m


def com_density_per_mpix(entry: Dict) -> float:
    """Annotated columns (xy_atms) per megapixel, used for split stratification.

    Both target types use this density so they share the same split.
    """
    img = np.asarray(entry["main_image"])
    h, w = img.shape
    ncom = int(np.asarray(entry["xy_atms"]).shape[0])
    return float(ncom / (h * w / 1e6))


def stratified_split_by_density(
    raw: Dict,
    keys: List[str],
    n_val: int,
    seed: int,
    force_train_keys: List[str] | None = None,
) -> Tuple[List[str], List[str], List[Tuple[str, float]]]:
    """
    Split keys into train/val by taking evenly spaced positions in density order.
    """
    force_train = set(force_train_keys or [])
    keys2 = [k for k in keys if k not in force_train]
    dens = [(k, com_density_per_mpix(raw[k])) for k in keys2]
    dens.sort(key=lambda t: t[1])  # low -> high
    if n_val <= 0:
        return keys, [], dens
    if n_val >= len(dens):
        n_val = max(1, len(dens) - 1)
    rng = np.random.default_rng(seed)
    # pick approximately evenly across density with random tie-break jitter
    positions = np.linspace(0, len(dens) - 1, n_val, dtype=int).tolist()
    positions = sorted(set(positions))
    while len(positions) < n_val:
        positions.append(int(rng.integers(0, len(dens))))
        positions = sorted(set(positions))
    positions = positions[:n_val]
    val_set = {dens[i][0] for i in positions}
    train_keys = [k for k in keys if k not in val_set]
    # forced train keys always included
    for k in force_train:
        if k in keys and k not in train_keys:
            train_keys.append(k)
    train_keys = sorted(train_keys)
    val_keys = sorted(list(val_set))
    return train_keys, val_keys, dens


def write_shards(
    out_root: Path,
    split_name: str,
    patches: List[Tuple[np.ndarray, np.ndarray]],
    shard_size: int,
) -> Tuple[List[str], List[int]]:
    out_dir = out_root / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_shards: List[str] = []
    counts: List[int] = []
    for start in range(0, len(patches), shard_size):
        chunk = patches[start : start + shard_size]
        xs = np.stack([c[0] for c in chunk], axis=0)
        ys = np.stack([c[1] for c in chunk], axis=0)
        name = f"shard_{len(rel_shards):05d}.npz"
        np.savez_compressed(out_dir / name, images=xs, masks=ys)
        rel_shards.append(f"{split_name}/{name}")
        counts.append(xs.shape[0])
    return rel_shards, counts


def parse_args():
    p = argparse.ArgumentParser(description="Preprocess Sm-BFO into the 11/3 diagnostic split")
    p.add_argument("--source", type=str, default="data/SmBFO_composition_series.npy")
    p.add_argument("--out", type=str, default="data/processed/sm_bfo_com")
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--sigma", type=float, default=3.0, help="Gaussian sigma of the target mask (pixels)")
    p.add_argument("--patches-per-key-train", type=int, default=400)
    p.add_argument("--patches-per-key-val", type=int, default=100)
    p.add_argument("--val-key-fraction", type=float, default=0.22)
    p.add_argument("--use-atms", action="store_true", help="Use xy_atms instead of xy_COM")
    p.add_argument("--shard-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-train-keys", type=str, default="Sm_7_0")
    return p.parse_args()


def main():
    args = parse_args()
    src = Path(args.source)
    if not src.is_file():
        raise SystemExit(f"Missing source: {src}. Run scripts/download_sm_bfo_dataset.py first.")

    ps = args.patch_size
    if ps % 8 != 0:
        raise SystemExit("--patch-size must be divisible by 8")

    raw: Dict = np.load(src, allow_pickle=True)[()]
    keys = sorted(raw.keys())
    n = len(keys)
    if n < 2:
        raise SystemExit("Need at least 2 composition keys for train/val split")

    n_val = max(1, int(round(args.val_key_fraction * n)))
    n_val = min(n_val, n - 1)
    force_train_keys = [k.strip() for k in args.force_train_keys.split(",") if k.strip()]
    train_keys, val_keys, dens_table = stratified_split_by_density(
        raw, keys, n_val=n_val, seed=args.seed, force_train_keys=force_train_keys
    )

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    keys_with_nan = [k for k in keys if clean_image(raw[k]["main_image"])[1]]
    com_key = "xy_atms" if args.use_atms else "xy_COM"

    def collect_for_key_list(key_list, n_per_key, rng):
        patches = []
        for k in key_list:
            entry = raw[k]
            img, _ = clean_image(entry["main_image"])
            com = np.asarray(entry[com_key], dtype=np.float64)
            h, w = img.shape
            if h < ps or w < ps:
                raise ValueError(f"Key {k}: image {h}x{w} smaller than patch {ps}")
            for _ in range(n_per_key):
                patches.append(sample_patch(img, com, ps, args.sigma, rng))
        return patches

    train_patches = collect_for_key_list(
        train_keys, args.patches_per_key_train, np.random.default_rng(args.seed + 1)
    )
    val_patches = collect_for_key_list(val_keys, args.patches_per_key_val, np.random.default_rng(args.seed + 2))
    train_shards, train_counts = write_shards(out_root, "train", train_patches, args.shard_size)
    val_shards, val_counts = write_shards(out_root, "val", val_patches, args.shard_size)

    manifest = {
        "version": 1,
        "source": src.name,
        "label_field": com_key,
        "patch_size": ps,
        "sigma": args.sigma,
        "seed": args.seed,
        "split_strategy": "stratified_by_com_density",
        "forced_train_keys": force_train_keys,
        "com_density_table_sorted": dens_table,
        "train_keys": train_keys,
        "val_keys": val_keys,
        "keys_with_nan_cleaned": keys_with_nan,
        "patches_per_key_train": args.patches_per_key_train,
        "patches_per_key_val": args.patches_per_key_val,
        "splits": {
            "train": {"shards": train_shards, "counts": train_counts},
            "val": {"shards": val_shards, "counts": val_counts},
        },
        "total_train": len(train_patches),
        "total_val": len(val_patches),
    }
    man_path = out_root / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {man_path}")
    print(
        f"Train: {len(train_patches)} patches ({len(train_keys)} keys), "
        f"Val: {len(val_patches)} patches ({len(val_keys)} keys)"
    )


if __name__ == "__main__":
    main()
