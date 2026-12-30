"""Foundry Wei atom-locating STEM benchmark helpers (DOI 10.18126/e73h-3w6n)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from gan_seg.dataset_patches import build_atom_mask_from_com
from gan_seg.jacs_data import crop_div8, normalize_patch2d

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOUNDRY_ROOT = ROOT / "external_stem_data" / "foundry_wei_atom_locating"
# HybridUNetTransformerBinary max_seq=4096 ⇒ at most 64×64 tokens after /8 ⇒ 512×512 input
DEFAULT_MAX_SIDE = 512


def center_crop_max_side(
    img: np.ndarray,
    coords_yx: np.ndarray,
    max_side: int = DEFAULT_MAX_SIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Center-crop so max(H, W) <= max_side (keeps atom coords inside)."""
    h, w = int(img.shape[0]), int(img.shape[1])
    if h <= max_side and w <= max_side:
        return img, coords_yx
    ch = min(h, max_side)
    cw = min(w, max_side)
    top = (h - ch) // 2
    left = (w - cw) // 2
    img_c = img[top : top + ch, left : left + cw].copy()
    if len(coords_yx) == 0:
        return img_c, coords_yx
    cy = coords_yx[:, 0] - top
    cx = coords_yx[:, 1] - left
    inside = (cy >= 0) & (cy < ch) & (cx >= 0) & (cx < cw)
    return img_c, np.column_stack([cy[inside], cx[inside]])


def prepare_image_coords(
    img: np.ndarray,
    coords_yx: np.ndarray,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop to max_side then to a multiple of `multiple`.

    Default multiple=16 so DeepLabV3+ (encoder stride 16) accepts Foundry frames;
    16 is also divisible by 8 for Hybrid-STEMSeg.
    """
    img, coords_yx = center_crop_max_side(img, coords_yx, max_side=max_side)
    return crop_div8(img, coords_yx, multiple=multiple)


def load_manifest(root: Path | str = DEFAULT_FOUNDRY_ROOT) -> dict:
    root = Path(root)
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run:\n"
            "  python scripts/download_foundry_wei_benchmark.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _load_hdf5_categories(root: Path) -> dict[str, dict[str, str]]:
    """Optional enrichment from wei_atom.h5 metadata table (material / type)."""
    h5_path = root / "wei_atom.h5"
    if not h5_path.is_file():
        return {}
    try:
        import h5py
    except ImportError:
        return {}
    out: dict[str, dict[str, str]] = {}
    with h5py.File(h5_path, "r") as f:
        if "metadata" not in f or "table" not in f["metadata"]:
            return {}
        table = f["metadata"]["table"]
        for row in table:
            try:
                vb1 = row["values_block_1"]
                kid = vb1[0].decode("utf-8", errors="ignore").strip()
                material = vb1[1].decode("utf-8", errors="ignore").strip()
                dtype = vb1[3].decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            # Coarse category for stratification / reporting
            low = material.lower()
            if "srtio3" in low:
                cat = "SrTiO3"
            elif "ws2" in low:
                cat = "WS2"
            else:
                cat = "other_lattice"
            if dtype.lower().startswith("sim"):
                cat = f"sim_{cat}"
            elif dtype.lower().startswith("exp"):
                cat = f"exp_{cat}"
            out[kid] = {"category": cat, "material": material, "type": dtype}
    return out


def discover_records(root: Path | str = DEFAULT_FOUNDRY_ROOT) -> list[dict]:
    """List image records from local Foundry cache (sorted by id)."""
    root = Path(root)
    man = load_manifest(root)
    meta = _load_hdf5_categories(root)
    records: list[dict] = []
    for rec in man.get("records", []):
        npz = root / rec["file"]
        if not npz.is_file():
            continue
        sid = str(rec["id"])
        # Strip any split/ prefix from Foundry keys
        sid_key = sid.split("/")[-1]
        info = meta.get(sid_key) or meta.get(sid) or {}
        cat = info.get("category") or "other"
        records.append(
            {
                "id": sid,
                "file": str(npz.resolve()),
                "category": cat,
                "material": info.get("material", ""),
                "type": info.get("type", ""),
                "h": int(rec.get("h", 0)),
                "w": int(rec.get("w", 0)),
                "n_atoms": int(rec.get("n_atoms", 0)),
            }
        )
    records.sort(key=lambda r: r["id"])
    return records


def load_sample(npz_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Return (image HxW float32, coords_yx Nx2) — Foundry stores (x,y)."""
    data = np.load(str(npz_path), allow_pickle=True)
    img = np.asarray(data["image"], dtype=np.float32)
    if img.ndim != 2:
        img = np.squeeze(img)
    xy = np.asarray(data["coords_xy"], dtype=np.float64)
    if xy.ndim == 1:
        xy = xy.reshape(-1, 2) if xy.size else np.zeros((0, 2), dtype=np.float64)
    # Foundry docs use scatter(coords[:,0], coords[:,1]) as (x,y) = (col, row)
    coords_yx = np.column_stack([xy[:, 1], xy[:, 0]]) if len(xy) else np.zeros((0, 2))
    return img, coords_yx


def train_val_test_split(
    records: list[dict],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Seeded stratified train / val / test split (default ~70/15/15).

    Val is for early stopping / LR; test is held out for final metrics only.
    """
    if not records:
        raise ValueError("No Foundry records to split")
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1.0:
        raise ValueError(f"Invalid fracs: val={val_frac} test={test_frac}")

    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[dict]] = {}
    for r in records:
        by_cat.setdefault(r.get("category", "other"), []).append(r)

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for _cat, group in sorted(by_cat.items()):
        order = rng.permutation(len(group))
        n = len(group)
        if n == 1:
            train.append(group[order[0]])
            continue
        if n == 2:
            # Prefer train + test when no room for three-way
            if test_frac > 0:
                test.append(group[order[0]])
                train.append(group[order[1]])
            else:
                val.append(group[order[0]])
                train.append(group[order[1]])
            continue

        n_test = int(round(n * test_frac)) if test_frac > 0 else 0
        n_val = int(round(n * val_frac)) if val_frac > 0 else 0
        # Keep at least one train sample
        n_test = min(n_test, n - 1)
        n_val = min(n_val, n - 1 - n_test)
        if n >= 5:
            n_test = max(n_test, 1) if test_frac > 0 else 0
            n_val = max(n_val, 1) if val_frac > 0 else 0
            while n_test + n_val >= n:
                if n_val > n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1
                else:
                    break
        for i, idx in enumerate(order):
            if i < n_test:
                test.append(group[idx])
            elif i < n_test + n_val:
                val.append(group[idx])
            else:
                train.append(group[idx])

    if not train:
        # Tiny dataset fallback: put almost everything in train
        train = list(records)
        val, test = [], []
        if len(train) > 2 and test_frac > 0:
            test = [train.pop()]
        if len(train) > 1 and val_frac > 0:
            val = [train.pop()]

    train.sort(key=lambda r: r["id"])
    val.sort(key=lambda r: r["id"])
    test.sort(key=lambda r: r["id"])
    return train, val, test


class FoundrySTEMDataset(Dataset):
    """One sample = one Foundry STEM frame (div8 crop) + Gaussian atom mask."""

    def __init__(self, records: list[dict], mask_sigma: float = 2.5):
        self.records = records
        self.mask_sigma = mask_sigma

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img, coords_yx = load_sample(rec["file"])
        if len(coords_yx) == 0:
            raise ValueError(f"No coords: {rec['id']}")
        img_c, coords_c = prepare_image_coords(img, coords_yx)
        if len(coords_c) < 1:
            raise ValueError(f"No atoms in crop: {rec['id']}")
        h, w = img_c.shape
        mask = build_atom_mask_from_com(h, w, coords_c, 0, 0, sigma=self.mask_sigma)
        x = normalize_patch2d(img_c)
        y = mask[np.newaxis, ...].astype(np.float32)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
