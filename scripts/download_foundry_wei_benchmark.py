#!/usr/bin/env python3
"""Download the Foundry atom-locating STEM benchmark (about 0.23 GB) and cache it as NPZ files.

Dataset page: https://www.materialsdatafacility.org/detail/foundry_wei_atom_locating_benchmark_v1.1
Dataset DOI:  https://doi.org/10.18126/e73h-3w6n (CC BY 4.0)

Keep wei_atom.h5 next to the cache: the split categories are read from its metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _download import ROOT, download, verify

DATASET_ID = "foundry_wei_atom_locating_benchmark_v1.1"
URL = f"https://data.materialsdatafacility.org/foundry/{DATASET_ID}/wei_atom.h5"
DOI = "https://doi.org/10.18126/e73h-3w6n"
SHA256 = "1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f"
DEFAULT_OUT = ROOT / "external_stem_data" / "foundry_wei_atom_locating"


def cache_from_hdf5(h5_path: Path, out_dir: Path) -> list[dict]:
    import h5py

    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    records = []
    with h5py.File(h5_path, "r") as f:
        for kid in f["imgs"].keys():
            if kid not in f["coords"]:
                continue
            img = np.asarray(f["imgs"][kid][...], dtype=np.float32)
            if img.ndim != 2:
                img = np.squeeze(img)
            if img.ndim != 2:
                continue
            xy = np.asarray(f["coords"][kid][...], dtype=np.float64)
            if xy.size == 0:
                xy = np.zeros((0, 2), dtype=np.float64)
            elif xy.ndim == 1:
                xy = xy.reshape(-1, 2)
            xy = xy[:, :2].copy()
            rel = f"samples/{kid.replace('/', '__').replace(' ', '_')}.npz"
            np.savez_compressed(out_dir / rel, image=img, coords_xy=xy, image_id=np.asarray(kid))
            records.append({"id": kid, "file": rel, "h": img.shape[0], "w": img.shape[1], "n_atoms": len(xy)})
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--url", default=URL)
    p.add_argument("--no-verify", action="store_true", help="Only warn on a checksum mismatch")
    args = p.parse_args()

    h5_path = args.out / "wei_atom.h5"
    download(args.url, h5_path)
    digest = verify(h5_path, SHA256, strict=not args.no_verify)
    records = cache_from_hdf5(h5_path, args.out)
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_doi": DOI,
        "license": "CC-BY 4.0",
        "source_h5": h5_path.name,
        "sha256": digest,
        "n_images": len(records),
        "records": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} images. Please cite {DOI} when using this dataset.")


if __name__ == "__main__":
    main()
