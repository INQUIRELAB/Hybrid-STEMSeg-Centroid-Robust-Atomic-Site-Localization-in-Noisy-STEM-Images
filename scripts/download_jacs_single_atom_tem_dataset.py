#!/usr/bin/env python3
"""Download and extract the Pt/Fe single-atom STEM dataset (about 0.56 GB).

Dataset DOI: https://doi.org/10.5281/zenodo.5931544 (CC BY 4.0)
Only the manually labelled images and positions are used by this repository.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from _download import ROOT, download, verify

BASE = "https://zenodo.org/records/5931544/files"
ZIP_NAME = "Supplementary_data_ja-2021-12466d.zip"
DOI = "https://doi.org/10.5281/zenodo.5931544"
SHA256 = "4babeb645ea5ce89d9563ba2eb461b94cfe240060cf6356962b091a63cfd32e2"
USED_DIRS = ("01_groundtruth_labeled_images_manual/", "02_groundtruth_atomic_positions_manual/")
DEFAULT_OUT = ROOT / "external_stem_data" / "jacs_single_atom_TEM"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--no-verify", action="store_true", help="Only warn on a checksum mismatch")
    args = p.parse_args()

    zpath = args.out / ZIP_NAME
    download(f"{BASE}/{ZIP_NAME}?download=1", zpath)
    digest = verify(zpath, SHA256, strict=not args.no_verify)

    extracted = args.out / "extracted"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(extracted, members=[n for n in zf.namelist() if n.startswith(USED_DIRS)])

    from gan_seg.jacs_data import discover_pairs

    pairs = discover_pairs(extracted)
    if not pairs:
        raise SystemExit(f"No labelled frames found in {extracted}")
    manifest = {
        "dataset_doi": DOI,
        "license": "CC-BY-4.0",
        "sha256": digest,
        "n_frames": len(pairs),
        "frames": [{"id": r["id"], "category": r["category"]} for r in pairs],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(pairs)} labelled frames. Please cite {DOI} when using this dataset.")


if __name__ == "__main__":
    main()
