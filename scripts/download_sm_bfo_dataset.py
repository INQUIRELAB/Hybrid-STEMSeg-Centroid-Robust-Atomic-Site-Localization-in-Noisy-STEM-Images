#!/usr/bin/env python3
"""Download the public Sm-BFO composition-series STEM dataset (about 2.2 GB).

Zenodo record: https://zenodo.org/records/4876786
Dataset DOI:   https://doi.org/10.13139/ORNLNCCS/1773704
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _download import ROOT, download, verify

URL = "https://zenodo.org/records/4876786/files/composition_series_dict_full.npy?download=1"
DOI = "https://doi.org/10.13139/ORNLNCCS/1773704"
SHA256 = "3051e9d4f834219033c026d5276692648f2ab6d678940e6e6917fb725e88fcc0"
DEFAULT_OUT = ROOT / "data" / "SmBFO_composition_series.npy"


def finish(out: Path, check: bool = True) -> None:
    digest = verify(out, SHA256, strict=check)
    manifest = {
        "filename": out.name,
        "size_bytes": out.stat().st_size,
        "sha256": digest,
        "source_url": URL,
        "dataset_doi": DOI,
    }
    (out.parent / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Please cite {DOI} when using this dataset.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--url", default=URL)
    p.add_argument("--no-verify", action="store_true", help="Only warn on a checksum mismatch")
    args = p.parse_args()
    download(args.url, args.out)
    finish(args.out, check=not args.no_verify)


if __name__ == "__main__":
    main()
