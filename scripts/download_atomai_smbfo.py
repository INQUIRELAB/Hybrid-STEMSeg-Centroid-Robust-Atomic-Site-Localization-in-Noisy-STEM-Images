#!/usr/bin/env python3
"""Alternative Sm-BFO download through AtomAI (same file as download_sm_bfo_dataset.py)."""

from __future__ import annotations

import argparse

from _download import ROOT
from download_sm_bfo_dataset import DEFAULT_OUT, finish


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-verify", action="store_true", help="Only warn on a checksum mismatch")
    args = p.parse_args()

    from atomai.utils import datasets

    (ROOT / "data").mkdir(exist_ok=True)
    data = datasets.stem_smbfo(download=not DEFAULT_OUT.is_file(), filedir=str(DEFAULT_OUT.parent))
    print(f"Loaded {len(data)} parent frames: {', '.join(sorted(data))}")
    finish(DEFAULT_OUT, check=not args.no_verify)


if __name__ == "__main__":
    main()
