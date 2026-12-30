#!/usr/bin/env python3
"""Build every processed dataset used in this work and check it against data/split_recipe_sm_bfo_com.json.

Stages:
  diagnostic   11/3 split with xy_COM targets (data/processed/sm_bfo_com)
  xy_atms      11/3 split with xy_atms targets (data/processed/sm_bfo_centroid)
  holdout      three 9/2/3 parent-holdout splits with xy_COM targets
  individual   the same holdout splits with xy_atms targets
  external     download Pt/Fe and Foundry data and check their splits
  verify       only check what is already built

Existing datasets are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

from _download import ROOT

RECIPE = ROOT / "data" / "split_recipe_sm_bfo_com.json"
RR = "results_communications_engineering/reviewer_resolution"
IND = "results_communications_engineering/hpo_optimized/reviewer_followup/individual_column_parent_holdout/data"
SEEDS = (42, 101, 202)
DATASETS = {
    "sm_bfo_com": "data/processed/sm_bfo_com",
    "sm_bfo_centroid": "data/processed/sm_bfo_centroid",
    **{f"holdout_s{s}": f"{RR}/data_parent_holdout/split_s{s}" for s in SEEDS},
    **{f"individual_s{s}": f"{IND}/split_s{s}" for s in SEEDS},
}


def run(*args: str) -> None:
    print("$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def fingerprint(rel: str) -> dict:
    """Split membership, patch counts and summary statistics of one processed dataset."""
    root = ROOT / rel
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    out: dict = {"path": rel, "splits": {}}
    for split, info in man["splits"].items():
        n = fg = 0
        img_abs = 0.0
        for shard in info["shards"]:
            with np.load(root / shard) as z:
                masks, images = z["masks"], z["images"]
                n += len(masks)
                fg += int((masks > 0.5).sum())
                img_abs += float(np.abs(images).sum(dtype=np.float64))
        out["splits"][split] = {
            "keys": man[f"{split}_keys"],
            "n_patches": n,
            "foreground_pixels": fg,
            "mean_abs_intensity": round(img_abs / (n * 256 * 256), 5),
        }
    return out


def external_fingerprint() -> dict:
    from gan_seg.foundry_data import discover_records, train_val_test_split
    from gan_seg.jacs_data import DEFAULT_JACS_EXTRACTED, discover_pairs

    pairs = discover_pairs(DEFAULT_JACS_EXTRACTED)
    order = np.random.default_rng(42).permutation(len(pairs)).tolist()
    n_test = max(5, int(round(0.2 * len(pairs))))
    records = discover_records()
    splits = dict(zip(("train", "val", "test"), train_val_test_split(records, 0.15, 0.15, 42)))
    return {
        "ptfe": {"n_frames": len(pairs), "test_ids": [pairs[i]["id"] for i in order[:n_test]]},
        "foundry": {
            "n_frames": len(records),
            **{f"n_{k}": len(v) for k, v in splits.items()},
            "split_sha256": hashlib.sha256(
                json.dumps({k: [r["id"] for r in v] for k, v in splits.items()}).encode()
            ).hexdigest(),
        },
    }


def compare(name: str, got: dict, ref: dict) -> bool:
    ok = True
    for split, r in ref["splits"].items():
        g = got["splits"].get(split, {})
        # Small tolerances absorb floating-point differences between platforms.
        good = (
            g.get("keys") == r["keys"]
            and g.get("n_patches") == r["n_patches"]
            and abs(g["foreground_pixels"] - r["foreground_pixels"]) <= 1e-4 * r["foreground_pixels"]
            and abs(g["mean_abs_intensity"] - r["mean_abs_intensity"]) <= 1e-3
        )
        print(f"  [{'OK' if good else 'MISMATCH'}] {name}/{split}: {g.get('n_patches')} patches")
        ok &= good
    return ok


def main() -> None:
    stages = ("diagnostic", "xy_atms", "holdout", "individual", "external", "verify")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", default="diagnostic,xy_atms,holdout,individual,external")
    args = p.parse_args()
    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(todo) - set(stages)
    if unknown:
        p.error(f"unknown stages: {sorted(unknown)}")
    os.chdir(ROOT)
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))

    def built(name: str) -> bool:
        return (ROOT / DATASETS[name] / "manifest.json").is_file()

    check: list[str] = []
    if any(s in todo for s in stages[:4]):
        run("scripts/download_sm_bfo_dataset.py")
    if "diagnostic" in todo:
        if not built("sm_bfo_com"):
            run("-m", "gan_seg.preprocess_dataset", "--out", DATASETS["sm_bfo_com"])
        check.append("sm_bfo_com")
    if "xy_atms" in todo:
        if not built("sm_bfo_centroid"):
            run("-m", "gan_seg.preprocess_dataset", "--use-atms", "--out", DATASETS["sm_bfo_centroid"])
        check.append("sm_bfo_centroid")
    if "holdout" in todo or "individual" in todo:
        run("-m", "gan_seg.ce_reviewer_resolution", "--phase", "prepare")
        check += [f"holdout_s{s}" for s in SEEDS]
    if "individual" in todo:
        run("-m", "gan_seg.ce_eval_individual_column_parent_holdout", "--phase", "preprocess")
        check += [f"individual_s{s}" for s in SEEDS]
    if "verify" in todo:
        check = [n for n in DATASETS if built(n)]

    ok = True
    for name in check:
        ok &= compare(name, fingerprint(DATASETS[name]), recipe["datasets"][name])

    ext_ready = (ROOT / "external_stem_data/foundry_wei_atom_locating/manifest.json").is_file()
    if "external" in todo:
        run("scripts/download_jacs_single_atom_tem_dataset.py")
        run("scripts/download_foundry_wei_benchmark.py")
    if "external" in todo or ("verify" in todo and ext_ready):
        got = external_fingerprint()
        for name, ref in recipe["external"].items():
            good = got[name] == ref
            print(f"  [{'OK' if good else 'MISMATCH'}] {name}: {got[name]['n_frames']} frames")
            ok &= good
    if not ok:
        raise SystemExit("Some datasets differ from the reference recipe.")
    print("Datasets ready.")


if __name__ == "__main__":
    main()
