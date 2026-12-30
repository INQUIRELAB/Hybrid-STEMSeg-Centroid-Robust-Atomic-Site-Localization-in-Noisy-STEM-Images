"""Run groups of experiments in dependency order.

  python -m gan_seg.run_pipeline --list
  python -m gan_seg.run_pipeline train-diagnostic eval-diagnostic
  python -m gan_seg.run_pipeline all --fast
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stages(fast: bool) -> dict[str, list[list[str]]]:
    def fu(*phases):
        return [["ce_reviewer_hpo_followup", "--phase", p] for p in phases]

    return {
        "train-diagnostic": [
            ["ce_arch_hpo_pipeline", "--phase", "selected" if fast else "all"]
        ],
        "train-ablations": [["ce_arch_hpo_pipeline", "--phase", "ablate"]],
        "train-holdout": [
            ["ce_reviewer_resolution", "--phase", "prepare"],
            ["ce_arch_hpo_parent_holdout", "--phase", "selected" if fast else "all"],
            ["ce_reviewer_resolution", "--phase", "parent"],
        ],
        "train-individual": [
            ["ce_eval_individual_column_parent_holdout", "--phase", "train"],
            ["ce_update_alt_target_comparisons", "--phase", "train"],
        ],
        "eval-diagnostic": [
            ["ce_arch_hpo_pipeline", "--phase", "eval"],
            *fu("audits", "matching", "downstream"),
            ["ce_recalc_structural_errors"],
            ["ce_verify_com_vs_atms"],
            ["ce_efficiency_benchmark"],
        ],
        "eval-ablations": fu("all_trials", "pos_weight"),
        "eval-external": [*fu("ptfe", "foundry", "summary")],
        "eval-holdout": [
            ["ce_arch_hpo_parent_holdout", "--phase", "eval"],
            ["ce_eval_parent_holdout_geometry"],
            ["ce_audit_reference_raster_floor"],
            ["ce_eval_match_tolerance_empty_patch"],
            ["ce_investigate_sm70_spacing"],
            ["ce_eval_lattice_deformation"],
            ["ce_eval_conventional_gaussian"],
            ["ce_eval_scan_distortion"],
            ["ce_eval_blind_spatial_scale"],
            ["ce_eval_coordinate_alignment"],
            ["ce_eval_equal_area_scale"],
            ["ce_eval_matched_region_structure"],
            ["ce_eval_fair_conventional"],
            *(
                [["ce_eval_essential_corrections", "--task", t] for t in ("E1", "E2", "E4", "E5", "E6", "E3")]
                if fast
                else [["ce_eval_essential_corrections", "--task", "ALL"]]
            ),
        ],
        "eval-individual": [
            ["ce_eval_individual_column_parent_holdout", "--phase", "eval"],
            ["ce_update_alt_target_comparisons", "--phase", "audit"],
            ["ce_update_alt_target_comparisons", "--phase", "eval"],
        ],
        "eval-additional": [
            ["ce_eval_recommended_analyses", "--task", "ALL"],
            ["ce_eval_a1_micro_p202", "--task", "A1R" if fast else "ALL"],
        ],
    }


def main() -> None:
    names = list(stages(False))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="STAGE")
    ap.add_argument("--list", action="store_true", help="Show the commands in each stage")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Train only the published winning learning rates; skips the analyses that need the full search grid",
    )
    ap.add_argument("--keep-going", action="store_true", help="Continue after a failed command")
    args = ap.parse_args()
    table = stages(args.fast)

    if args.list or not args.stages:
        for name, cmds in table.items():
            print(name)
            for c in cmds:
                print("    python -m gan_seg." + " ".join(c))
        return

    chosen: list[str] = []
    for s in args.stages:
        if s == "all":
            chosen += [n for n in names if not (args.fast and n.endswith("ablations"))]
        elif s == "eval":
            chosen += [n for n in names if n.startswith("eval") and not (args.fast and n.endswith("ablations"))]
        elif s in table:
            chosen.append(s)
        else:
            ap.error(f"unknown stage {s!r}; choose from all, eval, {', '.join(names)}")

    failed = []
    for s in chosen:
        for c in table[s]:
            text = "python -m gan_seg." + " ".join(c)
            print(f"\n=== [{s}] {text}", flush=True)
            if args.dry_run:
                continue
            t0 = time.time()
            rc = subprocess.run([sys.executable, "-u", "-m", f"gan_seg.{c[0]}", *c[1:]], cwd=ROOT).returncode
            print(f"=== exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
            if rc:
                failed.append(text)
                if not args.keep_going:
                    raise SystemExit(rc)
    if failed:
        raise SystemExit("Failed commands:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
