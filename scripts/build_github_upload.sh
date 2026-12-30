#!/usr/bin/env bash
# Copy only the publishable files into a clean directory and check their sizes.
# Datasets, checkpoints, results, caches and old figure scripts are left out.
# Usage: bash scripts/build_github_upload.sh [output_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/github_upload}"
MAX_KB="${MAX_KB:-51200}"

if [ -e "$OUT" ]; then
    echo "Output already exists: $OUT" >&2
    exit 1
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
cd "$ROOT"

copy() {
    case "$1" in
        gan_seg/export_*|gan_seg/make_noise_figures.py|gan_seg/paper_export_requirements.py|gan_seg/plot_comparison.py|gan_seg/visualize_gt_pred.py) return 0 ;;
    esac
    mkdir -p "$OUT/$(dirname "$1")"
    cp "$1" "$OUT/$1"
}

for f in README.md REPRODUCE.md EXCLUDED.md LICENSE LICENSE-CODE.txt LICENSE-MATERIALS.txt NOTICE \
         requirements.txt evaluate_all.sh .gitignore \
         data/README.md data/split_recipe_sm_bfo_com.json \
         gan_seg/*.py scripts/*.py scripts/*.sh \
         experiments/configs/README.txt experiments/configs/*/*.json; do
    [ -f "$f" ] && copy "$f"
done

too_big="$(find "$OUT" -type f -size +"${MAX_KB}"k)"
if [ -n "$too_big" ]; then
    echo "Files larger than ${MAX_KB} KiB:" >&2
    echo "$too_big" >&2
    exit 1
fi
echo "Built $OUT ($(du -sh "$OUT" | cut -f1))"
