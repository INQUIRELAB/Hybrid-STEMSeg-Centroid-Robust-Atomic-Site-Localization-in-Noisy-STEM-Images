#!/usr/bin/env bash
# Run every evaluation stage on previously trained checkpoints.
# Usage: bash evaluate_all.sh [stage ...] [--fast] [--dry-run] [--keep-going]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x .venv/bin/python ]; then PYTHON_BIN=.venv/bin/python; else PYTHON_BIN=python; fi
fi

if [ "$#" -eq 0 ] || [[ "$1" == --* ]]; then
    set -- eval "$@"
fi
exec "$PYTHON_BIN" -m gan_seg.run_pipeline "$@"
