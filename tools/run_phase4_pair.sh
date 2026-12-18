#!/usr/bin/env bash
# One allocated RTX 5090: Phase 4 idea 6, 64 routed experts of width 128, top-8 (bf16 loss test), against pr422-moe-baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/moe-64x128
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label moe64x128-top8 --candidate-env RTX_MOE_EXPERTS=64 --candidate-env RTX_MOE_HIDDEN=128 --candidate-env RTX_MOE_TOPK=8
