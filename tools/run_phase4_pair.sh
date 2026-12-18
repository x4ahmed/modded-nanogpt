#!/usr/bin/env bash
# Phase 4 idea 5 on one RTX 5090. Test 12 x 768 with linear load-balancing decay.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/moe-12x768-aux
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label moe12x768-aux0 \
    --candidate-env RTX_MOE_EXPERTS=12 --candidate-env RTX_MOE_HIDDEN=768 --candidate-env RTX_MOE_AUX_END=0
