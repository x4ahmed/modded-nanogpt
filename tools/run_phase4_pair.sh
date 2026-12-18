#!/usr/bin/env bash
# One allocated RTX 5090: Phase 4 idea 3, the load-balancing weight decayed 0.01 -> 0, against pr422-moe-baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/moe-aux-decay
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label moe-aux-decay0 --candidate-env RTX_MOE_AUX_END=0
