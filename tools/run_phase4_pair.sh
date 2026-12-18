#!/usr/bin/env bash
# One allocated RTX 5090: Phase 4 10 routed experts of width 896 at fixed auxiliary weight 0.01, against pr422-moe-baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/moe-10x896
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label moe10x896 --candidate-env RTX_MOE_EXPERTS=10 --candidate-env RTX_MOE_HIDDEN=896
