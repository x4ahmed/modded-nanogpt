#!/usr/bin/env bash
# One allocated RTX 5090. Both pairs use the frozen #422 control.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/moe-16x1024-delay
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 999 1000 --label moe-16x1024-delay --candidate-env RTX_MOE_EXPERTS=16 --candidate-env RTX_MOE_INTERVAL=2
