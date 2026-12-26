#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
if [[ $(git branch --show-current) != experiment/context-demand-all ]]; then
    echo "Start on experiment/context-demand-all." >&2
    exit 1
fi
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
# Hand off before the pair runner switches the checkout to the frozen control.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label context-demand-all --candidate-env RTX_CONTEXT_DEMAND=1
