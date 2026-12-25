#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
if [[ $(git branch --show-current) != experiment/fixed-pulse ]]; then
    echo "Start on experiment/fixed-pulse." >&2
    exit 1
fi
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
# Close this script before the first checkout on the shared filesystem.
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 1007 1008 --label fixed-pulse --candidate-env RTX_FIXED_PULSE=1
