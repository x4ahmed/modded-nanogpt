#!/usr/bin/env bash
# One allocated RTX 5090. The Python runner owns all checkouts.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == experiment/pulse-probe ]] || { echo "Start on experiment/pulse-probe"; exit 1; }
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
mkdir -p logs
trace_dir=$(mktemp -d logs/pulse-XXXXXXXX)
echo "PULSE_DIR $trace_dir"
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 999 1000 --label pulse-probe --candidate-env "RTX_PULSE_DIR=$trace_dir"
