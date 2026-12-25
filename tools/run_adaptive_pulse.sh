#!/usr/bin/env bash
# One allocated RTX 5090. Both controls and both timing modes use the same seed per triplet.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == experiment/adaptive-pulse ]] || { echo "Start on experiment/adaptive-pulse"; exit 1; }
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
# The normal smoke test ends before 361. Drive the real per-matrix staging buffer synthetically too.
python -u -m unittest discover -s tests -p test_adaptive_pulse.py -v
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 1001 1002 --label adaptive-pulse --pulse-control --candidate-env RTX_ADAPTIVE_PULSE=adaptive
