#!/usr/bin/env bash
# One allocated RTX 5090. Pass --sweep for nine arms per seed.
set -euo pipefail
extra=()
label=adaptive-pulse
if [[ $# == 1 && $1 == --sweep ]]; then
    extra+=(--pulse-sweep)
    label=pulse-sweep
elif [[ $# != 0 ]]; then
    echo "Usage: bash tools/run_adaptive_pulse.sh [--sweep]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == experiment/adaptive-pulse ]] || { echo "Start on experiment/adaptive-pulse"; exit 1; }
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
# The normal smoke test ends before 361. Drive the real per-matrix staging buffer synthetically too.
python -u -m unittest discover -s tests -p test_adaptive_pulse.py -v
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 1001 1002 --label "$label" --pulse-control --candidate-env RTX_ADAPTIVE_PULSE=adaptive "${extra[@]}"
