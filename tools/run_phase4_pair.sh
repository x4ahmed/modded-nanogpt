#!/usr/bin/env bash
# One allocated RTX 5090. Both arms use this branch at the same commit.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
control=pr422-moe-baseline
candidate=experiment/moe-fused-shapes
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Check both FP8 projection orders and profile before committing to four full runs.
python -u tools/bench_moe_accum.py
# Hand off to the runner for two smoke gates and two fresh pairs.
exec python -u tools/run_pair.py --check-baseline --fused-control --alternate-order --seeds 999 1000 --label moe-fused-shapes --candidate-env RTX_MOE_EXPERTS=16 --candidate-env RTX_MOE_HIDDEN=768 --candidate-env RTX_MOE_FUSED_ACCUM=1
