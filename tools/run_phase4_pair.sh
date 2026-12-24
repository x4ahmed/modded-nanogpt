#!/usr/bin/env bash
# One allocated RTX 5090. Both arms use this branch at the same commit.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
control=pr422-moe-baseline
candidate=experiment/moe-16x768-anvil
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Check the full ANVIL update and choose a tile before committing to four full runs.
selection=$(mktemp logs/anvil-tile.XXXXXXXX)
python -u tools/bench_moe_accum.py --select "$selection"
read -r tile < "$selection"
case "$tile" in
    t64|t128|t64k128) ;;
    *) echo "No verified ANVIL kernel" >&2; exit 1 ;;
esac
# Hand off to the runner for two smoke gates and two fresh pairs.
exec python -u tools/run_pair.py --check-baseline --fused-control --alternate-order --seeds 999 1000 --label moe-16x768-anvil --candidate-env RTX_MOE_EXPERTS=16 --candidate-env RTX_MOE_HIDDEN=768 --candidate-env RTX_MOE_FUSED_ACCUM=1 --candidate-env "RTX_MOE_ANVIL=$tile"
