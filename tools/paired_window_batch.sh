#!/usr/bin/env bash
# experiment/paired-window overnight batch (docs/paired-window.md): smoke at R=128, then the seed-999 pairs at
# R=128 and R=64. Stops at the first failure. Run from the repo root inside the GPU allocation:
#   bash tools/paired_window_batch.sh 2>&1 | tee logs/paired-window-batch.console.txt
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"

RTX_PAIRED_REACH=128 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-paired-window-128.console.txt
grep -q "RTX5090_CHECK status=pass" logs/smoke-paired-window-128.console.txt || { echo "BATCH stop: smoke failed"; exit 1; }
grep -q "^.*RTX_PAIRED_REACH=128 paired_reach " logs/smoke-paired-window-128.console.txt || { echo "BATCH stop: no proof line"; exit 1; }
echo "BATCH smoke pass $(date -Is)"

for R in 128 64; do
    python -u tools/run_pair.py --seeds 999 --label "paired-window-$R" --candidate-env "RTX_PAIRED_REACH=$R" \
        2>&1 | tee "logs/pair-paired-window-$R.console.txt"
    echo "BATCH pair R=$R done $(date -Is)"
done

echo "BATCH summary"
grep -h "PAIR_COMPLETE" logs/pair-paired-window-*.console.txt
echo "BATCH end $(date -Is)"
