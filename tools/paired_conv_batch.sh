#!/usr/bin/env bash
# experiment/paired-window convolution variants (docs/paired-window.md "Convolution"): seed-999 pairs, one per
# variant, in order. A failed pair is reported and the next one still runs. Run from the repo root of a clean
# checkout, inside the GPU allocation, in tmux:
#   bash tools/paired_conv_batch.sh 2>&1 | tee logs/paired-conv-batch.console.txt
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"

run() {  # label, then RTX_K=V ...
    local label=$1; shift
    local envs=()
    for kv in "$@"; do envs+=(--candidate-env "$kv"); done
    if python -u tools/run_pair.py --seeds 999 --label "$label" "${envs[@]}" 2>&1 | tee "logs/pair-$label.console.txt"; then
        echo "BATCH pair $label done $(date -Is)"
    else
        echo "BATCH pair $label FAILED $(date -Is)"
    fi
}

run paired-conv-025 RTX_PAIRED_CONV_LAYERS=0,2,5                     # attention off on all three paired layers
run paired-conv-05  RTX_PAIRED_CONV_LAYERS=0,5                       # two off (layer 2 keeps attention)
run paired-conv-0   RTX_PAIRED_CONV_LAYERS=0                         # one off
run paired-conv-add-r128 RTX_PAIRED_CONV_LAYERS=0,2,5 RTX_PAIRED_CONV_MODE=add RTX_PAIRED_REACH=128  # both

echo "BATCH summary"
grep -h "PAIR_COMPLETE" logs/pair-paired-conv-*.console.txt
echo "BATCH end $(date -Is)"
