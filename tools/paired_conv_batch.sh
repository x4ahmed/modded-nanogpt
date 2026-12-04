#!/usr/bin/env bash
# experiment/paired-window convolution variants (docs/paired-window.md "Convolution"): seed-999 pairs, one per
# variant, in order. A failed pair is reported and the next one still runs. Run from the repo root of a clean
# checkout, inside the GPU allocation, in tmux:
#   bash tools/paired_conv_batch.sh 2>&1 | tee logs/paired-conv-batch.console.txt
set -uo pipefail
# Run from a copy outside the checkout: run_pair switches branches, which deletes this file from the checkout; on
# NFS a deleted file that bash still has open turns into an untracked .nfs* file, and run_pair then refuses the
# candidate arm ("Checkout changed during the pair"). So the script re-executes itself from /tmp.
if [ -z "${PAIR_BATCH_COPY:-}" ]; then
    copy=$(mktemp /tmp/paired-batch-XXXXXX.sh)
    cp "$0" "$copy"
    PAIR_BATCH_COPY=1 PAIR_REPO="$(cd "$(dirname "$0")/.." && pwd)" exec bash "$copy" "$@"
fi
cd "$PAIR_REPO"
mkdir -p logs
git status --porcelain | grep -q . && { echo "BATCH stop: checkout not clean"; git status --short; exit 1; }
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
