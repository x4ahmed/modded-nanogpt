#!/usr/bin/env bash
# experiment/prores pre-registered grid (docs/prores.md): seven seed-999 pairs, each against a fresh
# pr422-moe-baseline control. Run from the repo root inside the 5090 allocation (one command):
#   bash tools/run_prores_batch.sh 2>&1 | tee logs/prores-batch.console.txt
# Optional: pass variant names to run a subset in that order, e.g. bash tools/run_prores_batch.sh w126 w32
set -euo pipefail
# run_pair switches branches, which removes this file from the checkout; run from a copy outside it.
if [ -z "${PRORES_BATCH_COPY:-}" ]; then
    copy=$(mktemp /tmp/prores-batch-XXXXXX.sh)
    cp "$0" "$copy"
    PRORES_BATCH_COPY=1 PRORES_REPO="$(cd "$(dirname "$0")/.." && pwd)" exec bash "$copy" "$@"
fi
cd "$PRORES_REPO"
mkdir -p logs
[[ $(git branch --show-current) == experiment/prores ]] || { echo "BATCH stop: start on experiment/prores"; exit 1; }
git status --porcelain | grep -q . && { echo "BATCH stop: checkout not clean"; git status --short; exit 1; }
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi

# name: RTX_PRORES_STEPS shape branches. W is the step at which the deepest layer reaches alpha = 1
# (1,049 updates: 32 = 3%, 63 = 6%, 126 = 12%, 262 = 25%).
declare -A VARIANT=(
    [w126]="126 linear both"        # paper fraction (T*L = 12% of training)
    [w32]="32 linear both"          # short ramp, keeps the peak-LR window
    [w63]="63 linear both"
    [w262]="262 linear both"        # paper's best fraction, ends with stage 1
    [equal-w126]="126 equal both"   # same length, no depth order: plain branch warmup
    [attn-w126]="126 linear attn"   # MLP c_proj already starts at zero
    [mlp-w126]="126 linear mlp"
)
ORDER=(w126 w32 w262 equal-w126 attn-w126 mlp-w126 w63)
(( $# )) && ORDER=("$@")
for name in "${ORDER[@]}"; do [[ -n ${VARIANT[$name]:-} ]] || { echo "BATCH stop: unknown variant $name"; exit 1; }; done

echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) variants=${ORDER[*]} gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
first=1
for name in "${ORDER[@]}"; do
    read -r steps shape branches <<< "${VARIANT[$name]}"
    check=(); (( first )) && check=(--check-baseline); first=0
    python -u tools/run_pair.py "${check[@]}" --seeds 999 --label "prores-$name" \
        --candidate-env "RTX_PRORES_STEPS=$steps" --candidate-env "RTX_PRORES_SHAPE=$shape" \
        --candidate-env "RTX_PRORES_BRANCHES=$branches" 2>&1 | tee "logs/pair-prores-$name.console.txt"
    echo "BATCH pair $name done $(date -Is)"
done

echo "BATCH summary"
for name in "${ORDER[@]}"; do echo "$name: $(grep -h "PAIR_COMPLETE" "logs/pair-prores-$name.console.txt" || echo missing)"; done
echo "BATCH end $(date -Is)"
