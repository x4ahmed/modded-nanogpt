#!/usr/bin/env bash
# experiment/chorus pre-registered batch (docs/chorus.md): two seed-999 pairs, each against a fresh
# pr422-moe-baseline control. Run from the repo root inside the 5090 allocation (one command):
#   bash tools/run_chorus_batch.sh 2>&1 | tee logs/chorus-batch.console.txt
# Optional: pass variant names to run a subset in that order, e.g. bash tools/run_chorus_batch.sh proj
set -euo pipefail
# run_pair switches branches, which removes this file from the checkout; run from a copy outside it.
if [ -z "${CHORUS_BATCH_COPY:-}" ]; then
    copy=$(mktemp /tmp/chorus-batch-XXXXXX.sh)
    cp "$0" "$copy"
    CHORUS_BATCH_COPY=1 CHORUS_REPO="$(cd "$(dirname "$0")/.." && pwd)" exec bash "$copy" "$@"
fi
cd "$CHORUS_REPO"
mkdir -p logs
[[ $(git branch --show-current) == experiment/chorus ]] || { echo "BATCH stop: start on experiment/chorus"; exit 1; }
git status --porcelain | grep -q . && { echo "BATCH stop: checkout not clean"; git status --short; exit 1; }
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi

# name: RTX_CHORUS mode (both read layers 2 and 8)
declare -A VARIANT=(
    [identity]="identity"   # A: z added to the value under a per-head gate and scale, nearly free
    [proj]="proj"           # B: a learned per-layer projection of z, the paper's main lever
)
ORDER=(identity proj)
(( $# )) && ORDER=("$@")
for name in "${ORDER[@]}"; do [[ -n ${VARIANT[$name]:-} ]] || { echo "BATCH stop: unknown variant $name"; exit 1; }; done

echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) variants=${ORDER[*]} gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
first=1
for name in "${ORDER[@]}"; do
    check=(); (( first )) && check=(--check-baseline); first=0
    python -u tools/run_pair.py "${check[@]}" --seeds 999 --label "chorus-$name" \
        --candidate-env "RTX_CHORUS=${VARIANT[$name]}" 2>&1 | tee "logs/pair-chorus-$name.console.txt"
    echo "BATCH pair $name done $(date -Is)"
done

echo "BATCH summary"
for name in "${ORDER[@]}"; do echo "$name: $(grep -h "PAIR_COMPLETE" "logs/pair-chorus-$name.console.txt" || echo missing)"; done
echo "BATCH end $(date -Is)"
