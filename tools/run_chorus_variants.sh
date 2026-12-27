#!/usr/bin/env bash
# experiment/chorus pre-registered variant batch (docs/chorus.md, "Low-rank and FP8 variants"), one command
# inside the 5090 allocation, from the repo root:
#   bash tools/run_chorus_variants.sh 2>&1 | tee logs/chorus-variants.console.txt
# 1. Kernel profiles (steps 200-209 of a 220-step run, seed 999): off, proj, lowrank, fp8; each compared with off.
# 2. Five pairs (seeds 999-1003, --alternate-order) for lowrank, then for fp8, each against fresh controls.
# Optional: pass variant names to run a subset of the pairs, e.g. bash tools/run_chorus_variants.sh fp8
set -euo pipefail
# run_pair switches branches, which removes this file from the checkout; run from a copy outside it.
if [ -z "${CHORUS_BATCH_COPY:-}" ]; then
    copy=$(mktemp /tmp/chorus-variants-XXXXXX.sh)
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

# name: RTX_CHORUS mode (all read layers 2 and 8)
declare -A VARIANT=(
    [lowrank]="lowrank"   # P = U V, rank 128, U zero and V orthonormal at the start (user)
    [fp8]="fp8"           # proj's P with all three GEMMs in fp8, dynamic per-tensor scales (user)
)
ORDER=(lowrank fp8)
(( $# )) && ORDER=("$@")
for name in "${ORDER[@]}"; do [[ -n ${VARIANT[$name]:-} ]] || { echo "BATCH stop: unknown variant $name"; exit 1; }; done
PROFILES=(off proj lowrank fp8)

echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) pairs=${ORDER[*]} gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
for mode in "${PROFILES[@]}"; do
    RTX_CHORUS=$mode RTX_WANDB_UPLOAD=0 RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210 \
        RTX_PROFILE_OUT="logs/profile-variants-$mode.json" TRAIN_SEED=999 bash run_rtx.sh \
        2>&1 | tee "logs/profile-variants-$mode.console.txt" | grep -E "^(RTX_PROFILE|RTX_CHORUS) " || true
    [[ -s "logs/profile-variants-$mode.json" ]] || { echo "BATCH stop: no profile for $mode"; exit 1; }
    echo "BATCH profile $mode done $(date -Is)"
done
for mode in proj lowrank fp8; do
    python tools/profile_compare.py logs/profile-variants-off.json "logs/profile-variants-$mode.json" --top 12
done 2>&1 | tee logs/profile-variants-compare.txt

first=1
for name in "${ORDER[@]}"; do
    check=(); (( first )) && check=(--check-baseline); first=0
    python -u tools/run_pair.py "${check[@]}" --seeds 999 1000 1001 1002 1003 --alternate-order \
        --label "chorus-$name" --candidate-env "RTX_CHORUS=${VARIANT[$name]}" 2>&1 | tee "logs/pair-chorus-$name-seeds.console.txt"
    echo "BATCH pairs $name done $(date -Is)"
done

echo "BATCH summary"
grep -h "^kernel ms/microbatch\|^PROFILE_COMPARE" logs/profile-variants-compare.txt
for name in "${ORDER[@]}"; do echo "$name: $(grep -h "PAIRED_SUMMARY" "logs/pair-chorus-$name-seeds.console.txt" || echo missing)"; done
echo "BATCH end $(date -Is)"
