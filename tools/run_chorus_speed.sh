#!/usr/bin/env bash
# experiment/chorus speed-variant batch (docs/chorus.md, "Speed variants", user 2026-12-29), one command inside the
# 5090 allocation, from the repo root:
#   bash tools/run_chorus_speed.sh 2>&1 | tee logs/chorus-speed.console.txt
# 0. GPU tests of the fused kernel and the compiled variants (tests/test_chorus_speed.py): stop on any failure.
# 1. Kernel profiles (steps 200-209 of a 220-step run, seed 999): off, proj, fp8 (the calibration), then narrow, fused,
#    static, fused+static, layer 2 only, layer 8 only (all fp8); each compared with off, then the H100 forecast.
# 2. Pairs against fresh #422 controls, --alternate-order, in this order (the user may stop after any):
#    fused-static 5 seeds (999-1003; the H100 candidate), static 3, l8 3, l2 3 (999-1001).
#    narrow and fused alone get profiles only: the same math as fp8 (fused: one bf16 rounding of the sum instead of two).
# Optional: pass variant names to run a subset of the pairs, e.g. bash tools/run_chorus_speed.sh fused-static
set -euo pipefail
# run_pair switches branches, which removes this file from the checkout; run from a copy outside it.
if [ -z "${CHORUS_BATCH_COPY:-}" ]; then
    copy=$(mktemp /tmp/chorus-speed-XXXXXX.sh)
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

# name: candidate settings (RTX_CHORUS=fp8 plus the variant knobs)
declare -A VARIANT=(
    [off]="RTX_CHORUS=off"
    [proj]="RTX_CHORUS=proj"
    [fp8]="RTX_CHORUS=fp8"
    [narrow]="RTX_CHORUS=fp8 RTX_CHORUS_NARROW=1"                          # option 1: no pad on layer 8
    [fused]="RTX_CHORUS=fp8 RTX_CHORUS_FUSED=1"                            # option 2: one kernel each way
    [static]="RTX_CHORUS=fp8 RTX_CHORUS_SCALE=static"                      # option 3: no grad amax pass
    [fused-static]="RTX_CHORUS=fp8 RTX_CHORUS_FUSED=1 RTX_CHORUS_SCALE=static"  # options 2 + 3: the H100 candidate
    [l2]="RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=2"                              # option 4: one read layer
    [l8]="RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=8"
)
declare -A SEEDS=([fused-static]="999 1000 1001 1002 1003" [static]="999 1000 1001" [l8]="999 1000 1001"
                  [l2]="999 1000 1001")
PROFILES=(off proj fp8 narrow fused static fused-static l2 l8)
ORDER=(fused-static static l8 l2)
(( $# )) && ORDER=("$@")
for name in "${ORDER[@]}"; do [[ -n ${SEEDS[$name]:-} ]] || { echo "BATCH stop: unknown pair variant $name"; exit 1; }; done

echo "BATCH start $(date -Is) commit=$(git rev-parse --short HEAD) pairs=${ORDER[*]} gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
python -m unittest tests.test_chorus_speed.GpuTests -v 2>&1 | tee logs/chorus-speed-gpu-tests.txt || true
grep -q "^OK" logs/chorus-speed-gpu-tests.txt && ! grep -q "skipped=" logs/chorus-speed-gpu-tests.txt \
    || { echo "BATCH stop: GPU tests failed or skipped"; exit 1; }

for name in "${PROFILES[@]}"; do
    env ${VARIANT[$name]} RTX_WANDB_UPLOAD=0 RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210 \
        RTX_PROFILE_OUT="logs/profile-speed-$name.json" TRAIN_SEED=999 bash run_rtx.sh \
        2>&1 | tee "logs/profile-speed-$name.console.txt" | grep -E "^(RTX_PROFILE|RTX_CHORUS) " || true
    [[ -s "logs/profile-speed-$name.json" ]] || { echo "BATCH stop: no profile for $name"; exit 1; }
    echo "BATCH profile $name done $(date -Is)"
done
for name in "${PROFILES[@]:1}"; do
    python tools/profile_compare.py logs/profile-speed-off.json "logs/profile-speed-$name.json" --top 12
done 2>&1 | tee logs/profile-speed-compare.txt
python tools/h100_forecast.py logs/profile-speed-{off,proj,fp8}.json \
    logs/profile-speed-{narrow,fused,static,fused-static,l2,l8}.json 2>&1 | tee logs/profile-speed-forecast.txt

first=1
for name in "${ORDER[@]}"; do
    check=(); (( first )) && check=(--check-baseline); first=0
    envs=(); for kv in ${VARIANT[$name]}; do envs+=(--candidate-env "$kv"); done
    python -u tools/run_pair.py "${check[@]}" --seeds ${SEEDS[$name]} --alternate-order \
        --label "chorus-$name" "${envs[@]}" 2>&1 | tee "logs/pair-chorus-$name-seeds.console.txt"
    echo "BATCH pairs $name done $(date -Is)"
done

echo "BATCH summary"
grep -h "^kernel ms/microbatch\|^PROFILE_COMPARE" logs/profile-speed-compare.txt
cat logs/profile-speed-forecast.txt
for name in "${ORDER[@]}"; do echo "$name: $(grep -h "PAIRED_SUMMARY" "logs/pair-chorus-$name-seeds.console.txt" || echo missing)"; done
echo "BATCH end $(date -Is)"
