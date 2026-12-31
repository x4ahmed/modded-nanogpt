#!/usr/bin/env bash
# Smoke checks for the #464 idea pool (user 2026-12-31: run these first, on their own; the pool runs seeds only).
#   bash tools/smoke_ideas_464.sh          (IDEAS="frz" checks only idea A)
# Each check is tests/check_rtx5090.py (2 updates, plus the warmup steps, which also run the phase end of idea 2 and
# the freeze start of idea A) with one setting per code path. Waits first until no train_gpt_rtx.py runs (the GPU
# would not hold both). Ends with SMOKE_SUMMARY; start the pool only if it says all=pass.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
qk="${QK_DIR:-$HOME/speed-run/modded-nanogpt-qk-damp-464}"
fr="${FREEZE_DIR:-$HOME/speed-run/modded-nanogpt-freeze-464}"
ideas=" ${IDEAS:-tst qk frz} "   # IDEAS="frz" runs only idea A (user 2027-01-01: TST and QK damping skipped)
want() { [[ $ideas == *" $1 "* ]]; }
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
for d in "$qk" "$fr"; do [[ -d "$d" ]] || { echo "SMOKE stop: no worktree at $d"; exit 1; }; done
shards=$(ls "$DATA_PATH"/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
echo "SMOKE shards=$shards (the pool's s=8 paper-budget run needs 8, s=6 needs 7)"

while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "SMOKE waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
mkdir -p "$here/logs"
summary=() all=pass
check() {  # check <name> <dir> <proof line regex> <RTX_X=v...>
    # The knobs go in as --env: check_rtx5090.py drops RTX_* from the shell (found 2026-12-31: the first smoke ran
    # the plain baseline six times). A check passes only with status=pass AND its idea's proof line.
    local name=$1 dir=$2 proof=$3; shift 3
    local args=(); for kv in "$@"; do args+=(--env "$kv"); done
    local log="$here/logs/smoke-$name.txt"
    echo "SMOKE check $name: $*"
    (cd "$dir" && python tests/check_rtx5090.py "${args[@]}" > "$log" 2>&1)
    grep -E "RTX5090_CHECK|(TST|QK_DAMP|FREEZE) run|^Warmup steps|Error|error:" "$log" | cut -c1-220
    if grep -q "RTX5090_CHECK status=pass" "$log" && grep -qE "$proof" "$log"; then
        summary+=("$name=pass")
    else
        grep -qE "$proof" "$log" || echo "SMOKE $name: proof line /$proof/ missing"
        summary+=("$name=FAIL"); all=FAIL
    fi
}
if want tst; then
# idea 2: largest memory (8x tokens), odd bag count (2688 bags), extras off, the half phase
check tst-time-s8-mean "$here" "TST run bag=8 phase_steps=0-415 budget=time extras=mean" RTX_TST=1 RTX_TST_BUDGET=time RTX_TST_S=8 RTX_TST_END=416 RTX_TST_EXTRAS=mean
check tst-data-s6-off "$here" "TST run bag=6 phase_steps=0-415 budget=data extras=off" RTX_TST=1 RTX_TST_BUDGET=data RTX_TST_S=6 RTX_TST_END=416 RTX_TST_EXTRAS=off
check tst-time-s4-p208-off "$here" "TST run bag=4 phase_steps=0-207 budget=time extras=off" RTX_TST=1 RTX_TST_BUDGET=time RTX_TST_S=4 RTX_TST_END=208 RTX_TST_EXTRAS=off
fi
# idea 1
want qk && check qk-l5 "$qk" "QK_DAMP run.*5,8,10" RTX_QK_DAMP=1 RTX_QK_DAMP_LAYERS=5,8,10
# idea A: deepest freeze with every switch on, the same with weights=stop, and the shallow stop/train one
if want frz; then
check frz-l3-coast-freeze "$fr" "FREEZE run layers=0-3 from_step=1196/1495 .*weights=coast embed=freeze" RTX_FREEZE=1 RTX_FREEZE_LAYERS=3 RTX_FREEZE_FRAC=0.2 RTX_FREEZE_WEIGHTS=coast RTX_FREEZE_EMBED=freeze
check frz-l3-stop-freeze "$fr" "FREEZE run layers=0-3 from_step=1196/1495 .*weights=stop embed=freeze" RTX_FREEZE=1 RTX_FREEZE_LAYERS=3 RTX_FREEZE_FRAC=0.2 RTX_FREEZE_WEIGHTS=stop RTX_FREEZE_EMBED=freeze
check frz-l1-stop-train "$fr" "FREEZE run layers=0-1 from_step=1346/1495 .*weights=stop embed=train" RTX_FREEZE=1 RTX_FREEZE_LAYERS=1 RTX_FREEZE_FRAC=0.1 RTX_FREEZE_WEIGHTS=stop RTX_FREEZE_EMBED=train
fi
echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-*.txt)"
