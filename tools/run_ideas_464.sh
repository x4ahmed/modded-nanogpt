#!/usr/bin/env bash
# The #464 idea pool, seeds only (user 2026-12-31; smoke checks first, on their own: tools/smoke_ideas_464.sh).
# One seed (SEED, default 1400) per variant, compared later with pr464_s<SEED> by tools/ideas_464_results.py:
#   idea 2, token superposition (this worktree)                       14 runs
#   idea 1, Q/K early lr damping (worktree experiment/qk-damp-464)     6 runs
#   idea A, late freezing of layers 0..K (worktree experiment/freeze-464)  24 runs
#   bash tools/run_ideas_464.sh
# Waits until no train_gpt_rtx.py runs. A failed run is logged and the pool goes on. touch STOP_IDEAS in this folder
# to stop after the current run. Env: SEED, QK_DIR, FREEZE_DIR, DATA_PATH, IDEAS (default "tst qk frz").
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
qk="${QK_DIR:-$HOME/speed-run/modded-nanogpt-qk-damp-464}"
fr="${FREEZE_DIR:-$HOME/speed-run/modded-nanogpt-freeze-464}"
seed="${SEED:-1400}"
ideas=" ${IDEAS:-tst qk frz} "   # IDEAS="frz" runs only idea A (user 2027-01-01: TST and QK damping skipped)
want() { [[ $ideas == *" $1 "* ]]; }
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
for d in "$qk" "$fr"; do [[ -d "$d" ]] || { echo "POOL stop: no worktree at $d"; exit 1; }; done
shards=$(ls "$DATA_PATH"/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)

while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "POOL waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
echo "POOL start $(date -u +%FT%TZ) ideas=${ideas// /,} seed=$seed shards=$shards tst=$(git -C "$here" rev-parse --short HEAD)" \
     "qk=$(git -C "$qk" rev-parse --short HEAD) freeze=$(git -C "$fr" rev-parse --short HEAD)"
done_runs=0 failed=()
run() {  # run <dir> <label> <env...>
    local dir=$1 label=$2; shift 2
    if [[ -e "$here/STOP_IDEAS" ]]; then echo "POOL stopped by STOP_IDEAS"; exit 0; fi
    echo "POOL run $((done_runs + ${#failed[@]} + 1)) $label $* ($(date -u +%H:%M:%S) UTC)"
    (cd "$dir" && env "$@" RTX_LABEL="$label" RTX_SEEDS="$seed" bash run_rtx.sh)
    # run_rtx.sh pipes into tee (exit 0 even on a crash): a run counts only with its SCREEN_RESULT line.
    local log; log=$(ls -td "$dir"/logs/rtx461-"$label"-*/ 2>/dev/null | head -1)
    # ... and only with its idea's proof line (the knobs reached the code).
    local proof; case $label in tst-*) proof="TST run";; qk-*) proof="QK_DAMP run";; frz-*) proof="FREEZE run";; esac
    if [[ -n "$log" ]] && grep -q '^SCREEN_RESULT ' "$log/console.txt" && ! grep -q "$proof" "$log/console.txt"; then
        failed+=("$label(no-proof-line)"); echo "POOL run $label FAILED: no '$proof' line, the knobs did not reach the code"
    elif [[ -n "$log" ]] && grep -q '^SCREEN_RESULT ' "$log/console.txt"; then
        done_runs=$((done_runs + 1))
    else
        failed+=("$label"); echo "POOL run $label FAILED"
    fi
}

# ---- idea 2 ----
variants=()
for b in time data; do for v in "4 416" "6 416" "4 208"; do for e in mean off; do variants+=("$b $v $e"); done; done; done
variants+=("time 8 416 mean" "data 8 416 mean")   # added: s = 8, the top of the paper's robust range
want tst || variants=()
for v in "${variants[@]}"; do
    set -- $v
    # The paper budget reads s x stage 0's 54.5M tokens: ~410M + 54.5M (s - 1) x phase share; 100M per shard.
    need=$(( (410 + 545 * ($2 - 1) * $3 / 4160 + 99) / 100 ))
    if [[ $1 == time && $shards -lt $need ]]; then echo "POOL skip tst-$1-s$2-p$3-$4: needs $need shards, have $shards"; failed+=("tst-$1-s$2-p$3-$4(skipped)"); continue; fi
    run "$here" "tst-$1-s$2-p$3-$4" RTX_TST=1 RTX_TST_BUDGET=$1 RTX_TST_S=$2 RTX_TST_END=$3 RTX_TST_EXTRAS=$4
done

# ---- idea 1 ----
if want qk; then
run "$qk" qk-base RTX_QK_DAMP=1
run "$qk" qk-l5 RTX_QK_DAMP=1 RTX_QK_DAMP_LAYERS=5,8,10
run "$qk" qk-f0.5 RTX_QK_DAMP=1 RTX_QK_DAMP_FACTOR=0.5
run "$qk" qk-f0.1 RTX_QK_DAMP=1 RTX_QK_DAMP_FACTOR=0.1
run "$qk" qk-late RTX_QK_DAMP=1 RTX_QK_DAMP_RELEASE=0.08 RTX_QK_DAMP_RAMP=0.02
run "$qk" qk-all RTX_QK_DAMP=1 RTX_QK_DAMP_LAYERS=0,1,2,3,5,8,10
fi

# ---- idea A ----
want frz && for k in 1 2 3; do for f in 0.1 0.2; do for w in stop coast; do for e in train freeze; do
    run "$fr" "frz-l$k-f$f-$w-$e" RTX_FREEZE=1 RTX_FREEZE_LAYERS=$k RTX_FREEZE_FRAC=$f RTX_FREEZE_WEIGHTS=$w RTX_FREEZE_EMBED=$e
done; done; done; done

echo "POOL done $(date -u +%FT%TZ): $done_runs runs finished, ${#failed[@]} failed or skipped ${failed[*]}"
