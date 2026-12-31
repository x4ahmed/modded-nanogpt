#!/usr/bin/env bash
# One-seed screen on the #464 port (user 2026-12-31): idea 2, token superposition (this worktree, 14 runs), then
# idea 1, Q/K early lr damping (worktree experiment/qk-damp-464, 6 runs). Compared later with pr464_s<SEED>
# (tools/ideas_464_results.py).
#   bash tools/run_ideas_464.sh
# Waits first until no train_gpt_rtx.py runs on this machine (the pr464 seeds). Two idea-2 smoke checks run before
# the idea-2 runs; if one fails, idea 2 is skipped and idea 1 still runs. touch STOP_IDEAS in this folder to stop
# after the current run. Env: SEED (1400), QK_DIR, DATA_PATH.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
qk="${QK_DIR:-$HOME/speed-run/modded-nanogpt-qk-damp-464}"
seed="${SEED:-1400}"
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
shards=$(ls "$DATA_PATH"/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
[[ -d "$qk" ]] || { echo "BATCH stop: no idea-1 worktree at $qk"; exit 1; }

while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "BATCH waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
echo "BATCH start $(date -u +%FT%TZ) seed=$seed shards=$shards tst=$(git -C "$here" rev-parse --short HEAD) qk=$(git -C "$qk" rev-parse --short HEAD)"

run() {  # run <dir> <label> <env...>
    local dir=$1 label=$2; shift 2
    if [[ -e "$here/STOP_IDEAS" ]]; then echo "BATCH stopped by STOP_IDEAS"; exit 0; fi
    echo "BATCH run $label $* ($(date -u +%H:%M:%S) UTC)"
    (cd "$dir" && env "$@" RTX_LABEL="$label" RTX_SEEDS="$seed" bash run_rtx.sh) || echo "BATCH run $label FAILED"
}

# ---- idea 2 ----
cd "$here"
if env RTX_TST=1 RTX_TST_BUDGET=time RTX_TST_S=8 RTX_TST_EXTRAS=mean python tests/check_rtx5090.py \
   && env RTX_TST=1 RTX_TST_BUDGET=data RTX_TST_S=6 RTX_TST_EXTRAS=off python tests/check_rtx5090.py; then
    variants=()
    for b in time data; do for v in "4 416" "6 416" "4 208"; do for e in mean off; do variants+=("$b $v $e"); done; done; done
    variants+=("time 8 416 mean" "data 8 416 mean")   # added: s = 8, the top of the paper's robust range
    for v in "${variants[@]}"; do
        set -- $v
        # The time budget reads s x stage 0's 54.5M tokens: ~410M + 54.5M (s - 1) x phase share; 100M per shard.
        need=$(( (410 + 545 * ($2 - 1) * $3 / 4160 + 99) / 100 ))
        if [[ $1 == time && $shards -lt $need ]]; then echo "BATCH skip tst-$1-s$2-p$3-$4: needs $need shards, have $shards"; continue; fi
        run "$here" "tst-$1-s$2-p$3-$4" RTX_TST=1 RTX_TST_BUDGET=$1 RTX_TST_S=$2 RTX_TST_END=$3 RTX_TST_EXTRAS=$4
    done
else
    echo "BATCH idea-2 smoke FAILED: idea 2 skipped"
fi

# ---- idea 1 ----
run "$qk" qk-base RTX_QK_DAMP=1
run "$qk" qk-l5 RTX_QK_DAMP=1 RTX_QK_DAMP_LAYERS=5,8,10
run "$qk" qk-f0.5 RTX_QK_DAMP=1 RTX_QK_DAMP_FACTOR=0.5
run "$qk" qk-f0.1 RTX_QK_DAMP=1 RTX_QK_DAMP_FACTOR=0.1
run "$qk" qk-late RTX_QK_DAMP=1 RTX_QK_DAMP_RELEASE=0.08 RTX_QK_DAMP_RAMP=0.02
run "$qk" qk-all RTX_QK_DAMP=1 RTX_QK_DAMP_LAYERS=0,1,2,3,5,8,10
echo "BATCH done $(date -u +%FT%TZ)"
