#!/usr/bin/env bash
# The MoD batch on the #464 port (branch experiment/mod-464, docs/mod-464.md; run tools/smoke_mod_464.sh first):
#   bash tools/run_mod_464.sh
# Per seed (SEEDS, default 1400), in this order, each a full 1,495-step run in its own process:
#   mod-off   RTX_MOD unset: the #464 port (the same-session control for time and loss)
#   mod-k50   RTX_MOD=1 RTX_MOD_KEEP=0.5   (layers 1,2,3,4,5,6,8)
#   mod-k25   RTX_MOD=1 RTX_MOD_KEEP=0.25
#   mod-alt25 RTX_MOD=1 RTX_MOD_KEEP=0.25 RTX_MOD_LAYERS=2,4,6,8 (alternating, the paper's every-other-block layout;
#             removes the same MLP work as mod-k50)
#   mod-off   again, last: with the first one it brackets the session's time drift
# Results: python tools/mod_464_results.py (pre-registered verdicts in docs/mod-464.md).
# Waits until no train_gpt_rtx.py runs. A failed run is logged and the batch goes on. touch STOP_MOD in this folder to
# stop after the current run. Env: SEEDS, DATA_PATH.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
seeds="${SEEDS:-1400}"
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
ls "$DATA_PATH"/data/fineweb10B/fineweb_train_*.bin >/dev/null 2>&1 || { echo "MOD stop: no data under $DATA_PATH"; exit 1; }
while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "MOD waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
echo "MOD start $(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD) seeds=$seeds"
done_runs=0 failed=()
run() {  # run <label> <seed> <env...>
    local label=$1 seed=$2; shift 2
    if [[ -e "$here/STOP_MOD" ]]; then echo "MOD stopped by STOP_MOD"; exit 0; fi
    echo "MOD run $((done_runs + ${#failed[@]} + 1)) $label seed=$seed ${*:-(no knobs)} ($(date -u +%H:%M:%S) UTC)"
    env "$@" RTX_LABEL="$label" RTX_SEEDS="$seed" bash run_rtx.sh
    # run_rtx.sh pipes into tee (exit 0 even on a crash): a run counts only with its SCREEN_RESULT line, and a MoD run
    # only with its proof line (the knobs reached the code); an off run must not have one.
    local log; log=$(ls -td logs/rtx461-"$label"-*/ 2>/dev/null | head -1)
    local console="$log/console.txt"
    if [[ -z "$log" ]] || ! grep -q '^SCREEN_RESULT ' "$console"; then
        failed+=("$label-s$seed"); echo "MOD run $label FAILED (no SCREEN_RESULT)"
    elif [[ $label == mod-off ]] && grep -q "MOD run" "$console"; then
        failed+=("$label-s$seed(mod-on)"); echo "MOD run $label FAILED: MoD ran with the knob off"
    elif [[ $label != mod-off ]] && ! grep -q "MOD run" "$console"; then
        failed+=("$label-s$seed(no-proof-line)"); echo "MOD run $label FAILED: no 'MOD run' line"
    else
        done_runs=$((done_runs + 1))
        grep -E "^SCREEN_RESULT|MOD_DIAG" "$console" | cut -c1-300
    fi
}
for seed in $seeds; do
    run mod-off "$seed"
    run mod-k50 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.5
    run mod-k25 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.25
    run mod-alt25 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.25 RTX_MOD_LAYERS=2,4,6,8
    run mod-off "$seed"
done
echo "MOD done $(date -u +%FT%TZ): $done_runs runs finished, ${#failed[@]} failed ${failed[*]}"
python tools/mod_464_results.py
