#!/usr/bin/env bash
# Record PR #461 on ONE RTX 5090 (branch rtx-461): the record's own run.sh environment, then train_gpt_rtx.py.
# Verify the port first: python tests/check_rtx5090.py
#   bash run_rtx.sh                       one trial at TRAIN_SEED (default 500), as run.sh
#   RTX_SEEDS="1400 1401 1402" bash run_rtx.sh
#                                         one trial per seed after ONE warmup (the record's SCREEN_SETTINGS loop)
#   RTX_PREFLIGHT=1 bash run_rtx.sh       memory preflight: warmup + one validation forward, PASS/FAIL, exit
# Port knobs: RTX_MAX_MICROBATCH_TOKENS, RTX_NGRAM_DIVISOR, RTX_VAL_SEQ_LEN, RTX_EVAL_CE_SLAB_ROWS, RTX_WARMUP_RANKS,
# RTX_MAX_STEPS (track_1_short/portable/config.py). A file named stop in the output folder ends the loop after the
# current trial. Results: one SCREEN_RESULT line and <output>/<name>.json per trial.
set -euo pipefail
cd "$(dirname "$0")"
# polar-switch (PS3_64 polar for moe_bank): the record's image has it at /opt/polar-switch, the cluster at ~/opt.
if [ -z "${POLAR_SWITCH_DIR:-}" ] && [ ! -d /opt/polar-switch ] && [ -d "$HOME/opt/polar-switch" ]; then
    export POLAR_SWITCH_DIR="$HOME/opt/polar-switch"
fi
export PORTABLE=1
export TRAIN_SEED="${TRAIN_SEED:-500}"
export NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-1455}"
export THREE_MAP_BANKS="${THREE_MAP_BANKS:-vo_bank,mlp_bank,qk_bank,moe_bank}"
export TAPER_BATCH_UNITS="${TAPER_BATCH_UNITS:-20}"
export MLP_TANGENT_GAIN="${MLP_TANGENT_GAIN:-0}"
export PR416_PARALLEL_RANK="${PR416_PARALLEL_RANK:-256}"
export PR416_PARALLEL_RELU="${PR416_PARALLEL_RELU:-1}"
export PR416_FACTOR_LR="${PR416_FACTOR_LR:-0.35}"
export SPEC_LARGE="${SPEC_LARGE:-1}"
export SPEC_SMALL="${SPEC_SMALL:-1}"
export FILTER_POWER="${FILTER_POWER:-1024}"
export FILTER_BANKS="${FILTER_BANKS:-vo_bank}"
export SPECTRUM_SOURCE="${SPECTRUM_SOURCE:-momentum}"
export POLAR_MODE="${POLAR_MODE:-ps3_64_moe}"
export MOE_MARGIN_OVERRIDE="${MOE_MARGIN_OVERRIDE:-1.0}"
export SCREEN_SERIES="${SCREEN_SERIES:-rtx461}"
label="${RTX_LABEL:-base}"
if [[ -z "${SCREEN_SETTINGS:-}" ]]; then
    seeds="${RTX_SEEDS:-$TRAIN_SEED}"
    items=()
    for s in $seeds; do
        items+=("{\"name\": \"${label}_s${s}\", \"seed\": ${s}, \"gains\": [0.25, 1]}")
    done
    SCREEN_SETTINGS="[$(IFS=,; echo "${items[*]}")]"
    export SCREEN_SETTINGS
fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
export TRACK1_OUTPUT_DIR="${TRACK1_OUTPUT_DIR:-$PWD/logs/rtx461-${label}-${stamp}}"
mkdir -p "$TRACK1_OUTPUT_DIR"
echo "RTX461_LAUNCH commit=$(git rev-parse --short HEAD 2>/dev/null || echo none) out=$TRACK1_OUTPUT_DIR settings=$SCREEN_SETTINGS"
torchrun --standalone --nproc_per_node=1 train_gpt_rtx.py "$@" 2>&1 | tee "$TRACK1_OUTPUT_DIR/console.txt"
