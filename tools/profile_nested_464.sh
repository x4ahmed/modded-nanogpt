#!/usr/bin/env bash
# Host and kernel profile of the nested block on one RTX 5090 (docs/nested-464.md, portable/nested_profile.py):
# the #464 control, then the 8,192 arm, each a short run at seed 1400 to step 1032 with RTX_PROFILE_STEPS=1000:1016
# (clean timing window 1000-1015, profiled window 1016-1031: both inside the nested block, one stage, one attention
# window, all 8 virtual ranks, after the warmup), then the comparison table. About 15 min per arm.
#   bash tools/profile_nested_464.sh
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
ls "$DATA_PATH"/data/fineweb10B/fineweb_val_*.bin >/dev/null 2>&1 || { echo "PROFILE stop: no data under $DATA_PATH"; exit 1; }
while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "PROFILE waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
# run_rtx.sh's frozen defaults and nothing else from this shell.
for v in $(compgen -e | grep -E '^(RTX_|SCREEN_|TRACK1_|SPEEDRUN_)' || true); do unset "$v"; done
unset TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN PR416_PARALLEL_RANK \
    PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE \
    MOE_MARGIN_OVERRIDE
root="$here/logs/profile-nested464-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$root"
echo "PROFILE start commit=$(git rev-parse --short HEAD) out=$root"
for arm in control nested8192; do
    out="$root/$arm"
    if [[ $arm == control ]]; then knobs=(RTX_NESTED=0); else knobs=(RTX_NESTED=1 RTX_NESTED_WIDTH=8192); fi
    echo "PROFILE arm=$arm console=$out/console.txt ($(date -u +%H:%M:%S) UTC)"
    env "${knobs[@]}" RTX_PROFILE_STEPS=1000:1016 RTX_MAX_STEPS=1032 RTX_SEEDS=1400 RTX_LABEL="prof-$arm" \
        TRACK1_OUTPUT_DIR="$out" bash run_rtx.sh > /dev/null 2>&1 || { echo "PROFILE stop: $arm failed, see $out/console.txt"; exit 1; }
    log="$out/console.txt"
    if [[ $arm == control ]]; then
        ! grep -q "^NESTED " "$log" || { echo "PROFILE stop: nested sampling was on in the control"; exit 1; }
    else
        grep -q "^NESTED run parent=14336 width=8192 " "$log" || { echo "PROFILE stop: no nested proof line"; exit 1; }
    fi
    grep -h "^PROFILE_SUMMARY" "$log" | cut -c1-400
    [[ -f "$out/profile-prof-${arm}_s1400.json" ]] || { echo "PROFILE stop: no profile file for $arm"; exit 1; }
done
python tools/profile_nested_464.py "$root/control/profile-prof-control_s1400.json" \
    "$root/nested8192/profile-prof-nested8192_s1400.json" | tee "$root/compare.txt"
echo "PROFILE done: $root/compare.txt"
