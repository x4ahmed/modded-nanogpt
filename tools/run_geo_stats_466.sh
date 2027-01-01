#!/usr/bin/env bash
# Single RTX 5090 diagnostic. Leave the radius pool to a separate launch.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
# Match the #466 launcher defaults even if the shell was used for earlier screens.
unset "${!RTX_@}" "${!SCREEN_@}" "${!TRACK1_@}" "${!SPEEDRUN_@}"
unset TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN \
      PR416_PARALLEL_RANK PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER \
      FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE MOE_MARGIN_OVERRIDE EXACT_LEVERS
mkdir -p logs
out="$PWD/logs/rtx461-geostats-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$out"
echo "GEO_STATS smoke commit=$(git rev-parse --short HEAD) out=$out"
python -u tests/check_rtx5090.py --env RTX_GEO_STATS=1 2>&1 | tee "$out/smoke.txt"
grep -q '^RTX5090_CHECK status=pass updates=2' "$out/smoke.txt"
grep -q '^GEO_STATS step 0;' "$out/smoke.txt"
export TRACK1_OUTPUT_DIR="$out" RTX_GEO_STATS=1 RTX_SEEDS=1400 RTX_LABEL=geostats
bash run_rtx.sh
log="$out/geo-stats-geostats_s1400.jsonl"
grep -q '^step:1463/1463 val_loss:' "$out/console.txt"
if [[ $(wc -l < "$log") -ne 59 ]]; then
    echo "Expected 59 diagnostic records in $log" >&2
    exit 1
fi
python tools/geo_stats_summary.py "$log" | tee "$out/summary.txt"
echo "GEO_STATS done $out/summary.txt"
