#!/usr/bin/env bash
# Phase 1 of the shared-QK study on one RTX 5090 (docs/shared-qk-466.md): the GPU correctness checks, a quick
# benchmark pass (the smoke), the full benchmark, then the summary tables. No training.
set -euo pipefail
cd "$(dirname "$0")/.."
# The launcher's defaults (the schedule's microbatches) even if the shell was used for earlier runs.
unset "${!RTX_@}" "${!SCREEN_@}" "${!TRACK1_@}" "${!SPEEDRUN_@}"
unset TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN \
      PR416_PARALLEL_RANK PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER \
      FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE MOE_MARGIN_OVERRIDE EXACT_LEVERS
export PORTABLE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
out="$PWD/logs/shared-qk-466-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$out"
echo "SHARED_QK launch commit=$(git rev-parse --short HEAD) out=$out"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv | tee "$out/gpu.txt"

python -u tests/check_shared_qk.py --out "$out/check.json" 2>&1 | tee "$out/check.txt"
grep -q '^SHARED_QK_CHECK status=pass' "$out/check.txt"

python -u tools/shared_qk_bench.py --quick --out "$out/bench-quick.json" 2>&1 | tee "$out/bench-quick.txt"
grep -q '^SHARED_QK_BENCH done' "$out/bench-quick.txt"

python -u tools/shared_qk_bench.py --out "$out/bench.json" 2>&1 | tee "$out/bench.txt"
grep -q '^SHARED_QK_BENCH done' "$out/bench.txt"

python tools/shared_qk_summary.py --bench "$out/bench.json" --check "$out/check.json" | tee "$out/summary.txt"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv | tee -a "$out/gpu.txt"
echo "SHARED_QK done $out"
