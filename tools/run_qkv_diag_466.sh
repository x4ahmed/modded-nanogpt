#!/usr/bin/env bash
# RTX_QKV_DIAG on one RTX 5090 (docs/qkv-share-466.md): smoke (2 updates, quick merge test), the projection GEMM
# timing, then one full #466 run at seed 1400 with the diagnostic, then the tables. Diagnostic only: the run's time is
# not a clean measurement (the mid-run points compile the eval graph off the clock).
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
# Match the #466 launcher defaults even if the shell was used for earlier screens.
unset "${!RTX_@}" "${!SCREEN_@}" "${!TRACK1_@}" "${!SPEEDRUN_@}"
unset TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN \
      PR416_PARALLEL_RANK PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER \
      FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE MOE_MARGIN_OVERRIDE EXACT_LEVERS
mkdir -p logs
out="$PWD/logs/rtx466-qkvdiag-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$out"
echo "QKV_DIAG launch commit=$(git rev-parse --short HEAD) out=$out"

python -u tests/check_rtx5090.py --env RTX_QKV_DIAG=1 --env RTX_QKV_DIAG_SURGERY=quick 2>&1 | tee "$out/smoke.txt"
grep -q '^RTX5090_CHECK status=pass updates=2' "$out/smoke.txt"
grep -q '^QKV_DIAG layout ok: 7 layers' "$out/smoke.txt"
grep -q '^QKV_DIAG step 0 chunks:' "$out/smoke.txt"
grep -q '^QKV_SURGERY done variants=4 .*restore_ok=True check_ok=True' "$out/smoke.txt"

python -u tools/qkv_gemm_bench.py 2>&1 | tee "$out/gemm_bench.txt"
grep -q '^QKV_GEMM_BENCH done' "$out/gemm_bench.txt"

export TRACK1_OUTPUT_DIR="$out" RTX_QKV_DIAG=1 RTX_SEEDS=1400 RTX_LABEL=qkvdiag
bash run_rtx.sh
python tools/qkv_diag_summary.py "$out/qkv-diag-qkvdiag_s1400.jsonl" | tee "$out/summary.txt"
grep -q '^step:1463/1463 val_loss:' "$out/console.txt"
grep -Eq '^QKV_SURGERY done variants=[0-9]+ .*restore_ok=True check_ok=True' "$out/console.txt"
echo "QKV_DIAG done $out/summary.txt"
