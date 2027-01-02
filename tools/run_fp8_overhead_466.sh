#!/usr/bin/env bash
# The FP8-overhead investigation on ONE RTX 5090 (branch analysis/fp8-overhead-466, docs/fp8-overhead-466.md), in order:
#   check    GPU correctness (tests/check_fp8_overhead.py), then tests/check_rtx5090.py for each RTX_QKV_IMPL
#            (2 real updates + full validation, finite losses/grads/updates, the QKV_IMPL proof line)
#   smoke    quick microbenchmark (T=16384) + a short real-step benchmark (2 rounds, each stage's most frequent step class)
#   full     full microbenchmark (3 shapes x 3 sizes x 4 implementations) + the real-step benchmark (5 rounds, all
#            39 step workload classes of the schedule, each from a primed state snapshot)
#   summary  tools/fp8_overhead_summary.py -> summary.md / summary.json
# Any failed stage stops the run (set -e). No full training run.
#   bash tools/run_fp8_overhead_466.sh [out_dir]          FP8OVH_STAGES="check smoke full summary" (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-$PWD/logs/fp8ovh-466-$(date -u +%Y%m%dT%H%M%SZ)}"
stages="${FP8OVH_STAGES:-check smoke full summary}"
mkdir -p "$out"
exec > >(tee -a "$out/launcher.txt") 2>&1
has() { [[ " $stages " == *" $1 "* ]]; }
echo "FP8OVH_LAUNCH commit=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) out=$out stages=$stages"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
t0=$SECONDS

if has check; then
    python -u tests/check_fp8_overhead.py --out "$out/check.json" 2>&1 | tee "$out/check.txt"
    grep -q "FP8OVH_CHECK status=pass" "$out/check.txt"
    for impl in orig direct cached bf16; do
        python -u tests/check_rtx5090.py --seed 999 --env RTX_QKV_IMPL=$impl 2>&1 | tee "$out/rtx5090-$impl.txt"
        grep -q "RTX5090_CHECK status=pass" "$out/rtx5090-$impl.txt"
        if [[ $impl == orig ]]; then
            if grep -q "QKV_IMPL impl=" "$out/rtx5090-$impl.txt"; then   # knob off: no proof line, the original path
                echo "FP8OVH_FAIL the orig check printed a QKV_IMPL line"; exit 1
            fi
        else
            grep -q "QKV_IMPL impl=$impl step_bench=0" "$out/rtx5090-$impl.txt"
        fi
    done
    echo "FP8OVH_STAGE check done $((SECONDS - t0))s"
fi

step_bench() {   # $1 = output folder, then RTX_STEP_BENCH_* settings
    local dir="$1"; shift
    mkdir -p "$dir"
    env "$@" RTX_STEP_BENCH=1 TRAIN_SEED=1400 RTX_LABEL=fp8ovh TRACK1_OUTPUT_DIR="$dir" bash run_rtx.sh
    grep -q "QKV_IMPL impl=orig step_bench=1" "$dir/console.txt"
    grep -q "STEP_BENCH done status=pass" "$dir/console.txt"
}

if has smoke; then
    python -u tools/fp8_overhead_bench.py --quick --out "$out/smoke/bench.json" 2>&1 | tee "$out/smoke-bench.txt"
    grep -q "FP8OVH_BENCH done cases=12 status=pass" "$out/smoke-bench.txt"
    step_bench "$out/smoke/step" RTX_STEP_BENCH_ROUNDS=2 RTX_STEP_BENCH_CLASSES=per-stage RTX_STEP_BENCH_PROFILE_STAGES=1
    python tools/fp8_overhead_summary.py --bench "$out/smoke/bench.json" --step "$out/smoke/step/step_bench.json" \
        --check "$out/check.json" --out "$out/smoke/summary.md" > /dev/null
    echo "FP8OVH_STAGE smoke done $((SECONDS - t0))s"
fi

if has full; then
    python -u tools/fp8_overhead_bench.py --out "$out/bench.json" 2>&1 | tee "$out/bench.txt"
    grep -q "FP8OVH_BENCH done cases=36 status=pass" "$out/bench.txt"
    step_bench "$out/step" RTX_STEP_BENCH_ROUNDS=5 RTX_STEP_BENCH_CLASSES=all
    echo "FP8OVH_STAGE full done $((SECONDS - t0))s"
fi

if has summary; then
    python tools/fp8_overhead_summary.py --bench "$out/bench.json" --step "$out/step/step_bench.json" \
        --check "$out/check.json" --out "$out/summary.md"
fi
echo "FP8OVH_DONE out=$out elapsed=$((SECONDS - t0))s"
