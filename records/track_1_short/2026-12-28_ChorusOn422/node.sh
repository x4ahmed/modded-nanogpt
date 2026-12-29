#!/usr/bin/env bash
# Everything that runs inside the record's Docker image on the 8xH100 node, from the repository root.
#
#   node.sh smoke                            setup, the fp8 GPU check (gpu_check.py), one fp8 run (seed 99, not in
#                                            any pool; it also warms the compile cache), its proof lines
#   node.sh pool1 [seeds=4]                  setup, pool 1 (run_pool.sh: #422 at fc772cf and fp8, 1049 steps,
#                                            paired by seed), then the statistics with the step cut to use
#   node.sh pool2 <scheduled> [runs=12] [first=0]
#                                            setup, pool 2 (fp8 at the cut, one #422 leg per four cut runs),
#                                            then the statistics; time left: rerun with first = runs done
#   node.sh stats                            the statistics of the logs copied so far
#   node.sh proj                             setup, one CHORUS=proj run (seed 0, 1049 steps) into proj/: its time
#                                            against pool 1's #422 seed 0 (stage_time.py proj); not a pool arm
#   node.sh insights                         stage_time.py for fp8 (and proj), then chorus_bench.py on GPU 0
#                                            (the read alone: proj vs fp8 kernel time); run with the pool stopped
#
# Setup is idempotent: the stack check, the data, and the attention kernel pre-seeded into a cache next to the
# repository so the runs go offline (anonymous get_kernel can return 401: record #92's README, "Five things that
# will bite you", item 2). #422 needs the same stack as #414 and record #92 (torch 2.10.0+cu128, Triton 3.6.0 with
# Gluon, CUDA 13.1 image, FA3 devenpzak/flash-attn3-12864 @ 64c1e6d1, tiktoken) plus libcublasLt.so.12 (its README):
# the stack check below covers them before a run is paid for. TORCHINDUCTOR_COMPILE_THREADS is unset, as in #422's
# confirmation runs.
set -euo pipefail

here=records/track_1_short/2026-12-28_ChorusOn422
[[ -f train_gpt.py && -d $here ]] || { echo "run from the repository root" >&2; exit 1; }
mode=${1:?smoke, pool1, pool2, stats, proj or insights}

if [[ $mode == stats ]]; then
    pip install -q scipy
    python "$here/pool_statistics.py"
    exit 0
fi

git config --global --add safe.directory '*'
pip install -q scipy  # the statistics, also run live from a second shell (docker exec) between legs
python - <<'PY'
import ctypes
import tiktoken  # noqa: F401  (the prefix table and canonical mask)
import torch
import triton
from triton.experimental import gluon  # noqa: F401  (the dense G3 kernel)
assert torch.__version__ == "2.10.0+cu128", f"torch {torch.__version__}: not the record's pinned build"
assert triton.__version__ == "3.6.0", f"triton {triton.__version__}: #422 certified 3.6.0"
ctypes.CDLL("libcublasLt.so.12")  # #422's cuBLASLt plans
assert torch.cuda.device_count() == 8, f"{torch.cuda.device_count()} GPUs visible, the run needs 8"
names = {torch.cuda.get_device_name(i) for i in range(8)}
assert all("H100" in name for name in names), f"not H100s: {names}"
print(f"stack ok: torch {torch.__version__}, triton {triton.__version__} with gluon, tiktoken, cublasLt 12, 8x {names.pop()}")
PY
nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 | awk -F. '{ if ($1 < 580) { print "driver " $0 " is below 580: the record README says the run is then ~35% slower"; exit 1 } else print "driver " $0 " ok" }'

python data/cached_fineweb10B.py 9

export HF_HOME=${HF_HOME:-$(cd .. && pwd)/hf-cache}
hub=$HF_HOME/hub
kernel=devenpzak--flash-attn3-12864
if [[ ! -d $hub/kernels--$kernel ]]; then
    hf download devenpzak/flash-attn3-12864 --revision 64c1e6d1f2780e7931839f41426ddcdb564a7cb9
    cp -rl "$hub/models--$kernel" "$hub/kernels--$kernel"
fi
export HF_HUB_OFFLINE=1
unset TORCHINDUCTOR_COMPILE_THREADS
echo "setup ok: data present, attention kernel cached in $HF_HOME, runs go offline"

case $mode in
    smoke)
        python "$here/gpu_check.py"
        before=$(ls logs 2>/dev/null | sort || true)
        CHORUS=fp8 TRAIN_SEED=99 torchrun --standalone --nproc_per_node=8 train_gpt.py
        log=logs/$(comm -13 <(echo "$before") <(ls logs | sort) | grep '\.txt$')
        grep -E "^(CHORUS|chorus |CHORUS_CHECK|step:1049/1049 val_loss)" "$log"
        ;;
    proj)
        [[ -z "${CHORUS+x}${NUM_SCHEDULED_ITERATIONS+x}" ]] || { echo "unset CHORUS and NUM_SCHEDULED_ITERATIONS" >&2; exit 1; }
        mkdir -p "$here/proj"
        before=$(ls logs 2>/dev/null | sort || true)
        CHORUS=proj TRAIN_SEED=0 torchrun --standalone --nproc_per_node=8 train_gpt.py
        log=$(comm -13 <(echo "$before") <(ls logs | sort) | grep '\.txt$')
        cp "logs/$log" "$here/proj/$log"
        grep -E "^(CHORUS|CHORUS_CHECK|step:1049/1049 val_loss)" "$here/proj/$log"
        python "$here/stage_time.py" proj
        ;;
    insights)
        python "$here/stage_time.py" fp8
        [[ -d $here/proj ]] && python "$here/stage_time.py" proj
        python "$here/chorus_bench.py"
        ;;
    pool1|pool2)
        bash "$here/run_pool.sh" "$@"
        python "$here/pool_statistics.py"
        ;;
    *)
        echo "unknown mode $mode" >&2; exit 1 ;;
esac
