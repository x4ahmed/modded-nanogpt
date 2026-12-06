#!/usr/bin/env bash
# Everything that runs inside the record's Docker image on the 8xH100 node, from the repository root.
#
#   node.sh smoke                     setup, the FA3 window check (gpu_check.py), one candidate run
#   node.sh profile [args]            setup, FA3 time per layer and stage, record vs caps (fa3_profile.py)
#   node.sh diag [args]               setup, the FA3 profile, then two ATTN_DIAG runs (reach 0 and 128): diag/
#   node.sh pool <candidate> <base>   setup, the interleaved pool (run_pool.sh: this branch, PAIRED_REACH=128 by
#                                     default, vs PR #414 at 5df6c16), the statistics (planned: pool 24 12)
#
# Setup is idempotent: the stack check, the data, and the attention kernel pre-seeded into a cache next
# to the repository so the runs go offline (anonymous get_kernel can return 401: record #92's README,
# "Five things that will bite you", item 2). PR #414 (and this branch) need the same stack as record #92
# (torch 2.10.0+cu128, Triton 3.6.0, CUDA 13.1 image, FA3 devenpzak/flash-attn3-12864 @ 64c1e6d1) plus
# tiktoken (prefix table, canonical mask; in #414's requirements.txt) and Triton's Gluon (the dense G3
# kernel, which main() requires): the stack check below covers all of them before a run is paid for.
set -euo pipefail

here=records/track_1_short/2026-12-06_PairedWindow128On414
[[ -f train_gpt.py && -d $here ]] || { echo "run from the repository root" >&2; exit 1; }
mode=${1:?smoke or pool}

git config --global --add safe.directory '*'
python - <<'PY'
import tiktoken  # noqa: F401  (PR #414's prefix table and canonical mask)
import torch
import triton
from triton.experimental import gluon  # noqa: F401  (PR #414's dense G3 kernel)
assert torch.__version__ == "2.10.0+cu128", f"torch {torch.__version__}: not the record's pinned build"
assert triton.__version__ == "3.6.0", f"triton {triton.__version__}: PR #414 certified 3.6.0"
assert torch.cuda.device_count() == 8, f"{torch.cuda.device_count()} GPUs visible, the run needs 8"
names = {torch.cuda.get_device_name(i) for i in range(8)}
assert all("H100" in name for name in names), f"not H100s: {names}"
print(f"stack ok: torch {torch.__version__}, triton {triton.__version__} with gluon, tiktoken, 8x {names.pop()}")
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
echo "setup ok: data present, attention kernel cached in $HF_HOME, runs go offline"

case $mode in
    smoke)
        python "$here/gpu_check.py"
        bash run.sh
        ;;
    profile)
        python "$here/fa3_profile.py" "${@:2}"
        ;;
    diag)
        # analysis/attn-diag-414-h100: the FA3 profile (with the window sweep), then one diagnostic run each of
        # PR #414's windows (PAIRED_REACH=0) and window 128: ATTN_DIAG=1 records every layer's attention at the end
        # of each stage and at the final validation (track_1_short/attn_diag.py). Everything lands in $here/diag/.
        mkdir -p "$here/diag"
        python "$here/fa3_profile.py" "${@:2}" 2>&1 | tee "$here/diag/fa3_profile.txt"
        for reach in 0 128; do
            before=$(ls logs 2>/dev/null | sort || true)
            ATTN_DIAG=1 PAIRED_REACH=$reach torchrun --standalone --nproc_per_node=8 train_gpt.py
            log=$(comm -13 <(echo "$before") <(ls logs | sort) | grep '\.txt$')
            cp "logs/$log" "$here/diag/attn_reach${reach}_$log"
            grep -c "^ATTN_DIAG_JSON" "$here/diag/attn_reach${reach}_$log" | sed "s/^/reach $reach: diagnostic points recorded: /"
        done
        ;;
    pool)
        bash "$here/run_pool.sh" "${2:?candidate runs}" "${3:?baseline runs}"
        pip install -q scipy
        python "$here/pool_statistics.py"
        ;;
    *)
        echo "unknown mode $mode" >&2; exit 1 ;;
esac
