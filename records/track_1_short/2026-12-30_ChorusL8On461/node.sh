#!/usr/bin/env bash
# Everything that runs inside the chorus461 image (Dockerfile here) on the 8xH100 node, from the repository root.
#
#   node.sh poolA                  setup, GPU check, pool A: #461 vs Chorus lean, both at 1495 steps, seeds 1400-1415,
#                                  ABBA blocks of 8 seeds per process (#461's protocol); then the statistics, which
#                                  print the pre-registered step cut and the poolB line to run
#   node.sh poolB <scheduled>      setup, pool B: #461 (1495 steps) vs lean with NUM_SCHEDULED_ITERATIONS=<scheduled>
#                                  (#461: 1455), seeds 1416-1431, the same ABBA blocks; then the statistics
#   node.sh stats                  the statistics of the blocks finished so far
# A stopped pool resumes: rerun the same line; finished blocks are kept (runner.py).
#
# Setup is idempotent: the stack check, the data, the attention kernel pre-seeded into a cache next to the
# repository (runs go offline), and two trainer trees built from git: base/ = PR #461 at 6a5a4e7, cand/ = this
# checkout's HEAD (both: train_gpt.py, run.sh, track_1_short, LICENSE; #461's README does the same).
set -euo pipefail

here=records/track_1_short/2026-12-30_ChorusL8On461
[[ -f train_gpt.py && -d $here ]] || { echo "run from the repository root" >&2; exit 1; }
mode=${1:?poolA, poolB <scheduled> or stats}
work=$(cd .. && pwd)/chorus461
base_commit=6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc

if [[ $mode == stats ]]; then
    python "$here/pool_stats.py" "$work"
    exit 0
fi

git config --global --add safe.directory '*'
python - <<'PY'
import ctypes, importlib.util, sys
sys.path.insert(0, "/opt/polar-switch")
import tiktoken, torch, triton  # noqa: F401
from triton.experimental import gluon  # noqa: F401
from quack.gemm_interface import gemm, gemm_add, gemm_symmetric  # noqa: F401  (#461's ozl_polar.py imports)
from polar_switch.coefficients import PS3_55, PS3_64  # noqa: F401
from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out  # noqa: F401
assert torch.__version__ == "2.10.0+cu128", f"torch {torch.__version__}: not the pinned build"
assert triton.__version__ == "3.6.0", f"triton {triton.__version__}: #461 uses 3.6.0"
assert importlib.util.find_spec("scipy"), "scipy missing (the statistics)"
ctypes.CDLL("libcublasLt.so.12")
assert torch.cuda.device_count() == 8, f"{torch.cuda.device_count()} GPUs visible, the run needs 8"
names = {torch.cuda.get_device_name(i) for i in range(8)}
assert all("H100" in name for name in names), f"not H100s: {names}"
print(f"stack ok: torch {torch.__version__}, triton {triton.__version__}, quack, cutlass dsl, polar-switch, 8x {names.pop()}")
PY
nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 | awk -F. '{ if ($1 < 580) { print "driver " $0 " is below 580"; exit 1 } else print "driver " $0 " ok" }'
[[ -f /usr/local/cuda/include/cuda_bf16.h ]] || { echo "CUDA headers missing (cross_entropy.py needs them)" >&2; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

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

git cat-file -e "$base_commit^{commit}" 2>/dev/null || git fetch -q https://github.com/KellerJordan/modded-nanogpt.git refs/pull/461/head
mkdir -p "$work/data"
for arm in base cand; do
    rev=$([[ $arm == base ]] && echo "$base_commit" || git rev-parse HEAD)
    if [[ ! -f $work/$arm/.rev || $(cat "$work/$arm/.rev") != "$rev" ]]; then
        rm -rf "$work/$arm" && mkdir -p "$work/$arm"
        git archive "$rev" train_gpt.py run.sh track_1_short LICENSE | tar -x -C "$work/$arm"
        echo "$rev" > "$work/$arm/.rev"
    fi
done
ln -sfn "$(pwd)/data/fineweb10B" "$work/data/fineweb10B"
export DATA_PATH=$work OMP_NUM_THREADS=1 NPROC_PER_NODE=8 PYTHONNOUSERSITE=1
echo "setup ok: data, attention kernel cached in $HF_HOME (offline), trees base=$(cat "$work/base/.rev" | cut -c1-7) cand=$(cat "$work/cand/.rev" | cut -c1-7)"

python "$here/gpu_check.py"
case $mode in
    poolA) python -u "$here/runner.py" "$work" poolA ;;
    poolB) python -u "$here/runner.py" "$work" poolB --scheduled "${2:?poolB needs <scheduled>}" ;;
    *) echo "unknown mode $mode" >&2; exit 1 ;;
esac
python "$here/pool_stats.py" "$work"
