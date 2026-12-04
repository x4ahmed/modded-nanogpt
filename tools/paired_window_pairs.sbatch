#!/usr/bin/env bash
#SBATCH --job-name=paired-window
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --time=05:00:00
#SBATCH --output=paired-window-%j.slurm.txt
# experiment/paired-window: the seed-999 pairs at RTX_PAIRED_REACH=128 and 64 (docs/paired-window.md), unattended.
# Submit from the repo root of a clean experiment/paired-window checkout (its own clone; DATA_PATH points at the
# data): sbatch tools/paired_window_pairs.sbatch. The GPU is released when the job ends.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/nanogpt/bin/activate
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
mkdir -p logs
echo "BATCH start $(date -Is) host=$(hostname) commit=$(git rev-parse --short HEAD) data=$DATA_PATH"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
for R in 128 64; do
    python -u tools/run_pair.py --seeds 999 --label "paired-window-$R" --candidate-env "RTX_PAIRED_REACH=$R" \
        2>&1 | tee "logs/pair-paired-window-$R.console.txt"
    echo "BATCH pair R=$R done $(date -Is)"
done
echo "BATCH summary"
grep -h "PAIR_COMPLETE" logs/pair-paired-window-*.console.txt
echo "BATCH end $(date -Is)"
