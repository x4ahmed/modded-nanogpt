#!/usr/bin/env bash
# Interleaved run pool on one 8xH100 node: this branch (candidate, PAIRED_REACH=128 by default) and
# the untouched PR #414 (baseline, commit 5df6c16, this branch's base).
#
#   bash records/track_1_short/2026-12-06_PairedWindow128On414/run_pool.sh <candidate runs> <baseline runs>   (planned: 24 12)
#
# Run from the repository root, inside the environment whose torchrun launches the run. The baseline
# legs run #414's own commit from a second checkout (../modded-nanogpt-record-414), so they are its
# code byte for byte; both checkouts read the same data. Neither leg sets an environment variable; an inherited
# PAIRED_REACH would change the candidate, so the pool refuses one.
# Legs alternate, the candidate first, so both pools see the same machine state. Each finished log is copied into this folder's this_pr/
# or baseline/ directory. A failed leg stops the pool; logs already copied stay.
set -euo pipefail

candidate_runs=${1:?candidate runs}
baseline_runs=${2:?baseline runs}
record_commit=5df6c1688a602d153bfb8a8f84302d095c483c44  # PR #414
root=$(pwd)
here=$root/records/track_1_short/2026-12-06_PairedWindow128On414
record=$root/../modded-nanogpt-record-414
[[ -z "${PAIRED_REACH+x}" ]] || { echo "unset PAIRED_REACH: the pool runs the branch default (128)" >&2; exit 1; }
[[ -f train_gpt.py && -d track_1_short ]] || { echo "run from the repository root" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "commit or drop local changes first" >&2; exit 1; }
git worktree prune  # a checkout made in an earlier container is gone; forget it
[[ -d $record ]] || git worktree add --detach "$record" "$record_commit"
[[ "$(git -C "$record" rev-parse HEAD)" == "$record_commit" ]] || { echo "$record is not the record commit" >&2; exit 1; }
export DATA_PATH=${DATA_PATH:-$root}
mkdir -p "$here/this_pr" "$here/baseline"

leg() {  # leg <name> <checkout> <log folder>
    local name=$1 dir=$2 folder=$3 before after log
    before=$(ls "$dir/logs" 2>/dev/null | sort || true)
    echo "=== $(date -u +%FT%TZ) $name leg in $dir"
    (cd "$dir" && torchrun --standalone --nproc_per_node=8 train_gpt.py)
    after=$(ls "$dir/logs" | sort)
    log=$(comm -13 <(echo "$before") <(echo "$after") | grep '\.txt$')
    [[ $(echo "$log" | wc -l) -eq 1 ]] || { echo "expected one new log in $dir/logs" >&2; exit 1; }
    cp "$dir/logs/$log" "$here/$folder/$log"
    grep -h "val_loss" "$here/$folder/$log" | tail -1
}

done_candidate=0
done_baseline=0
while (( done_candidate < candidate_runs || done_baseline < baseline_runs )); do
    if (( done_candidate < candidate_runs )); then
        leg candidate "$root" this_pr
        done_candidate=$((done_candidate + 1))
    fi
    # Spread the baseline legs evenly through the candidate legs.
    if (( done_baseline < baseline_runs && done_baseline * candidate_runs < done_candidate * baseline_runs )); then
        leg baseline "$record" baseline
        done_baseline=$((done_baseline + 1))
    fi
done
echo "=== $(date -u +%FT%TZ) POOL DONE candidate=$done_candidate baseline=$done_baseline"
