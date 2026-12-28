#!/usr/bin/env bash
# Three-arm run pool on one 8xH100 node, paired by seed: #422 untouched (baseline), Chorus proj, Chorus fp8.
#
#   bash records/track_1_short/2026-12-28_ChorusOn422/run_pool.sh <seeds> [first seed]    (planned: 8, i.e. 24 runs)
#
# Seed s runs all three arms with TRAIN_SEED=s, so each candidate is compared with #422 on the same init and data
# order. The leg order rotates with the seed (B P F, P F B, F B P, ...), so no arm always runs first or last.
# Run from the repository root, inside the environment whose torchrun launches the run. The baseline legs run
# #422's own commit from a second checkout (../modded-nanogpt-record-422), so they are its code byte for byte; the
# candidate legs run this branch with CHORUS=proj or CHORUS=fp8. An inherited CHORUS would be ambiguous, so the pool
# refuses one. Each finished log is copied into baseline_422/, proj/ or fp8/ here. A failed leg stops the pool; logs
# already copied stay, and pool_statistics.py reads whatever seeds are complete.
# POOL_DRY_RUN=1 prints the legs and runs nothing.
set -euo pipefail

seeds=${1:?number of seeds}
first=${2:-0}
record_commit=fc772cfb7ba811c417d8c83e88ffb8defc417359  # PR #422
root=$(pwd)
here=$root/records/track_1_short/2026-12-28_ChorusOn422
record=$root/../modded-nanogpt-record-422
dry=${POOL_DRY_RUN:-0}
[[ -z "${CHORUS+x}" ]] || { echo "unset CHORUS: the pool sets it per leg" >&2; exit 1; }
[[ -f train_gpt.py && -d track_1_short ]] || { echo "run from the repository root" >&2; exit 1; }
if [[ $dry != 1 ]]; then
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "commit or drop local changes first" >&2; exit 1; }
    git worktree prune  # a checkout made in an earlier container is gone; forget it
    [[ -d $record ]] || git worktree add --detach "$record" "$record_commit"
    [[ "$(git -C "$record" rev-parse HEAD)" == "$record_commit" ]] || { echo "$record is not the #422 commit" >&2; exit 1; }
    export DATA_PATH=${DATA_PATH:-$root}
    mkdir -p "$here/baseline_422" "$here/proj" "$here/fp8"
fi

leg() {  # leg <arm> <seed>
    local arm=$1 seed=$2 dir=$root mode folder before after log
    case $arm in
        B) dir=$record; mode=off; folder=baseline_422 ;;
        P) mode=proj; folder=proj ;;
        F) mode=fp8; folder=fp8 ;;
    esac
    echo "=== $(date -u +%FT%TZ) seed $seed $folder"
    [[ $dry == 1 ]] && return
    before=$(ls "$dir/logs" 2>/dev/null | sort || true)
    if [[ $arm == B ]]; then
        (cd "$dir" && TRAIN_SEED=$seed torchrun --standalone --nproc_per_node=8 train_gpt.py)
    else
        (cd "$dir" && CHORUS=$mode TRAIN_SEED=$seed torchrun --standalone --nproc_per_node=8 train_gpt.py)
    fi
    after=$(ls "$dir/logs" | sort)
    log=$(comm -13 <(echo "$before") <(echo "$after") | grep '\.txt$')
    [[ $(echo "$log" | wc -l) -eq 1 ]] || { echo "expected one new log in $dir/logs" >&2; exit 1; }
    cp "$dir/logs/$log" "$here/$folder/$log"
    grep -h "^step:[0-9]*/[0-9]* val_loss" "$here/$folder/$log" | tail -1
}

orders=("B P F" "P F B" "F B P")
for ((s = first; s < first + seeds; s++)); do
    for arm in ${orders[$((s % 3))]}; do
        leg "$arm" "$s"
    done
done
echo "=== $(date -u +%FT%TZ) POOL DONE seeds=$first..$((first + seeds - 1))"
